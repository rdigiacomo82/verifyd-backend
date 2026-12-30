# ============================================================
#  VeriFYD — video.py
# ============================================================

import os
import re
import uuid
import subprocess
import logging
import requests
import yt_dlp

from config import FFMPEG_BIN, FFPROBE_BIN, TMP_DIR
from video_cpu import tune_upload

log = logging.getLogger("verifyd.video")

# VERIFYD_VIDEO_FORMAT_EXPANSION_PATCH: public video containers supported by upload/link analysis.
# Keep final certified output normalized to MP4; ffprobe validates actual video streams.
VIDEO_ALLOWED_EXTENSIONS = {
    ".mp4", ".mov", ".m4v", ".avi", ".webm", ".mkv",
    ".mpg", ".mpeg", ".3gp", ".3g2", ".mts", ".m2ts",
    ".ts", ".ogv", ".flv", ".wmv",
}
VIDEO_FORMAT_LABEL = "MP4, MOV, M4V, AVI, WEBM, MKV, MPEG/MPG, 3GP/3G2, MTS/M2TS, TS, OGV, FLV, WMV"


# ── SMVD RapidAPI config ──────────────────────────────────────
# Social Media Video Downloader by Emmanuel David
RAPIDAPI_KEY  = os.environ.get("RAPIDAPI_KEY", "")
SMVD_HOST     = "social-media-video-downloader.p.rapidapi.com"
SMVD_BASE     = "https://social-media-video-downloader.p.rapidapi.com"

# Platforms SMVD handles
SMVD_DOMAINS = (
    "youtube.com", "youtu.be",
    "tiktok.com",
    "instagram.com",
    "facebook.com", "fb.watch",
)

# yt-dlp handles these without issues
YTDLP_DOMAINS = (
    "twitter.com", "x.com", "t.co",
    "reddit.com", "v.redd.it",
    "twitch.tv",
    "vimeo.com",
    "dailymotion.com",
    "streamable.com",
    "rumble.com",
)


def is_valid_video(path: str) -> bool:
    """
    Use ffprobe to verify the file is a readable video before processing.
    Returns True if the file contains at least one video stream.
    """
    cmd = [
        FFPROBE_BIN,
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=codec_type",
        "-of", "default=noprint_wrappers=1:nokey=1",
        path,
    ]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    output = r.stdout.decode().strip()
    return r.returncode == 0 and output == "video"


def _download_from_url(direct_url: str, output_path: str) -> None:
    """Download a direct video URL to output_path using requests."""
    headers = {"User-Agent": "Mozilla/5.0"}
    r = requests.get(direct_url, stream=True, timeout=60, headers=headers)
    r.raise_for_status()
    with open(output_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=65536):
            if chunk:
                f.write(chunk)



def _normalize_social_video_for_detection(path: str, source: str = "") -> None:
    """
    Normalize social-platform link downloads before detection.

    TikTok/Instagram/Facebook links often arrive as HEVC/H.265 platform re-encodes,
    while manual uploads are usually H.264 MP4s. HEVC/social transcodes can exaggerate
    DCT/grid/edge/shadow/omni-flow signals. Re-encoding to H.264 keeps link analysis
    closer to upload analysis.
    """
    src = str(source or "").lower()
    # VERIFYD_X_TWITTER_LINK_NORMALIZE_V1
    # Include Twitter/X yt-dlp downloads in social normalization so link analysis
    # matches manual upload analysis of the same social video content.
    if not any(s in src for s in ("tiktok", "instagram", "facebook", "fb.watch", "youtube", "smvd", "twitter", "x.com", "t.co")):
        return
    if not path or not os.path.exists(path):
        return

    try:
        import json as _json

        probe = subprocess.run(
            [
                FFPROBE_BIN, "-v", "quiet",
                "-print_format", "json",
                "-show_streams",
                path,
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )

        if probe.returncode != 0 or not probe.stdout.strip():
            return

        data = _json.loads(probe.stdout)
        codec = "unknown"
        width = 0
        height = 0

        for stream in data.get("streams", []) or []:
            if stream.get("codec_type") == "video":
                codec = str(stream.get("codec_name") or "unknown").lower()
                width = int(stream.get("width") or 0)
                height = int(stream.get("height") or 0)
                break

        _is_x_twitter = any(s in src for s in ("twitter", "x.com", "t.co"))
        needs_normalize = (
            codec in ("hevc", "h265", "bytevc1") or
            width > 720 or
            (height > 1280 and height > width) or
            (_is_x_twitter and height > width and width >= 540)
        )

        if not needs_normalize:
            log.info(
                "social normalize: source=%s skip codec=%s size=%sx%s",
                src, codec, width, height,
            )
            return

        tmp_out = path + ".h264norm.mp4"

        _target_width = 320 if _is_x_twitter else 576
        cmd = [
            FFMPEG_BIN, "-y",
            "-i", path,
            "-map", "0:v:0",
            "-map", "0:a?",
            "-vf", f"scale='min(iw,{_target_width})':-2",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-crf", "24",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "128k",
            "-movflags", "+faststart",
            tmp_out,
        ]

        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)

        if r.returncode != 0 or not os.path.exists(tmp_out) or os.path.getsize(tmp_out) < 1024:
            log.warning(
                "social normalize: ffmpeg failed source=%s codec=%s size=%sx%s err=%s",
                src, codec, width, height, r.stderr.decode(errors="replace")[-300:],
            )
            try:
                if os.path.exists(tmp_out):
                    os.remove(tmp_out)
            except Exception:
                pass
            return

        os.replace(tmp_out, path)

        log.info(
            "social normalize: source=%s original_codec=%s original=%sx%s normalized=h264 path=%s",
            src, codec, width, height, path,
        )

    except Exception as e:
        log.warning("social normalize: skipped source=%s error=%s", src, e)


def _extract_video_id(url: str) -> str:
    """Extract YouTube video ID from various URL formats."""
    import re
    patterns = [
        r'(?:v=|youtu\.be/|shorts/)([a-zA-Z0-9_-]{11})',
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return ""


def _try_smvd_youtube(url: str, output_path: str) -> bool:
    """
    Download YouTube video via SMVD API.
    Returns True on success, False on failure.
    """
    video_id = _extract_video_id(url)
    if not video_id:
        log.warning("SMVD: could not extract YouTube video ID from %s", url)
        return False

    headers = {
        "x-rapidapi-key":  RAPIDAPI_KEY,
        "x-rapidapi-host": SMVD_HOST,
    }

    # Request video details with 720p rendered format for better forensic signal.
    # 720p = 1,280x720 = 921,600px vs 480p = 854x480 = 401,380px — more than 2x the pixels.
    # More pixels = more forensic signal for both signal detector and GPT vision.
    # SMVD falls back to best available if 720p is not offered by this video.
    params = {
        "videoId":          video_id,
        "renderableFormats": "720p",
        "urlAccess":        "proxied",
        "getTranscript":    "false",
    }

    log.info("SMVD YouTube: requesting video ID %s", video_id)
    resp = requests.get(
        f"{SMVD_BASE}/youtube/v3/video/details",
        headers=headers,
        params=params,
        timeout=30,
    )

    if resp.status_code != 200:
        log.warning("SMVD YouTube: API returned %d — %s", resp.status_code, resp.text[:200])
        return False

    data = resp.json()

    if data.get("error"):
        log.warning("SMVD YouTube: API error: %s", data["error"])
        return False

    contents = data.get("contents", [])
    if not contents:
        log.warning("SMVD YouTube: no contents in response")
        return False

    content = contents[0]

    # ── Try renderableVideos first (pre-merged video+audio) ───
    renderable = content.get("renderableVideos", [])
    for rv in renderable:
        render_config = rv.get("renderConfig", {})
        execution_url = render_config.get("executionUrl", "")
        status_url    = render_config.get("statusUrl", "")

        if not execution_url:
            continue

        log.info("SMVD YouTube: triggering render for %s (requested 720p)", rv.get("label", "?"))
        try:
            # Trigger render (no auth needed)
            exec_resp = requests.get(execution_url, timeout=30)
            if exec_resp.status_code not in (200, 202):
                log.warning("SMVD render trigger failed: %d", exec_resp.status_code)
                continue

            # Poll status via WebSocket-style HTTP polling
            import time
            import websocket  # websocket-client

            download_url = None
            deadline = time.time() + 120  # 2 min timeout

            def on_message(ws, message):
                nonlocal download_url
                import json
                try:
                    msg = json.loads(message)
                    log.info("SMVD render status: %s", msg.get("status"))
                    if msg.get("status") == "done":
                        download_url = msg.get("output", {}).get("url", "")
                        ws.close()
                    elif msg.get("status") in ("failed", "error"):
                        ws.close()
                except Exception:
                    pass

            def on_error(ws, error):
                log.warning("SMVD render WS error: %s", error)
                ws.close()

            ws = websocket.WebSocketApp(
                status_url,
                on_message=on_message,
                on_error=on_error,
            )
            ws.run_forever(ping_timeout=10)

            if download_url:
                log.info("SMVD YouTube: render complete, downloading")
                _download_from_url(download_url, output_path)
                size = os.path.getsize(output_path)
                if size > 1024:
                    log.info("SMVD YouTube render: success — %d bytes", size)
                    return True

        except Exception as e:
            log.warning("SMVD render error: %s", e)
            continue

    # ── Fallback: try direct video URLs ───────────────────────
    videos = content.get("videos", [])
    audios = content.get("audios", [])

    # Find best video at 480p or lower
    video_url = None
    audio_url = None

    preferred = ["720p", "480p", "360p", "240p", "144p"]
    for quality in preferred:
        for v in videos:
            if v.get("label", "").startswith(quality):
                video_url = v.get("url", "")
                break
        if video_url:
            break

    # If no preferred quality found, take the last (lowest) video
    if not video_url and videos:
        video_url = videos[-1].get("url", "")

    # Get audio stream
    if audios:
        audio_url = audios[0].get("url", "")

    if not video_url:
        log.warning("SMVD YouTube: no video URL found in response")
        return False

    # If we have separate video+audio, merge with ffmpeg
    if audio_url and video_url != audio_url:
        log.info("SMVD YouTube: merging video+audio with ffmpeg")
        video_tmp = output_path + ".video.mp4"
        audio_tmp = output_path + ".audio.m4a"
        try:
            _download_from_url(video_url, video_tmp)
            _download_from_url(audio_url, audio_tmp)

            cmd = [
                FFMPEG_BIN, "-y",
                "-i", video_tmp,
                "-i", audio_tmp,
                "-c:v", "copy",
                "-c:a", "copy",
                "-movflags", "+faststart",
                output_path,
            ]
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
            if r.returncode != 0:
                log.warning("SMVD ffmpeg merge failed: %s", r.stderr.decode()[-200:])
                return False

            size = os.path.getsize(output_path)
            if size > 1024:
                log.info("SMVD YouTube merged: success — %d bytes", size)
                try:
                    import json as _ytj
                    _sc = output_path.replace(".mp4", ".meta.json")
                    with open(_sc, "w") as _sf:
                        _ytj.dump({"aigc_label_type": 0, "source": "youtube"}, _sf)
                    log.info("SMVD YouTube: wrote source sidecar → %s", _sc)
                except Exception as _e:
                    log.warning("SMVD YouTube: sidecar write failed: %s", _e)
                return True
        finally:
            for f in (video_tmp, audio_tmp):
                if os.path.exists(f):
                    os.remove(f)
    else:
        # Single stream — just download directly
        _download_from_url(video_url, output_path)
        size = os.path.getsize(output_path)
        if size > 1024:
            log.info("SMVD YouTube direct: success — %d bytes", size)
            try:
                import json as _ytj2
                _sc2 = output_path.replace(".mp4", ".meta.json")
                with open(_sc2, "w") as _sf2:
                    _ytj2.dump({"aigc_label_type": 0, "source": "youtube"}, _sf2)
                log.info("SMVD YouTube: wrote source sidecar → %s", _sc2)
            except Exception as _e2:
                log.warning("SMVD YouTube: sidecar write failed: %s", _e2)
            return True

    return False


def _try_smvd_tiktok(url: str, output_path: str) -> bool:
    """Download TikTok video via SMVD API."""
    headers = {
        "x-rapidapi-key":  RAPIDAPI_KEY,
        "x-rapidapi-host": SMVD_HOST,
    }
    params = {"url": url}

    log.info("SMVD TikTok: requesting %s", url)
    resp = requests.get(
        f"{SMVD_BASE}/tiktok/v3/post/details",
        headers=headers,
        params=params,
        timeout=30,
    )

    if resp.status_code != 200:
        log.warning("SMVD TikTok: API returned %d", resp.status_code)
        return False

    data = resp.json()
    if data.get("error"):
        log.warning("SMVD TikTok: API error: %s", data["error"])
        return False

    contents = data.get("contents", [])
    if not contents:
        return False

    # Extract AIGC label from SMVD post metadata and save as sidecar
    # so detection.py can apply the same metadata override as uploaded files
    try:
        post_meta = contents[0] if contents else {}
        aigc_label = (
            post_meta.get("aigc_label_type") or
            post_meta.get("aigc_label") or
            data.get("aigc_label_type") or
            data.get("aigc_label") or
            post_meta.get("extra", {}).get("aigc_label_type") or
            0
        )
        log.info("SMVD TikTok: aigc_label_type=%s", aigc_label)
        # Write sidecar JSON — detection.py will read this
        import json as _json
        sidecar = output_path.replace(".mp4", ".meta.json")
        with open(sidecar, "w") as sf:
            _json.dump({"aigc_label_type": aigc_label, "source": "tiktok"}, sf)
    except Exception as meta_err:
        log.warning("SMVD TikTok: could not extract AIGC metadata: %s", meta_err)

    videos = contents[0].get("videos", [])
    if not videos:
        return False

    # Log all available qualities for debugging
    for v in videos:
        log.info("SMVD TikTok available: quality=%s size=%s url_preview=%s",
                 v.get("quality", v.get("label", "unknown")),
                 v.get("size", "?"),
                 v.get("url", "")[:60])

    # Prefer the smallest usable TikTok video stream.
    #
    # Why:
    # - Manual TikTok downloads are usually lower-resolution H.264 social encodes.
    # - SMVD/RapidAPI may expose higher-res HEVC or alternate platform encodes.
    # - Those high-res/social transcodes can exaggerate forensic signals
    #   such as edge crawl, frozen saturation, and omni-flow noise.
    # - Choosing the smallest usable video stream keeps link-analysis closer
    #   to the same content users get when they manually upload the TikTok file.
    def _vfyd_int_size(value):
        try:
            if value is None:
                return 0
            s = str(value).strip().lower().replace(",", "")
            mult = 1
            if s.endswith("kb"):
                mult = 1024
                s = s[:-2]
            elif s.endswith("mb"):
                mult = 1024 * 1024
                s = s[:-2]
            elif s.endswith("gb"):
                mult = 1024 * 1024 * 1024
                s = s[:-2]
            return int(float(s) * mult)
        except Exception:
            return 0

    def _vfyd_quality_height(v):
        q = str(v.get("quality", v.get("label", ""))).lower()
        nums = []
        for m in re.findall(r'(\d{3,4})p', q):
            try:
                nums.append(int(m))
            except Exception:
                pass
        for m in re.findall(r'[_\- ](\d{3,4})(?:[_\- ]|$)', q):
            try:
                nums.append(int(m))
            except Exception:
                pass
        return min(nums) if nums else 9999

    candidates = []
    for v in videos:
        direct = v.get("url", "")
        if not direct:
            continue
        quality = str(v.get("quality", v.get("label", "unknown"))).lower()
        size = _vfyd_int_size(v.get("size"))
        height = _vfyd_quality_height(v)

        # Prefer known social/mobile qualities; penalize HD when smaller options exist.
        q_rank = 50
        if any(x in quality for x in ("low", "lowest", "sd", "360", "480", "540", "normal")):
            q_rank = 0
        elif any(x in quality for x in ("720", "hd", "1080", "fhd", "uhd", "2k", "4k")):
            q_rank = 90

        candidates.append({
            "url": direct,
            "quality": quality,
            "size": size,
            "height": height,
            "q_rank": q_rank,
        })

    video_url = None
    if candidates:
        # If SMVD gives sizes, size is the best proxy for the user-facing TikTok download.
        # Otherwise fall back to quality label / height.
        any_size = any(c["size"] > 0 for c in candidates)
        if any_size:
            candidates.sort(key=lambda c: (
                c["size"] if c["size"] > 0 else 10**18,
                c["q_rank"],
                c["height"],
            ))
        else:
            candidates.sort(key=lambda c: (
                c["q_rank"],
                c["height"],
            ))

        selected = candidates[0]
        video_url = selected["url"]
        log.info(
            "SMVD TikTok: selected smallest usable stream quality=%s size=%s height=%s",
            selected["quality"],
            selected["size"] or "?",
            selected["height"] if selected["height"] != 9999 else "?",
        )

    # Fallback: take last video (usually lowest quality)
    if not video_url:
        video_url = videos[-1].get("url", "")
        log.info("SMVD TikTok: fallback to last video in list")

    if not video_url:
        return False

    _download_from_url(video_url, output_path)
    _normalize_social_video_for_detection(output_path, "tiktok")
    size = os.path.getsize(output_path)
    if size > 1024:
        log.info("SMVD TikTok: success — %d bytes", size)
        return True
    return False


def _try_smvd_instagram(url: str, output_path: str) -> bool:
    """Download Instagram video via SMVD API."""
    import re
    # Extract shortcode from Instagram URL
    match = re.search(r'/(?:p|reel|reels)/([A-Za-z0-9_-]+)', url)
    if not match:
        log.warning("SMVD Instagram: could not extract shortcode from %s", url)
        return False

    shortcode = match.group(1)
    headers = {
        "x-rapidapi-key":  RAPIDAPI_KEY,
        "x-rapidapi-host": SMVD_HOST,
    }
    params = {"shortcode": shortcode}

    log.info("SMVD Instagram: requesting shortcode %s", shortcode)
    resp = requests.get(
        f"{SMVD_BASE}/instagram/v3/media/post/details",
        headers=headers,
        params=params,
        timeout=30,
    )

    if resp.status_code != 200:
        log.warning("SMVD Instagram: API returned %d", resp.status_code)
        return False

    data = resp.json()
    if data.get("error"):
        log.warning("SMVD Instagram: API error: %s", data["error"])
        return False

    contents = data.get("contents", [])
    if not contents:
        return False

    videos = contents[0].get("videos", [])
    if not videos:
        return False

    # Log all available qualities for debugging
    for v in videos:
        log.info("SMVD TikTok available: quality=%s size=%s url_preview=%s",
                 v.get("quality", v.get("label", "unknown")),
                 v.get("size", "?"),
                 v.get("url", "")[:60])

    # Prefer lowest quality — matches what users manually download from TikTok
    # and produces more consistent detection results. High-res SMVD encodes
    # have different noise characteristics that confuse the signal detector.
    preferred_qualities = ["low", "normal", "sd", "360p", "480p", "540p", "lowest_540", "adapt_540", "normal_540", "720p", "hd", "1080p"]
    video_url = None
    for q in preferred_qualities:
        for v in videos:
            quality = str(v.get("quality", v.get("label", ""))).lower()
            if q in quality:
                video_url = v.get("url", "")
                log.info("SMVD TikTok: selected quality=%s", quality)
                break
        if video_url:
            break

    # Fallback: take last video (usually lowest quality)
    if not video_url:
        video_url = videos[-1].get("url", "")
        log.info("SMVD TikTok: fallback to last video in list")

    if not video_url:
        return False

    _download_from_url(video_url, output_path)
    _normalize_social_video_for_detection(output_path, "instagram")
    size = os.path.getsize(output_path)
    if size > 1024:
        log.info("SMVD Instagram: success — %d bytes", size)
        try:
            import json as _igj
            _sc_ig = output_path.replace(".mp4", ".meta.json")
            with open(_sc_ig, "w") as _sf_ig:
                _igj.dump({"aigc_label_type": 0, "source": "instagram"}, _sf_ig)
            log.info("SMVD Instagram: wrote source sidecar → %s", _sc_ig)
        except Exception as _e_ig:
            log.warning("SMVD Instagram: sidecar write failed: %s", _e_ig)
        return True
    return False


def _try_smvd(url: str, output_path: str) -> bool:
    """
    Route to the correct SMVD handler based on platform.
    Returns True on success, False on failure.
    """
    if not RAPIDAPI_KEY:
        log.warning("RAPIDAPI_KEY not set — skipping SMVD")
        return False

    try:
        if "youtube.com" in url or "youtu.be" in url:
            return _try_smvd_youtube(url, output_path)
        elif "tiktok.com" in url:
            return _try_smvd_tiktok(url, output_path)
        elif "instagram.com" in url:
            return _try_smvd_instagram(url, output_path)
        else:
            log.warning("SMVD: no handler for %s", url)
            return False
    except Exception as e:
        log.warning("SMVD error: %s", e)
        return False


def download_video_ytdlp(url: str, output_path: str) -> None:
    """
    Download a video from any supported platform to output_path.

    Strategy:
      1. SMVD RapidAPI — YouTube, TikTok, Instagram, Facebook
      2. yt-dlp        — Twitter/X, Reddit, Vimeo, Twitch, and fallback

    Raises RuntimeError with a user-friendly message on failure.
    """
    # Delete stale temp file — yt-dlp skips download if file already exists
    if os.path.exists(output_path):
        os.remove(output_path)

    uses_smvd = any(d in url for d in SMVD_DOMAINS)

    # ── Step 1: Try SMVD for supported platforms ──────────────
    if uses_smvd:
        try:
            success = _try_smvd(url, output_path)
            if success:
                return
            log.info("SMVD failed — falling back to yt-dlp")
        except Exception as e:
            log.warning("SMVD error: %s — falling back to yt-dlp", e)

    # ── Step 2: yt-dlp fallback ───────────────────────────────
    log.info("Using yt-dlp for: %s", url)

    if os.path.exists(output_path):
        os.remove(output_path)

    ydl_opts = {
        "format":              "bestvideo[ext=mp4][height<=480]+bestaudio[ext=m4a]/best[ext=mp4][height<=480]/best[height<=480]/best",
        "outtmpl":             output_path,
        "quiet":               False,
        "no_warnings":         False,
        "no_cache_dir":        True,
        "verbose":             True,
        "merge_output_format": "mp4",
        "socket_timeout":      30,
        "sleep_interval":      1,
        "max_sleep_interval":  3,
        "writethumbnail":      False,
        "writeinfojson":       False,
        "writesubtitles":      False,
        "ffmpeg_location":     os.path.dirname(FFMPEG_BIN),
        "js_runtimes":         {"node": {"path": "/opt/render/project/.render/node/bin/node"}},
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
        if os.path.exists(output_path) and os.path.getsize(output_path) > 1024:
            try:
                import json as _ydj
                _u = url.lower()
                _src = ("tiktok" if "tiktok.com" in _u else
                        "instagram" if "instagram.com" in _u else
                        "facebook" if "facebook.com" in _u or "fb.watch" in _u else
                        "youtube" if "youtube.com" in _u or "youtu.be" in _u else
                        "twitter" if "twitter.com" in _u or "x.com" in _u or "t.co" in _u else "unknown")
                _scyd = output_path.replace(".mp4", ".meta.json")
                with open(_scyd, "w") as _sfyd:
                    _ydj.dump({"aigc_label_type": 0, "source": _src}, _sfyd)
                log.info("yt-dlp: wrote source sidecar source=%s", _src)
                try:
                    _normalize_social_video_for_detection(output_path, _src)
                except Exception as _norm_e:
                    log.warning("yt-dlp: social normalize failed source=%s err=%s", _src, _norm_e)
            except Exception as _sce:
                log.warning("yt-dlp: sidecar write failed: %s", _sce)
    except yt_dlp.utils.DownloadError as e:
        msg = str(e)
        if "Private video" in msg or "private" in msg.lower():
            raise RuntimeError("This video is private and cannot be analyzed.")
        if "login" in msg.lower() or "sign in" in msg.lower():
            raise RuntimeError("This video requires a login and cannot be accessed.")
        if "not available" in msg.lower() or "unavailable" in msg.lower():
            raise RuntimeError("This video is unavailable or has been removed.")
        if "Unsupported URL" in msg:
            raise RuntimeError(
                "This URL is not supported. Please try a direct video file link or "
                "a URL from YouTube, TikTok, Instagram, Twitter/X, or Reddit."
            )
        log.error("yt-dlp download error: %s", msg)
        raise RuntimeError(f"Could not download video: {msg[:200]}")


_PREVIEW_FILTER = "scale='min(iw,720)':'min(ih,1280)',scale=trunc(iw/2)*2:trunc(ih/2)*2"


def _preview_offset(input_path: str) -> int:
    # Verify the selected stream and obtain the same container duration
    # in one ffprobe process. Keep the original path for unusual formats.
    if os.getenv("VERIFYD_VIDEO_PREVIEW_PROBE", "1") == "1":
        import json
        import math
        try:
            probe = subprocess.run([
                FFPROBE_BIN, "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=codec_type:format=duration",
                "-of", "json", input_path,
            ], capture_output=True, text=True, timeout=10, check=True)
            info = json.loads(probe.stdout)
            duration = float(info["format"]["duration"])
            if (info["streams"][0]["codec_type"] == "video"
                    and math.isfinite(duration) and duration >= 0):
                return int(duration * 0.20) if duration > 12.0 else 0
        except (subprocess.SubprocessError, LookupError, ValueError, TypeError):
            pass
    if not is_valid_video(input_path):
        raise ValueError(
            "File does not appear to be a valid video. "
            "Please try a direct supported video file link or a URL from a supported platform."
        )

    # Determine start offset — skip intro for longer videos
    start_offset = 0
    try:
        probe = subprocess.run([
            FFPROBE_BIN, "-v", "quiet", "-show_entries", "format=duration",
            "-of", "csv=p=0", input_path
        ], capture_output=True, text=True, timeout=10)
        duration = float(probe.stdout.strip() or 0)
        if duration > 12.0:
            # Start at 20% in — avoids static intros that skew sat/motion stats
            start_offset = int(duration * 0.20)
            log.info("clip_first_6_seconds: duration=%.1fs, starting at %ds (20%%)", duration, start_offset)
    except Exception:
        pass

    return start_offset


def clip_first_6_seconds(input_path: str) -> str:
    """
    Clip 6 seconds from input_path into a temp file for detection.
    For videos longer than 12s, clips from 20% into the video rather than
    the very start — avoids intro frames that may not represent the full video.
    Returns the path to the clipped file.
    Caller is responsible for deleting it after use.
    Raises ValueError if the input file is not valid video.
    """
    start_offset = _preview_offset(input_path)
    clipped = os.path.join(TMP_DIR, f"{uuid.uuid4()}.mp4")
    cmd = [
        FFMPEG_BIN, "-y",
        "-ss", str(start_offset),
        "-i", input_path,
        "-t", "6",
        "-vf", _PREVIEW_FILTER,
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-crf", "28",
        "-c:a", "aac",
        "-ar", "44100",
        "-movflags", "+faststart",
        clipped,
    ]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0:
        log.error("clip failed: %s", r.stderr.decode()[-300:])
        raise RuntimeError(f"ffmpeg clip failed: {r.stderr.decode()[-300:]}")
    return clipped


def stamp_preview(input_path: str, output_path: str, cert_id: str) -> None:
    """Encode only the certified six-second excerpt, retaining the old compatibility path."""
    import time
    from video_cert import preview_packet_status

    if os.getenv("VERIFYD_FAST_PREVIEW", "1") == "1":
        try:
            stamp_video(input_path, output_path, cert_id, preview=True)
            if os.path.getsize(output_path) > 0:
                started = time.monotonic()
                valid = preview_packet_status(output_path)
                if valid is None:
                    valid = is_valid_video(output_path)
                else:
                    log.info("Video preview packet check valid=%s duration_ms=%d",
                             valid, 1000 * (time.monotonic() - started))
                if valid:
                    return
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            pass
        log.warning("Single-pass preview unavailable, using compatibility encoder")
    clip = clip_first_6_seconds(input_path)
    try:
        stamp_video(clip, output_path, cert_id)
    finally:
        if os.path.exists(clip):
            os.remove(clip)


def _encode_upload(cmd, stage, *, tuned, complex_filter=False, phone_graph=None):
    """Bound decoder and filter concurrency only. Keep x264 output options intact."""
    import time
    started = time.monotonic()
    if tuned:
        # Stream-specific threads go before the first input. Applying this
        # after the input changes the encoder and can alter analysis frames.
        options = ["-threads:v:0", "2" if stage == "preview" else "1",
                   "-filter_complex_threads" if complex_filter else "-filter_threads", "1"]
        if phone_graph and stage == "preview" and complex_filter:
            # Only simplify the filters for previously probed, rotated HEVC.
            # Keep the decoder, x264, AAC and seek options intact.
            phone = [cmd[0], *options, "-nostdin", "-v", "error", *cmd[1:]]
            phone[phone.index("-filter_complex") + 1] = phone_graph
            result = subprocess.run(phone, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if result.returncode == 0 and os.path.isfile(cmd[-1]) and os.path.getsize(cmd[-1]):
                log.info("Video encode stage=preview bounded=True phone=True duration_ms=%d",
                         1000 * (time.monotonic() - started))
                return result
            log.warning("Phone preview unavailable, retrying with original filters")
        limited = [cmd[0], *options, *cmd[1:]]
        result = subprocess.run(limited, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if result.returncode == 0 and os.path.isfile(cmd[-1]) and os.path.getsize(cmd[-1]):
            log.info("Video encode stage=%s bounded=True duration_ms=%d", stage,
                     1000 * (time.monotonic() - started))
            return result
        # Re-run the original command on this same private destination.
        log.warning("Video encode stage=%s retrying with default threads", stage)
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def stamp_video(input_path: str, output_path: str, cert_id: str, *, preview=False, pending=None) -> None:
    """
    Burn VeriFYD logo watermark into the video.
    Bottom-right corner, 85% opacity, scales to 25% of video width.
    """
    import tempfile
    from video_cert import take_preview_plan, preview_logo

    tune_preview = preview and tune_upload("PREVIEW")
    # Limit input and output even if an audio track extends beyond the video.
    source = ["-i", input_path]
    limits = []
    video_input = "[0:v]"
    phone = False
    if preview:
        offset, phone = take_preview_plan(input_path) if tune_preview else (None, False)
        reused_probe = offset is not None
        if not reused_probe:
            offset = _preview_offset(input_path)
        source = ["-ss", str(offset), "-t", "6", "-i", input_path]
        limits = ["-t", "6", "-map_metadata", "-1", "-map_chapters", "-1",
                  "-pix_fmt", "yuv420p"]
        video_input = "[0:v:0]" + _PREVIEW_FILTER + "[scaled];[scaled]"

    # Try multiple paths to find logo
    _here = os.path.dirname(os.path.abspath(__file__))
    logo_src = None
    for _candidate in [
        os.path.join(_here, "assets", "VeriFYD_Logo.png"),
        "/opt/render/project/src/assets/VeriFYD_Logo.png",
        os.path.join(os.getcwd(), "assets", "VeriFYD_Logo.png"),
    ]:
        if os.path.exists(_candidate):
            logo_src = _candidate
            break
    log.info("stamp_video: logo_src=%s", logo_src)

    if not logo_src:
        if pending is not None:
            return
        log.warning("Logo not found - falling back to text watermark bottom-right")
        vf = (
            "drawtext=text=\'VeriFYD\':"
            "x=w-tw-10:y=h-th-10:"
            "fontsize=28:fontcolor=white@0.85:"
            "shadowcolor=black@0.6:shadowx=2:shadowy=2"
        )
        cmd = [
            FFMPEG_BIN, "-y", *source, *limits,
            "-vf", (_PREVIEW_FILTER + "," + vf) if preview else vf,
            "-map", "0:v:0", "-map", "0:a:0?" if preview else "0:a?",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "24",
            "-c:a", "aac", "-ar", "44100", "-ac", "2",
            "-movflags", "+faststart", output_path,
        ]
        r = _encode_upload(cmd, "preview", tuned=tune_preview)
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg text stamp failed: {r.stderr.decode()[-300:]}")
        return

    png, size, reused_logo = preview_logo(logo_src, upload=tune_preview)
    if tune_preview:
        log.info("Video preview reused_probe=%s reused_logo=%s", reused_probe, reused_logo)
    tmp_logo = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    try:
        with tmp_logo:
            tmp_logo.write(png)
        log.info("stamp_video: logo size=%dx%d", *size)
        cmd = [
            FFMPEG_BIN, "-y",
            *source,
            "-i", tmp_logo.name, *limits,
            "-filter_complex",
            "[1:v]scale=280:-1,format=rgba,colorchannelmixer=aa=1.0[logo];"
            + video_input + "[logo]overlay=W-w-10:H-h-10[vout]",
            "-map", "[vout]",          # explicit video output — fixes mobile glitch/flutter
            "-map", "0:a:0?" if preview else "0:a?",            # explicit audio map — fixes missing audio on iOS/mobile
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-crf", "24",
            "-c:a", "aac",             # re-encode audio to AAC for universal mobile compatibility
            "-ar", "44100",            # standard sample rate — required by iOS/Safari
            "-ac", "2",                # stereo — prevents mono/channel issues on mobile
            "-movflags", "+faststart", # progressive download — critical for mobile streaming
            output_path,
        ]
        # The packaged PNG is already 280px RGBA. No second scale is
        # needed after 1080x1920 -> 720x1280. Keep FFmpeg autorotation.
        phone_graph = None
        if phone and size[0] == 280:
            phone_graph = ("[1:v]format=rgba[logo];"
                           "[0:v:0]scale='min(iw,720)':'min(ih,1280)'[scaled];"
                           "[scaled][logo]overlay=W-w-10:H-h-10[vout]")
        if pending is not None:
            if phone_graph and reused_logo and tune_preview:
                pending.launch(cmd, phone_graph, tmp_logo.name)
            return
        r = _encode_upload(cmd, "preview", tuned=tune_preview, complex_filter=True,
                           phone_graph=phone_graph)
        if r.returncode != 0:
            log.error("stamp failed: %s", r.stderr.decode()[-300:])
            raise RuntimeError(f"ffmpeg stamp failed: {r.stderr.decode()[-300:]}")
        sz = os.path.getsize(output_path) if os.path.exists(output_path) else 0
        log.info("stamp_video: success output=%s size=%d", output_path, sz)
    finally:
        if os.path.exists(tmp_logo.name):
            os.remove(tmp_logo.name)






def stamp_photo(input_path: str, output_path: str, cert_id: str) -> None:
    """
    Burn VeriFYD logo watermark onto a still image.
    Bottom-right corner, 85% opacity, scales to 20% of image width.
    Preserves original format (JPEG/PNG/WebP) and quality.
    Mirrors stamp_video() but uses PIL compositing instead of ffmpeg.
    """
    import tempfile
    import numpy as np
    from PIL import Image

    # Find logo — same search path as stamp_video
    _here = os.path.dirname(os.path.abspath(__file__))
    logo_src = None
    for _candidate in [
        os.path.join(_here, "assets", "VeriFYD_Logo.png"),
        "/opt/render/project/src/assets/VeriFYD_Logo.png",
        os.path.join(os.getcwd(), "assets", "VeriFYD_Logo.png"),
    ]:
        if os.path.exists(_candidate):
            logo_src = _candidate
            break

    log.info("stamp_photo: logo_src=%s cert_id=%s", logo_src, cert_id)

    ext = os.path.splitext(input_path)[1].lower()
    img = Image.open(input_path).convert("RGBA")
    iw, ih = img.size

    if not logo_src:
        # Fallback: text watermark using PIL
        from PIL import ImageDraw, ImageFont
        draw = ImageDraw.Draw(img)
        text = f"VeriFYD  {cert_id[:8].upper()}"
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
        except Exception:
            font = ImageFont.load_default()
        tx, ty = iw - 200, ih - 48
        draw.text((tx + 2, ty + 2), text, font=font, fill=(0, 0, 0, 180))
        draw.text((tx, ty), text, font=font, fill=(255, 255, 255, 220))
        log.info("stamp_photo: used text fallback watermark")
    else:
        # Load and process logo — same treatment as stamp_video
        logo = Image.open(logo_src).convert("RGBA")
        logo_data = np.array(logo)
        r_ch = logo_data[:, :, 0]
        g_ch = logo_data[:, :, 1]
        b_ch = logo_data[:, :, 2]
        a_ch = logo_data[:, :, 3]
        # Remove near-black pixels (same as stamp_video)
        black_mask = (r_ch < 40) & (g_ch < 40) & (b_ch < 40) & (a_ch > 10)
        logo_data[:, :, 3][black_mask] = 0
        logo = Image.fromarray(logo_data)

        # Scale logo to 20% of image width
        logo_w = max(80, int(iw * 0.20))
        logo_h = int(logo.height * (logo_w / logo.width))
        logo = logo.resize((logo_w, logo_h), Image.LANCZOS)

        # Apply 85% opacity
        logo_arr = np.array(logo)
        logo_arr[:, :, 3] = (logo_arr[:, :, 3] * 0.85).astype(np.uint8)
        logo = Image.fromarray(logo_arr)

        # Composite: bottom-right with 10px margin
        paste_x = iw - logo_w - 10
        paste_y = ih - logo_h - 10
        img.paste(logo, (paste_x, paste_y), logo)
        log.info("stamp_photo: logo placed at (%d,%d) size=%dx%d",
                 paste_x, paste_y, logo_w, logo_h)

    # Save output — preserve original format where possible
    if ext in (".jpg", ".jpeg"):
        img = img.convert("RGB")   # JPEG doesn't support alpha
        img.save(output_path, "JPEG", quality=92)
    elif ext in (".webp",):
        img.save(output_path, "WEBP", quality=90)
    else:
        img.save(output_path, "PNG")

    sz = os.path.getsize(output_path) if os.path.exists(output_path) else 0
    log.info("stamp_photo: success output=%s size=%d", output_path, sz)


def _shared_clip_plan(video_path, info, second_start, *, closed_pts=None, packets=None):
    """Share a decode only when timestamps and the seek boundary are unambiguous."""
    import json
    from fractions import Fraction

    def decline(reason):
        log.info("Video clip windows shared=False reason=%s", reason)
        return None

    stream, fmt = info["streams"][0], info["format"]
    extended = os.getenv("VERIFYD_VIDEO_EXTENDED_CLIPS", "1") == "1"
    phone = extended and os.getenv("VERIFYD_VIDEO_PHONE_STREAMS", "1") == "1"
    hevc = stream.get("codec_name") == "hevc"
    if not 0 < os.path.getsize(video_path) <= 128 * 1024 * 1024:
        return decline("size")
    if hevc:
        if not phone or stream.get("codec_tag_string") not in ("hvc1", "hev1"):
            return decline("hevc_tag")
    elif stream.get("codec_tag_string") != "avc1" or stream.get("codec_name") != "h264":
        return decline("codec")
    if stream.get("pix_fmt") != "yuv420p" and not (
            phone and stream.get("pix_fmt") == ("yuv420p10le" if hevc else "yuvj420p")):
        return decline("pixel_format")
    # Some phone MP4s omit container field order. Never assume the missing
    # value means progressive. Check decoded picture flags and timestamps on
    # the very same frames fed to both windows, before accepting either.
    check_fields = (phone and hevc and stream.get("field_order") in (None, "unknown")
                    and stream.get("codec_tag_string") == "hvc1"
                    and stream.get("pix_fmt") == "yuv420p"
                    # The additional packet check costs more than it saves
                    # on small recordings. Restrict to full-HD phone inputs.
                    and (stream.get("width"), stream.get("height")) in
                    ((1920, 1080), (1080, 1920))
                    and os.getenv("VERIFYD_VIDEO_HEVC_FIELDS", "1") == "1")
    if stream.get("field_order") != "progressive" and not check_fields:
        return decline("field_order")
    if "mp4" not in fmt["format_name"].split(",") or float(fmt["start_time"]) != 0:
        return decline("container")
    if (not 640 <= stream["width"] <= 4096 or
            not 360 <= stream["height"] <= min(4096, 2 * stream["width"])):
        return decline("dimensions")

    # FFmpeg applies the same display transform before either scale filter.
    # Restrict the extension to pure phone quarter-turns, never flips or crops.
    side = stream.get("side_data_list")
    lang = stream.get("tags", {}).get("language", "und")
    if lang != "und" and not (extended and lang == "eng"):
        return decline("language")
    if side:
        if (not extended or len(side) != 1 or side[0].get("side_data_type") != "Display Matrix"
                or side[0].get("rotation") not in (-90, 90)
                or stream["width"] > 2 * stream["height"]):
            return decline("side_data")
        sign = 65536 if side[0]["rotation"] == 90 else -65536
        matrix = [[int(v) for v in line.split()[1:]]
                  for line in side[0]["displaymatrix"].strip().splitlines()]
        if matrix != [[0, -sign, 0], [sign, 0, 0], [0, 0, 1073741824]]:
            return decline("transform")

    rate = Fraction(stream["avg_frame_rate"])
    tb = Fraction(stream["time_base"])
    count = int(stream["nb_frames"])
    if (not 23 <= rate <= 30 or tb.numerator != 1 or not 1 <= tb.denominator <= 1_000_000
            or not 1 <= count <= 560):
        return decline("rate")
    step = 1 / (rate * tb)
    seek = Fraction(second_start) / tb
    # Audio can start at zero a fraction of a second before the video.
    # Preserve that phase in both windows. Reject negative preroll, half-tick
    # rounding ties and starts that could trigger video frame duplication.
    origin = stream.get("start_pts")
    if origin != 0 and (not phone or not isinstance(origin, int) or
                        not 0 < origin * tb * 30 < Fraction(3, 2) or
                        (origin * tb * 30).denominator == 2):
        return decline("video_start")
    fixed = (rate in (24, 25, 30, Fraction(30000, 1001), Fraction(24000, 1001)) and
             rate == Fraction(stream["r_frame_rate"]) and step.denominator == 1)
    # An MP4 edit list may shorten the last picture while the frame rate
    # still describes the original sample table. Keep the actual seek fixed.
    # A tail adjustment must be entirely beyond the sampled windows and
    # leave both end times inside the same final picture (checked below).
    reordered = (check_fields and not fixed and origin == 0 and
                 stream.get("has_b_frames") in (1, 2, 3, 4))
    nominal, duration = count * step, stream["duration_ts"]
    if type(duration) is not int or not 0 < duration <= 2**31:
        return decline("track_duration")
    if seek.denominator == 2 or (not fixed and (not extended or seek.denominator != 1)):
        return decline("seek_ticks")
    if nominal < seek + 8 / tb + 2 * step:
        return decline("window_length")
    # Preserve the existing sub-millisecond B-frame allowance. Any new
    # case needs an integral tick count and the full decoder proof.
    tail = nominal != duration and not (reordered and nominal.denominator == 1
                                        and abs(nominal - duration) * tb * 1000 < 1)
    if tail:
        log.info("Video clip timing count=%d duration_ticks=%d nominal_ticks=%d seek_ticks=%d",
                 count, duration, round(nominal), round(seek))
        if (not check_fields or fixed or origin != 0 or nominal.denominator != 1
                or stream.get("has_b_frames", 0) not in (0, 1, 2, 3, 4)
                or not 0 < nominal - duration < step
                or duration * tb < Fraction(second_start) + Fraction(83, 10)
                or os.getenv("VERIFYD_VIDEO_HEVC_TAIL", "1") != "1"):
            return decline("duration_summary")
    # Match the demuxer's rounded seek in stream ticks. Keep fractional
    # sample phase for fps=30 instead of resetting to the first frame.
    shift = round(seek)
    # Container averages alone cannot establish actual frame timing.
    # Read at most one packet beyond the bounded count, without decoding.
    if packets is None:
        probe = subprocess.run([
            FFPROBE_BIN, "-v", "error", "-select_streams", "v:0",
            "-read_intervals", "%+#561", "-show_entries",
            "packet=pts,dts,duration,flags,pos,size:packet_side_data=side_data_type",
            "-of", "json", video_path,
        ], capture_output=True, text=True, timeout=5, check=True)
        if probe.stderr:
            return decline("packets")
        packets = json.loads(probe.stdout)["packets"]
    # The validated time base is 1/N and ffprobe emits integer ticks. Keep
    # cadence, delay and rounding tests exact without constructing thousands
    # of intermediate Fractions per phone recording. Never round probe data.
    if (len(packets) != count or
            any(type(p.get(key)) is not int for p in packets
                for key in ("pts", "dts", "duration")) or packets[0]["pts"] != origin or
            not origin - 16 * step <= packets[0]["dts"] <= origin or
            "K" not in packets[0]["flags"] or any(p["flags"].strip("K_") for p in packets)):
        return decline("packets")
    ticks = tb.denominator
    # Inclusive 20–50 ms packet intervals, in whole ticks.
    min_interval, max_interval = (20 * ticks + 999) // 1000, (50 * ticks) // 1000
    pts = [p["pts"] for p in packets]
    if tail:
        last = max(pts)
        if (last * tb <= Fraction(second_start) + Fraction(81, 10) or
                any(not 20 <= (end - last) * tb * 1000 <= 50 for end in (duration, nominal))):
            return decline("tail_picture")
    if fixed:
        stride = int(step)  # fixed requires step.denominator == 1
        if (sorted(pts) != list(range(origin, origin + count * stride, stride)) or
                any(p["duration"] != stride or p["dts"] != packets[0]["dts"] + i * stride
                    for i, p in enumerate(packets))):
            return decline("cadence")
    elif reordered:
        # Decode order and display order must each be complete. A closed
        # keyframe must begin a new display sequence. Frame flags, actual
        # decoder timestamps and exact output counts are checked separately.
        display = sorted(pts)
        decode = [p["dts"] for p in packets]
        max_delay = int(10 * step)
        if (not -5 * step <= decode[0] < 0 or
                any(not min_interval <= b - a <= max_interval
                    for seq in (display, decode) for a, b in zip(seq, seq[1:])) or
                any(not 0 <= t - d <= max_delay for t, d in zip(pts, decode)) or
                any(not min_interval <= p["duration"] <= max_interval for p in packets) or
                any(p["pts"] != display[i] for i, p in enumerate(packets) if "K" in p["flags"]) or
                not min_interval <= duration - display[-1] <= max_interval):
            return decline("decode_order")
    else:
        # Irregular phone timing is safe only with an exact integer seek and
        # strictly contiguous, unreordered packets at normal capture intervals.
        end = origin
        for packet in packets:
            if (packet["pts"] != end or packet["dts"] != end or
                    not min_interval <= packet["duration"] <= max_interval):
                return decline("irregular")
            end += packet["duration"]
        if pts[-1] * tb < Fraction(second_start) + 8:
            return decline("duration")
        if end != origin + duration:
            # A phone MP4 can declare a track one tick shorter than its
            # sample table. The demuxer may retain the last packet's full
            # duration. Require exact agreement of that packet end with
            # the nominal timeline, with no tolerance at either seek.
            # The tail guard already placed this final packet beyond both
            # windows. Both outputs still require full decoded PTS proof.
            if (not tail or not check_fields or end != nominal or end - duration != 1
                    or tb > Fraction(1, 90000)
                    or os.getenv("VERIFYD_VIDEO_HEVC_ONE_TICK", "1") != "1"):
                log.info("Video clip packet end_ticks=%d track_ticks=%d", end, origin + duration)
                return decline("duration")
            log.info("Video clip verified unsampled HEVC tail correction_ticks=1")
    # A half-frame tie at 30 fps has fractional remainder exactly N/2.
    if any(2 * (((t - shift) * 30) % ticks) == ticks for t in pts):
        return decline("rounding")

    later_key = any("K" in p["flags"] and min(p["pts"], p["dts"]) <= shift
                    for p in packets[1:])
    if later_key or not fixed or hevc or origin or stream["pix_fmt"] == "yuvj420p":
        # A decoder that seeks by DTS must not land on a future picture.
        if any(p["dts"] <= shift < p["pts"] for p in packets if "K" in p["flags"]):
            return decline("reordering")
        if hevc:
            if not _independent_avc(video_path, packets, hevc=True, verified_fields=check_fields):
                return decline("hevc_seek")
        elif (not extended or stream.get("is_avc") != "true" or
              stream.get("nal_length_size") != "4" or
              not _independent_avc(video_path, packets)):
            return decline("seek")
    # Preserve the first frame's fractional phase. A nonzero seek may
    # therefore produce 239 frames instead of 240 on the second output.
    first_pts = min(t for t in pts if t >= shift) - shift
    second_frames = 240 - round(first_pts * tb * 30)
    if check_fields:
        # Include the next frames required by fps=30 to flush both windows,
        # but do not force a decode of the tail outside the sampled region.
        stop = shift + int(Fraction(81, 10) / tb)
        expected = tuple(sorted(t for t in pts if t < stop))
        # Optional preview hint only. All IDRs have passed _independent_avc.
        # Do not consume this until the decoder has proved every timestamp.
        if (closed_pts is not None and ticks == 90000 and origin == 0 and
                stream.get("has_b_frames") == 0 and all(p["pts"] == p["dts"] for p in packets)):
            closed_pts.update(p["pts"] for p in packets if "K" in p["flags"])
        return shift, second_frames, stop, expected
    return shift, second_frames


def _independent_avc(video_path, packets, *, hevc=False, verified_fields=False):
    """Verify actual closed IDR boundaries, not just the MP4 sync flag.

    Inspect only the length and header of each NAL unit in a bounded local
    upload. Reject recovery points, in-band parameter changes and ambiguous
    packet layouts. No pixel data is copied, stored or logged.
    """
    import stat
    if not all(hasattr(os, name) for name in ("O_NOFOLLOW", "O_NONBLOCK", "pread")):
        return False
    fd = os.open(video_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        source = os.fstat(fd)
        if not stat.S_ISREG(source.st_mode) or not 0 < source.st_size <= 128 * 1024 * 1024:
            return False
        last_end = 0
        needed = 7 if hevc else 5
        for packet in packets:
            if packet.get("side_data_list"):
                if hevc and verified_fields:
                    log.info("Video HEVC boundary rejected reason=packet_side_data")
                return False
            offset, size = int(packet["pos"]), int(packet["size"])
            end = offset + size
            if offset < last_end or size < max(6, needed) or end > source.st_size:
                return False
            last_end = end
            # Four-byte length prefixes. Require a single complete picture
            # and allow only an optional leading delimiter and SEI.
            picture = None
            for unit in range(17 if hevc and verified_fields else 3):
                if end - offset < needed:
                    return False
                header = os.pread(fd, needed, offset)
                if len(header) != needed or header[4] & 0x80:
                    return False
                length = int.from_bytes(header[:4], "big")
                offset += 4 + length
                if length < 2 or offset > end:
                    return False
                if hevc:
                    # Closed IDR only. Permit a bounded set of same-layer
                    # slices only when the decoder will confirm every PTS.
                    # Reject extra pictures, in-band headers and open GOPs.
                    kind = header[4] >> 1
                    if (verified_fields and unit == 0 and length == 3 and
                            header[4:6] == b"\x46\x01" and header[6] in (16, 48, 80)
                            and offset < end):
                        continue  # a single access unit delimiter
                    if (length < 3 or header[4] & 1 or not 1 <= header[5] <= 7
                            or bool(header[6] & 0x80) != (picture is None)
                            or (picture is not None and picture != header[4:6])
                            or kind not in ((19, 20) if "K" in packet["flags"] else (0, 1))):
                        if verified_fields:
                            # Fixed categories only. Never log NAL bytes or arbitrary SEI.
                            reason = ("random_access" if kind == 21 else
                                      "parameter_set" if kind in (32, 33, 34) else
                                      "metadata" if kind in (39, 40) else "picture_layout")
                            log.info("Video HEVC boundary rejected reason=%s", reason)
                        return False
                    if offset == end:
                        break
                    if not verified_fields:
                        return False
                    picture = header[4:6]
                    continue
                kind = header[4] & 31
                if offset == end:
                    if kind != (5 if "K" in packet["flags"] else 1):
                        return False
                    if kind == 5 and (header[4] & 0x60) == 0:
                        return False
                    break
                if kind not in (6, 9):
                    return False
            else:
                return False
        return True
    finally:
        os.close(fd)


def _shared_upload_clips(video_path, info, second_start, offsets, encoder, *, packets=None):
    """Decode and Lanczos-scale overlapping windows once, or retry both independently."""
    import time

    def packet_count_ok(path, expected):
        # Only on our own silent, one-packet-per-frame x264 output. Check
        # container count AND bounded raw packet count without re-decoding.
        # Unsupported OpenCV builds retain the external probe below.
        if os.getenv("VERIFYD_VIDEO_EXTENDED_CLIPS", "1") != "1" or not os.path.isfile(path):
            return None
        try:
            import cv2
            cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG, [
                cv2.CAP_PROP_FORMAT, -1, cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
            try:
                if not cap.isOpened() or cap.get(cv2.CAP_PROP_FORMAT) != -1:
                    return None
                return (cap.get(cv2.CAP_PROP_FRAME_COUNT) == expected and
                        cap.get(cv2.CAP_PROP_FPS) == 30 and
                        all(cap.grab() for _ in range(expected)) and not cap.grab())
            finally:
                cap.release()
        except Exception:
            return None

    paths = []
    success = False
    try:
        started = time.monotonic()
        closed_pts = set()
        plan = _shared_clip_plan(video_path, info, second_start, closed_pts=closed_pts,
                                 packets=packets)
        if plan is None:
            return None
        shift, second_frames = plan[:2]
        if info["streams"][0].get("tags", {}).get("language") == "eng":
            encoder = [*encoder, "-metadata:s:v:0", "language=eng"]
        paths = [os.path.join(TMP_DIR, f"{uuid.uuid4()}.mp4") for _ in offsets]
        source = "[0:v:0]"
        proof = []
        if len(plan) == 4:
            stop, expected = plan[2:]
            # A private null output gives one integer per progressive frame.
            # No metadata, pixel bytes or packet payloads are recorded. The
            # verification filter never drops or changes a detection sample.
            source = (f"[0:v:0]trim=end_pts={stop},split=2[raw][flags];"
                      "[flags]select='eq(interlace_type,PROGRESSIVE)'[checked];[raw]")
            proof = ["-map", "[checked]", "-c:v", "wrapped_avframe",
                     "-fps_mode", "passthrough", "-enc_time_base", "filter",
                     "-frames:v", str(len(expected) + 1), "-stats_mux_pre", "pipe:1",
                     "-stats_mux_pre_fmt", "{pts}", "-f", "null", "-"]
        graph = (source + "scale=320:-2:flags=lanczos,split=2[a][b];"
                 "[a]fps=30,trim=end=8[first];"
                 f"[b]trim=start_pts={shift},setpts=PTS-{shift},fps=30,trim=end=8[second]")
        cmd = [
            FFMPEG_BIN, "-nostdin", "-y", "-v", "error", "-xerror", "-threads:v:0", "1",
            "-filter_complex_threads", "1", "-ss", "0.000", "-i", video_path,
            "-filter_complex", graph,
            "-map", "[first]", "-t", "8.0", *encoder, paths[0],
            "-map", "[second]", "-t", "8.0", *encoder, paths[1],
            *proof,
        ]
        encoding = time.monotonic()
        result = subprocess.run(cmd, capture_output=True, timeout=60, check=True)
        verifying = time.monotonic()
        if result.stderr:
            return None
        if proof and result.stdout != b"".join(b"%d\n" % t for t in expected):
            log.info("Video clip windows shared=False reason=decoded_fields_or_timing")
            return None
        if proof:
            log.info("Video HEVC decoded progressive frames verified count=%d", len(expected))
        first_frames = 240
        stream = info["streams"][0]
        if stream.get("start_pts"):
            from fractions import Fraction
            first_frames -= round(stream["start_pts"] * Fraction(stream["time_base"]) * 30)
        for path, expected in zip(paths, (first_frames, second_frames)):
            verified = packet_count_ok(path, expected)
            if verified is False:
                return None
            if verified is True:
                continue
            check = subprocess.run([
                FFPROBE_BIN, "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=nb_frames", "-of", "csv=p=0", path,
            ], capture_output=True, text=True, timeout=5, check=True)
            if check.stderr or check.stdout.strip() != str(expected):
                return None
        log.info("Video shared clip timing plan_ms=%d decode_scale_encode_ms=%d verify_ms=%d",
                 1000 * (encoding - started), 1000 * (verifying - encoding),
                 1000 * (time.monotonic() - verifying))
        if proof and closed_pts:
            from video_cert import remember_preview_idr
            remember_preview_idr(video_path, info, plan[3], closed_pts)
        success = True
        return list(zip(paths, offsets))
    except (OSError, subprocess.SubprocessError, LookupError, ValueError, TypeError,
            ArithmeticError, AttributeError):
        log.info("Shared clip path unavailable; extracting both windows independently")
        return None
    finally:
        if not success:
            for path in paths:
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass


def extract_clips_for_detection(video_path: str) -> list:
    """
    Extract 1-3 clips from different positions in the video for multi-clip detection.
    Returns list of (clip_path, offset_pct) tuples.
    Eligible overlapping uploads share one decode, otherwise clips run in parallel.

    Strategy:
      < 12s  → 1 clip at 20%
      12-60s → 2 clips at 20%, 65%
      > 60s  → 3 clips at 20%, 50%, 75%
    """
    import concurrent.futures

    import json
    import time
    from fractions import Fraction

    started = time.monotonic()
    # Keep stream validation and sampling metadata in a single local probe.
    fast = os.getenv("VERIFYD_FAST_CLIP_PROBE", "1") == "1"
    early_fps = False
    tune_clip = False
    packets = None
    duration = None
    if fast:
        from video_cert import probe_key, remember_offset
        preview_key = probe_key(video_path)
        try:
            from video_probe import phone_preflight, report
            info = report(video_path, FFPROBE_BIN)
            combined = None
            fields = ("stream=codec_type,codec_name,avg_frame_rate,field_order,"
                      "r_frame_rate,codec_tag_string,pix_fmt,width,height,start_pts,nb_frames,"
                      "time_base,duration_ts,is_avc,nal_length_size,has_b_frames:"
                      "stream_side_data=rotation,displaymatrix,side_data_type:stream_tags=language:"
                      "format=duration,start_time,format_name")
            if (info is None and tune_upload("CLIP") and
                    os.getenv("VERIFYD_VIDEO_SHARED_CLIPS", "1") == "1" and
                    os.getenv("VERIFYD_VIDEO_PHONE_STREAMS", "1") == "1"):
                combined = phone_preflight(video_path, FFPROBE_BIN, fields)
                if combined:
                    info, packets = combined
            if info is None:
                probe = subprocess.run([
                    FFPROBE_BIN, "-v", "error", "-select_streams", "v:0",
                    "-show_entries", fields, "-of", "json", video_path
                ], capture_output=True, text=True, timeout=10, check=True)
                info = json.loads(probe.stdout)
                clean_probe = not probe.stderr
            else:
                clean_probe = True
                if combined and packets is None:
                    log.info("Video HEVC configured preview tracks verified")
                elif packets is None:
                    log.info("Video source probe reused for clip extraction")
                else:
                    log.info("Video HEVC combined stream and packet probe count=%d", len(packets))
            stream = info["streams"][0]
            if stream["codec_type"] == "video":
                duration = float(info["format"]["duration"])
                if clean_probe:
                    remember_offset(video_path, preview_key, duration, stream=stream)
                # Only scale frames retained by the existing 30 fps sampler.
                early_fps = (stream.get("field_order") == "progressive" and
                             Fraction(stream.get("avg_frame_rate", "0")) > 30)
                tune_clip = (stream.get("codec_name") in ("h264", "hevc") and
                             stream.get("field_order") in ("progressive", "unknown", None) and
                             tune_upload("CLIP"))
                if tune_clip:
                    # Only fixed enums and bounded numbers from the probe.
                    # Never emit filenames, arbitrary tags, side data or probe text.
                    def enum(value, choices):
                        return value if value in choices else "other"

                    def number(value):
                        return value if type(value) is int and abs(value) <= 2**31 else "unknown"

                    def ratio(value):
                        try:
                            value = Fraction(value)
                            if abs(value.numerator) <= 2**31 and value.denominator <= 2**31:
                                return str(value)
                        except (TypeError, ValueError, ArithmeticError):
                            pass
                        return "unknown"

                    side = stream.get("side_data_list")
                    rotation = "other" if side else 0
                    if isinstance(side, list) and len(side) == 1 and isinstance(side[0], dict):
                        rotation = enum(side[0].get("rotation"), (-180, -90, 0, 90, 180))
                    log.info("Video stream codec=%s tag=%s pixel=%s dimensions=%sx%s "
                             "fps=%s field=%s rotation=%s start_pts=%s time_base=%s",
                             stream["codec_name"],
                             enum(stream.get("codec_tag_string"), ("avc1", "avc3", "hvc1", "hev1")),
                             enum(stream.get("pix_fmt"), ("yuv420p", "yuvj420p", "yuv420p10le")),
                             number(stream.get("width")), number(stream.get("height")),
                             ratio(stream.get("avg_frame_rate")),
                             enum(stream.get("field_order", "missing"),
                                  ("progressive", "unknown", "missing", "tt", "bb", "tb", "bt")),
                             rotation, number(stream.get("start_pts")), ratio(stream.get("time_base")))
        except (subprocess.SubprocessError, LookupError, ValueError, TypeError, ZeroDivisionError):
            duration = None
    if duration is None:
        if not is_valid_video(video_path):
            raise ValueError("File does not appear to be a valid video.")
        duration = 0.0
        try:
            probe = subprocess.run([
                FFPROBE_BIN, "-v", "quiet", "-show_entries", "format=duration",
                "-of", "csv=p=0", video_path
            ], capture_output=True, text=True, timeout=10)
            duration = float(probe.stdout.strip() or 0)
        except Exception:
            pass

    if duration < 12.0:
        offsets = [0.20]
    elif duration < 60.0:
        offsets = [0.20, 0.65]
    else:
        # Long videos: wider spread at 10%, 45%, 80%
        # Avoids clustering in middle, catches variety across full video
        offsets = [0.10, 0.45, 0.80]

    # Keep the exact same encoder, compression and temporal windows on both
    # paths. Audio analysis continues to read the untouched original file.
    def _start(offset):
        center = duration * offset if duration > 0 else 4.0
        start = max(0.0, center - 4.0)
        return min(start, duration - 8.0) if duration > 8.0 else start

    encoder = [
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "24",
        "-pix_fmt", "yuv420p", "-an", "-avoid_negative_ts", "make_zero",
    ]
    if (tune_clip and not early_fps and len(offsets) == 2 and
            os.getenv("VERIFYD_VIDEO_SHARED_CLIPS", "1") == "1"):
        second_start = f"{_start(offsets[1]):.3f}"
        if _start(offsets[0]) == 0 and 0 < float(second_start) < 8.0:
            shared = _shared_upload_clips(video_path, info, second_start, offsets, encoder,
                                          packets=packets)
            if shared:
                log.info("Clip extraction duration_ms=%d count=2 early_fps=False shared=True",
                         1000 * (time.monotonic() - started))
                return shared

    def _extract_one(offset_pct):
        # VERIFYD_SOCIAL_LINK_SAMPLING_PARITY_V1
        # Treat configured offsets as clip centers. Re-encode instead of stream-copying:
        # keyframe-aligned copies can begin early, retain source timestamps, and produce
        # variable 9-12 second samples from social-platform renditions.
        clip_duration = 8.0
        start_sec = _start(offset_pct)
        out_path = os.path.join(TMP_DIR, f"{uuid.uuid4()}.mp4")
        cmd = [
            FFMPEG_BIN, "-y",
            "-ss", f"{start_sec:.3f}",
            "-i", video_path,
            "-t", f"{clip_duration:.1f}",
            "-map", "0:v:0",
            "-vf", ("fps=30,scale=320:-2:flags=lanczos" if early_fps else
                    "scale=320:-2:flags=lanczos,fps=30"),
            *encoder,
            out_path,
        ]
        r = _encode_upload(cmd, "clip", tuned=tune_clip)
        if r.returncode != 0:
            log.error("extract_clips: ffmpeg failed at offset %.0f%%: %s",
                      offset_pct * 100, r.stderr.decode()[-200:])
            return None, offset_pct
        log.info(
            "extract_clips: canonical clip center=%.0f%% start=%.3fs duration=%.1fs "
            "format=320px/30fps/h264 → %s",
            offset_pct * 100, start_sec, clip_duration, out_path,
        )
        return out_path, offset_pct

    # Extract all clips in parallel
    clips = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futures = [ex.submit(_extract_one, pct) for pct in offsets]
        for f in concurrent.futures.as_completed(futures):
            clip_path, pct = f.result()
            if clip_path and os.path.exists(clip_path):
                clips.append((clip_path, pct))

    # Sort by offset so results are in time order
    clips.sort(key=lambda x: x[1])
    log.info("Clip extraction duration_ms=%d count=%d early_fps=%s",
             1000 * (time.monotonic() - started), len(clips), early_fps)
    return clips























