"""Prepare a bounded preview in an unnamed local file during final review.

No storage client, certificate or download route is available here. Only
the job that passed the final credential and verdict checks can consume it.
"""
from contextvars import copy_context
import logging
import os
import shutil
import subprocess
import tempfile
import time

import video_cert

log = logging.getLogger("verifyd.preview")


class PendingPreview:
    def __init__(self, source, job_id):
        self.source, self.job_id = source, job_id
        self.key = self.proc = self.scratch = None
        self.idr = self.timestamps = None
        self.armed = self.attempted = False

    def arm(self, scores, frames, hybrid):
        # Only schedule likely useful work. This is never a verdict.
        self.armed = (not hybrid and len(scores) == 2 and frames == 12 and
                      all(type(s) is int and 0 <= s < 35 for s in scores))

    def start(self):
        if not self.armed or self.attempted:
            return
        self.attempted = True
        try:
            self.key = video_cert.pending_phone_key(self.source)
            if (not self.key or self.key[1] != self.job_id or
                    not self.source.lower().endswith(".mp4") or not os.path.isdir("/proc/self/fd")):
                return
            self.idr = video_cert.preview_idr(self.key)
            from video import stamp_video
            # Keep the original probe plan available for the ordinary encoder.
            copy_context().run(stamp_video, self.source, "", self.job_id,
                               preview=True, pending=self)
        except Exception:
            self.close()
            log.info("Video private preview unavailable at dispatch")

    def _seek_to_first_frame(self, args):
        # Keep the original seek for audio. Seek video directly to its first
        # verified picture and put back the fractional offset in stream ticks.
        start, micros, pts = self.idr
        src = args.index("-ss")
        if (args[src:src+6] != ["-ss", str(start), "-t", "6", "-i", self.source]
                or args.count("0:a:0?") != 1 or args.count("-i") != 2):
            return False
        graph = args.index("-filter_complex") + 1
        if args[graph].count("[0:v:0]scale=") != 1:
            return False
        args[graph] = args[graph].replace("[0:v:0]scale=",
            "[0:v:0]split=2[phone][verify];[phone]scale=")
        args[args.index("0:a:0?")] = "2:a:0"
        args[src:src+6] = ["-ss", f"{start}.{micros:06d}", "-itsoffset", f"0.{micros:06d}",
                           "-t", f"5.{1000000-micros:06d}", "-an", "-i", self.source]
        pos = args.index("-i", args.index("-i")+1) + 2
        args[pos:pos] = ["-ss", str(start), "-t", "6", "-vn", "-i", self.source]
        args.insert(1, "-xerror")
        # Fixed-length, anonymous timestamp output. Any difference from the
        # original full-resolution pass requires the normal preview instead.
        args.extend(["-map", "[verify]", "-c:v", "wrapped_avframe", "-fps_mode", "passthrough",
                     "-enc_time_base", "filter", "-frames:v", str(len(pts)+1),
                     "-stats_mux_pre", "pipe:1", "-stats_mux_pre_fmt", "{pts}", "-f", "null", "-"])
        return True

    def launch(self, cmd, graph, logo):
        if self.proc is not None or self.scratch is not None:
            raise ValueError("Duplicate preview")
        self.scratch = tempfile.TemporaryFile(mode="w+b")
        out_fd = self.scratch.fileno()
        info = os.fstat(out_fd)
        if info.st_nlink or info.st_mode & 0o077 or info.st_uid != os.geteuid():
            raise ValueError("Anonymous destination unavailable")
        # Same codec, filters, seek and watermark as the regular phone path.
        # Both descriptors remain open for FFmpeg's faststart seek. The
        # output never has a directory entry, even if the job is terminated.
        with open(logo, "rb") as png:
            args = [cmd[0], "-threads:v:0", "2", "-filter_complex_threads", "1",
                    "-nostdin", "-v", "error", *cmd[1:-1], "-f", "mp4",
                    "/proc/self/fd/%d" % out_fd]
            args[args.index("-filter_complex") + 1] = graph
            args[args.index(logo)] = "/proc/self/fd/%d" % png.fileno()
            if self.idr and self._seek_to_first_frame(args):
                self.timestamps = tempfile.TemporaryFile(mode="w+b")
                log.info("Video private preview verified IDR seek frames=%d", len(self.idr[2]))
            self.started = time.monotonic()
            self.proc = subprocess.Popen(args, stdin=subprocess.DEVNULL,
                                         stdout=self.timestamps or subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL, pass_fds=(png.fileno(), out_fd))
        log.info("Video private preview started during review")

    def finish(self, target, *, label, certify):
        """Called only after the worker has stored its approved REAL result."""
        path = None
        try:
            if self.proc is None or label != "REAL" or certify is not True:
                return False
            started = time.monotonic()
            if self.proc.wait(timeout=30) != 0:
                return False
            if self.key != video_cert.probe_key(self.source):
                raise ValueError("Preview source or job changed")
            if self.timestamps is not None:
                self.timestamps.seek(0)
                expected = b"".join(b"%d\n" % t for t in self.idr[2])
                if self.timestamps.read(len(expected)+1) != expected:
                    log.info("Video preview timeline changed, using ordinary encoder")
                    return False
            size = os.fstat(self.scratch.fileno()).st_size
            if not 0 < size <= 64 * 1024 * 1024:
                return False
            self.scratch.seek(0)
            with tempfile.NamedTemporaryFile(dir=os.path.dirname(target), suffix=".mp4",
                                             delete=False) as approved:
                path = approved.name
                shutil.copyfileobj(self.scratch, approved, length=1024 * 1024)
            if os.path.getsize(path) != size or video_cert.preview_packet_status(path) is not True:
                return False
            os.replace(path, target)
            path = None
            log.info("Video private preview accepted lead_ms=%d remaining_ms=%d",
                     1000*(started-self.started), 1000*(time.monotonic()-started))
            return True
        except (OSError, subprocess.SubprocessError):
            return False
        finally:
            self.close()
            if path:
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass

    def close(self):
        if self.proc is not None:
            try:
                if self.proc.poll() is None:
                    self.proc.kill()
                self.proc.wait(timeout=5)
            except (OSError, subprocess.SubprocessError):
                log.warning("Video private encoder cleanup incomplete")
            self.proc = None
        if self.timestamps is not None:
            self.timestamps.close()
            self.timestamps = None
        if self.scratch is not None:
            self.scratch.close()
            self.scratch = None
