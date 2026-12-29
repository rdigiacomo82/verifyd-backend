# ============================================================
#  VeriFYD — gpt_vision.py  v5
#
#  GPT-4o vision analysis for AI video detection.
#
#  v5 ARCHITECTURE — Structured 14-Dimension Rubric:
#
#  Previously: one narrative prompt → one number (inconsistent,
#  undebuggable, can't tune individual dimensions).
#
#  GPT scores 14 independent dimensions 0-10 with a
#  visual explanation. Python computes the final
#  score using content-type-aware weights. This gives:
#    - Reproducible weighting for a given set of scores
#    - Per-dimension debugging (know exactly what fired)
#    - Generator fingerprinting (Sora vs Kling vs Pika)
#    - Tunable weights per content type without re-prompting
#    - Full evidence trail stored per job
#
#  DIMENSIONS (0=definitely real, 10=definitely AI):
#    1.  skin_texture       — pores/grain vs waxy/smooth
#    2.  hair_detail        — individual strands vs helmet mass
#    3.  eye_quality        — natural imperfection vs glassy/symmetric
#    4.  motion_physics     — inertia/weight vs floaty/smooth CGI
#    5.  background_realism — photographed depth vs rendered/stock
#    6.  lighting_coherence — consistent real source vs AI-perfect
#    7.  temporal_stability — frame consistency vs flicker/morph
#    8.  color_naturalism   — camera palette vs hyperreal/flat
#    9.  crowd_behavior     — organic chaos vs synchronized/scripted
#    10. text_objects       — readable/stable vs garbled/morphing
#    11. physics_violations — plausible motion vs impossible motion
#    12. generator_artifacts— no AI evidence vs explicit AI label
#    13. behavioral_plausibility
#    14. scene_staging
#
#  FRAME STRATEGY:
#    - 8 frames at 'high' detail for person content (skin/eye texture)
#    - 8 frames at 'low' detail for non-person content
#    - Spread: 5%–95% of video to avoid title/end cards
# ============================================================

import os
import cv2
import base64
import logging
import tempfile
import threading
import numpy as np
from typing import Optional

log = logging.getLogger("verifyd.gpt_vision")

# ─────────────────────────────────────────────────────────────
#  Configuration
# ─────────────────────────────────────────────────────────────
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
GPT_MODEL      = os.environ.get("VERIFYD_GPT_MODEL", "gpt-4o")
GPT_MINI_MODEL = os.environ.get("VERIFYD_GPT_MINI_MODEL", "gpt-4o-mini")
GPT_MINI_ENABLED = os.environ.get("VERIFYD_GPT_MINI_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")
MAX_FRAMES     = 8           # increased from 6
FRAME_QUALITY  = 85          # increased from 80
MAX_DIMENSION  = 768         # increased from 512

# ─────────────────────────────────────────────────────────────
#  Concurrency limiter — max 3 simultaneous GPT calls
# ─────────────────────────────────────────────────────────────
_gpt_semaphore = threading.Semaphore(3)


# ─────────────────────────────────────────────────────────────
#  Dimension definitions & content-type-aware weights
# ─────────────────────────────────────────────────────────────

DIMENSIONS = [
    "skin_texture",
    "hair_detail",
    "eye_quality",
    "motion_physics",
    "background_realism",
    "lighting_coherence",
    "temporal_stability",
    "color_naturalism",
    "crowd_behavior",
    "text_objects",
    "physics_violations",
    "generator_artifacts",
    "behavioral_plausibility",
    "scene_staging",
]

# Base weights (unnormalized — normalized at runtime)
_BASE_WEIGHTS = {
    "skin_texture":       1.5,
    "hair_detail":        1.2,
    "eye_quality":        1.3,
    "motion_physics":     1.5,
    "background_realism": 1.0,
    "lighting_coherence": 0.8,
    "temporal_stability": 1.2,
    "color_naturalism":   0.8,
    "crowd_behavior":     0.8,
    "text_objects":       0.6,
    "physics_violations": 2.0,   # always high — impossible physics = certain AI
    "generator_artifacts":2.5,   # always highest — explicit label = certain AI
    "behavioral_plausibility": 1.8,  # high — unnatural human reaction is strong AI signal
    "scene_staging":      1.5,   # moderate-high — narratively perfect framing = AI
}

# Per-content-type multipliers applied on top of base weights
_CONTENT_WEIGHTS = {
    "talking_head": {
        "skin_texture": 2.5, "hair_detail": 2.0, "eye_quality": 2.5,
        "motion_physics": 0.7, "crowd_behavior": 0.2, "background_realism": 0.6,
    },
    "selfie": {
        "skin_texture": 2.5, "hair_detail": 2.0, "eye_quality": 2.5,
        "motion_physics": 0.4, "crowd_behavior": 0.2, "background_realism": 0.6,
    },
    "single_subject": {
        "skin_texture": 2.0, "hair_detail": 1.5, "eye_quality": 1.5,
        "background_realism": 1.5, "motion_physics": 1.2,
    },
    "action": {
        "motion_physics": 2.0, "physics_violations": 2.5,
        "temporal_stability": 1.5, "crowd_behavior": 1.2,
        "color_naturalism": 1.8,   # boosted: hypersat is a key AI tell in action videos
        "background_realism": 1.4, # AI action has rendered backgrounds
        "skin_texture": 1.0,       # raised from 0.7: person action videos need skin check
        "hair_detail": 0.7,
        "behavioral_plausibility": 2.5,
        "scene_staging": 2.0,
    },
    "cinematic": {
        "background_realism": 2.0, "lighting_coherence": 1.8,
        "color_naturalism": 1.5, "motion_physics": 1.8,
        "skin_texture": 1.2, "hair_detail": 0.7,
    },
    "static": {
        "background_realism": 1.8, "lighting_coherence": 1.8,
        "color_naturalism": 1.5, "temporal_stability": 0.5,
        "motion_physics": 0.4,
    },
}


def _get_weights(content_type: str) -> dict:
    """Return normalized per-dimension weights for a given content type."""
    weights = dict(_BASE_WEIGHTS)
    for dim, mult in _CONTENT_WEIGHTS.get(content_type, {}).items():
        weights[dim] = weights.get(dim, 1.0) * mult
    total = sum(weights.values())
    return {k: v / total for k, v in weights.items()}


def _scores_to_ai_probability(scores: dict, content_type: str) -> int:
    """
    Convert per-dimension 0–10 scores → 0–100 AI probability.
    Hard floor rules for unambiguous signals:
      generator_artifacts >= 8 → floor 90
      physics_violations  >= 8 → floor 80
      any dimension       >= 9 → floor 75
    """
    weights = _get_weights(content_type)
    weighted_sum = sum(scores.get(d, 5) * weights.get(d, 0) for d in DIMENSIONS)
    prob = int(round(weighted_sum * 10))
    prob = max(0, min(100, prob))

    if scores.get("generator_artifacts", 0) >= 8:
        prob = max(prob, 90)
    if scores.get("physics_violations", 0) >= 8:
        prob = max(prob, 80)
    if any(scores.get(d, 0) >= 9 for d in DIMENSIONS):
        prob = max(prob, 75)
    if scores.get("behavioral_plausibility", 0) >= 8:
        prob = max(prob, 70)
    return prob


# ─────────────────────────────────────────────────────────────
#  Frame extraction
# ─────────────────────────────────────────────────────────────
def review_frame_indices(total_frames, n_frames):
    start = max(0, int(total_frames * 0.05))
    end = min(total_frames - 1, int(total_frames * 0.95))
    return [int(start + (end - start) * i / (n_frames - 1)) for i in range(n_frames)]


def encode_review_frame(frame):
    h, w = frame.shape[:2]
    if max(h, w) > MAX_DIMENSION:
        scale = MAX_DIMENSION / max(h, w)
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, FRAME_QUALITY])
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def extract_key_frames(video_path: str, n_frames: int = MAX_FRAMES, *, canonical_clip=False) -> list:
    """
    Extract n evenly-spaced frames from the video.
    Returns list of base64-encoded JPEG strings.
    Converts WebM/MKV/MOV and legacy video containers to MP4 first for cv2 reliability.
    """
    import subprocess

    converted_path = None
    ext = os.path.splitext(video_path)[1].lower()
    if ext in ('.webm', '.mkv', '.ogg', '.ogv', '.mov', '.m4v', '.avi', '.mpg', '.mpeg', '.3gp', '.3g2', '.mts', '.m2ts', '.ts', '.flv', '.wmv'):
        try:
            tmp = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
            converted_path = tmp.name
            tmp.close()
            result = subprocess.run(
                ['ffmpeg', '-y', '-i', video_path, '-c:v', 'libx264',
                 '-preset', 'ultrafast', '-crf', '28', '-an', converted_path],
                capture_output=True, timeout=60
            )
            if result.returncode == 0 and os.path.exists(converted_path):
                log.info("gpt_vision: converted %s → mp4 for frame extraction", ext)
                video_path = converted_path
            else:
                log.warning("gpt_vision: ffmpeg conversion failed, trying original")
                if os.path.exists(converted_path):
                    os.remove(converted_path)
                converted_path = None
        except Exception as e:
            log.warning("gpt_vision: conversion error: %s — trying original", e)
            converted_path = None

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        log.error("gpt_vision: cannot open %s", video_path)
        if converted_path and os.path.exists(converted_path):
            os.remove(converted_path)
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < 1:
        cap.release()
        return []

    indices = review_frame_indices(total_frames, n_frames)

    sampled = None
    if canonical_clip:
        from video_cpu import read_clip_frames
        sampled = read_clip_frames(cap, indices)
        if sampled is None:
            cap.release()
            cap = cv2.VideoCapture(video_path)
    frames_b64 = []
    for pos, idx in enumerate(indices):
        if sampled is not None:
            frame = sampled[pos]
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                continue

        frames_b64.append(encode_review_frame(frame))

    cap.release()
    if converted_path and os.path.exists(converted_path):
        os.remove(converted_path)

    log.info("gpt_vision: extracted %d frames from %s", len(frames_b64), video_path)
    return frames_b64


# ─────────────────────────────────────────────────────────────
#  Legacy prompt retained for link checks and rollback.
# ─────────────────────────────────────────────────────────────

_DIMENSION_GUIDE = """\
You are a forensic AI video detection expert. Score each of the 12 dimensions below
from 0 to 10, where:
  0  = strongly real  (clear evidence this is genuine camera footage)
  5  = uncertain / not visible / not applicable to this content
  10 = strongly AI    (clear evidence of synthesis or manipulation)

Score ONLY what you can actually observe. If a dimension is not visible in these
frames (e.g. no people visible → skin_texture is N/A → score 5), score it exactly 5.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 FAST-PATH: BROADCAST / NEWS FOOTAGE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
If you see a NEWS NETWORK LOGO (BBC, CNN, Fox, Reuters, AP, Sky, NBC, ABC, CBS)
COMBINED WITH news lower-thirds, chyrons, or a press briefing room podium:
→ Score ALL 12 dimensions as 1 and explain in reasoning. This is real broadcast.
A TikTok or Instagram watermark ALONE does not qualify — AI videos are posted there.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 DO NOT PENALIZE COMPRESSION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Blockiness, grain, blur, pixelation from social media re-compression are normal in
REAL videos. Score dimensions on the underlying content — not on compression quality.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 THE 12 DIMENSIONS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. SKIN_TEXTURE
   0-2 = Real: visible pores, subtle redness/variation, natural color heterogeneity,
         fine lines, natural imperfections, subsurface scattering in ears/nose.
   8-10= AI:   porcelain-smooth, uniform color, airbrushed/plastic quality, no pores,
         no texture variation under any lighting. "Too perfect" is the tell.
   5   = No skin visible in frames, or too compressed to assess.

2. HAIR_DETAIL
   0-2 = Real: individual strands visible, flyaways, directional variation, matte
         roots vs. glossy tips, color variation strand-to-strand.
   8-10= AI:   rendered as a uniform mass, helmet-like, too smooth, all strands
         perfectly aligned, lacks micro-chaos of real hair.
   5   = No hair visible, or too compressed to assess.

3. EYE_QUALITY
   0-2 = Real: irregular catchlights (environmental), natural sclera amount, asymmetric
         iris, realistic moisture, natural lid droop, slight redness.
   8-10= AI:   perfectly symmetric, too bright, circular studio catchlights, too much
         white sclera (wide stare), glassy doll quality, identical in every frame.
   5   = Eyes not visible or too small to assess.

4. MOTION_PHYSICS
   0-2 = Real: subjects decelerate with inertia, hair/clothing lag behind body,
         foot-ground contact causes compression, impact creates visible reaction.
   8-10= AI:   fluid and frictionless, no inertia delay, objects move with perfect
         smoothness like CGI, no secondary motion in hair or fabric.
   5   = Static video or motion not assessable.

5. BACKGROUND_REALISM
   0-2 = Real: natural depth variation, real leaves with irregular edges, real
         bokeh following depth of field, environmental context (dirt, debris, shadows).
   8-10= AI:   synthetic circular bokeh, vegetation looks repetitive/rendered,
         background resembles stock photo, subject and background have mismatched lighting.
   5   = Background not visible or not enough context.

6. LIGHTING_COHERENCE
   0-2 = Real: shadows from consistent real source, rim light follows environment,
         winter outdoor = cool blue-tinted diffuse, indoor = warm uneven.
   8-10= AI:   too diffuse and perfect (render-farm quality), OR incoherent (shadows
         in different directions), OR subject lit differently from background.
   5   = Lighting not assessable.

7. TEMPORAL_STABILITY
   0-2 = Stable: texture, geometry, and lighting are consistent across frames.
   8-10= Unstable: subtle flickering in fine details, texture changes between frames,
         face geometry drifts slightly, background elements appear/disappear.
   Compare multiple frames carefully. Does any fine detail shift in ways a real camera
   wouldn't produce?

8. COLOR_NATURALISM
   0-2 = Real: slightly muted, natural gamut, color variation across scene, subtle
         color noise in shadows. Outdoor overcast = slightly cool and desaturated.
   8-10= AI:   oversaturated "candy" colors, suspiciously perfect color gradients,
         or bizarrely flat/uniform color with no natural variation.
   5   = Color not assessable.

9. CROWD_BEHAVIOR  (score 5 if no crowd / multiple people in scene)
   0-2 = Real: individuals move independently, unpredictable, genuine emotional
         reactions (flinching, running, recording), organic chaos.
   8-10= AI:   synchronized movement, uniform crowd behavior, bystanders too calm
         for the event severity, people act as if central event isn't happening.

10. TEXT_OBJECTS  (score 5 if no text visible in scene)
    0-2 = Real: visible text (signs, labels, screens) is readable and stable across frames.
    8-10= AI:   text is garbled, morphing, misspelled, or transforms between frames.
          AI generators still struggle with consistent text rendering.

11. PHYSICS_VIOLATIONS  ← MOST IMPORTANT DIMENSION
    0-2 = Real: objects obey gravity, water flows down, human trajectories follow
          parabolic arcs, no body part bends at impossible angles.
    8-10= AI:   people floating upward against gravity on slides/slopes, water flowing
          the wrong direction, limbs bending impossibly, body rising without physical cause.
    Score 10 for any clear, unambiguous physics violation. This is dispositive.
    STRUCTURAL CASCADE: Retail store shelving units are INDEPENDENT freestanding
    structures. An entire aisle of shelves collapsing simultaneously from a single
    event is physically impossible — one shelf tipping does not topple all others.
    If you see an entire row of shelves collapsing at once → score 9-10 immediately.

12. GENERATOR_ARTIFACTS  ← SECOND MOST IMPORTANT DIMENSION
    0-2 = No AI labels, watermarks, or known generator signatures visible.
    8-10= Explicit AI evidence: text saying "AI-generated", "Sora", "Kling", "Runway",
          "Pika", "Midjourney", "DALL-E", or visible AI tool watermark.
    6-8 = Strong known generator signature without explicit label:
          Sora: characteristic smooth particle systems, slightly dreamlike depth.
          Kling: portrait-mode compression blur, subtle face warping on motion.
          Pika: color bloom on edges, slightly over-sharpened subjects.
          Runway: cinematic color grading, smooth camera moves, slight temporal flicker.
          HeyGen/D-ID: talking-head with slightly too-smooth skin and perfect eye contact.

13. BEHAVIORAL_PLAUSIBILITY
    0-2 = Real: human reactions show correct neurological timing — 200-400ms startle
          delay before fleeing, children show freeze-then-flee pattern, witnesses
          react to nearby events within normal response windows.
    8-10= AI:   reactions are instantaneous (zero delay), people ignore major nearby
          events entirely, injury victims are completely motionless (ragdoll stillness),
          predator approach goes unnoticed by nearby people.
    Key checks:
      REACTION TIMING: Does anyone react with ZERO delay to a sudden event? Real
        humans have a 200-400ms neurological startle delay — instant reaction = AI.
      INJURY RESPONSE: Does an injured person lie completely still after major impact?
        Real injured people moan, shift, clutch wounds — ragdoll stillness = AI.
      PREDATOR APPROACH BLINDNESS: Does a person watch a predator approach without
        any defensive response? Animals and humans sense threats — no reaction = AI.
      NON-REACTING BYSTANDERS: If even ONE background person is completely oblivious
        to a major nearby event (explosion, collapse, animal attack) → score 8.

14. SCENE_STAGING
    0-2 = Real: incident is partial, poorly framed, chaotic — real events are
          rarely captured at the perfect angle with perfect timing.
    8-10= AI:   complete narrative arc (setup → buildup → climax → resolution)
          all visible in a single continuous shot, camera perfectly positioned,
          incident begins and ends cleanly within the clip.
    Key checks:
      PERFECT FRAMING: Is the camera perfectly positioned to capture the key moment?
        Real incidents are rarely perfectly framed — they start before the camera,
        the camera is often off-angle, or the key moment is partially missed.
      NARRATIVE COMPLETENESS: Does the clip contain a full story with clear beginning,
        middle, and end? Real caught-on-camera incidents are almost always partial.
      SECURITY CAMERA PATTERN: Fake security cam overlays (timestamps, FRONT DOCK
        labels, etc.) are commonly added to AI videos to fake authenticity.
        If the video has a security cam overlay but the content seems too dramatic
        or perfectly framed → score scene_staging 8-9.



━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 VIRAL AI SKIT / STAGED SOCIAL REEL PATTERN
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
AI video generators increasingly create short vertical social-media clips that look
like casual phone footage but contain a complete, overly convenient narrative. Do
not score these as real merely because individual frames look photorealistic.

Raise SCENE_STAGING, BEHAVIORAL_PLAUSIBILITY, and GENERATOR_ARTIFACTS when a clip
has several of these traits:
  • full setup → action → punchline/reaction arc captured cleanly in one short clip;
  • camera is already perfectly positioned before the unusual event begins;
  • a baby, child, animal, worker, or bystander performs an unlikely action that creates a viral visual payoff;
  • adults/bystanders enter or react at exactly the right moment for the joke;
  • the incident is centered, cleanly framed, and easy to understand without missing context;
  • the event resembles a generated social-media prank, “caught on camera” skit, or AI viral reel;
  • there is no messy real-world interruption, no partial/missed action, and no believable camera reaction to surprise.

Examples include a baby/toddler walking through wet concrete, paint, mud, spilled
food, or fragile objects while adults react perfectly; animals/children creating
an unusually perfect mess or pattern; construction/DIY accidents captured from
the ideal angle; driveway/garage/backyard incidents with a clean punchline.

If this pattern is present:
  → score scene_staging 8-10;
  → score behavioral_plausibility 7-10 if reactions feel scripted or theatrically convenient;
  → score generator_artifacts 6-8 even without a visible watermark;
  → include top_flags value "viral_ai_reel_pattern";
  → mention “viral AI skit pattern” or “staged social reel pattern” in reasoning.


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 STATIC PHOTO / AI POSTER / GROUP-PORTRAIT CHECKS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
If the input is a single still photo rather than video, motion/temporal dimensions may be N/A,
but still photos can contain strong AI evidence. Do not mark a still photo as real merely
because it is photorealistic, high-resolution, or has fake grain.

For AI-generated social images, event posters, group photos, holiday images, or promotional
scenes, check especially for:
  • overly staged composition where every person/prop/sign is perfectly arranged;
  • exaggerated anatomy, identical muscle definition, plastic skin, or airbrushed bodies;
  • inconsistent hands, fingers, arms, torsos, clothing straps, boots, logos, or seams;
  • repeated face shapes, repeated body shapes, duplicated hats/props, or mismatched scale;
  • text/signage that is unusually clean, warped into objects, misspelled, or poster-like;
  • lighting that makes subjects look composited into the background;
  • fake camera grain/noise that does not match real sensor provenance.

If a still image has NO camera EXIF/device provenance and looks like a generated social/poster
scene with people, signs, costumes, or props, raise GENERATOR_ARTIFACTS and SCENE_STAGING.
If anatomy/skin/hair/clothing/text also show generated-image traits, score it as AI even if
it appears superficially photographic.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 AUDIO-VISUAL MANIPULATION FLAGS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Even when video frames appear real, look for signs of AUDIO or NARRATIVE manipulation:

LIP-SYNC MISMATCH
  - If you see a person speaking, do their lip movements match the expected
    cadence and mouth shapes for the audio that would accompany this content?
  - Obvious mismatch (mouth barely moving during fast speech, or mouth moving
    when no speech would occur) = dubbing/voice replacement indicator.
  - Score GENERATOR_ARTIFACTS higher (6-8) if clear lip-sync mismatch is visible.

COMPILED PROPAGANDA
  - Multiple rapid scene cuts between unrelated clips (news footage + crowd footage
    + close-up faces) with no clear narrative continuity = compiled manipulation.
  - Real documentary footage has logical scene progression.
  - Abrupt cuts between very different settings/lighting/camera quality = stitched content.

TITLE CARDS / GRAPHIC OVERLAYS
  - Sudden shift to solid-color frames with text at end of video = added propaganda title.
  - Overlaid text in a language different from the video's apparent origin country.
  - Score TEXT_OBJECTS higher if text overlays appear inconsistent with the video's source.

DEEPFAKE VOICE-OVER INDICATORS (visible in frames)
  - Person speaking but facial expression doesn't match emotional content of speech.
  - Neutral/calm facial expression during what appears to be dramatic/urgent speech.
  - Eyes looking away from camera while appearing to address the viewer directly.

Note: These are MANIPULATION indicators, not necessarily AI GENERATION indicators.
Flag them in top_flags and reasoning even if individual frames look visually real.
Add "audio_visual_manipulation" to top_flags if you detect any of the above.


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 SHORT-FORM PUBLIC DESTRUCTION / IMPOSSIBLE EVENT REELS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Be very strict with short vertical social-media reels that show a dramatic
public incident, luxury object destruction, museum/store/gallery accident,
crowd shock event, child-caused destruction, impossible collapse, or "who is
at fault?" style viral scenario.

These videos are commonly AI-generated even when still frames look photographic.
Do NOT classify them as Real merely because:
  • the lighting looks plausible;
  • the clip has social-media compression grain;
  • the crowd/background is detailed;
  • one frame looks like real phone footage.

For these event reels, check the sequence, not just the still image quality:
  • Does the destruction/damage progress with realistic force transfer?
  • Do objects break, scatter, deform, and settle naturally?
  • Do people react with realistic delay, urgency, eye-lines, and body language?
  • Do security/staff/bystanders behave as real people would after a major event?
  • Does the background/ground plane subtly warp during movement?
  • Are shadows, object boundaries, hands, faces, clothing, and debris stable
    from frame to frame?
  • Does the camera perfectly capture a complete dramatic story from setup to
    climax and aftermath?

Score guidance for public destruction/event reels:
  • motion_physics should be 7-10 if the damage, impact, collapse, or human
    movement lacks realistic inertia, recoil, debris, deformation, or follow-through.
  • temporal_stability should be 7-10 if objects, edges, shadows, debris,
    faces, clothing, or background geometry morph between frames.
  • physics_violations should be 7-10 if a large object breaks/collapses in a
    way that lacks realistic force transfer or material behavior.
  • behavioral_plausibility should be 7-10 if bystanders, staff, security,
    parents, or witnesses react too calmly, too late, too uniformly, or not at all.
  • scene_staging should be 7-10 if the video has perfect viral framing,
    perfect narrative timing, or a complete setup→incident→reaction arc.

If the scene is visually plausible but narratively and physically suspicious,
use generator_guess="Unknown-AI" rather than "Real".


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 SHORT-FORM ANIMAL / ACTION / COLLISION CLIPS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Important: Be stricter with short-form animal/action/collision clips from Instagram,
TikTok, X, or uploaded social-media videos. Do not classify the video as Real
simply because individual frames look photographic, have natural color, or show
plausible camera grain. Social-media re-encoding and screen recording can add
real-looking noise over AI-generated content.

For animal/action/collision scenes, raise the AI probability when multiple frames
show any of the following:
  • animal, person, object, or vehicle movement that appears too perfectly timed
    with the camera or environment;
  • impact/collision/action that looks dramatic but lacks realistic body physics,
    recoil, secondary motion, dust/debris, injury response, crowd reaction, or
    environmental reaction;
  • background or ground plane subtly warping during movement;
  • fur, skin, horns, hooves, legs, shadows, or object boundaries changing shape
    frame-to-frame;
  • cinematic social-media framing where the scene looks like a viral hyperreal
    render rather than normal captured footage.

For these animal/action/collision clips, if the scene is visually plausible but
suspicious, do NOT output generator_guess="Real" with all-real low scores. Use
Unknown-AI when motion physics, scene behavior, or temporal stability are
questionable. Use high AI scores when the action depends on unlikely or
inconsistent physics.

Score guidance for these clips:
  • motion_physics should be 7-10 if the impact or animal movement looks
    exaggerated, too smooth, or physically implausible.
  • temporal_stability should be 6-10 if body parts, background, shadows, or
    object boundaries vary across frames.
  • background_realism should be 5-10 if the ground/background appears to warp,
    smear, or react unnaturally.
  • physics_violations should be 7-10 if the collision/reaction lacks realistic
    force transfer, recoil, deformation, dust, debris, or natural follow-through.
  • behavioral_plausibility should be 7-10 if bystanders, animals, or people fail
    to react naturally to the action.

Large animal examples include bull, ram, goat, deer, elk, moose, horse, bear,
cow, bison, elephant, exotic bird, and predator-encounter clips. In these scenes,
real evidence requires specific visible physical interaction: hooves striking the
ground, weight transfer, dust/debris, disturbed grass, contact shadows, body recoil,
and natural follow-through. If these are missing or inconsistent, score toward AI.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Respond ONLY with this exact JSON — no markdown, no preamble, no extra text:
{
  "scores": {
    "skin_texture": <0-10>,
    "hair_detail": <0-10>,
    "eye_quality": <0-10>,
    "motion_physics": <0-10>,
    "background_realism": <0-10>,
    "lighting_coherence": <0-10>,
    "temporal_stability": <0-10>,
    "color_naturalism": <0-10>,
    "crowd_behavior": <0-10>,
    "text_objects": <0-10>,
    "physics_violations": <0-10>,
    "generator_artifacts": <0-10>,
    "behavioral_plausibility": <0-10>,
    "scene_staging": <0-10>
  },
  "reasoning": "<2-3 sentence explanation written for a general audience — be specific about what you actually observed in these frames, reference the content type, mention specific visual evidence. Do NOT use generic phrases like 'the video appears to be' or 'analysis suggests'. Instead write exactly what you saw: e.g. 'This wildlife footage shows a moose moving with unnaturally smooth locomotion — no ground impact, floating gait, and fur texture that lacks the micro-variation of real animal coats. The background vegetation appears rendered rather than photographed.' For REAL videos: mention specific real-camera characteristics you observed. For AI: name the specific artifacts. For mixed/uncertain: explain the contradiction you see.>",
  "top_flags": ["<most significant finding>", "<second finding>", "<third finding>"],
  "generator_guess": "<Sora | Kling | Runway | Pika | HeyGen | Unknown-AI | Manipulated | Real>"
}
"""


# ─────────────────────────────────────────────────────────────
#  Align all three counts with the existing JSON schema and physics summary.
#  Keep the original examples, evidence rules and scoring ranges intact.
_UPLOAD_GUIDE = _DIMENSION_GUIDE.replace(
    "12 dimensions", f"{len(DIMENSIONS)} dimensions"
).replace("12 DIMENSIONS", f"{len(DIMENSIONS)} DIMENSIONS")


#  GPT-4o Analysis
# ─────────────────────────────────────────────────────────────
def analyze_frames_with_gpt(frames_b64: list, physics_summary: str = "",
                             content_type: str = "cinematic",
                             model: str | None = None, *, review=None) -> dict:
    """
    Send frames to GPT-4o for 14-dimension rubric scoring.
    Returns dict: ai_probability, scores, reasoning, flags, generator_guess.
    """
    if not OPENAI_API_KEY:
        log.warning("gpt_vision: OPENAI_API_KEY not set — skipping GPT analysis")
        return _unavailable_result("GPT analysis unavailable — no API key")

    if not frames_b64:
        return _unavailable_result("No frames extracted")

    try:
        import urllib.request
        import urllib.error
        import json
        import time

        # Higher detail for person content where texture matters most.
        # Also use high detail for action content — we need to see skin/color
        # quality in child/person action videos (AI_Child: action but person visible).
        # Low detail only for truly non-person content (cinematic/animal/static).
        img_detail = "low" if content_type in ("cinematic", "static") else "high"

        from video_review import log_review, read_review, stable_upload
        stable = stable_upload(review, model or GPT_MODEL)
        stage = "mini" if model == GPT_MINI_MODEL else "full"
        content = [
            {
                "type": "text",
                "text": (
                    (physics_summary + "\n\n") if physics_summary else ""
                ) + (_UPLOAD_GUIDE if stable else _DIMENSION_GUIDE)
            }
        ]

        for b64 in frames_b64:
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{b64}",
                    "detail": img_detail
                }
            })

        payload = {
            "model":       model or GPT_MODEL,
            "messages":    [{"role": "user", "content": content}],
            "max_tokens":  500,         # reduced from 800 — typical response is 260-310 tokens, 500 gives 60% buffer
            "temperature": 0 if stable else 0.1,
        }

        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type":  "application/json",
                "Authorization": f"Bearer {OPENAI_API_KEY}",
            },
            method="POST"
        )

        data = None
        with _gpt_semaphore:
            for attempt in range(4):
                try:
                    body = read_review(req, timeout=60, review=review, stage=stage)
                    data = json.loads(body.decode("utf-8"))
                    break
                except urllib.error.HTTPError as e:
                    if e.code == 429 and attempt < 3:
                        wait = (attempt + 1) * 15
                        log.warning("GPT rate limited, retrying in %ds (attempt %d)",
                                    wait, attempt + 1)
                        time.sleep(wait)
                        continue
                    raise

        if data is None:
            raise RuntimeError("GPT API failed after 4 attempts")

        choice = data["choices"][0]
        message = choice["message"]
        refusal = bool(message.get("refusal")) or choice.get("finish_reason") == "content_filter"
        raw_text = "" if refusal else message["content"].strip()

        # Detect GPT content refusal — return neutral result rather than crashing
        # Refusals happen when frames contain sensitive historical content,
        # violence, or other flagged material. Treat as inconclusive, not error.
        _refusal_phrases = [
            "i'm sorry, i can't",
            "i cannot assist",
            "i can't assist",
            "i'm not able to",
            "i cannot help",
            "i can't help",
            "i'm unable to",
        ]
        if refusal or any(p in raw_text.lower() for p in _refusal_phrases):
            log_review(review, stage, req, data, valid=0)
            log.warning("gpt_vision: GPT refused request (content policy) — returning neutral")
            return {
                "ai_probability":  50,
                "reasoning":       "Visual analysis inconclusive — content review pending.",
                "flags":           [],
                "scores":          {},
                "generator_guess": "Unknown",
                "available":       True,   # True so hybrid clamping still fires
                "gpt_refused":     True,
            }

        # Strip markdown fences if present
        if "```" in raw_text:
            raw_text = raw_text.split("```")[1]
            if raw_text.startswith("json"):
                raw_text = raw_text[4:]

        # json.loads normally keeps the last of two conflicting ratings.
        # Do not accept ambiguous or truncated evidence for certification.
        duplicate = False
        def unique_fields(pairs):
            nonlocal duplicate
            obj = dict(pairs)
            if len(obj) != len(pairs):
                duplicate = True
            return obj

        result = json.loads(raw_text.strip(), object_pairs_hook=unique_fields)

        # Extract and clamp scores
        raw_scores = result.get("scores", {})
        valid = sum(type(raw_scores.get(k)) in (int, float) and 0 <= raw_scores[k] <= 10
                    for k in DIMENSIONS)
        complete = (valid == len(DIMENSIONS) and not duplicate
                    and choice.get("finish_reason") == "stop")
        log_review(review, stage, req, data, valid=valid)
        scores = {}
        for dim in DIMENSIONS:
            val = raw_scores.get(dim, 5)
            scores[dim] = max(0, min(10, int(round(float(val)))))

        # Compute weighted AI probability in Python
        ai_prob = _scores_to_ai_probability(scores, content_type)

        reasoning       = str(result.get("reasoning", ""))[:500]
        top_flags       = [str(f)[:150] for f in result.get("top_flags", [])][:5]
        generator_guess = str(result.get("generator_guess", "Unknown"))[:50]

        # Large animal / short-form action guard
        # GPT sometimes calls viral AI animal/action clips "Real" when frames look
        # photographic. If several behavior/physics dimensions are suspicious but the
        # weighted score is still too low, lift GPT into at least uncertain territory
        # so detection.py forensic overrides can work consistently.
        _large_action_dims = (
            scores.get("motion_physics", 0),
            scores.get("temporal_stability", 0),
            scores.get("background_realism", 0),
            scores.get("physics_violations", 0),
            scores.get("behavioral_plausibility", 0),
            scores.get("scene_staging", 0),
        )
        _large_action_hits = sum(1 for v in _large_action_dims if v >= 6)
        _is_social_action = content_type in ("action", "cinematic")
        if _is_social_action and _large_action_hits >= 2 and ai_prob < 50:
            old_prob = ai_prob
            ai_prob = max(ai_prob, 50)
            if generator_guess == "Real":
                generator_guess = "Unknown-AI"
            log.info(
                "gpt_vision: large animal/action guard %d→%d hits=%d",
                old_prob, ai_prob, _large_action_hits
            )
        if _is_social_action and _large_action_hits >= 3 and ai_prob < 70:
            old_prob = ai_prob
            ai_prob = max(ai_prob, 70)
            if generator_guess == "Real":
                generator_guess = "Unknown-AI"
            log.info(
                "gpt_vision: strong animal/action guard %d→%d hits=%d",
                old_prob, ai_prob, _large_action_hits
            )


        # Viral public-event/destruction reel guard
        # If GPT scores multiple event-level dimensions as suspicious, do not let
        # a photorealistic still-frame impression collapse the score to REAL.
        # This supports LEGO/luxury-object/public-incident/social-event reels.
        _event_dims = (
            scores.get("motion_physics", 0),
            scores.get("temporal_stability", 0),
            scores.get("background_realism", 0),
            scores.get("physics_violations", 0),
            scores.get("behavioral_plausibility", 0),
            scores.get("scene_staging", 0),
        )
        _event_hits = sum(1 for v in _event_dims if v >= 6)
        _event_strong_hits = sum(1 for v in _event_dims if v >= 7)
        if content_type in ("action", "cinematic") and _event_hits >= 3 and ai_prob < 68:
            old_prob = ai_prob
            ai_prob = max(ai_prob, 68)
            if generator_guess == "Real":
                generator_guess = "Unknown-AI"
            log.info(
                "gpt_vision: public-event/destruction guard %d→%d hits=%d strong_hits=%d",
                old_prob, ai_prob, _event_hits, _event_strong_hits
            )
        elif content_type in ("action", "cinematic") and _event_strong_hits >= 2 and ai_prob < 58:
            old_prob = ai_prob
            ai_prob = max(ai_prob, 58)
            if generator_guess == "Real":
                generator_guess = "Unknown-AI"
            log.info(
                "gpt_vision: soft public-event/destruction guard %d→%d hits=%d strong_hits=%d",
                old_prob, ai_prob, _event_hits, _event_strong_hits
            )




        # VERIFYD_VIRAL_AI_REEL_PATCH_V1 — post-GPT staged social reel guard
        _viral_dims = (
            scores.get("scene_staging", 0),
            scores.get("behavioral_plausibility", 0),
            scores.get("generator_artifacts", 0),
            scores.get("motion_physics", 0),
            scores.get("temporal_stability", 0),
        )
        _viral_hits = sum(1 for v in _viral_dims if v >= 7)
        _viral_flagged = any("viral_ai_reel_pattern" in str(f).lower() or "staged_social_reel" in str(f).lower() for f in top_flags)
        if content_type in ("action", "cinematic", "single_subject", "portrait") and (_viral_flagged or _viral_hits >= 2):
            old_prob = ai_prob
            ai_prob = max(ai_prob, 68 if _viral_hits < 3 else 78)
            if "viral_ai_reel_pattern" not in top_flags:
                top_flags.append("viral_ai_reel_pattern")
            if generator_guess == "Real":
                generator_guess = "Unknown-AI"
            if ai_prob != old_prob:
                log.info("gpt_vision: viral AI reel guard %d→%d hits=%d flags=%d",
                         old_prob, ai_prob, _viral_hits, len(top_flags))

        # Audio-visual manipulation boost
        # If GPT flagged manipulation signals AND score looks real (>40),
        # push into UNDETERMINED minimum (55).
        # IMPORTANT: do NOT boost if score is already low (AI territory <=40)
        # — "Manipulated" on an AI video means it's still AI, not ambiguous.
        _manipulation_flags = [f for f in top_flags
                                if any(kw in f.lower() for kw in
                                       ("audio_visual_manipulation", "lip-sync", "lipsync",
                                        "dubbed", "dubbing", "compiled propaganda",
                                        "voice replacement", "title card"))]
        if (_manipulation_flags or generator_guess == "Manipulated") and ai_prob > 40:
            old_prob = ai_prob
            ai_prob = max(ai_prob, 55)  # Push into UNDETERMINED minimum
            if ai_prob != old_prob:
                log.info("gpt_vision: manipulation flag boost %d→%d count=%d",
                         old_prob, ai_prob, len(_manipulation_flags))
        elif generator_guess == "Manipulated" and ai_prob <= 40:
            log.info("gpt_vision: manipulation boost skipped — score=%d already AI territory",
                     ai_prob)

        log.info(
            "gpt_vision: ai_prob=%d  content=%s  generator=%s  scores=%s",
            ai_prob, content_type, generator_guess if generator_guess in (
                "Sora", "Kling", "Runway", "Pika", "HeyGen", "Unknown-AI", "Manipulated", "Real"
            ) else "Unknown",
            " ".join(f"{k[:4]}={v}" for k, v in scores.items())
        )

        return {
            "ai_probability":   ai_prob,
            "reasoning":        reasoning,
            "flags":            top_flags,
            "scores":           scores,
            "generator_guess":  generator_guess,
            "available":        True,
            "visual_review_complete": complete,
        }

    except Exception as e:
        log.error("gpt_vision error: %s", type(e).__name__)
        return {
            "ai_probability":  50,
            "reasoning":       f"GPT analysis error: {str(e)[:100]}",
            "flags":           [],
            "scores":          {},
            "generator_guess": "Unknown",
            "available":       False,
        }


def reconcile_x_forensic_explanation(
    final_label: str,
    authenticity: int,
    ai_score: int,
    content_type: str,
    evidence: dict,
) -> str | None:
    """Write result-aware prose only for the X forensic AI override.

    The caller owns scope and final classification. This function cannot change
    a score or label; it only explains the supplied settled result. A strict
    validator rejects prose that concludes the footage is genuine/authentic.
    """
    if not OPENAI_API_KEY or str(final_label).upper() != "AI":
        return None

    try:
        import json
        import urllib.request

        safe_evidence = {
            "cross_clip_override": bool(evidence.get("cross_clip_override")),
            "channel_correlation": evidence.get("channel_correlation", []),
            "npr_scores": evidence.get("npr_scores", []),
            "omnidirectional_motion_votes": evidence.get("omnidirectional_motion_votes", 0),
            "shadow_drift_max": evidence.get("shadow_drift_max", 0),
            "edge_crawl_max": evidence.get("edge_crawl_max", 0),
            "temporal_consistency_max": evidence.get("temporal_consistency_max", 0),
            "dct_grid_max": evidence.get("dct_grid_max", 0),
            "original_gpt_probability": evidence.get("original_gpt_probability", 50),
        }
        prompt = (
            "Write a concise 2-3 sentence explanation for a finalized VeriFYD video result. "
            "The settled classification is AI / Tampering Detected and is authoritative; "
            "do not change, question, or repeat the scores. Explain specifically how the "
            "persistent cross-clip forensic evidence outweighed the realistic appearance "
            "and the earlier visual-model assessment. Mention only supplied evidence, use "
            "plain language, and do not claim or imply that the footage is genuine, authentic, "
            "natural camera footage, or free of AI artifacts. Return only the explanation.\n\n"
            f"Content type: {content_type or 'video'}\n"
            f"Final label: {final_label}\n"
            f"Authenticity: {int(authenticity)}\n"
            f"AI/manipulation: {int(ai_score)}\n"
            f"Forensic evidence: {json.dumps(safe_evidence, sort_keys=True)}"
        )
        payload = {
            "model": os.environ.get("VERIFYD_GPT_EXPLANATION_MODEL", GPT_MINI_MODEL),
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 220,
            "temperature": 0.15,
        }
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {OPENAI_API_KEY}",
            },
            method="POST",
        )
        with _gpt_semaphore:
            with urllib.request.urlopen(req, timeout=35) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        explanation = str(data["choices"][0]["message"]["content"]).strip()
        if explanation.startswith("```"):
            explanation = explanation.strip("`").strip()

        lowered = explanation.lower()
        forbidden = (
            "genuine camera footage", "genuine footage", "authentic camera footage",
            "appears authentic", "appears genuine", "suggesting genuine",
            "consistent with real camera", "no ai artifacts", "no signs of ai",
            "free of ai artifacts", "classified as real",
        )
        if not (100 <= len(explanation) <= 900):
            log.warning("result-aware explanation rejected: invalid length=%d", len(explanation))
            return None
        if any(phrase in lowered for phrase in forbidden):
            log.warning("result-aware explanation rejected: contradicts final AI label")
            return None
        if not any(term in lowered for term in ("forensic", "correlation", "render", "motion", "cross-clip", "sample")):
            log.warning("result-aware explanation rejected: supplied evidence not referenced")
            return None

        log.info(
            "VERIFYD_X_RESULT_AWARE_EXPLANATION_V1: generated model=%s chars=%d",
            payload["model"], len(explanation),
        )
        return explanation
    except Exception as e:
        log.warning("result-aware X explanation unavailable: %s", e)
        return None


def _unavailable_result(reason: str) -> dict:
    return {
        "ai_probability":  50,
        "reasoning":       reason,
        "flags":           [],
        "scores":          {},
        "generator_guess": "Unknown",
        "available":       False,
    }


# ─────────────────────────────────────────────────────────────
#  Signal detector context → GPT pre-amble
# ─────────────────────────────────────────────────────────────
def _build_physics_summary(ctx: dict) -> str:
    """
    Convert signal detector context dict into a focused visual inspection
    guide for GPT. Only passes signals that have a visual correlate GPT
    can actually confirm — avoids flooding GPT with numbers it can't see.
    """
    if not ctx:
        return ""

    content_type   = ctx.get("content_type", "cinematic")
    signal_score   = ctx.get("signal_score")
    sat_std        = ctx.get("sat_frame_std")
    bg_drift       = ctx.get("bg_drift")
    flicker_std    = ctx.get("flicker_std")
    quad_cov       = ctx.get("quad_cov")
    motion_sync    = ctx.get("motion_sync")
    avg_saturation = ctx.get("avg_saturation")
    flow_entropy   = ctx.get("flow_dir_entropy")
    vert_flow      = ctx.get("vert_flow")

    is_person = content_type in ("talking_head", "selfie", "single_subject")
    is_action = content_type == "action"

    lines = ["═══ SIGNAL DETECTOR PRE-ANALYSIS ═══"]
    lines.append("Pixel-level detector measured these signals before you see the frames.")
    lines.append("Use them to guide your visual inspection — confirm or override with what you observe.")
    lines.append("IMPORTANT: Your 'reasoning' field must reference what you specifically observe")
    lines.append("in these frames — not generic phrases. Be concrete about what you see.\n")
    # AI_SOURCE_PROVENANCE_PATCH: tell GPT when source text explicitly names an AI generator.
    ai_source = ctx.get("ai_source_generator") or ctx.get("ai_source") or ""
    ai_source_reason = ctx.get("ai_source_reason") or ""
    ai_source_text = ctx.get("ai_source_text") or ""
    if ctx.get("ai_source_detected") or ai_source:
        lines.append("EXPLICIT AI-SOURCE PROVENANCE DETECTED:")
        lines.append(
            "The filename, caption, source text, or metadata explicitly references an AI generator/platform. "
            "This is direct provenance evidence, not a weak visual clue."
        )
        if ai_source:
            lines.append(f"Detected generator/platform: {ai_source}")
        if ai_source_reason:
            lines.append(f"Reason: {ai_source_reason}")
        if ai_source_text:
            lines.append(f"Source text excerpt: {str(ai_source_text)[:500]}")
        lines.append(
            "Instruction: score generator_artifacts as 10 and set generator_guess to the detected generator/platform. "
            "Do not mark this as real merely because the frames look photorealistic."
        )
        lines.append("")

    # Pass full signal values so GPT can reference them in the explanation
    signal_details = []
    flat_noise  = ctx.get("flat_noise")
    chan_corr   = ctx.get("chan_corr")
    dct_val     = ctx.get("dct_score")
    noise_val   = ctx.get("avg_noise")
    omni_val    = ctx.get("omni_flow_entropy")
    period_val2 = ctx.get("motion_period", ctx.get("period"))
    hue_val     = ctx.get("hue_entropy")
    n_clips_val = ctx.get("n_clips")
    clip_scores = ctx.get("clip_signal_scores")
    hybrid_val  = ctx.get("hybrid_detected", False)

    if flat_noise is not None:
        if flat_noise < 0.80:
            signal_details.append(f"flat_region_noise={flat_noise:.2f} — no camera sensor fingerprint, AI-smooth flat areas")
        elif flat_noise >= 1.40:
            signal_details.append(f"flat_region_noise={flat_noise:.2f} — real camera PRNU sensor noise confirmed")
    if chan_corr is not None and chan_corr > 0.85:
        signal_details.append(f"channel_correlation={chan_corr:.3f} — very high RGB channel lock, AI render signature")
    if dct_val is not None and dct_val > 15:
        signal_details.append(f"dct_artifact={dct_val:.1f} — extreme compression grid pattern, AI upscaling artifact")
    if noise_val is not None:
        if noise_val > 600:
            signal_details.append(f"camera_noise={noise_val:.0f} — strong real camera sensor grain")
        elif noise_val < 200:
            signal_details.append(f"camera_noise={noise_val:.0f} — suspiciously low noise, AI-smooth")
    if omni_val is not None and omni_val > 3.5:
        signal_details.append(f"motion_entropy={omni_val:.2f} — omnidirectional noise motion, AI rendering artifact")
    if period_val2 is not None and period_val2 > 0.65:
        signal_details.append(f"motion_periodicity={period_val2:.3f} — strong animation loop, motion repeats cyclically")
    if hue_val is not None and hue_val < 2.0:
        signal_details.append(f"color_palette_entropy={hue_val:.2f} — very limited color range, AI color banding")
    if hybrid_val and clip_scores:
        signal_details.append(
            f"HYBRID CONTENT: signal varied across {n_clips_val} time samples "
            f"{clip_scores} — some sections real footage, some AI-generated"
        )

    if signal_details:
        lines.append("KEY MEASURED SIGNALS — reference these specifically in your reasoning field:")
        for d in signal_details:
            lines.append(f"  • {d}")
        lines.append("")

    # PHOTO_SOCIAL_AI_COMPOSITE context hint
    if ctx.get("photo_ai_social_composite"):
        lines.append("🚨 PHOTO SOCIAL/POSTER AI COMPOSITE DETECTED BY SIGNALS:")
        lines.append(
            "No camera/device provenance plus high RGB channel-lock, borderline PRNU, clean ELA, "
            "and staged people/poster composition suggest a generated still image. Inspect anatomy, "
            "skin, clothing seams, hands, repeated faces/body shapes, props, and text/signage. "
            "Do not score this as real merely because it has fake grain or looks photorealistic."
        )
        lines.append(
            "Instruction: if the visual scene confirms a generated social/poster/group image, "
            "score generator_artifacts 7-9, scene_staging 7-9, and text_objects/skin_texture/hair_detail as applicable."
        )
        lines.append("")

    ct_labels = {
        "talking_head":   "📱 PERSON VIDEO — talking head or active portrait",
        "selfie":         "📱 SELFIE — static portrait",
        "single_subject": "🎥 SINGLE PERSON IN FRAME — landscape",
        "action":         "⚡ ACTION / SPORT CONTENT",
        "cinematic":      "🎬 CINEMATIC / NATURE / ANIMAL",
        "static":         "📷 STATIC / LOW-MOTION CONTENT",
    }
    lines.append(ct_labels.get(content_type, f"Content type: {content_type}"))

    if signal_score is not None:
        tier = ("HIGH — strong AI indicators" if signal_score > 60
                else "LOW — consistent with real footage" if signal_score < 35
                else "MODERATE — ambiguous")
        lines.append(f"Signal score: {signal_score}/100 ({tier})\n")

    # Only emit hints that map to something GPT can visually verify
    hints = []

    min_vert_flow  = ctx.get("min_vert_flow")
    upward_frac    = ctx.get("upward_frac", 0)

    # VERIFYD_GPT_REAL_SOCIAL_VISION_GUARD_V1
    # Global optical flow measures image motion, not gravity. Handheld tilt/pan,
    # road grade, vehicle suspension, parallax, stabilization and scene cuts can
    # all produce strong upward flow in completely real footage.
    if min_vert_flow is not None and min_vert_flow < -5.0 and upward_frac > 0.15:
        hints.append(
            f"⚠ STRONG UPWARD IMAGE FLOW (peak={min_vert_flow:.1f}, "
            f"{upward_frac*100:.0f}% of frames). This is an inspection clue only, "
            "NOT proof of a gravity violation. First distinguish global camera motion "
            "(handheld tilt/pan, stabilization, hills, vehicle suspension, parallax or "
            "cuts) from persistent subject-relative motion. Score physics_violations "
            "8-10 only if the supplied frames visibly show a specific object or subject "
            "rising contrary to stable environmental reference points and physical "
            "contact. State that exact visible violation in reasoning. Otherwise do not "
            "raise the score from optical flow alone."
        )
    elif vert_flow is not None and vert_flow < -0.5:
        hints.append(
            f"⚠ Upward image flow measured (average={vert_flow:.2f}, "
            f"{upward_frac*100:.0f}% of frames). Treat this only as a request to inspect "
            "the frames. Ordinary camera/vehicle motion and perspective can cause it. "
            "Do not increase physics_violations unless a localized, visually specific, "
            "physically impossible trajectory persists across frames."
        )

    if sat_std is not None and sat_std < 3.0:
        # Frozen lighting is an AI signal regardless of content type.
        # Previously suppressed for person content — but AI_Child is action AND has frozen sat.
        # Only suppress if it's a known legitimate case (indoor selfie with sat_std 3-8).
        hints.append(
            f"⚠ FROZEN LIGHTING (sat_std={sat_std:.2f}). "
            "Color saturation is unnaturally constant across all frames — real footage "
            "always has variation from motion, lighting shifts, and camera response. "
            "→ If confirmed: score lighting_coherence 7-9 and color_naturalism 7-9."
        )

    if avg_saturation is not None and avg_saturation > 130:
        hints.append(
            f"⚠ HYPERREAL SATURATION (sat_mean={avg_saturation:.0f}, normal real video: 50-110). "
            "Colors are significantly oversaturated beyond any real camera. "
            "Look for candy-colored skin tones, unnatural greens, electric blues. "
            "→ If confirmed: score color_naturalism 8-10."
        )

    if bg_drift is not None and bg_drift < 3.0:
        hints.append(
            f"⚠ FROZEN BACKGROUND (bg_drift={bg_drift:.2f}). "
            "Background corners are nearly static — look for painted/rendered background. "
            "→ If confirmed: score background_realism 7-9."
        )

    if flicker_std is not None and flicker_std > 4.0:
        n_cuts_val = ctx.get("n_scene_cuts", 0)
        if n_cuts_val >= 3 or flicker_std > 8.0:
            # High flicker + multiple cuts = likely stitched AI compilation
            hints.append(
                f"⚠ TEMPORAL INSTABILITY (flicker_std={flicker_std:.2f}, cuts={n_cuts_val}). "
                "This video may be multiple AI-generated clips stitched together. "
                "Look for: subject/background inconsistencies between segments, "
                "subtle lighting color shifts at cuts, animal/person rendered "
                "slightly differently in each clip, environment resets between segments. "
                "Also check within each segment for AI texture shimmer/flicker. "
                "→ Score temporal_stability 7-9 if confirmed."
            )
        else:
            hints.append(
                f"⚠ FRAME FLICKER (flicker_std={flicker_std:.2f}). "
                "Compare frames for subtle texture or geometry changes between frames. "
                "→ If confirmed: score temporal_stability 7-9."
            )

    if quad_cov is not None and quad_cov < 0.40:
        hints.append(
            f"⚠ UNIFORM RENDER FOCUS (quad_cov={quad_cov:.3f}). "
            "All frame quadrants are identically sharp — real cameras have DOF variation. "
            "→ If confirmed: score background_realism 7-9."
        )

    if motion_sync is not None and motion_sync < 0.09 and not is_person:
        hints.append(
            f"⚠ LOCKSTEP MOTION (sync={motion_sync:.3f}). "
            "Left/right halves move identically — AI crowd signature. "
            "→ If confirmed: score crowd_behavior 7-9."
        )

    if flow_entropy is not None and flow_entropy < 1.5 and is_action:
        hints.append(
            f"⚠ UNIFORM CROWD MOTION (entropy={flow_entropy:.3f}). "
            "All motion vectors same direction — real action is chaotic. "
            "→ If confirmed: score crowd_behavior 7-9."
        )

    skin_ratio = ctx.get("skin_ratio", 0)
    if is_person or (skin_ratio is not None and skin_ratio > 0.10):
        hints.append(
            "✓ PERSON VISIBLE: Inspect skin_texture, hair_detail, eye_quality carefully. "
            "Real skin has pores, redness variation, fine lines. "
            "AI skin is porcelain-smooth and uniformly colored. "
            "Score 0-3 if genuinely real; score 7-9 if unnaturally perfect."
        )

    # ── AI Compilation hint ──────────────────────────────────
    n_cuts = ctx.get("n_scene_cuts", 0)
    is_comp = ctx.get("is_compilation", False)
    if is_comp and n_cuts >= 5:
        avg_clip_dur = ctx.get("avg_saturation", 0)  # use video_duration / n_cuts
        hints.append(
            (
                f"COMPILATION DETECTED ({n_cuts} scene cuts). "
                "This video is multiple short AI-generated clips stitched together. "
                "Look for: inconsistent lighting between cuts, subject appears "
                "slightly different in each clip (re-rendered), background changes "
                "subtly at cuts despite same apparent location, behavior resets "
                "unnaturally between clips. "
                "Score temporal_stability 8-10. Evaluate background_realism and "
                "physics_violations across clips, not just within one."
            )
        )


    # ── Viral public destruction / social-event hint ────────
    # Signal composite for short vertical social reels: these may look like
    # real phone footage in still frames, but the sequence often reveals AI.
    _portrait_evt = ctx.get("portrait", False)
    _bg_evt = ctx.get("bg_drift", 0) or 0
    _period_evt = ctx.get("motion_period", ctx.get("period", 0)) or 0
    _edge_evt = ctx.get("edge_cov", ctx.get("edge_cov_var", 0)) or 0
    _tcv_evt = ctx.get("tcv", 0) or 0
    _omni_evt = ctx.get("omni_flow_entropy", ctx.get("omni_ent", 0)) or 0
    _ifdv_evt = ctx.get("ifdv", 1.0) or 1.0
    _motion_evt = ctx.get("motion", 0) or 0
    _public_event_signature = (
        content_type in ("action", "cinematic") and
        _portrait_evt and
        _motion_evt >= 18 and
        _bg_evt >= 30 and
        _period_evt >= 0.60 and
        _edge_evt >= 0.50 and
        _tcv_evt >= 250 and
        (_omni_evt >= 3.35 or _ifdv_evt <= 0.12)
    )
    if _public_event_signature:
        hints.append(
            "🚨 VIRAL PUBLIC-EVENT / DESTRUCTION REEL SIGNATURE DETECTED:\n"
            "The signal detector found a short vertical action/event pattern that "
            "often appears in AI-generated social reels: high background drift, "
            "strong periodic/generated motion, coherent edge coverage, elevated "
            "temporal variance, and AI-like motion/detail variation. Do NOT judge "
            "this clip only from one realistic still frame.\n\n"
            "CHECK THE FULL EVENT SEQUENCE:\n"
            "  • Does the destruction/collapse/damage progress with real force transfer?\n"
            "  • Do pieces/debris scatter, deform, and settle naturally?\n"
            "  • Do people react with realistic startle delay, urgency, eye-lines, "
            "and body language? Or do they seem staged/too calm/too synchronized?\n"
            "  • Do shadows, object edges, clothing, faces, hands, and background "
            "geometry remain stable from frame to frame?\n"
            "  • Is the camera perfectly framed to capture a complete viral story "
            "from setup to incident to reaction?\n\n"
            "If the incident is dramatic but the physics, crowd behavior, or damage "
            "progression is not clearly realistic, score motion_physics, "
            "temporal_stability, physics_violations, behavioral_plausibility, and "
            "scene_staging high (7-10). Use generator_guess='Unknown-AI' rather "
            "than 'Real' for visually plausible but suspicious public-event reels."
        )


    # ── Animal / Wildlife / Pet content hint ────────────────
    # AI-generated animal videos are extremely common on TikTok/social media.
    # Generators like Sora, Kling, and Hailuo produce convincing but detectable
    # animal renders. Key tells are different from human deepfakes.
    avg_noise = ctx.get("avg_noise", 999)
    is_low_noise = avg_noise is not None and avg_noise < 300
    # VERIFYD_GPT_REAL_SOCIAL_VISION_GUARD_V1
    # Low human-skin coverage is not evidence that a scene contains wildlife.
    # Require affirmative upstream animal semantics before adding the specialist
    # wildlife rubric. Generic road, vehicle, machinery, landscape, fire and storm
    # footage must remain under the ordinary action/cinematic rubric.
    _animal_context_text = " ".join(str(ctx.get(k, "")) for k in (
        "detected_objects", "object_labels", "semantic_labels", "content_labels",
        "scene_description", "caption", "subject_type",
    )).lower()
    _animal_terms = (
        "animal", "wildlife", "pet", "dog", "cat", "horse", "bull", "ram",
        "goat", "deer", "elk", "moose", "bear", "bird", "snake", "creature",
    )
    _animal_affirmatively_detected = bool(
        ctx.get("animal_detected")
        or ctx.get("wildlife_detected")
        or str(content_type).lower() in ("animal", "wildlife", "pet")
        or any(term in _animal_context_text for term in _animal_terms)
    )
    if (_animal_affirmatively_detected and content_type in
            ("cinematic", "action", "animal", "wildlife", "pet") and
            not is_person and skin_ratio < 0.15):
        hints.append(
            "🚨 WILDLIFE/NATURE SCENE — TREAT AS AI UNTIL PROVEN REAL:\n"
            "AI-generated wildlife videos are among the most viral fake content on "
            "TikTok in 2025-2026. Kling, Hailuo, Sora, and Veo produce photorealistic "
            "animal videos that fool most viewers. Your BASE ASSUMPTION should be AI "
            "— real wildlife videos filmed this cleanly are extremely rare.\n\n"
            "CRITICAL CHECKS FOR THIS VIDEO:\n"
            "  🦶 MOVEMENT BIOMECHANICS: Does the animal move with correct anatomy? "
            "Real large animals (moose, deer, elk, bear) have specific gait patterns — "
            "diagonal leg pairs move together, body bobs with each stride, hooves "
            "strike ground with visible impact. AI generators frequently get leg "
            "sequencing wrong, create floating legs, or produce unnaturally smooth "
            "gliding motion with no physical weight.\n"
            "  ❄️ SURFACE INTERACTION: If snow, mud, or grass is present — do the "
            "animal's feet sink, create tracks, or displace material? AI animals "
            "almost always float slightly above surfaces with zero physical trace.\n"
            "  💨 BREATH/VAPOR: In cold environments, real animals produce visible "
            "breath vapor on exhale. AI renders consistently miss this or render "
            "it incorrectly (wrong timing, wrong position relative to nostrils).\n"
            "  🌲 BACKGROUND QUALITY: Real wildlife footage looks like it was filmed "
            "— compression, handheld shake, imperfect focus. AI wildlife has "
            "cinematic-quality backgrounds that look rendered: too-perfect bokeh, "
            "repeating vegetation, unnaturally even lighting across the scene.\n"
            "  👁️ EYE AND FUR DETAIL: Zoom into the animal's eyes and fur. "
            "AI eyes are too perfect — symmetrical catchlights, no moisture or "
            "irregularity. AI fur has identical strand rendering without the natural "
            "clumping, matting, and directional variation of real animal coats.\n"
            "  📐 PROPORTIONS ACROSS FRAMES: Do the animal's proportions stay "
            "consistent? AI generators sometimes drift — legs lengthen slightly, "
            "body shape shifts between frames. Check antlers, ears, and limbs.\n\n"
            "SCORING: If the video looks 'cinematic' or 'too perfect' for wildlife: "
            "THAT IS AN AI SIGNAL. Score physics_violations 7-9, "
            "background_realism 7-9, motion_physics 7-9. "
            "Aim for ai_probability 70-90 unless you see clear real-camera artifacts "
            "(compression noise, shaky camera, imperfect focus on subject).\n\n"
            "⛔ SCORING BLOCK — DO NOT score any dimension 0-2 (real) unless you can "
            "state a SPECIFIC visual observation as evidence. Examples of valid evidence:\n"
            "  motion_physics=2: 'hooves visibly compress into mud on each stride'\n"
            "  background_realism=2: 'visible camera shake and imperfect focus on subject'\n"
            "  temporal_stability=2: 'fur texture consistent with real compression grain'\n"
            "'Looks natural' or 'appears real' is NOT evidence — score 5 not 2.\n"
            "Compression noise from VP9/H264 re-encoding is NOT real camera grain — "
            "do not treat it as evidence of authentic footage."
        )

    # ── Exotic bird / large animal portrait hint ────────────
    # Shoebill, cassowary, hornbill, pelican, secretary bird videos
    # filmed in close-up portrait style with a human nearby are
    # extremely common AI content. The portrait=True flag combined
    # with cinematic/action content type and moderate skin_ratio
    # (the human in frame) is the telltale pattern.
    _portrait_flag = ctx.get("portrait", False)
    _is_exotic_bird_pattern = (
        content_type in ("cinematic", "action") and
        _portrait_flag and
        skin_ratio is not None and 0.08 < skin_ratio < 0.30
    )
    if _is_exotic_bird_pattern:
        hints.append(
            "🚨 EXOTIC BIRD / LARGE ANIMAL PORTRAIT — EXTREMELY HIGH AI PROBABILITY:\n"
            "Videos showing large exotic birds (shoebill, cassowary, hornbill, pelican, "
            "secretary bird, condor) or large animals filmed in close-up portrait style "
            "with a human nearby are among the most viral AI-generated content in 2026. "
            "Kling and Sora produce these convincingly. Your DEFAULT assumption is AI.\n\n"
            "THIS VIDEO MATCHES THE PATTERN: cinematic/action content + portrait framing "
            "+ moderate skin ratio (human visible in frame with animal).\n\n"
            "CRITICAL — DO NOT score 0-2 (real) on ANY dimension without SPECIFIC evidence:\n"
            "  ❌ INVALID: 'the bird looks natural' → score 5 (uncertain), not 2\n"
            "  ❌ INVALID: 'motion appears realistic' → score 5 (uncertain), not 2\n"
            "  ❌ INVALID: 'lighting seems consistent' → score 5 (uncertain), not 2\n"
            "  ✓ VALID for score 2: 'beak has visible keratin texture variation and "
            "asymmetric edge wear consistent with real bone/keratin'\n"
            "  ✓ VALID for score 2: 'feathers show individual barb separation and "
            "directional clumping from air movement, not uniform rendering'\n"
            "  ✓ VALID for score 2: 'visible handheld camera shake with natural "
            "focus breathing on the bird'\n\n"
            "SPECIFIC CHECKS FOR BIRD CONTENT:\n"
            "  👁️ EYES: Real bird eyes have visible scleral rings, iris texture, "
            "natural moisture highlights, and asymmetric catchlights. AI bird eyes "
            "are perfectly round, symmetrically lit, and glassy.\n"
            "  🪶 FEATHERS: Real feathers have micro-barb detail, dirt/wear at "
            "tips, and shift direction with movement. AI feathers are uniformly "
            "rendered with identical texture across the entire surface.\n"
            "  🦵 FEET/LEGS: Real bird feet grip surfaces, show tendon movement "
            "under skin, and leave physical impressions. AI bird feet often float "
            "slightly or have unnaturally smooth skin.\n"
            "  🎬 CAMERA BEHAVIOR: Real wildlife footage has imperfect focus, "
            "natural exposure adjustment as the bird moves, and micro-shake. "
            "AI content has cinematic-quality stable framing — too perfect.\n\n"
            "→ If you cannot cite SPECIFIC feather/eye/foot evidence for a real score: "
            "score motion_physics 7, background_realism 7, temporal_stability 7, "
            "and aim for ai_probability 65-85."
        )

    # ── High-skin-ratio creature / AI animal render hint ───
    # When the signal detector sees very high skin-range color ratio (>0.50) combined
    # with a strong motion period, this is likely an AI-generated animal/creature video.
    # Bunny, dog, cat, fox fur all trigger HSV skin detection at 0.50-0.70.
    # These are among the most common AI video types on TikTok (Kling, Hailuo, Sora).
    period_val = ctx.get("motion_period", ctx.get("period", 0))
    if skin_ratio is not None and skin_ratio > 0.50 and period_val > 0.70:
        hints.append(
            "🚨 HIGH PROBABILITY AI CREATURE/ANIMAL VIDEO "
            "(warm-color-ratio={:.2f}, motion_loop={:.3f}):\n"
            "The signal detector found very high warm-tone color coverage typical of animal fur "
            "(bunny, dog, cat, fox) combined with a strong animation loop signature. "
            "This combination is a strong indicator of AI-generated animal content "
            "from Kling, Hailuo, or Sora.\n"
            "  CRITICAL CHECKS:\n"
            "  FUR QUALITY: Zoom into the fur texture. AI fur looks perfectly rendered — "
            "every strand identical, no matting, no directional clumping from motion. "
            "Real fur has irregular texture, compression artifacts, and shifts direction "
            "naturally with movement.\n"
            "  LOOPING MOTION: AI animal videos often have subtle looping animation — "
            "the creature repeats the same motion cycle. Watch for: identical head tilt "
            "sequence, same ear flick repeating, body sway that loops. "
            "Real animals have natural variation.\n"
            "  EYE REALISM: AI animal eyes are often glassy, too symmetrical, or have "
            "unnaturally perfect catchlights. Real animal eyes have moisture, iris "
            "variation, and asymmetry.\n"
            "  BACKGROUND RENDER: AI backgrounds behind animals are often too smooth — "
            "painted-looking bokeh, repetitive foliage patterns, or unnaturally uniform "
            "depth separation.\n"
            "  ENVIRONMENT CONTACT: Does the animal touch/disturb the environment "
            "naturally? AI animals often float slightly above surfaces or leave no "
            "physical trace.\n"
            "  BODY PROPORTIONS: AI generators often slightly distort limb ratios — "
            "legs too long, ears too large, or facial features that shift between frames.\n"
            "→ Score fur as skin_texture, motion loop as temporal_stability, "
            "background as background_realism. Be AGGRESSIVE — these videos are "
            "almost always AI.\n"
            "→ If you see ANY of the above: score ai_probability 75-95."
            .format(skin_ratio, period_val)
        )

    # ── YouTube source — MANDATORY scoring rules ────────────
    # YouTube is a primary distribution platform for AI-generated video.
    # YouTube's H264 re-encoding pipeline creates compression noise that mimics
    # real camera grain — this noise is NOT evidence of a real camera.
    # When source is YouTube, the noise signal is unreliable.
    # ── Astronomical / space footage hint ──────────────────
    # Space footage breaks all terrestrial signal assumptions:
    # black space = perfect RGB lock, stable spacecraft = no flicker,
    # iPhone NR = no grain, bright planet vs black = high saturation.
    _avg_sat_val = ctx.get("avg_saturation", 0) or 0
    _avg_noise_val2 = ctx.get("avg_noise", 999) or 999
    _motion_val2 = ctx.get("motion", 99) or 99
    _is_astronomical = (
        content_type in ("static", "cinematic") and
        _avg_noise_val2 < 200 and
        _motion_val2 < 3 and
        (_avg_sat_val > 120 or _avg_sat_val < 20)
    )
    if _is_astronomical:
        hints.append(
            "POSSIBLE SPACE / ASTRONOMICAL FOOTAGE:\n"
            "Low noise + minimal motion + extreme saturation is consistent with\n"
            "real space footage from a smartphone aboard a spacecraft.\n"
            "Space footage breaks normal AI detection rules:\n"
            "  Black space = near-identical RGB channels (looks like AI render)\n"
            "  Stable spacecraft = unnaturally smooth (looks like AI)\n"
            "  iPhone noise reduction = no grain (looks like AI)\n"
            "  Bright planet vs black space = high saturation (looks like AI)\n"
            "If you see: star field, Moon surface, Earth from orbit, spacecraft\n"
            "hardware, or any planetary body against black space:\n"
            "  -> Score ALL dimensions 1-2 (real). This is real camera footage.\n"
            "  -> Do NOT penalize smooth motion, dark frames, or high contrast."
        )

    # ── Security camera incident hint ──────────────────────
    # Fake security cam overlays are commonly added to AI videos.
    # When flicker_std < 1.0 AND chan_corr > 0.90 on selfie/cinematic content,
    # this combination is suspicious — real security cams have more variation.
    _flicker_val = ctx.get("flicker_std", 99) or 99
    _chan_val = ctx.get("chan_corr", 0) or 0
    _is_security_cam_suspect = (
        content_type in ("cinematic", "static") and
        _flicker_val < 1.0 and _chan_val > 0.90
    )
    if _is_security_cam_suspect:
        hints.append(
            "⚠ POSSIBLE FAKE SECURITY CAMERA OVERLAY:\n"
            "Very stable footage (low flicker) combined with high RGB channel "
            "lock is suspicious for security cam content. Real security cameras "
            "have more variation. Fake security cam overlays are commonly added "
            "to AI videos to fake authenticity.\n"
            "CHECK:\n"
            "  • Does the timestamp/overlay look authentic or slightly off?\n"
            "  • Is the content TOO dramatic for a real security cam catch?\n"
            "  • Is the incident perfectly framed for the camera angle?\n"
            "→ If security cam + staged incident: score scene_staging 8-9."
        )

    _is_youtube = "youtube" in str(ctx.get("source", "")).lower()
    if _is_youtube:
        hints.append(
            "🚨 YOUTUBE SOURCE — MANDATORY SCORING RULES:\n"
            "YouTube's H264 compression creates noise that mimics real camera grain.\n"
            "High noise in this video does NOT confirm it is real camera footage.\n\n"
            "MANDATORY RULE — Score 2 (real) ONLY if you can state a SPECIFIC real-camera\n"
            "observation for that dimension. Examples of valid evidence for score 2:\n"
            "  • background_realism=2: 'I can see dirt, debris, natural shadows, real bokeh'\n"
            "  • lighting_coherence=2: 'Shadows follow one consistent light source direction'\n"
            "  • color_naturalism=2: 'Colors are slightly muted with natural noise variation'\n"
            "  • motion_physics=2: 'Subject decelerates with real inertia, hair lags body'\n\n"
            "If you CANNOT state specific real-camera evidence: score 5 (uncertain).\n"
            "'Looks fine' or 'appears real' is NOT evidence — score 5 not 2.\n"
            "'Cannot confirm either way' = score 5 not 2.\n\n"
            "For this YouTube video specifically:\n"
            "  → background_realism: Does the background have natural depth, real shadows,\n"
            "    environmental debris? Or does it look rendered/stock? Score 5 if unsure.\n"
            "  → lighting_coherence: Can you trace ONE consistent real light source across\n"
            "    all frames? Or is lighting suspiciously even/perfect? Score 5 if unsure.\n"
            "  → color_naturalism: Are colors slightly muted with noise variation like a real\n"
            "    camera? Or oversaturated/flat? Score 5 if unsure.\n"
            "  → temporal_stability: Do ANY fine details (texture, edges, background elements)\n"
            "    shift between frames in ways a real camera would not produce? Score 7-9 if yes."
        )

    # ── Sports / outdoor real-camera hint ──────────────────
    # Real sports/action phone videos have characteristics that look like AI signals
    # but are actually camera physics: telephoto blur (ball vs crowd), limited color
    # palette (grass + dirt + sky), and motion blur artifacts.
    # Help GPT understand when these are real physics, not AI renders.
    # NOTE: This hint is suppressed for YouTube sources since YouTube compression
    # noise is not real camera PRNU — the noise guard does not apply.
    avg_noise_val = ctx.get("avg_noise", 0)
    if content_type in ("action", "cinematic") and avg_noise_val > 400 and not _is_youtube:
        hints.append(
            "📷 REAL CAMERA INDICATORS DETECTED (noise={:.0f}): "
            "High sensor noise confirms real camera capture. "
            "In sports/outdoor video this means:\n"
            "  • Telephoto blur (ball/subject vs blurred crowd) is natural DOF, not AI render\n"
            "  • Limited color palette (grass/dirt/sky) is the real scene, not AI curation\n"
            "  • Motion blur on fast objects (balls, birds) is real shutter physics\n"
            "  • Compression artifacts from social media re-encoding are normal\n"
            "→ Only flag background_realism or color_naturalism as AI if you see "
            "RENDERED/PAINTED qualities, not just blur or palette limitation.\n"
            "⚠ IMPORTANT: Real camera noise does NOT override impossible physics. "
            "Even genuine camera footage can be AI-generated. You MUST still check:\n"
            "  • STRUCTURAL CASCADE: Did an entire row of store shelves collapse "
            "simultaneously from one event? Real shelves are INDEPENDENT — "
            "one falling does not topple all others. Score physics_violations 9-10.\n"
            "  • BYSTANDER REACTIONS: Did anyone in the background continue "
            "normally despite a loud nearby crash? Score crowd_behavior 8.\n"
            "  • INJURY RESPONSE: Did an injured person lie completely still "
            "after major impact (ragdoll)? Score behavioral_plausibility 8-10.\n"
            "  • REACTION TIMING: Did a child react with zero delay, no freeze "
            "phase? Score behavioral_plausibility 8-10."
            .format(avg_noise_val)
        )

    # ── Audio mismatch hint ─────────────────────────────────
    audio_has_signal = ctx.get("audio_has_signal", False)
    audio_dur_mismatch = ctx.get("audio_dur_mismatch", 0)
    audio_stereo_corr = ctx.get("audio_stereo_corr", 0)
    audio_reason = ctx.get("audio_reason", "")

    if audio_has_signal:
        hint_parts = []
        if audio_dur_mismatch > 0.07:
            hint_parts.append(
                f"audio track is {audio_dur_mismatch:.3f}s longer than video "
                f"(typical of stock audio added after generation)"
            )
        if audio_stereo_corr > 0.87:
            hint_parts.append(
                f"stereo L/R channels are nearly identical (corr={audio_stereo_corr:.3f}) "
                f"— stock music panned to stereo, not real ambient sound"
            )
        if hint_parts:
            hints.append(
                "🎵 AI AUDIO SIGNATURES DETECTED: " + "; ".join(hint_parts) + ".\n"
                "  This strongly suggests the audio was added after video generation, "
                "not recorded with the scene.\n"
                "  → Check: does the audio match the environment? "
                "Is there natural ambient sound (wind, crowd noise, room tone)? "
                "Does the audio feel 'placed on top' rather than captured with the video?\n"
                "  → If audio feels artificial or mismatched: "
                "score temporal_stability 7-9 and color_naturalism 7-8."
            )



    # VERIFYD_VIRAL_AI_REEL_PATCH_V1 — GPT context for mobile-renamed AI reels
    try:
        if ctx.get("viral_ai_reel_candidate") or ctx.get("generic_mobile_filename"):
            hints.append(
                "🎬 VIRAL AI REEL / STAGED SOCIAL CLIP CONTEXT: "
                f"generic_mobile_filename={ctx.get('generic_mobile_filename')}, "
                f"short_vertical_social_video={ctx.get('short_vertical_social_video')}, "
                f"no_real_device_metadata={ctx.get('no_real_device_metadata')}, "
                f"deepfake_score={ctx.get('deepfake_score', 0)}, "
                f"motion_period={ctx.get('max_motion_period', 0)}, "
                f"omni_flow_entropy={ctx.get('max_omni_flow_entropy', 0)}.\n"
                "  Look for a complete setup→action→punchline/reaction arc, perfect camera placement, "
                "scripted adult/bystander reaction timing, and a viral social-media skit pattern.\n"
                "  If present, score scene_staging 8-10, behavioral_plausibility 7-10, "
                "generator_artifacts 6-8, and add top_flags=['viral_ai_reel_pattern']."
            )
    except Exception:
        pass

    # VERIFYD_GPT_REAL_SOCIAL_VISION_GUARD_V1
    _social_source_text = " ".join(str(ctx.get(k, "")) for k in (
        "source", "social_reencode_source", "source_url", "video_source",
    )).lower()
    _known_social_reencode = bool(
        ctx.get("social_reencode_guard")
        or any(token in _social_source_text for token in (
            "twitter", "x.com", "tiktok", "instagram", "facebook", "fb.watch",
            "youtube", "youtu.be", "smvd",
        ))
    )
    if _known_social_reencode:
        lines.append("SOCIAL RE-ENCODE REAL-VIDEO REVIEW:")
        lines.append(
            "This input came from a social-platform link/re-encode with no platform AIGC label. "
            "Do not treat Twitter/X, TikTok, Instagram, Facebook, or YouTube compression as AI evidence. "
            "Blockiness, DCT grids, edge crawl, low flat-region noise, shadow drift, missing device metadata, "
            "and social-media transcode artifacts can occur in real phone videos."
        )
        lines.append(
            "Only raise AI probability when you can visually confirm explicit AI evidence: impossible physics, "
            "morphing face/hands/text, unstable anatomy, garbled/morphing text, AI watermark/source label, "
            "or a genuinely staged complete viral AI event pattern. For ordinary selfie/person/kitchen/social footage, "
            "score conservatively toward Real or Undetermined."
        )
        lines.append(
            "For ordinary road, traffic, pedestrian, machinery, and vehicle footage, unusual vehicle geometry, "
            "an uncommon event, handheld panning, suspension movement, hills, reflections, or dramatic framing "
            "are not AI evidence. Do not choose Unknown-AI merely because the event looks surprising. A "
            "physics_violations score above 7 requires a specific visible impossible interaction or trajectory "
            "that can be named and located across the supplied frames."
        )
        lines.append("")

    # VERIFYD_SURREAL_ANIMAL_OBJECT_PROMPT_V2
    try:
        hints.append(
            "SURREAL ANIMAL / OBJECT INSERTION CHECK: Inspect for AI-edited phone-style scenes where the people/background look real "
            "but an animal, snake, food item, prop, costume, sign, or object is inserted with impossible contact, scale, grip, shadow, pressure, or deformation. "
            "Examples include a large snake wrapped around a person without realistic weight/contact behavior, floating food, floating objects, oversized props, "
            "or novelty objects placed on people without believable shadows or physical interaction. Do not score as Real solely because skin, hair, background, "
            "camera noise, or JPEG grain look photographic. If the inserted animal/object is physically implausible, raise physics_violations, scene_staging, "
            "lighting_coherence, and generator_artifacts."
        )
    except Exception:
        pass
    if hints:
        lines.append("VISUAL INSPECTION PRIORITIES:")
        for h in hints:
            lines.append(f"  {h}")

    lines.append("\n═══════════════════════════════════════")
    lines.append("Now score all 14 dimensions based on what you observe in the frames.")
    lines.append("")

    return "\n".join(lines)



# VERIFYD_GPT_MINI_EASY_CASE_ROUTER_V1
def _vfyd_mini_easy_case(physics_context: dict) -> tuple[bool, str]:
    """Return True only for ordinary, non-conflicting footage safe for mini triage."""
    ctx = physics_context or {}
    content_type = str(ctx.get("content_type", "") or "").strip().lower()

    if not GPT_MINI_ENABLED:
        return False, "disabled"

    hard_flags = (
        "ai_source_detected",
        "ai_source_generator",
        "viral_ai_reel_candidate",
        "generic_mobile_filename",
        "short_vertical_social_video",
        "social_reencode_guard",
        "youtube_signal_unreliable",
        "surreal_animal_object_candidate",
        "animal_object_candidate",
        "possible_composite",
    )
    if any(bool(ctx.get(name)) for name in hard_flags):
        return False, "risk_flag"

    # Event, action, cinematic, crowd, animal and unknown footage stays on full GPT.
    hard_content = {
        "action", "animal", "cinematic", "crowd", "event", "sports",
        "wildlife", "unknown", "",
    }
    if content_type in hard_content:
        return False, f"content:{content_type or 'unknown'}"

    try:
        if float(ctx.get("deepfake_score", 0) or 0) >= 40:
            return False, "deepfake_signal"
    except Exception:
        return False, "invalid_deepfake_signal"

    # Only routine, visually simple categories enter the inexpensive first pass.
    easy_content = {
        "portrait", "selfie", "single_subject", "talking_head", "static",
        "document", "screen", "landscape", "product",
    }
    if content_type not in easy_content:
        return False, f"content:{content_type}"

    return True, f"easy:{content_type}"


def _vfyd_mini_requires_full_gpt(result: dict) -> tuple[bool, str]:
    """Escalate ambiguous or suspicious mini results; mini never decides hard cases."""
    if not result or not result.get("available", False):
        return True, "mini_unavailable"
    if result.get("gpt_refused"):
        return True, "mini_refused"

    try:
        score_value = result.get("ai_probability", 50)
        score = int(50 if score_value is None else score_value)
    except Exception:
        return True, "invalid_score"

    # The middle band is uncertain. Full GPT reviews it.
    if 25 <= score <= 75:
        return True, f"ambiguous:{score}"

    generator = str(result.get("generator_guess", "") or "").strip().lower()
    if generator in {"unknown-ai", "manipulated"}:
        return True, f"generator:{generator}"

    flags = result.get("flags", []) or result.get("top_flags", []) or []
    flag_text = " ".join(str(item).lower() for item in flags)
    suspicious = ("impossible", "morph", "artifact", "staged", "deepfake", "composite")
    if any(term in flag_text for term in suspicious):
        return True, "suspicious_flag"

    return False, f"confident:{score}"


# ─────────────────────────────────────────────────────────────
#  Public interface
# ─────────────────────────────────────────────────────────────
def gpt_vision_score(video_path: str) -> dict:
    """
    Main entry point — no signal context.
    Extract frames and run GPT-4o rubric analysis.
    Returns dict: ai_probability, scores, reasoning, flags, generator_guess.
    """
    if not OPENAI_API_KEY:
        log.warning("gpt_vision: OPENAI_API_KEY not configured")
        return _unavailable_result("GPT vision not configured")

    frames = extract_key_frames(video_path)
    if not frames:
        return _unavailable_result("Could not extract frames")

    result = analyze_frames_with_gpt(frames)
    # A failed request must remain unavailable. Source evidence above may
    # independently establish AI, but cannot establish visual completeness.
    return result


def gpt_vision_score_with_context(frames_b64: list, physics_context: dict, *, review=None) -> dict:
    """
    Primary entry point — with signal detector context.
    physics_context dict contains measured signals from detector.py.
    Returns dict: ai_probability, scores, reasoning, flags, generator_guess.
    """
    if not OPENAI_API_KEY:
        return _unavailable_result("GPT vision not configured")

    if not frames_b64:
        return _unavailable_result("Could not extract frames")

    content_type    = physics_context.get("content_type", "cinematic")
    physics_summary = _build_physics_summary(physics_context)

    review_options = {"review": review} if review is not None else {}
    _use_mini, _route_reason = _vfyd_mini_easy_case(physics_context)
    if _use_mini:
        log.info("GPT_MODEL_ROUTE: model=%s reason=%s", GPT_MINI_MODEL, _route_reason)
        result = analyze_frames_with_gpt(
            frames_b64, physics_summary, content_type, model=GPT_MINI_MODEL, **review_options
        )
        _escalate, _escalate_reason = _vfyd_mini_requires_full_gpt(result)
        if _escalate:
            log.info(
                "GPT_MODEL_ROUTE: escalating %s -> %s reason=%s",
                GPT_MINI_MODEL, GPT_MODEL, _escalate_reason,
            )
            result = analyze_frames_with_gpt(
                frames_b64, physics_summary, content_type, model=GPT_MODEL, **review_options
            )
            result["model_route"] = f"mini_escalated:{_escalate_reason}"
        else:
            result["model_route"] = f"mini_easy:{_route_reason}"
    else:
        log.info("GPT_MODEL_ROUTE: model=%s reason=%s", GPT_MODEL, _route_reason)
        result = analyze_frames_with_gpt(
            frames_b64, physics_summary, content_type, model=GPT_MODEL, **review_options
        )
        result["model_route"] = f"full:{_route_reason}"
    # Decide only after the existing Mini routing has finished. A malformed
    # final review must not supply a vote in either direction or cause a retry.
    if result.get("visual_review_complete") is False:
        result = {**_unavailable_result("Incomplete visual review."),
                  "model_route": result["model_route"], "visual_review_complete": False}
    # VERIFYD_SURREAL_ANIMAL_OBJECT_GPT_GUARD_V2
    # Gemini/AI edits can preserve realistic people/backgrounds while inserting an impossible animal/object.
    # Lift GPT out of REAL/low-undetermined when visual staging plus forensic signals indicate AI-composite risk.
    try:
        _scores_v2 = result.get("scores", {}) or {}
        _flags_v2 = result.get("flags", []) or result.get("top_flags", []) or []
        if not isinstance(_flags_v2, list):
            _flags_v2 = [str(_flags_v2)]

        _ai_v2 = int(result.get("ai_probability", 50) or 50)
        _gen_v2 = str(result.get("generator_guess", "") or "").lower()
        _ct_v2 = str(physics_context.get("content_type", content_type) or "").lower()

        def _vfyd_float_v2(*names, default=None):
            for name in names:
                if name in physics_context and physics_context.get(name) is not None:
                    try:
                        return float(physics_context.get(name))
                    except Exception:
                        pass
            return default

        _flat_v2 = _vfyd_float_v2("flat_noise", "flat_region_noise", default=None)
        _corr_v2 = _vfyd_float_v2("chan_corr", "channel_correlation", default=None)
        _shadow_v2 = _vfyd_float_v2("shadow_drift", default=0.0)
        _omni_v2 = _vfyd_float_v2("omni_flow_entropy", "omni_ent", default=0.0)
        _nfloor_v2 = _vfyd_float_v2("noise_floor", default=None)

        _scene_v2 = int(_scores_v2.get("scene_staging", 0) or 0)
        _phys_v2 = int(_scores_v2.get("physics_violations", 0) or 0)
        _light_v2 = int(_scores_v2.get("lighting_coherence", 0) or 0)
        _color_v2 = int(_scores_v2.get("color_naturalism", 0) or 0)
        _genart_v2 = int(_scores_v2.get("generator_artifacts", 0) or 0)

        _forensic_photo_v2 = (
            _flat_v2 is not None and _flat_v2 <= 0.55 and
            _corr_v2 is not None and _corr_v2 >= 0.94
        )
        _forensic_video_v2 = (
            _corr_v2 is not None and _corr_v2 >= 0.94 and
            (
                (_shadow_v2 is not None and _shadow_v2 >= 0.80) or
                (_omni_v2 is not None and _omni_v2 >= 3.60) or
                (_nfloor_v2 is not None and _nfloor_v2 <= 0.70)
            )
        )

        _semantic_v2 = (
            "unknown-ai" in _gen_v2 or
            _scene_v2 >= 7 or
            _phys_v2 >= 7 or
            _genart_v2 >= 7 or
            (_light_v2 >= 8 and _color_v2 >= 8)
        )

        if (_forensic_photo_v2 or _forensic_video_v2) and _semantic_v2:
            _old_v2 = _ai_v2
            _target_v2 = 72 if (_scene_v2 >= 7 or _phys_v2 >= 7 or _genart_v2 >= 7) else 68
            result["ai_probability"] = max(_ai_v2, _target_v2)
            result["generator_guess"] = "Unknown-AI"
            if "surreal_animal_object_composite_guard" not in _flags_v2:
                _flags_v2.insert(0, "surreal_animal_object_composite_guard")
            result["flags"] = _flags_v2[:8]
            result["reasoning"] = (
                "The scene contains forensic and/or visual indicators of an AI-generated or AI-edited animal/object composite. "
                "Realistic camera grain or lifelike people/backgrounds should not override impossible animal/object contact, scale, grip, shadow, or staging. "
                + str(result.get("reasoning", ""))
            )[:700]
            log.info(
                "VERIFYD_SURREAL_ANIMAL_OBJECT_GPT_GUARD_V2: ai_prob %d->%d ct=%s flat=%s corr=%s shadow=%s omni=%s scene=%s phys=%s gen=%s",
                _old_v2, result["ai_probability"], _ct_v2, _flat_v2, _corr_v2, _shadow_v2, _omni_v2, _scene_v2, _phys_v2, _gen_v2
            )
    except Exception as _e:
        log.warning("VERIFYD_SURREAL_ANIMAL_OBJECT_GPT_GUARD_V2 skipped: %s", _e)

    # AI_SOURCE_PROVENANCE_PATCH: enforce direct source/caption/filename evidence after GPT.
    # This protects against photorealistic AI frames being visually scored as real.
    if physics_context.get("ai_source_detected") or physics_context.get("ai_source_generator"):
        generator = physics_context.get("ai_source_generator") or physics_context.get("ai_source") or "AI generator"
        reason = physics_context.get("ai_source_reason") or "Source text explicitly identifies an AI generator/platform."
        scores = dict(result.get("scores") or {})
        scores["generator_artifacts"] = max(int(scores.get("generator_artifacts", 0) or 0), 10)
        flags = list(result.get("flags") or [])
        if "ai_source_provenance" not in flags:
            flags.insert(0, "ai_source_provenance")
        result.update({
            "ai_probability": max(int(result.get("ai_probability", 50) or 50), 95),
            "scores": scores,
            "flags": flags[:8],
            "generator_guess": generator,
            "reasoning": f"{reason} Generator/platform: {generator}. " + str(result.get("reasoning", "")),
            "available": True,
        })

    result["available"] = True
    return result




















