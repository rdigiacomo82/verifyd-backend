/* VeriFYD Access Phase B: local iris geometry, calibration, and blink intents.
 * Pure logic — safe to unit test without a camera or website.
 */

  'use strict';
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  const middle = (a, b) => (a + b) / 2;
  const mean = (a) => a.reduce((sum, x) => sum + x, 0) / a.length;
  const distance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
  const iris = (landmarks, from) => ({
    x: mean(landmarks.slice(from, from + 4).map(p => p.x)),
    y: mean(landmarks.slice(from, from + 4).map(p => p.y)),
  });
  function eyeReading(pts, eye) {
    const a = pts[eye.a], b = pts[eye.b], top = pts[eye.top], bottom = pts[eye.bottom];
    if (!a || !b || !top || !bottom) return null;
    const width = Math.max(.00001, Math.abs(b.x - a.x));
    const height = Math.max(.00001, Math.abs(bottom.y - top.y));
    const originX = Math.min(a.x, b.x);
    const centerX = pts.length >= eye.iris + 4 ? iris(pts, eye.iris).x : middle(a.x, b.x);
    const centerY = pts.length >= eye.iris + 4 ? iris(pts, eye.iris).y : middle(top.y, bottom.y);
    return { x: (centerX - originX) / width, y: (centerY - top.y) / height,
      aspect: height / Math.max(.00001, distance(a, b)) };
  }
  export function sampleLandmarks(pts, categories = []) {
    if (!Array.isArray(pts) || pts.length < 478) return null; // Iris refinement required.
    const a = eyeReading(pts, {a: 33, b: 133, top: 159, bottom: 145, iris: 469});
    const b = eyeReading(pts, {a: 263, b: 362, top: 386, bottom: 374, iris: 474});
    if (!a || !b) return null;
    const blinkEntries = categories.filter(c => /eyeBlink(Left|Right)/.test(c.categoryName || ''));
    // Prefer MediaPipe eyeBlink blendshapes. Eye aspect ratio is only a fallback.
    const blink = blinkEntries.length === 2
      ? blinkEntries.every(c => (c.score || 0) >= .56)
      : a.aspect < .13 && b.aspect < .13;
    return {
      x: clamp(mean([a.x, b.x]), -.3, 1.3),
      y: clamp(mean([a.y, b.y]), -.3, 1.3),
      blink,
      face: true,
    };
  }
