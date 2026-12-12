"use client";

/**
 * Barbell path tracking (client-side, zero second video pass).
 *
 * 1. Pick 3–5 keyframes (standing start, rep bottoms, standing end) from the
 *    preliminary rep segmentation and send them — as small JPEGs, never video —
 *    to /api/bar-anchor in ONE batched request.
 * 2. Build grayscale templates around each VLM anchor using the 320px luminance
 *    buffers already cached by poseExtractor.ts.
 * 3. Track the sleeve/plate centre through every sampled frame with a
 *    constrained-window Normalized Cross-Correlation (NCC) search, run forward
 *    and backward between anchors and fused per frame.
 * 4. Gate: NCC < 0.65 => "occluded". Smooth confident points (median + moving
 *    average) and write BarPoints into the telemetry frames.
 *
 * If the anchor step reports no barbell, or the request fails (no API key, rate
 * limit, offline), no bar points are produced — nothing is faked — and the
 * returned summary explains why. Bar drift metrics are then computed
 * deterministically in kinematics.ts from frame.bar.
 */
import type { KinematicsResult } from "./kinematics";
import { PipelineError } from "./pipelineError";
import type { GrayFrames, PoseExtraction } from "./poseExtractor";
import {
  ApiErrorResponseSchema,
  BAR_ANCHOR_MAX_BODY_BYTES,
  BAR_NCC_THRESHOLD,
  BarAnchorResponseSchema,
  type BarAnchor,
  type BarAnchorKeyframe,
  type BarAnchorKeyframeKind,
  type BarAnchorRequest,
  type BarAnchorResponse,
  type BarPoint,
  type BarTrackingSummary,
  type FrameTelemetry,
} from "./schema";

// ---------------------------------------------------------------------------
// Parameters (tracking signal quality — NOT technique standards)
// ---------------------------------------------------------------------------

export const BAR_TRACK_PARAMS = {
  /** VLM anchors below this confidence are not used as seeds. */
  minAnchorConfidence: 0.5,
  /** VLM anchors at/above this confidence are plotted as observed at their own frame. */
  observedAnchorConfidence: BAR_NCC_THRESHOLD,
  /** Template side as a fraction of the plate box's shorter side (≈ inscribed square of a disc). */
  templateFraction: 0.7,
  /** Template side (px at working scale) the tracker aims for; larger plates are tracked on a downsampled image. */
  targetTemplatePx: 21,
  minTemplatePx: 9,
  /** Templates with less luminance spread than this are too flat for NCC. */
  minTemplateStd: 3,
  /** Search radius as a fraction of template side (bar moves ≲ 0.15 plate diameters per frame at 15 fps). */
  searchRadiusFraction: 0.5,
  minSearchRadiusPx: 4,
  /** Radius multiplier growth per consecutive low-NCC frame (re-acquisition), capped. */
  lostRadiusGrowth: 0.5,
  maxRadiusMultiplier: 3,
  /** Fraction of last confident velocity used to predict the next position. */
  velocityCarry: 0.8,
  /** NCC needed to re-register a secondary anchor onto the primary template's reference point. */
  crossRegisterNcc: 0.8,
  /** Forward/backward confident passes further apart than this (template sides) => "estimated". */
  disagreementTemplates: 0.5,
  /** Smoothing window (frames): median spike rejection, then moving average (CLAUDE.md §3). */
  smoothingWindow: 5,
  /** Low-NCC gaps up to this many frames between confident points are bridged by interpolation (drawn dashed). */
  maxInterpolationGap: 15,
  /** Keyframe JPEG encodings tried in order until the request fits the payload budget. */
  keyframeEncodings: [
    { maxWidth: 640, quality: 0.75 },
    { maxWidth: 512, quality: 0.65 },
    { maxWidth: 400, quality: 0.6 },
  ],
  /** Per-keyframe base64 cap (matches KeyframeSchema). */
  maxKeyframeBase64: 200_000,
  /** Leave headroom under the server's 1.5 MB cap for JSON framing. */
  payloadBudgetBytes: BAR_ANCHOR_MAX_BODY_BYTES - 50_000,
} as const;

const P = BAR_TRACK_PARAMS;

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

export interface BarTrackProgress {
  phase: "keyframes" | "anchor" | "tracking";
  /** 0..1 within the tracking phase. */
  fraction?: number;
  detail: string;
}

export interface BarTrackResult {
  /** Copy of the input frames with `bar` filled where tracked (null elsewhere). */
  frames: FrameTelemetry[];
  summary: BarTrackingSummary;
  anchors: BarAnchor[];
}

export interface RunBarTrackingOptions {
  extraction: PoseExtraction;
  /** Preliminary (pose-only) kinematics, used to choose keyframes. */
  kinematics: KinematicsResult;
  signal?: AbortSignal;
  onProgress?: (p: BarTrackProgress) => void;
}

// ---------------------------------------------------------------------------
// Keyframe selection + anchor request
// ---------------------------------------------------------------------------

/** Standing start, up to three rep bottoms (first / middle / last), standing end — 3 to 5 distinct frames. */
export function selectAnchorKeyframes(
  kin: KinematicsResult,
  frameCount: number,
): { frame_index: number; kind: BarAnchorKeyframeKind }[] {
  const reps = kin.reps;
  if (!reps.length) return [];
  const clampF = (i: number) => Math.min(frameCount - 1, Math.max(0, i));
  const picks: { frame_index: number; kind: BarAnchorKeyframeKind }[] = [
    { frame_index: clampF(reps[0].start_frame), kind: "standing_start" },
  ];
  const bottomReps = [reps[0], reps[Math.floor((reps.length - 1) / 2)], reps[reps.length - 1]];
  for (const r of bottomReps) picks.push({ frame_index: clampF(r.bottom_frame), kind: "bottom" });
  picks.push({ frame_index: clampF(reps[reps.length - 1].end_frame), kind: "standing_end" });

  const seen = new Set<number>();
  const unique = picks.filter((p) => (seen.has(p.frame_index) ? false : (seen.add(p.frame_index), true)));
  // A single very short rep could collapse to < 3 frames; pad with the mid-descent frame.
  if (unique.length < 3) {
    const r = reps[0];
    for (const f of [Math.round((r.start_frame + r.bottom_frame) / 2), Math.round((r.bottom_frame + r.end_frame) / 2)]) {
      const fi = clampF(f);
      if (!seen.has(fi)) {
        seen.add(fi);
        unique.push({ frame_index: fi, kind: "bottom" });
      }
    }
  }
  return unique.sort((a, b) => a.frame_index - b.frame_index).slice(0, 5);
}

async function grabAnchorKeyframes(
  extraction: PoseExtraction,
  picks: { frame_index: number; kind: BarAnchorKeyframeKind }[],
  signal?: AbortSignal,
): Promise<BarAnchorKeyframe[]> {
  for (const enc of P.keyframeEncodings) {
    const out: BarAnchorKeyframe[] = [];
    for (const p of picks) {
      if (signal?.aborted) throw new PipelineError("aborted", "Analysis was cancelled.");
      const k = await extraction.grabKeyframe(p.frame_index, enc);
      out.push({
        kind: p.kind,
        frame_index: k.frame_index,
        timestamp_sec: Number(k.timestamp_sec.toFixed(4)),
        width_px: k.width_px,
        height_px: k.height_px,
        jpeg_base64: k.jpeg_base64,
      });
    }
    const total = out.reduce((s, k) => s + k.jpeg_base64.length + 200, 0);
    if (total <= P.payloadBudgetBytes && out.every((k) => k.jpeg_base64.length <= P.maxKeyframeBase64)) return out;
  }
  throw new Error("keyframes could not be compressed under the 1.5 MB payload limit");
}

type AnchorOutcome =
  | { ok: true; response: BarAnchorResponse; payloadBytes: number }
  | { ok: false; message: string };

/** One POST to /api/bar-anchor. Never retried here (free-tier request budget: 1 per video). */
export async function requestBarAnchors(body: BarAnchorRequest, signal?: AbortSignal): Promise<AnchorOutcome> {
  const payload = JSON.stringify(body);
  let res: Response;
  try {
    res = await fetch("/api/bar-anchor", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: payload,
      signal,
    });
  } catch {
    if (signal?.aborted) throw new PipelineError("aborted", "Analysis was cancelled.");
    return { ok: false, message: "Couldn't reach the barbell-locating service (network error)." };
  }
  let json: unknown = null;
  try {
    json = await res.json();
  } catch {
    /* handled below */
  }
  if (res.ok) {
    const parsed = BarAnchorResponseSchema.safeParse(json);
    if (parsed.success) return { ok: true, response: parsed.data, payloadBytes: payload.length };
    return { ok: false, message: "The barbell-locating service returned an unexpected response." };
  }
  const err = ApiErrorResponseSchema.safeParse(json);
  if (err.success) {
    const prefix =
      err.data.code === "llm_not_configured"
        ? "Barbell tracking needs an AI key on the server. "
        : err.data.code === "llm_rate_limited"
          ? "The AI service is busy. "
          : "";
    return { ok: false, message: `${prefix}${err.data.error}` };
  }
  return { ok: false, message: `The barbell-locating service failed (HTTP ${res.status}).` };
}

// ---------------------------------------------------------------------------
// Image pyramid + templates
// ---------------------------------------------------------------------------

interface WorkImage {
  data: Uint8Array;
  w: number;
  h: number;
}

/** Integer box-average downsample (factor 1 returns the cached buffer as-is). */
function downsample(src: Uint8Array, W: number, H: number, f: number): WorkImage {
  if (f <= 1) return { data: src, w: W, h: H };
  const w = Math.floor(W / f);
  const h = Math.floor(H / f);
  const out = new Uint8Array(w * h);
  const area = f * f;
  for (let v = 0; v < h; v++) {
    for (let u = 0; u < w; u++) {
      let sum = 0;
      for (let dy = 0; dy < f; dy++) {
        const row = (v * f + dy) * W + u * f;
        for (let dx = 0; dx < f; dx++) sum += src[row + dx];
      }
      out[v * w + u] = Math.round(sum / area);
    }
  }
  return { data: out, w, h };
}

interface Template {
  /** Side length (odd). */
  size: number;
  /** Zero-mean template values. */
  values: Float32Array;
  /** sqrt(Σ t'^2). */
  norm: number;
  frame: number;
}

function extractTemplate(img: WorkImage, cu: number, cv: number, size: number, frame: number): Template | null {
  const h = (size - 1) >> 1;
  if (cu - h < 0 || cv - h < 0 || cu + h >= img.w || cv + h >= img.h) return null;
  const n = size * size;
  const values = new Float32Array(n);
  let sum = 0;
  for (let y = 0; y < size; y++) {
    const row = (cv - h + y) * img.w + (cu - h);
    for (let x = 0; x < size; x++) {
      const v = img.data[row + x];
      values[y * size + x] = v;
      sum += v;
    }
  }
  const mean = sum / n;
  let ss = 0;
  for (let i = 0; i < n; i++) {
    values[i] -= mean;
    ss += values[i] * values[i];
  }
  if (Math.sqrt(ss / n) < P.minTemplateStd) return null;
  return { size, values, norm: Math.sqrt(ss), frame };
}

interface Match {
  /** Sub-pixel centre in working-image pixel indices. */
  u: number;
  v: number;
  score: number;
}

/**
 * Exhaustive NCC over a (2r+1)² window of candidate centres around (cu, cv),
 * taking the best score across the template bank, with parabolic sub-pixel
 * refinement of the peak.
 */
function matchWindow(img: WorkImage, tpls: Template[], cu: number, cv: number, r: number): Match | null {
  if (!tpls.length) return null;
  const size = tpls[0].size;
  const h = (size - 1) >> 1;
  const n = size * size;
  const side = 2 * r + 1;
  const scores = new Float32Array(side * side).fill(-2);
  let best = -2;
  let bu = 0;
  let bv = 0;
  const { data, w } = img;

  for (let dv = -r; dv <= r; dv++) {
    const v = cv + dv;
    if (v - h < 0 || v + h >= img.h) continue;
    for (let du = -r; du <= r; du++) {
      const u = cu + du;
      if (u - h < 0 || u + h >= img.w) continue;
      let sI = 0;
      let sI2 = 0;
      for (let y = 0; y < size; y++) {
        const row = (v - h + y) * w + (u - h);
        for (let x = 0; x < size; x++) {
          const p = data[row + x];
          sI += p;
          sI2 += p * p;
        }
      }
      const varI = sI2 - (sI * sI) / n;
      if (varI <= 1e-6) continue;
      const denomI = Math.sqrt(varI);
      let sc = -2;
      for (const t of tpls) {
        let sIT = 0;
        const tv = t.values;
        for (let y = 0; y < size; y++) {
          const row = (v - h + y) * w + (u - h);
          const trow = y * size;
          for (let x = 0; x < size; x++) sIT += data[row + x] * tv[trow + x];
        }
        const s = sIT / (denomI * t.norm);
        if (s > sc) sc = s;
      }
      scores[(dv + r) * side + (du + r)] = sc;
      if (sc > best) {
        best = sc;
        bu = du;
        bv = dv;
      }
    }
  }
  if (best <= -2) return null;

  const at = (du: number, dv: number) =>
    Math.abs(du) <= r && Math.abs(dv) <= r ? scores[(dv + r) * side + (du + r)] : -2;
  const parabola = (a: number, b: number, c: number) => {
    if (a <= -2 || c <= -2) return 0;
    const den = a - 2 * b + c;
    return den < 0 ? Math.max(-0.5, Math.min(0.5, (a - c) / (2 * den))) : 0;
  };
  return {
    u: cu + bu + parabola(at(bu - 1, bv), best, at(bu + 1, bv)),
    v: cv + bv + parabola(at(bu, bv - 1), best, at(bu, bv + 1)),
    score: Math.max(-1, Math.min(1, best)),
  };
}

// ---------------------------------------------------------------------------
// Tracking core
// ---------------------------------------------------------------------------

interface Seed {
  frame: number;
  /** Centre in working-image pixel indices (integer for template extraction). */
  u: number;
  v: number;
  confidence: number;
  template: Template;
}

interface PassResult {
  u: Float64Array;
  v: Float64Array;
  score: Float64Array;
  /** 1 where the value comes from a seed. */
  seed: Uint8Array;
}

const tick = () => new Promise<void>((resolve) => setTimeout(resolve, 0));

/**
 * Median spike rejection followed by a moving average, each over the largest
 * SYMMETRIC window (≤ win) that has finite values on both sides. Next to gaps
 * and at the clip ends the window shrinks instead of going one-sided, so the
 * smoothed path never lags or leads the motion at a re-acquisition point.
 */
function smoothSymmetric(src: Float64Array, win: number): Float64Array {
  const halfMax = win >> 1;
  const pass = (input: Float64Array, reduce: (vals: number[]) => number) => {
    const out = new Float64Array(input.length).fill(NaN);
    const buf: number[] = [];
    for (let i = 0; i < input.length; i++) {
      if (!Number.isFinite(input[i])) continue;
      let h = 0;
      while (
        h < halfMax &&
        i - h - 1 >= 0 &&
        i + h + 1 < input.length &&
        Number.isFinite(input[i - h - 1]) &&
        Number.isFinite(input[i + h + 1])
      ) {
        h++;
      }
      buf.length = 0;
      for (let k = i - h; k <= i + h; k++) buf.push(input[k]);
      out[i] = reduce(buf);
    }
    return out;
  };
  const median = (v: number[]) => {
    const s = [...v].sort((a, b) => a - b);
    return s[s.length >> 1]; // window length is always odd
  };
  const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
  return pass(pass(src, median), mean);
}

/** Track in one temporal direction, re-seeding at every anchor frame. */
async function runPass(
  images: (i: number) => WorkImage,
  n: number,
  seeds: Seed[],
  direction: 1 | -1,
  baseRadius: number,
  report: (done: number) => void,
  signal?: AbortSignal,
): Promise<PassResult> {
  const res: PassResult = {
    u: new Float64Array(n).fill(NaN),
    v: new Float64Array(n).fill(NaN),
    score: new Float64Array(n).fill(NaN),
    seed: new Uint8Array(n),
  };
  const seedAt = new Map(seeds.map((s) => [s.frame, s]));
  const seedFrames = seeds.map((s) => s.frame).sort((a, b) => a - b);
  // Templates of the two temporally nearest seeds (appearance is ~constant; this bounds cost).
  const bankFor = (i: number): Template[] => {
    const sorted = [...seeds].sort((a, b) => Math.abs(a.frame - i) - Math.abs(b.frame - i));
    return sorted.slice(0, 2).map((s) => s.template);
  };

  let haveTrack = false;
  let lastU = 0;
  let lastV = 0;
  let velU = 0;
  let velV = 0;
  let lost = 0;
  let prevConfident = false;
  let bank: Template[] = [];
  let bankFrom = -1;

  const start = direction === 1 ? 0 : n - 1;
  for (let step = 0, i = start; step < n; step++, i += direction) {
    if (step % 24 === 0) {
      if (signal?.aborted) throw new PipelineError("aborted", "Analysis was cancelled.");
      report(step);
      await tick();
    }
    const seed = seedAt.get(i);
    if (seed) {
      res.u[i] = seed.u;
      res.v[i] = seed.v;
      res.score[i] = 1;
      res.seed[i] = 1;
      haveTrack = true;
      lastU = seed.u;
      lastV = seed.v;
      velU = velV = 0;
      lost = 0;
      prevConfident = true;
      continue;
    }
    if (!haveTrack) continue;

    // Refresh the bank when we pass a seed boundary.
    const nearestSeed = seedFrames.reduce((b, f) => (Math.abs(f - i) < Math.abs(b - i) ? f : b), seedFrames[0]);
    if (nearestSeed !== bankFrom) {
      bank = bankFor(i);
      bankFrom = nearestSeed;
    }

    const predU = lastU + P.velocityCarry * velU;
    const predV = lastV + P.velocityCarry * velV;
    const mult = Math.min(P.maxRadiusMultiplier, 1 + P.lostRadiusGrowth * lost);
    const r = Math.round(baseRadius * mult);
    const m = matchWindow(images(i), bank, Math.round(predU), Math.round(predV), r);
    if (!m) {
      lost++;
      prevConfident = false;
      continue;
    }
    res.u[i] = m.u;
    res.v[i] = m.v;
    res.score[i] = m.score;
    if (m.score >= BAR_NCC_THRESHOLD) {
      if (prevConfident) {
        velU = m.u - lastU;
        velV = m.v - lastV;
      } else {
        velU = velV = 0;
      }
      lastU = m.u;
      lastV = m.v;
      lost = 0;
      prevConfident = true;
    } else {
      // Untrusted match: keep predicting from the last confident position.
      lost++;
      velU *= 0.5;
      velV *= 0.5;
      prevConfident = false;
    }
  }
  report(n);
  return res;
}

interface TrackOutput {
  points: (BarPoint | null)[];
  seedsUsed: Seed[];
}

/**
 * Track the bar across all cached grayscale frames from the given anchors.
 * Returns null when no anchor yields a usable template.
 */
export async function trackBar(
  gray: GrayFrames,
  anchors: BarAnchor[],
  opts: { signal?: AbortSignal; onProgress?: (fraction: number) => void } = {},
): Promise<TrackOutput | null> {
  const n = gray.frames.length;
  const GW = gray.width;
  const GH = gray.height;
  const usable = anchors.filter(
    (a) =>
      a.bar_visible &&
      a.center &&
      a.box &&
      a.confidence >= P.minAnchorConfidence &&
      a.frame_index >= 0 &&
      a.frame_index < n,
  );
  if (!usable.length) return null;

  // Template side in gray px from the plate box, shared scale across seeds.
  const sides = usable.map((a) => {
    const [x0, y0, x1, y1] = a.box!;
    return Math.min((x1 - x0) * GW, (y1 - y0) * GH) * P.templateFraction;
  });
  const sortedSides = [...sides].sort((a, b) => a - b);
  const sideGray = sortedSides[sortedSides.length >> 1];
  const f = Math.max(1, Math.ceil(sideGray / P.targetTemplatePx));
  let T = Math.round(sideGray / f);
  T = Math.max(P.minTemplatePx, T % 2 === 0 ? T + 1 : T);

  const cache = new Map<number, WorkImage>();
  const images = (i: number): WorkImage => {
    let img = cache.get(i);
    if (!img) {
      img = downsample(gray.frames[i], GW, GH, f);
      cache.set(i, img);
    }
    return img;
  };
  // normalized <-> working pixel index (pixel u covers continuous [u, u+1) * f gray px)
  const toWork = (xn: number, yn: number) => ({ u: (xn * GW) / f - 0.5, v: (yn * GH) / f - 0.5 });
  const toNorm = (u: number, v: number) => ({ x: ((u + 0.5) * f) / GW, y: ((v + 0.5) * f) / GH });

  // Build seeds, primary = highest VLM confidence.
  const ordered = [...usable].sort((a, b) => b.confidence - a.confidence);
  const seeds: Seed[] = [];
  for (const a of ordered) {
    const c = toWork(a.center![0], a.center![1]);
    let u = Math.round(c.u);
    let v = Math.round(c.v);
    const img = images(a.frame_index);
    if (seeds.length) {
      // Cross-register onto the primary template so every seed shares one reference point.
      const m = matchWindow(img, [seeds[0].template], u, v, Math.max(2, Math.round(T * 0.35)));
      if (m && m.score >= P.crossRegisterNcc) {
        u = Math.round(m.u);
        v = Math.round(m.v);
      }
    }
    const template = extractTemplate(img, u, v, T, a.frame_index);
    if (template) seeds.push({ frame: a.frame_index, u, v, confidence: a.confidence, template });
  }
  if (!seeds.length) return null;

  const baseRadius = Math.max(P.minSearchRadiusPx, Math.round(T * P.searchRadiusFraction));
  const progress = (pass: number) => (done: number) => opts.onProgress?.(Math.min(1, (pass * n + done) / (2 * n)));
  const fwd = await runPass(images, n, seeds, 1, baseRadius, progress(0), opts.signal);
  const bwd = await runPass(images, n, seeds, -1, baseRadius, progress(1), opts.signal);
  cache.clear();

  // Fuse passes.
  const seedConf = new Map(seeds.map((s) => [s.frame, s.confidence]));
  const fu = new Float64Array(n).fill(NaN);
  const fv = new Float64Array(n).fill(NaN);
  const fscore = new Float64Array(n).fill(NaN);
  const disagree = new Uint8Array(n);
  const disagreePx = P.disagreementTemplates * T;
  for (let i = 0; i < n; i++) {
    const fOk = Number.isFinite(fwd.score[i]);
    const bOk = Number.isFinite(bwd.score[i]);
    if (!fOk && !bOk) continue;
    let pick: PassResult;
    if (fOk && bOk) {
      pick = fwd.score[i] >= bwd.score[i] ? fwd : bwd;
      const bothConfident = fwd.score[i] >= BAR_NCC_THRESHOLD && bwd.score[i] >= BAR_NCC_THRESHOLD;
      if (bothConfident && !fwd.seed[i] && Math.hypot(fwd.u[i] - bwd.u[i], fwd.v[i] - bwd.v[i]) > disagreePx) {
        disagree[i] = 1;
      }
    } else {
      pick = fOk ? fwd : bwd;
    }
    fu[i] = pick.u[i];
    fv[i] = pick.v[i];
    fscore[i] = pick.score[i];
  }

  // Classify, then smooth confident points only (median spike rejection + moving average).
  const isSeed = (i: number) => seedConf.has(i);
  const confident = new Uint8Array(n);
  const rawX = new Float64Array(n).fill(NaN);
  const rawY = new Float64Array(n).fill(NaN);
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(fu[i])) continue;
    const ok = isSeed(i) ? true : fscore[i] >= BAR_NCC_THRESHOLD && !disagree[i];
    if (ok) {
      confident[i] = 1;
      const p = toNorm(fu[i], fv[i]);
      rawX[i] = p.x;
      rawY[i] = p.y;
    }
  }
  const sx = smoothSymmetric(rawX, P.smoothingWindow);
  const sy = smoothSymmetric(rawY, P.smoothingWindow);

  const round5 = (v: number) => Math.round(v * 1e5) / 1e5;
  const points: (BarPoint | null)[] = new Array(n).fill(null);
  for (let i = 0; i < n; i++) {
    if (confident[i]) {
      if (isSeed(i)) {
        const c = seedConf.get(i)!;
        points[i] = {
          x: round5(sx[i]),
          y: round5(sy[i]),
          source: "vlm_anchor",
          ncc_score: null,
          confidence: round5(c),
          provenance: c >= P.observedAnchorConfidence ? "observed" : "estimated",
        };
      } else {
        points[i] = {
          x: round5(sx[i]),
          y: round5(sy[i]),
          source: "ncc_track",
          ncc_score: round5(fscore[i]),
          confidence: round5(Math.max(0, fscore[i])),
          provenance: "observed",
        };
      }
    } else if (disagree[i]) {
      // Both passes matched confidently but on different spots: plausible location, not trustworthy.
      const p = toNorm(fu[i], fv[i]);
      points[i] = {
        x: round5(p.x),
        y: round5(p.y),
        source: "ncc_track",
        ncc_score: round5(fscore[i]),
        confidence: round5(Math.max(0, fscore[i]) * 0.5),
        provenance: "estimated",
      };
    }
  }

  // Bridge short low-NCC gaps between tracked points (gated as occluded, drawn dashed); leave long gaps empty.
  let i = 0;
  while (i < n) {
    if (points[i]) {
      i++;
      continue;
    }
    const gs = i;
    while (i < n && !points[i]) i++;
    const ge = i; // exclusive
    const before = gs > 0 ? points[gs - 1] : null;
    const after = ge < n ? points[ge] : null;
    if (!before || !after || ge - gs > P.maxInterpolationGap) continue;
    for (let k = gs; k < ge; k++) {
      const t = (k - gs + 1) / (ge - gs + 1);
      const score = fscore[k];
      points[k] = {
        x: round5(before.x + (after.x - before.x) * t),
        y: round5(before.y + (after.y - before.y) * t),
        source: "interpolated",
        ncc_score: null,
        confidence: Number.isFinite(score) ? round5(Math.max(0, Math.min(1, score))) : 0,
        provenance: "occluded",
      };
    }
  }

  return { points, seedsUsed: seeds };
}

// ---------------------------------------------------------------------------
// Orchestration
// ---------------------------------------------------------------------------

function summary(
  status: BarTrackingSummary["status"],
  note: string,
  extra: Partial<BarTrackingSummary> = {},
): BarTrackingSummary {
  return {
    status,
    note,
    anchor_frames: [],
    observed_fraction: 0,
    plates_occlude_near_shoulder: null,
    plates_occlude_head: null,
    anchor_model: null,
    ...extra,
  };
}

/**
 * Full bar stage. Never throws for anchor/tracking failures (it degrades and
 * explains why); only throws PipelineError("aborted") on cancellation.
 */
export async function runBarTracking({
  extraction,
  kinematics,
  signal,
  onProgress,
}: RunBarTrackingOptions): Promise<BarTrackResult> {
  const n = extraction.frames.length;
  const clearFrames = () => extraction.frames.map((f) => ({ ...f, bar: null }));

  const picks = selectAnchorKeyframes(kinematics, n);
  if (picks.length < 3) {
    return {
      frames: clearFrames(),
      anchors: [],
      summary: summary("tracking_failed", "The clip is too short to pick the keyframes needed to locate the barbell."),
    };
  }

  onProgress?.({ phase: "keyframes", detail: `Preparing ${picks.length} keyframes…` });
  let keyframes: BarAnchorKeyframe[];
  try {
    keyframes = await grabAnchorKeyframes(extraction, picks, signal);
  } catch (e) {
    if (e instanceof PipelineError && e.code === "aborted") throw e;
    return {
      frames: clearFrames(),
      anchors: [],
      summary: summary("anchor_unavailable", "We couldn't prepare keyframes for barbell localization."),
    };
  }

  const kb = keyframes.reduce((s, k) => s + (k.jpeg_base64.length * 3) / 4, 0) / 1024;
  onProgress?.({ phase: "anchor", detail: `Locating the barbell on ${keyframes.length} keyframes (${Math.round(kb)} KB)…` });
  const outcome = await requestBarAnchors({ keyframes, facing: kinematics.facing }, signal);
  if (!outcome.ok) {
    return {
      frames: clearFrames(),
      anchors: [],
      summary: summary("anchor_unavailable", `${outcome.message} Bar path was not drawn and bar-path checks can't be assessed.`),
    };
  }
  const r = outcome.response;
  const occlusion = {
    plates_occlude_near_shoulder: r.plates_occlude_near_shoulder,
    plates_occlude_head: r.plates_occlude_head,
    anchor_model: r.model,
  };
  if (!r.bar_visible) {
    return {
      frames: clearFrames(),
      anchors: r.anchors,
      summary: summary(
        "bar_not_visible",
        "No barbell was visible in the keyframes, so no bar path was drawn. Bar-path checks will be reported as cannot-assess.",
        occlusion,
      ),
    };
  }

  onProgress?.({ phase: "tracking", fraction: 0, detail: "Tracking the bar through every frame…" });
  const tracked = await trackBar(extraction.gray, r.anchors, {
    signal,
    onProgress: (fraction) => onProgress?.({ phase: "tracking", fraction, detail: "Tracking the bar through every frame…" }),
  });
  if (!tracked) {
    return {
      frames: clearFrames(),
      anchors: r.anchors,
      summary: summary(
        "tracking_failed",
        "The barbell was located, but too uncertainly or too close to the frame edge to track reliably. No bar path was drawn.",
        occlusion,
      ),
    };
  }

  const frames = extraction.frames.map((f, i) => ({ ...f, bar: tracked.points[i] }));
  const observed = tracked.points.filter((p) => p?.provenance === "observed").length;
  const fraction = n ? observed / n : 0;
  return {
    frames,
    anchors: r.anchors,
    summary: summary(
      "tracked",
      `Bar tracked from ${tracked.seedsUsed.length} AI-located anchor frame${tracked.seedsUsed.length === 1 ? "" : "s"}; confidently matched in ${Math.round(
        fraction * 100,
      )}% of sampled frames. Frames where the image match fell below ${BAR_NCC_THRESHOLD} correlation are marked occluded and drawn dashed.`,
      {
        ...occlusion,
        anchor_frames: tracked.seedsUsed.map((s) => s.frame).sort((a, b) => a - b),
        observed_fraction: Math.round(fraction * 1e4) / 1e4,
      },
    ),
  };
}
