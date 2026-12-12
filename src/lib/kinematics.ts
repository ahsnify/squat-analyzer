/**
 * Deterministic kinematics: facing / near-side detection, camera-quality gates,
 * trajectory smoothing, canonical angles, hysteresis rep detection and every
 * per-rep measurement that skills/squat-standards.yaml needs.
 *
 * IMPORTANT: this module MEASURES; it never JUDGES. There are no technique
 * pass/fail thresholds here — those live only in the skill YAML and are applied
 * at assessment time. The constants in KINEMATICS_PARAMS are signal-processing
 * and rep-segmentation parameters (how to find a rep in a noisy trace), not
 * squat standards.
 *
 * Geometry is computed in pixel space (normalized x/y scaled by frame width and
 * height) so angles are not distorted by non-square aspect ratios. Image y
 * grows downward.
 */
import { PipelineError } from "./pipelineError";
import {
  LANDMARK_VISIBILITY_THRESHOLD,
  type CameraQuality,
  type FrameTelemetry,
  type LandmarkName,
  type MeasuredValue,
  type MeasurementUnit,
  type Provenance,
  type RepKinematics,
  type Side,
  type BarTrackingSummary,
  type Telemetry,
  type VideoMeta,
} from "./schema";

// ---------------------------------------------------------------------------
// Parameters (signal processing / segmentation — NOT technique standards)
// ---------------------------------------------------------------------------

export const KINEMATICS_PARAMS = {
  /** CLAUDE.md: |x_L_sh - x_R_sh| / torso_len above this = oblique / non-profile camera. */
  obliqueRatioMax: 0.35,
  /** Normalized y beyond which a foot landmark is treated as cropped by the frame edge. */
  feetCroppedY: 0.98,
  /** Fraction of pose frames that must show the near foot for the clip to count as feet-visible. */
  feetVisibleMinFraction: 0.8,
  /** Below this fraction of frames with a detected pose we treat the clip as "no lifter found". */
  minPoseCoverage: 0.5,
  /** Window (frames) for both the median spike filter and the moving average. */
  smoothingWindow: 5,
  /** Gaps (frames) up to this length are linearly interpolated before smoothing. */
  maxInterpolationGap: 5,
  /** Percentile of hip height used as the standing baseline. */
  standingPercentile: 0.05,
  /** Hip drop (femur lengths) that leaves STANDING. */
  repEnterDepth: 0.12,
  /** A dip must reach this hip drop (femur lengths) to count as a squat rep (rejects walkout bobs / unracking). */
  repMinDepth: 0.35,
  /** Hip rise above the lowest point (femur lengths) that confirms ASCENDING. */
  ascentHysteresis: 0.08,
  /** Band (femur lengths) around the lowest hip point that defines the bottom / dwell window. */
  bottomBand: 0.03,
  /** Fraction of the rep's vertical range recovered that defines the early-ascent frame. */
  earlyAscentRecovery: 0.25,
  /** Shortest plausible rep. */
  minRepDurationSec: 0.6,
  /** Heel horizontal travel (femur lengths) within a candidate rep above which it is a step, not a rep. */
  maxFootTravelInRep: 0.3,
  /** Heel horizontal travel (femur lengths) outside reps that indicates walkout / re-rack stepping. */
  walkoutTravel: 0.25,
  /** Rep-frame coverage needed to call a foot-lift / bar trace "observed" rather than "estimated". */
  observedCoverage: 0.8,
  /**
   * Activity-recognition gates (is this a standing squat at all?) — NOT technique standards.
   * They only reject movements that are physically not a squat (horizontal floor exercises,
   * straight-body bobbing); they never grade a real squat.
   */
  /** 90th-percentile torso inclination (deg above horizontal) below which the person never stands upright. */
  uprightBackAngleMin: 45,
  /** Percentile of the observed back-angle trace used for the upright check. */
  uprightPercentile: 0.9,
  /** A candidate rep must start/end with the torso at least this inclined (deg) to count as standing. */
  repStandingBackAngleMin: 45,
  /** Minimum observed hip angle (deg) over a candidate rep must drop below this — otherwise no hip flexion occurred. */
  repMaxMinHipAngle: 150,
  /** Fraction of pose frames with the near knee below visibility threshold that, combined with cropped feet, means legs are out of frame. */
  legsOutOfFrameFraction: 0.85,
} as const;

const P = KINEMATICS_PARAMS;

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

export type Phase = "STANDING" | "DESCENDING" | "BOTTOM" | "ASCENDING" | "NO_POSE";
export type Facing = "screen_left" | "screen_right";

export interface KinematicsIssue {
  code:
    | "oblique_camera"
    | "feet_cropped"
    | "low_pose_coverage"
    | "walkout_detected"
    | "rerack_detected"
    | "camera_motion_suspected"
    | "facing_uncertain"
    | "rep_rejected"
    | "incomplete_last_rep";
  severity: "warning" | "info";
  message: string;
}

export interface FootTravel {
  detected: boolean;
  start_frame: number;
  end_frame: number;
  /** Heel horizontal travel range in femur lengths. */
  travel_femur_lengths: number;
}

export interface RejectedCandidate {
  start_frame: number;
  end_frame: number;
  reason: string;
}

export interface KinematicsSeries {
  /** Hip drop below standing baseline, femur lengths (positive = lower). */
  depth: (number | null)[];
  hip_angle: (number | null)[];
  knee_angle: (number | null)[];
  back_angle: (number | null)[];
  phase: Phase[];
  /** 1-based rep number per frame, null outside reps. */
  rep: (number | null)[];
}

export interface KinematicsResult {
  near_side: Side;
  facing: Facing;
  /** 0..1 agreement of the facing votes. */
  facing_confidence: number;
  camera: CameraQuality;
  pose_coverage: number;
  feet_visible_fraction: number;
  scale: { femur_len_px: number; shoe_len_px: number | null; torso_len_px: number };
  standing_hip_y_px: number;
  reps: RepKinematics[];
  rejected_candidates: RejectedCandidate[];
  walkout: { start: FootTravel | null; end: FootTravel | null };
  /**
   * Set-level: signed horizontal bar position relative to the near shoulder while standing
   * at the top of each rep (positive = bar in front of the shoulder, toward the toes), in
   * torso lengths. Context for distinguishing a front squat; no threshold is applied here.
   */
  bar_standing_shoulder_offset: MeasuredValue;
  series: KinematicsSeries;
  issues: KinematicsIssue[];
}

// ---------------------------------------------------------------------------
// Numeric helpers
// ---------------------------------------------------------------------------

const isNum = (v: number): boolean => Number.isFinite(v);
const DEG = 180 / Math.PI;

function median(values: number[]): number {
  const v = values.filter(isNum).sort((a, b) => a - b);
  if (!v.length) return NaN;
  const m = v.length >> 1;
  return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
}

function percentile(values: number[], p: number): number {
  const v = values.filter(isNum).sort((a, b) => a - b);
  if (!v.length) return NaN;
  const idx = Math.min(v.length - 1, Math.max(0, Math.round(p * (v.length - 1))));
  return v[idx];
}

const round = (v: number, dp = 3) => Math.round(v * 10 ** dp) / 10 ** dp;
const toNull = (v: number): number | null => (isNum(v) ? round(v, 4) : null);

/** Linear interpolation of NaN gaps of length <= maxGap that have finite values on both sides. */
function interpolateGaps(src: Float64Array, maxGap: number): { out: Float64Array; filled: Uint8Array } {
  const out = Float64Array.from(src);
  const filled = new Uint8Array(src.length);
  let i = 0;
  while (i < out.length) {
    if (isNum(out[i])) {
      i++;
      continue;
    }
    const gapStart = i;
    while (i < out.length && !isNum(out[i])) i++;
    const gapEnd = i; // exclusive
    const len = gapEnd - gapStart;
    if (gapStart > 0 && gapEnd < out.length && len <= maxGap) {
      const a = out[gapStart - 1];
      const b = out[gapEnd];
      for (let k = gapStart; k < gapEnd; k++) {
        out[k] = a + ((b - a) * (k - gapStart + 1)) / (len + 1);
        filled[k] = 1;
      }
    }
  }
  return { out, filled };
}

/** Centered NaN-aware median filter; NaN centers stay NaN. */
function medianFilter(src: Float64Array, win: number): Float64Array {
  const half = win >> 1;
  const out = new Float64Array(src.length);
  const buf: number[] = [];
  for (let i = 0; i < src.length; i++) {
    if (!isNum(src[i])) {
      out[i] = NaN;
      continue;
    }
    buf.length = 0;
    for (let k = Math.max(0, i - half); k <= Math.min(src.length - 1, i + half); k++) {
      if (isNum(src[k])) buf.push(src[k]);
    }
    out[i] = median(buf);
  }
  return out;
}

/** Centered NaN-aware moving average; NaN centers stay NaN. */
function movingAverage(src: Float64Array, win: number): Float64Array {
  const half = win >> 1;
  const out = new Float64Array(src.length);
  for (let i = 0; i < src.length; i++) {
    if (!isNum(src[i])) {
      out[i] = NaN;
      continue;
    }
    let sum = 0;
    let n = 0;
    for (let k = Math.max(0, i - half); k <= Math.min(src.length - 1, i + half); k++) {
      if (isNum(src[k])) {
        sum += src[k];
        n++;
      }
    }
    out[i] = sum / n;
  }
  return out;
}

/** Median spike rejection, then moving average (CLAUDE.md §3). */
export function smoothSeries(src: Float64Array, win = P.smoothingWindow): Float64Array {
  return movingAverage(medianFilter(src, win), win);
}

/** Angle at vertex b between rays b->a and b->c, in degrees [0, 180]. */
export function angleAtDeg(ax: number, ay: number, bx: number, by: number, cx: number, cy: number): number {
  const ux = ax - bx;
  const uy = ay - by;
  const vx = cx - bx;
  const vy = cy - by;
  const nu = Math.hypot(ux, uy);
  const nv = Math.hypot(vx, vy);
  if (!(nu > 0) || !(nv > 0)) return NaN;
  const cos = Math.min(1, Math.max(-1, (ux * vx + uy * vy) / (nu * nv)));
  return Math.acos(cos) * DEG;
}

/** Inclination of the shoulder->hip line relative to the horizontal floor, degrees [0, 90]. */
export function inclinationDeg(x1: number, y1: number, x2: number, y2: number): number {
  const dx = Math.abs(x2 - x1);
  const dy = Math.abs(y2 - y1);
  if (dx === 0 && dy === 0) return NaN;
  return Math.atan2(dy, dx) * DEG;
}

const PROV_RANK: Record<Provenance, number> = { observed: 0, estimated: 1, occluded: 2 };
function worstProvenance(list: Provenance[]): Provenance {
  let worst: Provenance = "observed";
  for (const p of list) if (PROV_RANK[p] > PROV_RANK[worst]) worst = p;
  return worst;
}

// ---------------------------------------------------------------------------
// Landmark tracks
// ---------------------------------------------------------------------------

interface Track {
  /** Smoothed pixel coordinates (NaN when unavailable). */
  x: Float64Array;
  y: Float64Array;
  /** Raw visibility per frame (0 when no pose). */
  vis: Float64Array;
  /** Provenance of the smoothed point per frame. */
  prov: Provenance[];
  /** Raw normalized y (for crop checks). */
  rawYNorm: Float64Array;
}

function buildTrack(frames: FrameTelemetry[], name: LandmarkName, W: number, H: number): Track {
  const n = frames.length;
  const rx = new Float64Array(n).fill(NaN);
  const ry = new Float64Array(n).fill(NaN);
  const vis = new Float64Array(n);
  const rawYNorm = new Float64Array(n).fill(NaN);
  const rawProv: (Provenance | null)[] = new Array(n).fill(null);

  for (let i = 0; i < n; i++) {
    const lm = frames[i].pose?.landmarks[name];
    if (!lm) continue;
    vis[i] = lm.visibility;
    rawYNorm[i] = lm.y;
    rawProv[i] = lm.provenance;
    // Occluded coordinates are model guesses with no visual support: keep them out of smoothing.
    if (lm.provenance !== "occluded") {
      rx[i] = lm.x * W;
      ry[i] = lm.y * H;
    }
  }

  const ix = interpolateGaps(rx, P.maxInterpolationGap);
  const iy = interpolateGaps(ry, P.maxInterpolationGap);
  const x = smoothSeries(ix.out);
  const y = smoothSeries(iy.out);

  const prov: Provenance[] = new Array(n);
  for (let i = 0; i < n; i++) {
    if (!isNum(x[i]) || !isNum(y[i])) prov[i] = "occluded";
    else if (rawProv[i] === "occluded") prov[i] = "occluded";
    else if (rawProv[i] === null || ix.filled[i] || iy.filled[i]) prov[i] = "estimated";
    else prov[i] = rawProv[i] as Provenance;
  }
  return { x, y, vis, prov, rawYNorm };
}

type NearPart = "ear" | "shoulder" | "elbow" | "wrist" | "hip" | "knee" | "ankle" | "heel" | "foot_index";
const NEAR_PARTS: NearPart[] = ["ear", "shoulder", "elbow", "wrist", "hip", "knee", "ankle", "heel", "foot_index"];
const sideName = (side: Side, part: NearPart) => `${side}_${part}` as LandmarkName;

// ---------------------------------------------------------------------------
// Facing + near side
// ---------------------------------------------------------------------------

function detectNearSide(frames: FrameTelemetry[]): Side {
  const parts: NearPart[] = ["shoulder", "hip", "knee", "ankle", "heel", "foot_index"];
  const score = { left: [] as number[], right: [] as number[] };
  const depth = { left: [] as number[], right: [] as number[] };
  for (const f of frames) {
    const lm = f.pose?.landmarks;
    if (!lm) continue;
    for (const side of ["left", "right"] as const) {
      for (const part of parts) {
        const p = lm[sideName(side, part)];
        score[side].push(p.visibility);
        if (p.z !== undefined) depth[side].push(p.z);
      }
    }
  }
  const mean = (a: number[]) => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : 0);
  const diff = mean(score.left) - mean(score.right);
  if (Math.abs(diff) >= 0.03) return diff > 0 ? "left" : "right";
  // Tie-break: MediaPipe z is smaller (more negative) for points nearer the camera.
  return median(depth.left) <= median(depth.right) ? "left" : "right";
}

function detectFacing(frames: FrameTelemetry[], side: Side): { facing: Facing; confidence: number } {
  let right = 0;
  let total = 0;
  for (const f of frames) {
    const lm = f.pose?.landmarks;
    if (!lm) continue;
    const heel = lm[sideName(side, "heel")];
    const toe = lm[sideName(side, "foot_index")];
    if (heel.provenance === "observed" && toe.provenance === "observed" && toe.x !== heel.x) {
      total++;
      if (toe.x > heel.x) right++;
    }
    const ear = lm[sideName(side, "ear")];
    const nose = lm.nose;
    if (ear.provenance === "observed" && nose.provenance === "observed" && nose.x !== ear.x) {
      total++;
      if (nose.x > ear.x) right++;
    }
  }
  if (!total) return { facing: "screen_right", confidence: 0 };
  const share = right / total;
  return {
    facing: share >= 0.5 ? "screen_right" : "screen_left",
    confidence: round(Math.abs(share - 0.5) * 2, 3),
  };
}

// ---------------------------------------------------------------------------
// Measurement helper
// ---------------------------------------------------------------------------

function measured(
  value: number,
  unit: MeasurementUnit,
  provs: Provenance[],
  vis: number[],
  frame: number | null,
  note?: string,
): MeasuredValue {
  let provenance = worstProvenance(provs);
  if (!isNum(value)) provenance = "occluded";
  const confidence = vis.length ? Math.min(1, Math.max(0, Math.min(...vis))) : 0;
  return {
    value: provenance === "occluded" ? null : round(value, 4),
    unit,
    provenance,
    confidence: round(confidence, 3),
    frame_index: frame,
    ...(note ? { note } : {}),
  };
}

function unavailable(unit: MeasurementUnit, note: string, frame: number | null = null): MeasuredValue {
  return { value: null, unit, provenance: "occluded", confidence: 0, frame_index: frame, note };
}

// ---------------------------------------------------------------------------
// Main analysis
// ---------------------------------------------------------------------------

interface RepWindow {
  start: number;
  end: number;
  incomplete: boolean;
}

export interface AnalyzeOptions {
  /** Why frame.bar is empty (shown in bar measurement notes when the bar was not tracked). */
  barUnavailableNote?: string;
}

export function analyzeKinematics(
  meta: VideoMeta,
  frames: FrameTelemetry[],
  opts: AnalyzeOptions = {},
): KinematicsResult {
  const n = frames.length;
  const W = meta.width_px;
  const H = meta.height_px;
  const fps = meta.sample_fps;
  const issues: KinematicsIssue[] = [];

  // --- Pose coverage gate ---------------------------------------------------
  const poseFrames = frames.filter((f) => f.pose !== null).length;
  const poseCoverage = n ? poseFrames / n : 0;
  if (poseFrames === 0 || poseCoverage < P.minPoseCoverage) {
    throw new PipelineError(
      "no_person_detected",
      poseFrames === 0
        ? "We couldn't find a person in this video."
        : "We could only see a person in a small part of this video, so we can't analyze it reliably.",
      "Film from the side with your whole body (head to feet) in frame for the entire set, in good lighting.",
    );
  }

  // --- Side, facing ---------------------------------------------------------
  const side = detectNearSide(frames);
  const { facing, confidence: facingConfidence } = detectFacing(frames, side);
  const fwd = facing === "screen_right" ? 1 : -1;
  if (facingConfidence < 0.5) {
    issues.push({
      code: "facing_uncertain",
      severity: "warning",
      message:
        "We couldn't clearly tell which way you're facing, so forward/backward measurements (knee and bar position) are less certain.",
    });
  }

  // --- Tracks ---------------------------------------------------------------
  const near = Object.fromEntries(
    NEAR_PARTS.map((part) => [part, buildTrack(frames, sideName(side, part), W, H)]),
  ) as Record<NearPart, Track>;
  const nose = buildTrack(frames, "nose", W, H);

  // --- Scales ---------------------------------------------------------------
  const femurSamples: number[] = [];
  const shoeSamples: number[] = [];
  const torsoSamples: number[] = [];
  const obliqueSamples: number[] = [];
  for (let i = 0; i < n; i++) {
    const lm = frames[i].pose?.landmarks;
    if (!lm) continue;
    const hip = lm[sideName(side, "hip")];
    const knee = lm[sideName(side, "knee")];
    const heel = lm[sideName(side, "heel")];
    const toe = lm[sideName(side, "foot_index")];
    if (hip.provenance === "observed" && knee.provenance === "observed") {
      femurSamples.push(Math.hypot((hip.x - knee.x) * W, (hip.y - knee.y) * H));
    }
    if (heel.provenance === "observed" && toe.provenance === "observed") {
      shoeSamples.push(Math.hypot((heel.x - toe.x) * W, (heel.y - toe.y) * H));
    }
    const ls = lm.left_shoulder;
    const rs = lm.right_shoulder;
    const lh = lm.left_hip;
    const rh = lm.right_hip;
    const torso = Math.hypot(
      ((ls.x + rs.x) / 2 - (lh.x + rh.x) / 2) * W,
      ((ls.y + rs.y) / 2 - (lh.y + rh.y) / 2) * H,
    );
    if (torso > 0) {
      torsoSamples.push(torso);
      obliqueSamples.push((Math.abs(ls.x - rs.x) * W) / torso);
    }
  }
  let femurLen = median(femurSamples);
  if (!isNum(femurLen)) {
    // Fall back to smoothed (possibly estimated) points.
    const s: number[] = [];
    for (let i = 0; i < n; i++) s.push(Math.hypot(near.hip.x[i] - near.knee.x[i], near.hip.y[i] - near.knee.y[i]));
    femurLen = median(s);
  }
  if (!isNum(femurLen) || femurLen <= 0) {
    throw new PipelineError(
      "no_person_detected",
      "We couldn't track your hips and knees clearly enough to measure the squat.",
      "Film from the side with your hips and knees unobstructed by plates, rack uprights or bystanders.",
    );
  }
  const shoeLen = median(shoeSamples);
  const shoeLenPx = isNum(shoeLen) && shoeLen > 0 ? shoeLen : null;
  const torsoLen = median(torsoSamples);

  // --- Camera quality: oblique ---------------------------------------------
  const obliqueRatio = isNum(median(obliqueSamples)) ? median(obliqueSamples) : 0;
  const isOblique = obliqueRatio > P.obliqueRatioMax;
  if (isOblique) {
    issues.push({
      code: "oblique_camera",
      severity: "warning",
      message: `The camera looks angled rather than side-on (shoulder spread is ${Math.round(
        obliqueRatio * 100,
      )}% of torso length). Angles and depth from an oblique view are distorted, so treat these measurements with caution — for best results film exactly side-on at hip height.`,
    });
  }

  // --- Camera quality: feet -------------------------------------------------
  const footParts: NearPart[] = ["ankle", "heel", "foot_index"];
  const feetOk = new Uint8Array(n);
  let feetOkCount = 0;
  for (let i = 0; i < n; i++) {
    const lm = frames[i].pose?.landmarks;
    if (!lm) continue;
    const ok = footParts.every((part) => {
      const p = lm[sideName(side, part)];
      return p.y <= P.feetCroppedY && p.visibility >= LANDMARK_VISIBILITY_THRESHOLD;
    });
    if (ok) {
      feetOk[i] = 1;
      feetOkCount++;
    }
  }
  const feetVisibleFraction = feetOkCount / poseFrames;
  const feetVisible = feetVisibleFraction >= P.feetVisibleMinFraction;
  if (!feetVisible) {
    issues.push({
      code: "feet_cropped",
      severity: "warning",
      message: `Your feet are cut off or hard to see in ${Math.round(
        (1 - feetVisibleFraction) * 100,
      )}% of the video. Foot contact, knee-over-toe and mid-foot balance checks may not be possible.`,
    });
  }
  // --- Activity gate: legs out of frame ---------------------------------------
  // Only when BOTH the near knee is mostly invisible AND the feet are mostly cropped.
  // Cropped feet alone (knees visible) must still proceed — those criteria become cannot_assess.
  {
    let kneeHidden = 0;
    for (let i = 0; i < n; i++) {
      const lm = frames[i].pose?.landmarks;
      if (!lm) continue;
      if (lm[sideName(side, "knee")].visibility < LANDMARK_VISIBILITY_THRESHOLD) kneeHidden++;
    }
    const kneeHiddenFraction = kneeHidden / poseFrames;
    const feetHiddenFraction = 1 - feetVisibleFraction;
    if (kneeHiddenFraction > P.legsOutOfFrameFraction && feetHiddenFraction > P.legsOutOfFrameFraction) {
      throw new PipelineError(
        "no_reps_detected",
        "Your legs and knees are out of frame, so we can't verify any squat repetitions.",
        `Your knees were hard to see in ${Math.round(kneeHiddenFraction * 100)}% of the video and your feet in ${Math.round(
          feetHiddenFraction * 100,
        )}%. Film from the side with your full body (head to feet) in frame for the entire set.`,
      );
    }
  }

  if (poseCoverage < 0.9) {
    issues.push({
      code: "low_pose_coverage",
      severity: "info",
      message: `A person was detected in ${Math.round(poseCoverage * 100)}% of frames; gaps were bridged only when short.`,
    });
  }

  // --- Angles & depth series -------------------------------------------------
  const hipAngle = new Float64Array(n);
  const kneeAngle = new Float64Array(n);
  const backAngle = new Float64Array(n);
  const sh = near.shoulder;
  const hp = near.hip;
  const kn = near.knee;
  const an = near.ankle;
  for (let i = 0; i < n; i++) {
    // hip_angle: torso (shoulder->hip) vs femur (hip->knee), vertex at hip
    hipAngle[i] = angleAtDeg(sh.x[i], sh.y[i], hp.x[i], hp.y[i], kn.x[i], kn.y[i]);
    // knee_angle: femur (hip->knee) vs tibia (knee->ankle), vertex at knee
    kneeAngle[i] = angleAtDeg(hp.x[i], hp.y[i], kn.x[i], kn.y[i], an.x[i], an.y[i]);
    // back_angle: torso line vs horizontal floor
    backAngle[i] = inclinationDeg(sh.x[i], sh.y[i], hp.x[i], hp.y[i]);
  }

  // Frames where the torso line rests on observed (not estimated/occluded) shoulder and hip points.
  const torsoObserved = (i: number) => sh.prov[i] === "observed" && hp.prov[i] === "observed";

  // --- Activity gate: never stands upright (horizontal floor exercise) -------
  {
    const observedBack: number[] = [];
    for (let i = 0; i < n; i++) if (torsoObserved(i) && isNum(backAngle[i])) observedBack.push(backAngle[i]);
    const p90Back = percentile(observedBack, P.uprightPercentile);
    // With no observed torso frames we can't tell; later gates (rep detection) still apply.
    if (isNum(p90Back) && p90Back < P.uprightBackAngleMin) {
      throw new PipelineError(
        "no_reps_detected",
        "This video does not appear to show a standing squat.",
        "The person stays nearly horizontal (for example, a floor exercise like push-ups). Upload a side-view video of a standing barbell squat with your full body in frame.",
      );
    }
  }

  const standingHipY = percentile(Array.from(hp.y), P.standingPercentile);
  const depth = new Float64Array(n);
  for (let i = 0; i < n; i++) depth[i] = (hp.y[i] - standingHipY) / femurLen;

  // Heel (fallback ankle) horizontal position for step / walkout detection.
  const footX = new Float64Array(n);
  for (let i = 0; i < n; i++) footX[i] = isNum(near.heel.x[i]) ? near.heel.x[i] : near.ankle.x[i];
  const footTravel = (a: number, b: number): number => {
    let lo = Infinity;
    let hi = -Infinity;
    for (let i = Math.max(0, a); i <= Math.min(n - 1, b); i++) {
      if (!isNum(footX[i])) continue;
      lo = Math.min(lo, footX[i]);
      hi = Math.max(hi, footX[i]);
    }
    return hi >= lo ? (hi - lo) / femurLen : NaN;
  };

  // --- Hysteresis state machine ----------------------------------------------
  // STANDING -> DESCENDING -> BOTTOM -> ASCENDING -> STANDING
  const windows: RepWindow[] = [];
  const rejected: RejectedCandidate[] = [];
  type State = "STANDING" | "DESCENDING" | "BOTTOM" | "ASCENDING";
  let state: State = "STANDING";
  let candStart = 0;
  let maxD = -Infinity;

  const backtrackToTop = (from: number, floor: number): number => {
    let j = from;
    while (j - 1 >= floor && isNum(depth[j - 1]) && depth[j - 1] <= depth[j]) j--;
    return j;
  };

  for (let i = 0; i < n; i++) {
    const d = depth[i];
    if (!isNum(d)) continue;
    switch (state) {
      case "STANDING":
        if (d > P.repEnterDepth) {
          state = "DESCENDING";
          candStart = backtrackToTop(i, windows.length ? windows[windows.length - 1].end : 0);
          maxD = d;
        }
        break;
      case "DESCENDING": {
        if (d > maxD) maxD = d;
        if (d <= P.repEnterDepth) {
          rejected.push({
            start_frame: candStart,
            end_frame: i,
            reason: `shallow dip (hip dropped ${round(maxD, 2)} femur lengths; a rep needs ${P.repMinDepth})`,
          });
          state = "STANDING";
          break;
        }
        const prev = i > 0 && isNum(depth[i - 1]) ? depth[i - 1] : d;
        if (maxD >= P.repMinDepth && d <= prev) state = "BOTTOM";
        break;
      }
      case "BOTTOM":
        if (d > maxD) maxD = d;
        else if (d < maxD - P.ascentHysteresis) state = "ASCENDING";
        break;
      case "ASCENDING":
        if (d > maxD) {
          maxD = d;
          state = "BOTTOM";
        } else if (d <= P.repEnterDepth) {
          // Extend to the local top after crossing back into standing range.
          let end = i;
          while (end + 1 < n && isNum(depth[end + 1]) && depth[end + 1] < depth[end] && depth[end + 1] <= P.repEnterDepth) end++;
          windows.push({ start: candStart, end, incomplete: false });
          state = "STANDING";
          i = end;
        }
        break;
    }
  }
  if (state === "ASCENDING" || state === "BOTTOM") {
    // Clip ended mid-rep: keep it only if the lifter clearly came back up.
    let lastFinite = n - 1;
    while (lastFinite > candStart && !isNum(depth[lastFinite])) lastFinite--;
    const recovered = maxD - depth[lastFinite];
    if (state === "ASCENDING" && recovered >= 0.5 * maxD) {
      windows.push({ start: candStart, end: lastFinite, incomplete: true });
    } else {
      rejected.push({ start_frame: candStart, end_frame: lastFinite, reason: "clip ended before the rep was completed" });
    }
  }

  // Squat-mechanics checks on a candidate window. Each returns NaN when unmeasurable, in which
  // case the check is skipped (conservative: missing data never rejects a rep by itself).
  const standingBackAngle = (w: RepWindow): number => {
    const top = [w.start, w.start + 1, w.start + 2, w.end - 2, w.end - 1, w.end].filter(
      (i, k, arr) => i >= w.start && i <= w.end && arr.indexOf(i) === k && torsoObserved(i) && isNum(backAngle[i]),
    );
    return median(top.map((i) => backAngle[i]));
  };
  const minObservedHipAngle = (w: RepWindow): number => {
    let min = Infinity;
    for (let i = w.start; i <= w.end; i++) {
      if (!torsoObserved(i) || kn.prov[i] !== "observed" || !isNum(hipAngle[i])) continue;
      min = Math.min(min, hipAngle[i]);
    }
    return isFinite(min) ? min : NaN;
  };

  // Reject steps / walkout dips, implausibly fast "reps", and non-squat motion.
  const accepted: RepWindow[] = [];
  for (const w of windows) {
    const travel = footTravel(w.start, w.end);
    const durationSec = (w.end - w.start) / fps;
    const standBack = standingBackAngle(w);
    const minHip = minObservedHipAngle(w);
    if (isNum(standBack) && standBack < P.repStandingBackAngleMin) {
      rejected.push({
        start_frame: w.start,
        end_frame: w.end,
        reason: `torso was not upright at the start/end (${round(standBack, 1)}° from horizontal) — not a standing squat`,
      });
    } else if (isNum(minHip) && minHip >= P.repMaxMinHipAngle) {
      rejected.push({
        start_frame: w.start,
        end_frame: w.end,
        reason: `the hips never bent (smallest hip angle ${round(minHip, 1)}°) — straight-body up-and-down motion, not a squat`,
      });
    } else if (isNum(travel) && travel > P.maxFootTravelInRep) {
      rejected.push({
        start_frame: w.start,
        end_frame: w.end,
        reason: `feet moved ${round(travel, 2)} femur lengths horizontally (stepping, e.g. walkout or re-rack — not a rep)`,
      });
    } else if (durationSec < P.minRepDurationSec) {
      rejected.push({ start_frame: w.start, end_frame: w.end, reason: `too brief (${round(durationSec, 2)} s) to be a rep` });
    } else {
      accepted.push(w);
    }
  }
  for (const r of rejected) {
    issues.push({
      code: "rep_rejected",
      severity: "info",
      message: `Ignored movement at ${round(r.start_frame / fps, 2)}–${round(r.end_frame / fps, 2)} s: ${r.reason}.`,
    });
  }
  if (accepted.some((w) => w.incomplete)) {
    issues.push({
      code: "incomplete_last_rep",
      severity: "info",
      message: "The video ends before the last rep fully locks out; that rep was measured up to the final frame.",
    });
  }

  // --- Walkout / re-rack translation outside reps ----------------------------
  let walkStart: FootTravel | null = null;
  let walkEnd: FootTravel | null = null;
  {
    const firstStart = accepted.length ? accepted[0].start : n - 1;
    const lastEnd = accepted.length ? accepted[accepted.length - 1].end : 0;
    if (firstStart > 0) {
      const t = footTravel(0, firstStart);
      if (isNum(t)) walkStart = { detected: t > P.walkoutTravel, start_frame: 0, end_frame: firstStart, travel_femur_lengths: round(t, 3) };
    }
    if (lastEnd < n - 1 && accepted.length) {
      const t = footTravel(lastEnd, n - 1);
      if (isNum(t)) walkEnd = { detected: t > P.walkoutTravel, start_frame: lastEnd, end_frame: n - 1, travel_femur_lengths: round(t, 3) };
    }
    if (walkStart?.detected) {
      issues.push({
        code: "walkout_detected",
        severity: "info",
        message: `Foot stepping detected before the first rep (0–${round(firstStart / fps, 1)} s) — likely the unrack/walkout. It was excluded from rep detection.`,
      });
    }
    if (walkEnd?.detected) {
      issues.push({
        code: "rerack_detected",
        severity: "info",
        message: `Foot stepping detected after the last rep (${round(lastEnd / fps, 1)} s onward) — likely the re-rack walk. It was excluded from rep detection.`,
      });
    }
  }

  // Stationary camera proxy: the planted foot should not drift across the set.
  let stationaryCamera = false;
  if (accepted.length) {
    const t = footTravel(accepted[0].start, accepted[accepted.length - 1].end);
    stationaryCamera = isNum(t) && t <= P.maxFootTravelInRep;
    if (isNum(t) && !stationaryCamera) {
      issues.push({
        code: "camera_motion_suspected",
        severity: "warning",
        message:
          "Your planted foot appears to shift across the set — either the camera moved or you stepped between reps. Bar-path measurements need a fixed camera.",
      });
    }
  }

  // --- Per-rep measurements --------------------------------------------------
  const phase: Phase[] = frames.map((f) => (f.pose ? "STANDING" : "NO_POSE"));
  const repOf: (number | null)[] = new Array(n).fill(null);
  const reps: RepKinematics[] = [];
  const sec = (i: number) => frames[i].timestamp_sec;
  const nearVisAt = (i: number): Partial<Record<LandmarkName, number>> => {
    const lm = frames[i].pose?.landmarks;
    const out: Partial<Record<LandmarkName, number>> = {};
    if (!lm) return out;
    for (const part of NEAR_PARTS) out[sideName(side, part)] = round(lm[sideName(side, part)].visibility, 3);
    out.nose = round(lm.nose.visibility, 3);
    return out;
  };

  accepted.forEach((w, idx) => {
    const repNumber = idx + 1;
    const { start: s, end: e } = w;

    // Bottom = lowest hip point.
    let b = s;
    for (let i = s; i <= e; i++) if (isNum(depth[i]) && (!isNum(depth[b]) || depth[i] > depth[b])) b = i;
    const dMax = depth[b];

    // Dwell window = contiguous frames within bottomBand of the lowest point.
    let dwellStart = b;
    let dwellEnd = b;
    while (dwellStart - 1 >= s && isNum(depth[dwellStart - 1]) && depth[dwellStart - 1] >= dMax - P.bottomBand) dwellStart--;
    while (dwellEnd + 1 <= e && isNum(depth[dwellEnd + 1]) && depth[dwellEnd + 1] >= dMax - P.bottomBand) dwellEnd++;

    // Early ascent = first frame after the dwell that recovered 25% of the ascent range.
    const dEnd = isNum(depth[e]) ? depth[e] : 0;
    const target = dMax - P.earlyAscentRecovery * (dMax - dEnd);
    let ea = e;
    for (let i = dwellEnd + 1; i <= e; i++) {
      if (isNum(depth[i]) && depth[i] <= target) {
        ea = i;
        break;
      }
    }
    if (ea < b) ea = b;

    for (let i = s; i <= e; i++) {
      repOf[i] = repNumber;
      if (!frames[i].pose) continue;
      phase[i] = i < dwellStart ? "DESCENDING" : i <= dwellEnd ? "BOTTOM" : "ASCENDING";
    }

    const pv = (t: Track, i: number) => t.prov[i];
    const vv = (t: Track, i: number) => t.vis[i];

    // Canonical angles at bottom
    const hipAngleM = measured(hipAngle[b], "deg", [pv(sh, b), pv(hp, b), pv(kn, b)], [vv(sh, b), vv(hp, b), vv(kn, b)], b,
      "Angle between torso (shoulder→hip) and femur (hip→knee) at the lowest hip point.");
    const kneeAngleM = measured(kneeAngle[b], "deg", [pv(hp, b), pv(kn, b), pv(an, b)], [vv(hp, b), vv(kn, b), vv(an, b)], b,
      "Angle between femur (hip→knee) and tibia (knee→ankle) at the lowest hip point.");
    const backAngleM = measured(backAngle[b], "deg", [pv(sh, b), pv(hp, b)], [vv(sh, b), vv(hp, b)], b,
      "Inclination of the shoulder→hip line above image horizontal (0° = flat, 90° = upright). Camera roll shifts this value.");

    // Depth: hip joint vs knee joint, normalized by femur length (positive = hip below knee).
    const hipBelowKnee = measured(
      (hp.y[b] - kn.y[b]) / femurLen,
      "femur_lengths",
      [pv(hp, b), pv(kn, b)],
      [vv(hp, b), vv(kn, b)],
      b,
      "Vertical offset of the pose hip-joint centre below the knee-joint centre. Pose landmarks approximate joint centres, not the shorts crease (Point B) or top of the patella (Point A) the manual uses, so inspect the bottom keyframe near zero.",
    );

    const dwellProvs: Provenance[] = [];
    const dwellVis: number[] = [];
    for (let i = dwellStart; i <= dwellEnd; i++) {
      dwellProvs.push(hp.prov[i]);
      dwellVis.push(hp.vis[i]);
    }
    const bottomDwell = measured(
      (dwellEnd - dwellStart) / fps,
      "sec",
      dwellProvs,
      dwellVis,
      b,
      `Time the hip stayed within ${P.bottomBand} femur lengths of its lowest point (${dwellEnd - dwellStart + 1} sampled frame${dwellEnd === dwellStart ? "" : "s"}). At ${fps} fps the resolution is ±${round(1 / fps, 3)} s.`,
    );

    // Knee vs toe (horizontal, along facing direction)
    const toe = near.foot_index;
    const kneeToe = shoeLenPx
      ? measured(
          ((kn.x[b] - toe.x[b]) * fwd) / shoeLenPx,
          "shoe_lengths",
          [pv(kn, b), pv(toe, b), facingConfidence < 0.5 ? "estimated" : "observed"],
          [vv(kn, b), vv(toe, b)],
          b,
          "Horizontal knee-centre position relative to the toe tip at the bottom (positive = knee in front of toe), in shoe lengths.",
        )
      : unavailable("shoe_lengths", "Heel and toe were never both clearly visible, so shoe length (the scale) is unknown.", b);

    // Heel / toe lift relative to the rep's own standing baseline, sustained over 2 consecutive frames.
    const footLift = (t: Track, label: string): MeasuredValue => {
      if (!shoeLenPx) return unavailable("shoe_lengths", `Shoe length unknown; ${label} lift not measured.`);
      const baseIdx = [s, s + 1, s + 2, e - 2, e - 1, e].filter((i) => i >= s && i <= e && t.prov[i] === "observed");
      const baseline = median(baseIdx.map((i) => t.y[i]));
      if (!isNum(baseline)) return unavailable("shoe_lengths", `${label} not clearly visible while standing at the start/end of this rep.`);
      let best = -Infinity;
      let bestI: number | null = null;
      let observedCount = 0;
      const repLen = e - s + 1;
      for (let i = s; i <= e; i++) {
        if (t.prov[i] === "observed") observedCount++;
        if (i === e) break;
        if (t.prov[i] !== "observed" || t.prov[i + 1] !== "observed") continue;
        const sustained = Math.min(baseline - t.y[i], baseline - t.y[i + 1]) / shoeLenPx;
        if (sustained > best) {
          best = sustained;
          bestI = i;
        }
      }
      const coverage = observedCount / repLen;
      if (bestI === null || coverage < 0.5) {
        return unavailable("shoe_lengths", `${label} visible in only ${Math.round(coverage * 100)}% of this rep's frames.`);
      }
      return {
        value: round(best, 4),
        unit: "shoe_lengths",
        provenance: coverage >= P.observedCoverage ? "observed" : "estimated",
        confidence: round(coverage, 3),
        frame_index: bestI,
        note: `Largest rise above the rep's standing ${label.toLowerCase()} height held for ≥2 consecutive frames (positive = lifted). ${label} visible in ${Math.round(coverage * 100)}% of rep frames.`,
      };
    };

    // Early ascent: torso angle change, hip vertical speed, hip forward shift
    const backChange = measured(
      backAngle[ea] - backAngle[b],
      "deg",
      [pv(sh, b), pv(hp, b), pv(sh, ea), pv(hp, ea)],
      [vv(sh, b), vv(hp, b), vv(sh, ea), vv(hp, ea)],
      ea,
      `Back-angle change from the bottom (${round(sec(b), 2)} s) to early ascent (${round(sec(ea), 2)} s); positive = torso more upright, negative = torso tipping forward.`,
    );
    const ascentFrom = ea > dwellEnd ? dwellEnd : b;
    const dt = (ea - ascentFrom) / fps;
    const hipVel =
      dt > 0
        ? measured(
            (hp.y[ascentFrom] - hp.y[ea]) / femurLen / dt,
            "femur_lengths_per_sec",
            [pv(hp, ascentFrom), pv(hp, ea)],
            [vv(hp, ascentFrom), vv(hp, ea)],
            ea,
            "Average upward hip speed from leaving the bottom to early ascent (positive = rising).",
          )
        : unavailable("femur_lengths_per_sec", "Early ascent coincided with the bottom frame; speed not measurable at this sampling rate.", ea);
    const hipShift = measured(
      ((hp.x[ea] - hp.x[b]) * fwd) / femurLen,
      "femur_lengths",
      [pv(hp, b), pv(hp, ea), facingConfidence < 0.5 ? "estimated" : "observed"],
      [vv(hp, b), vv(hp, ea)],
      ea,
      "Horizontal hip travel from bottom to early ascent (positive = hips moving toward the toes / forward).",
    );

    // Head pitch: ear->nose direction vs horizontal-forward (positive = nose above ear, i.e. chin up).
    const ear = near.ear;
    const ex = (nose.x[b] - ear.x[b]) * fwd;
    const ey = ear.y[b] - nose.y[b];
    const pitch = ex === 0 && ey === 0 ? NaN : Math.atan2(ey, ex) * DEG;
    const neckDev = angleAtDeg(hp.x[b], hp.y[b], sh.x[b], sh.y[b], ear.x[b], ear.y[b]);
    const headPitch = measured(
      pitch,
      "deg",
      [pv(ear, b), pv(nose, b)],
      [vv(ear, b), vv(nose, b)],
      b,
      `Ear→nose line relative to horizontal in the facing direction (positive = chin raised, negative = chin down).${
        isNum(neckDev) ? ` Hip–shoulder–ear angle: ${round(neckDev, 1)}° (180° = head in line with torso).` : ""
      } Gaze direction itself cannot be measured.`,
    );

    // Bar metrics (populated once the bar tracker fills frame.bar).
    const barMetrics = computeBarMetrics(frames, s, b, e, near.heel, toe, fwd, W, shoeLenPx, opts.barUnavailableNote);

    reps.push({
      rep_number: repNumber,
      start_frame: s,
      bottom_frame: b,
      end_frame: e,
      start_sec: sec(s),
      bottom_sec: sec(b),
      end_sec: sec(e),
      hip_angle_at_bottom: hipAngleM,
      knee_angle_at_bottom: kneeAngleM,
      back_angle_at_bottom: backAngleM,
      hip_below_knee_at_bottom: hipBelowKnee,
      bottom_dwell: bottomDwell,
      bar_max_offset_from_midfoot: barMetrics.maxOffset,
      bar_horizontal_range: barMetrics.range,
      bar_tracking_coverage: barMetrics.coverage,
      bar_horizontal_drift_ascent: barMetrics.ascentDrift,
      knee_forward_of_toe_at_bottom: kneeToe,
      heel_lift_max: footLift(near.heel, "Heel"),
      toe_lift_max: footLift(toe, "Toe"),
      early_ascent_frame: ea,
      back_angle_change_early_ascent: backChange,
      hip_vertical_velocity_early_ascent: hipVel,
      hip_forward_shift_early_ascent: hipShift,
      head_pitch_at_bottom: headPitch,
      visibility_at_bottom: nearVisAt(b),
    });
  });

  if (!reps.length) {
    const hints: string[] = [];
    if (isOblique) hints.push("the camera appears angled rather than side-on");
    if (!feetVisible) hints.push("your feet are cropped or hard to see");
    if (rejected.length) hints.push(`${rejected.length} movement${rejected.length > 1 ? "s were" : " was"} too shallow, involved stepping, or didn't look like a squat`);
    throw new PipelineError(
      "no_reps_detected",
      "We didn't find any complete squat reps in this video.",
      hints.length
        ? `Possible causes: ${hints.join("; ")}. Film a side-on view of a full set with your whole body in frame.`
        : "Make sure the clip shows at least one full squat (standing → bottom → standing) filmed from the side.",
    );
  }

  return {
    near_side: side,
    facing,
    facing_confidence: facingConfidence,
    camera: {
      oblique_ratio: round(obliqueRatio, 4),
      is_oblique: isOblique,
      feet_visible: feetVisible,
      stationary_camera: stationaryCamera,
    },
    pose_coverage: round(poseCoverage, 4),
    feet_visible_fraction: round(feetVisibleFraction, 4),
    scale: {
      femur_len_px: round(femurLen, 2),
      shoe_len_px: shoeLenPx === null ? null : round(shoeLenPx, 2),
      torso_len_px: round(isNum(torsoLen) ? torsoLen : 0, 2),
    },
    standing_hip_y_px: round(standingHipY, 2),
    reps,
    rejected_candidates: rejected,
    walkout: { start: walkStart, end: walkEnd },
    bar_standing_shoulder_offset: computeStandingBarShoulderOffset(
      frames,
      accepted,
      sh,
      fwd,
      W,
      isNum(torsoLen) && torsoLen > 0 ? torsoLen : null,
      facingConfidence,
      opts.barUnavailableNote,
    ),
    series: {
      depth: Array.from(depth, toNull),
      hip_angle: Array.from(hipAngle, toNull),
      knee_angle: Array.from(kneeAngle, toNull),
      back_angle: Array.from(backAngle, toNull),
      phase,
      rep: repOf,
    },
    issues,
  };
}

// ---------------------------------------------------------------------------
// Bar metrics (consumes frame.bar written by the bar tracker)
// ---------------------------------------------------------------------------

interface BarMetrics {
  maxOffset: MeasuredValue;
  range: MeasuredValue;
  coverage: MeasuredValue;
  ascentDrift: MeasuredValue;
}

const BAR_NOT_TRACKED_NOTE = "Bar path was not tracked for this video.";

function computeBarMetrics(
  frames: FrameTelemetry[],
  s: number,
  b: number,
  e: number,
  heel: Track,
  toe: Track,
  fwd: number,
  W: number,
  shoeLenPx: number | null,
  unavailableNote = BAR_NOT_TRACKED_NOTE,
): BarMetrics {
  const repLen = e - s + 1;
  let observed = 0;
  let anyBar = false;
  const xs: number[] = [];
  const idx: number[] = [];
  for (let i = s; i <= e; i++) {
    const bar = frames[i].bar;
    if (!bar) continue;
    anyBar = true;
    if (bar.provenance === "observed") {
      observed++;
      xs.push(bar.x * W);
      idx.push(i);
    }
  }
  if (!anyBar) {
    return {
      maxOffset: unavailable("shoe_lengths", unavailableNote),
      range: unavailable("shoe_lengths", unavailableNote),
      coverage: unavailable("fraction", unavailableNote),
      ascentDrift: unavailable("shoe_lengths", unavailableNote, b),
    };
  }
  const cov = observed / repLen;
  const coverage: MeasuredValue = {
    value: round(cov, 4),
    unit: "fraction",
    provenance: "observed",
    confidence: 1,
    frame_index: null,
    note: `${observed} of ${repLen} rep frames have a confidently tracked bar position.`,
  };
  const covProv: Provenance = cov >= P.observedCoverage ? "observed" : "estimated";
  if (!shoeLenPx || !xs.length) {
    const note = !shoeLenPx ? "Shoe length unknown, so bar travel cannot be scaled." : "No confidently tracked bar frames in this rep.";
    return {
      maxOffset: unavailable("shoe_lengths", note),
      range: unavailable("shoe_lengths", note),
      coverage,
      ascentDrift: unavailable("shoe_lengths", note, b),
    };
  }

  const range: MeasuredValue = {
    value: round((Math.max(...xs) - Math.min(...xs)) / shoeLenPx, 4),
    unit: "shoe_lengths",
    provenance: covProv,
    confidence: round(cov, 3),
    frame_index: null,
    note: "Horizontal extent of the tracked bar path over the rep, in shoe lengths.",
  };

  // Ascent drift: bar x relative to its position at the bottom, from bottom to lockout.
  let ascentDrift: MeasuredValue;
  {
    let baseK = -1;
    for (let k = 0; k < idx.length; k++) {
      if (Math.abs(idx[k] - b) <= 2 && (baseK < 0 || Math.abs(idx[k] - b) < Math.abs(idx[baseK] - b))) baseK = k;
    }
    if (baseK < 0) {
      ascentDrift = unavailable("shoe_lengths", "Bar not confidently tracked at the bottom of this rep; ascent drift not measured.", b);
    } else {
      let bestOff = 0;
      let bestFrame = idx[baseK];
      let ascObserved = 0;
      for (let k = 0; k < idx.length; k++) {
        if (idx[k] < b) continue;
        ascObserved++;
        const off = ((xs[k] - xs[baseK]) * fwd) / shoeLenPx;
        if (Math.abs(off) > Math.abs(bestOff)) {
          bestOff = off;
          bestFrame = idx[k];
        }
      }
      const ascCov = ascObserved / Math.max(1, e - b + 1);
      ascentDrift = {
        value: round(bestOff, 4),
        unit: "shoe_lengths",
        provenance: ascCov >= P.observedCoverage ? "observed" : "estimated",
        confidence: round(ascCov, 3),
        frame_index: bestFrame,
        note: `Largest horizontal bar travel between the bottom (${round(frames[idx[baseK]].timestamp_sec, 2)} s) and lockout, relative to the bar's bottom position (positive = toward the toes), in shoe lengths. Bar confidently tracked in ${Math.round(ascCov * 100)}% of ascent frames.`,
      };
    }
  }

  // Midfoot = halfway between heel and toe, taken as the rep median (feet are planted).
  const mids: number[] = [];
  for (let i = s; i <= e; i++) {
    if (heel.prov[i] === "observed" && toe.prov[i] === "observed") mids.push((heel.x[i] + toe.x[i]) / 2);
  }
  const midfoot = median(mids);
  if (!isNum(midfoot)) {
    return {
      maxOffset: unavailable("shoe_lengths", "Heel and toe not clearly visible during this rep; mid-foot position unknown."),
      range,
      coverage,
      ascentDrift,
    };
  }
  let best = 0;
  let bestI = idx[0];
  for (let k = 0; k < xs.length; k++) {
    const off = ((xs[k] - midfoot) * fwd) / shoeLenPx;
    if (Math.abs(off) > Math.abs(best)) {
      best = off;
      bestI = idx[k];
    }
  }
  return {
    maxOffset: {
      value: round(best, 4),
      unit: "shoe_lengths",
      provenance: mids.length / repLen >= P.observedCoverage ? covProv : "estimated",
      confidence: round(Math.min(cov, mids.length / repLen), 3),
      frame_index: bestI,
      note: "Largest horizontal bar distance from mid-foot during the rep (positive = toward the toes), in shoe lengths.",
    },
    range,
    coverage,
    ascentDrift,
  };
}

/**
 * Bar vs near shoulder while standing at the top of each rep (first/last 3 frames of the rep).
 * Uses observed bar points and observed shoulder landmarks only.
 */
function computeStandingBarShoulderOffset(
  frames: FrameTelemetry[],
  reps: RepWindow[],
  shoulder: Track,
  fwd: number,
  W: number,
  torsoLenPx: number | null,
  facingConfidence: number,
  unavailableNote = BAR_NOT_TRACKED_NOTE,
): MeasuredValue {
  const unit: MeasurementUnit = "torso_lengths";
  if (!frames.some((f) => f.bar)) return unavailable(unit, unavailableNote);
  if (!torsoLenPx) return unavailable(unit, "Torso length unknown, so the bar-to-shoulder offset cannot be scaled.");
  const offsets: number[] = [];
  const at: number[] = [];
  let candidates = 0;
  for (const w of reps) {
    const top = [w.start, w.start + 1, w.start + 2, w.end - 2, w.end - 1, w.end].filter(
      (i, k, arr) => i >= w.start && i <= w.end && arr.indexOf(i) === k,
    );
    for (const i of top) {
      candidates++;
      const bar = frames[i].bar;
      if (!bar || bar.provenance !== "observed" || shoulder.prov[i] !== "observed") continue;
      offsets.push(((bar.x * W - shoulder.x[i]) * fwd) / torsoLenPx);
      at.push(i);
    }
  }
  if (!offsets.length) {
    return unavailable(unit, "Bar and near shoulder were never both clearly visible while standing at the top of a rep.");
  }
  const med = median(offsets);
  let nearest = 0;
  for (let k = 1; k < offsets.length; k++) if (Math.abs(offsets[k] - med) < Math.abs(offsets[nearest] - med)) nearest = k;
  const cov = offsets.length / Math.max(1, candidates);
  return {
    value: round(med, 4),
    unit,
    provenance: cov >= 0.5 && facingConfidence >= 0.5 ? "observed" : "estimated",
    confidence: round(cov, 3),
    frame_index: at[nearest],
    note: `Median horizontal position of the tracked bar (sleeve/plate centre) relative to the near shoulder joint while standing at the top of each rep (positive = bar in front of the shoulder, toward the toes), in torso lengths, from ${offsets.length} frame${offsets.length === 1 ? "" : "s"}. Context only: a bar resting on the front of the shoulders sits in front of the shoulder joint; a back squat bar sits over or behind it.`,
  };
}

// ---------------------------------------------------------------------------
// Telemetry assembly
// ---------------------------------------------------------------------------

export function buildTelemetry(
  meta: VideoMeta,
  frames: FrameTelemetry[],
  kin: KinematicsResult,
  barTracking?: BarTrackingSummary,
): Telemetry {
  return {
    video: meta,
    near_side: kin.near_side,
    facing: kin.facing,
    camera: kin.camera,
    ...(barTracking ? { bar_tracking: barTracking } : {}),
    frames,
  };
}
