"use client";

/**
 * Browser side of /api/assess: assemble the deterministic telemetry summary and
 * a capped keyframe bundle ONCE per upload, then post it (and re-post it with a
 * live-edited skill) without ever re-running computer vision.
 *
 * Keyframe priority (max 12, 512 px, JPEG q0.65, whole body < 1.5 MB):
 *   standing start → standing end → each rep's bottom → each rep's early ascent.
 * When there are more reps than slots, bottoms are spread evenly across the set.
 */
import type { PoseExtraction } from "./poseExtractor";
import type { KinematicsResult } from "./kinematics";
import {
  ASSESS_KEYFRAME_MAX_WIDTH,
  ASSESS_KEYFRAME_QUALITY,
  ASSESS_MAX_BODY_BYTES,
  ASSESS_MAX_KEYFRAMES,
  AssessResponseSchema,
  AssessTelemetrySchema,
  type AssessKeyframe,
  type AssessResponse,
  type AssessTelemetry,
  type BarTrackingSummary,
  type FrameTelemetry,
  type LandmarkName,
} from "./schema";

/** Leave headroom under the server cap for the YAML override and JSON framing. */
const BODY_BUDGET_BYTES = ASSESS_MAX_BODY_BYTES - 300_000;
const MAX_KEYFRAME_B64 = 200_000;

export interface AssessBundle {
  telemetry: AssessTelemetry;
  keyframes: AssessKeyframe[];
  /** Serialized size of telemetry + keyframes. */
  bytes: number;
}

export class AssessError extends Error {
  constructor(
    message: string,
    readonly code: string,
    readonly details: string[] = [],
  ) {
    super(message);
    this.name = "AssessError";
  }
}

const NEAR_PARTS = ["ear", "shoulder", "elbow", "wrist", "hip", "knee", "ankle", "heel", "foot_index"] as const;

function standingVisibility(frames: FrameTelemetry[], frameIndex: number, side: "left" | "right") {
  const out: Partial<Record<LandmarkName, number>> = {};
  const lm = frames.find((f) => f.frame_index === frameIndex)?.pose?.landmarks;
  if (!lm) return out;
  for (const part of NEAR_PARTS) {
    const name = `${side}_${part}` as LandmarkName;
    out[name] = Math.round(lm[name].visibility * 1000) / 1000;
  }
  out.nose = Math.round(lm.nose.visibility * 1000) / 1000;
  return out;
}

export function buildAssessTelemetry(
  frames: FrameTelemetry[],
  kin: KinematicsResult,
  barTracking: BarTrackingSummary | null,
  meta: AssessTelemetry["video"],
): AssessTelemetry {
  const first = kin.reps[0];
  const last = kin.reps[kin.reps.length - 1];
  const telemetry: AssessTelemetry = {
    video: meta,
    near_side: kin.near_side,
    facing: kin.facing,
    facing_confidence: Math.min(1, Math.max(0, kin.facing_confidence)),
    camera: kin.camera,
    pose_coverage: Math.min(1, Math.max(0, kin.pose_coverage)),
    feet_visible_fraction: Math.min(1, Math.max(0, kin.feet_visible_fraction)),
    bar_tracking: barTracking,
    bar_standing_shoulder_offset: kin.bar_standing_shoulder_offset,
    unrack_detected: !!kin.walkout.start?.detected,
    rerack_detected: !!kin.walkout.end?.detected,
    standing_frame: first.start_frame,
    end_frame: last.end_frame,
    standing_visibility: standingVisibility(frames, first.start_frame, kin.near_side),
    reps: kin.reps,
    issues: kin.issues.slice(0, 50).map((i) => ({ code: i.code, severity: i.severity, message: i.message })),
  };
  const parsed = AssessTelemetrySchema.safeParse(telemetry);
  if (!parsed.success) {
    throw new AssessError(
      "The measured telemetry failed validation, so it was not sent for evaluation.",
      "bad_telemetry",
      parsed.error.issues.slice(0, 5).map((i) => `${i.path.join(".")}: ${i.message}`),
    );
  }
  return parsed.data;
}

export interface KeyframePick {
  rep_number: AssessKeyframe["rep_number"];
  kind: AssessKeyframe["kind"];
  frame_index: number;
}

function evenlySpaced<T>(xs: T[], n: number): T[] {
  if (xs.length <= n) return xs;
  if (n <= 0) return [];
  if (n === 1) return [xs[0]];
  return Array.from({ length: n }, (_, i) => xs[Math.round((i * (xs.length - 1)) / (n - 1))]);
}

export function selectKeyframes(t: AssessTelemetry): KeyframePick[] {
  const picks: KeyframePick[] = [
    { rep_number: "set_level", kind: "standing", frame_index: t.standing_frame },
    { rep_number: "set_level", kind: "standing_end", frame_index: t.end_frame },
  ];
  const slots = ASSESS_MAX_KEYFRAMES - picks.length;
  const bottomReps = evenlySpaced(t.reps, slots);
  for (const r of bottomReps) picks.push({ rep_number: r.rep_number, kind: "bottom", frame_index: r.bottom_frame });
  const ascentReps = evenlySpaced(bottomReps, slots - bottomReps.length);
  for (const r of ascentReps) picks.push({ rep_number: r.rep_number, kind: "early_ascent", frame_index: r.early_ascent_frame });
  return picks.slice(0, ASSESS_MAX_KEYFRAMES);
}

/** Grab and size-cap the keyframe bundle from the already-decoded video (no CV is run). */
export async function buildAssessBundle(
  extraction: PoseExtraction,
  telemetry: AssessTelemetry,
  onProgress?: (done: number, total: number) => void,
): Promise<AssessBundle> {
  const picks = selectKeyframes(telemetry);
  const keyframes: AssessKeyframe[] = [];
  for (let i = 0; i < picks.length; i++) {
    const p = picks[i];
    onProgress?.(i, picks.length);
    let k = await extraction.grabKeyframe(p.frame_index, {
      maxWidth: ASSESS_KEYFRAME_MAX_WIDTH,
      quality: ASSESS_KEYFRAME_QUALITY,
    });
    if (k.jpeg_base64.length > MAX_KEYFRAME_B64) {
      k = await extraction.grabKeyframe(p.frame_index, { maxWidth: ASSESS_KEYFRAME_MAX_WIDTH, quality: 0.45 });
    }
    if (k.jpeg_base64.length > MAX_KEYFRAME_B64) continue; // never send an oversized frame
    keyframes.push({
      rep_number: p.rep_number,
      kind: p.kind,
      frame_index: k.frame_index,
      timestamp_sec: Math.round(k.timestamp_sec * 1000) / 1000,
      width_px: k.width_px,
      height_px: k.height_px,
      jpeg_base64: k.jpeg_base64,
    });
  }
  onProgress?.(picks.length, picks.length);

  // Drop lowest-priority frames (picks are in priority order) until the body fits.
  const telemetryBytes = new TextEncoder().encode(JSON.stringify(telemetry)).byteLength;
  let bytes = telemetryBytes + keyframes.reduce((s, k) => s + k.jpeg_base64.length + 200, 0);
  while (bytes > BODY_BUDGET_BYTES && keyframes.length) {
    const dropped = keyframes.pop()!;
    bytes -= dropped.jpeg_base64.length + 200;
  }
  return { telemetry, keyframes, bytes };
}

/** POST the bundle to /api/assess. Pass `skillYamlOverride` to evaluate against a live-edited skill. */
export async function requestAssessment(
  bundle: AssessBundle,
  skillYamlOverride: string | null,
  signal?: AbortSignal,
): Promise<AssessResponse> {
  const body = JSON.stringify({
    telemetry: bundle.telemetry,
    keyframes: bundle.keyframes,
    ...(skillYamlOverride ? { skillYamlOverride } : {}),
  });
  if (new TextEncoder().encode(body).byteLength >= ASSESS_MAX_BODY_BYTES) {
    throw new AssessError("The evaluation payload is larger than the 1.5 MB limit.", "payload_too_large");
  }

  let res: Response;
  try {
    res = await fetch("/api/assess", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body,
      signal,
    });
  } catch (e) {
    if (signal?.aborted) throw new AssessError("Evaluation cancelled.", "aborted");
    throw new AssessError("Could not reach the evaluation service. Check your connection and try again.", "network", [
      e instanceof Error ? e.message : String(e),
    ]);
  }

  let json: unknown;
  try {
    json = await res.json();
  } catch {
    throw new AssessError(`The evaluation service returned an unreadable response (HTTP ${res.status}).`, "bad_response");
  }

  if (!res.ok) {
    const j = json as { code?: unknown; error?: unknown; details?: unknown };
    throw new AssessError(
      typeof j.error === "string" ? j.error : `Evaluation failed (HTTP ${res.status}).`,
      typeof j.code === "string" ? j.code : "http_error",
      Array.isArray(j.details) ? j.details.filter((d): d is string => typeof d === "string") : [],
    );
  }

  const parsed = AssessResponseSchema.safeParse(json);
  if (!parsed.success) {
    throw new AssessError(
      "The evaluation response did not match the expected structure, so it is not shown.",
      "bad_response",
      parsed.error.issues.slice(0, 5).map((i) => `${i.path.join(".")}: ${i.message}`),
    );
  }
  return parsed.data;
}

/** Consumer-friendly framing for each error code. */
export function describeAssessError(e: unknown): { message: string; hint?: string; details: string[]; code: string } {
  if (e instanceof AssessError) {
    const hint: Record<string, string> = {
      llm_not_configured:
        "Add GEMINI_API_KEY (free from Google AI Studio) to .env.local and restart the app. Your measurements below are still valid.",
      llm_rate_limited: "The free AI tier is busy. Wait a minute, then press Retry. No video re-processing is needed.",
      llm_unavailable: "The AI models did not respond. Press Retry; your measurements are kept.",
      invalid_skill: "Fix the errors in the Skill Editor and re-evaluate.",
      payload_too_large: "Try a shorter clip with fewer reps.",
      network: "Check your connection and press Retry.",
    };
    return { message: e.message, hint: hint[e.code], details: e.details, code: e.code };
  }
  return {
    message: "Skill evaluation failed unexpectedly.",
    details: [e instanceof Error ? e.message : String(e)],
    code: "unknown",
  };
}
