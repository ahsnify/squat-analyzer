/**
 * Deterministic signal gates for /api/assess.
 *
 * Each skill rule lists `required_signals` in the YAML. This module resolves a
 * signal NAME to a check against the deterministic telemetry: landmark
 * visibility (CLAUDE.md §5 gate, 0.60), camera angle (oblique gate), bar
 * tracking status, feet visibility, measurement provenance and keyframe
 * availability. It contains NO rule ids, technique standards, pass/fail
 * thresholds or coaching cues — those live only in skills/squat-standards.yaml.
 *
 *   ok        signal is usable as observed evidence
 *   degraded  usable, but low-confidence / partial (the LLM is told, and the
 *             finding's uncertainty note says so)
 *   failed    signal is missing or unreliable → the finding is forced to
 *             cannot_assess deterministically, the LLM never sees the pair
 *
 * Unknown signal names (a YAML author added a new one) resolve to "degraded":
 * there is no deterministic measurement, so the model may judge only from the
 * keyframes and must say so.
 */
import {
  LANDMARK_VISIBILITY_THRESHOLD,
  type AssessKeyframe,
  type AssessTelemetry,
  type LandmarkName,
  type MeasuredValue,
  type RepKinematics,
  type SkillRule,
} from "./schema";

export type SignalStatus = "ok" | "degraded" | "failed";

export interface SignalCheck {
  signal: string;
  status: SignalStatus;
  /** Plain-English reason for a degraded / failed status. */
  reason?: string;
  /** Plain-English recording fix for a failed status. */
  fix?: string;
  /** Deterministic measurement text (never produced by the LLM). */
  measurement?: string;
}

export interface GateResult {
  status: SignalStatus;
  checks: SignalCheck[];
}

export interface GateContext {
  telemetry: AssessTelemetry;
  /** null for a set-level evaluation. */
  rep: RepKinematics | null;
  keyframes: AssessKeyframe[];
}

type Check = Omit<SignalCheck, "signal">;
type Resolver = (ctx: GateContext) => Check;

// ---------------------------------------------------------------------------
// Formatting
// ---------------------------------------------------------------------------

const UNIT_TEXT: Record<MeasuredValue["unit"], string> = {
  deg: "°",
  sec: " s",
  femur_lengths: " femur lengths",
  shoe_lengths: " shoe lengths",
  fraction: "",
  femur_lengths_per_sec: " femur lengths/s",
  torso_lengths: " torso lengths",
};

export function formatMeasured(m: MeasuredValue): string {
  if (m.value === null) return "not visible";
  const v =
    m.unit === "fraction"
      ? `${Math.round(m.value * 100)}%`
      : `${m.value > 0 && m.unit !== "deg" && m.unit !== "sec" ? "+" : ""}${m.value.toFixed(m.unit === "deg" ? 1 : 2)}${UNIT_TEXT[m.unit]}`;
  return `${v} (${m.provenance})`;
}

const RANK: Record<SignalStatus, number> = { ok: 0, degraded: 1, failed: 2 };
const worst = (a: SignalStatus, b: SignalStatus): SignalStatus => (RANK[a] >= RANK[b] ? a : b);

// ---------------------------------------------------------------------------
// Building blocks
// ---------------------------------------------------------------------------

const ok = (measurement?: string): Check => ({ status: "ok", ...(measurement ? { measurement } : {}) });
const degraded = (reason: string, measurement?: string): Check => ({
  status: "degraded",
  reason,
  ...(measurement ? { measurement } : {}),
});
const failed = (reason: string, fix: string, measurement?: string): Check => ({
  status: "failed",
  reason,
  fix,
  ...(measurement ? { measurement } : {}),
});

/** Status from a deterministic measurement's provenance. */
function fromMeasured(label: string, m: MeasuredValue | undefined, fix: string, opts: { failSoft?: string } = {}): Check {
  if (!m) return failed(`${label} was not measured`, fix);
  const measurement = `${label}: ${formatMeasured(m)}`;
  if (m.provenance === "occluded" || m.value === null) {
    const why = `${label} could not be measured${m.note ? ` — ${m.note}` : ""}`;
    return opts.failSoft ? degraded(`${why}. ${opts.failSoft}`, measurement) : failed(why, fix, measurement);
  }
  if (m.provenance === "estimated") {
    return degraded(`${label} is estimated from low-confidence tracking`, measurement);
  }
  return ok(measurement);
}

const landmarkName = (t: AssessTelemetry, part: string) => `${t.near_side}_${part}` as LandmarkName;

/** Near-side landmark visibility at a rep's bottom frame vs the 0.60 CV gate. */
function landmarkAtBottom(part: string, label: string, fix: string): Resolver {
  return ({ telemetry, rep }) => {
    if (!rep) return degraded(`${label} is a per-rep signal used in a set-level rule`);
    const vis = rep.visibility_at_bottom[landmarkName(telemetry, part)];
    const at = `rep ${rep.rep_number} bottom (frame ${rep.bottom_frame})`;
    if (vis === undefined) return failed(`no pose was detected at ${at}`, fix);
    const measurement = `${label} visibility at bottom: ${vis.toFixed(2)}`;
    if (vis < LANDMARK_VISIBILITY_THRESHOLD) {
      return failed(
        `${label} visibility ${vis.toFixed(2)} at ${at} is below the ${LANDMARK_VISIBILITY_THRESHOLD.toFixed(2)} confidence gate`,
        fix,
        measurement,
      );
    }
    return ok(measurement);
  };
}

function keyframe(kind: AssessKeyframe["kind"], label: string, missing: "degraded" | "failed"): Resolver {
  return ({ rep, keyframes }) => {
    const want = rep ? rep.rep_number : "set_level";
    const k = keyframes.find((f) => f.kind === kind && f.rep_number === want);
    if (k) return ok();
    const reason = `no ${label} keyframe was included for ${rep ? `rep ${rep.rep_number}` : "the set"} (keyframe budget)`;
    return missing === "failed" ? failed(reason, "upload a shorter clip with fewer reps") : degraded(reason);
  };
}

/** Wrap a geometry-based resolver with the oblique-camera gate (|x_L_sh − x_R_sh| / torso_len). */
function profile(resolve: Resolver): Resolver {
  return (ctx) => {
    const { camera } = ctx.telemetry;
    if (camera.is_oblique) {
      return failed(
        `the camera is angled rather than side-on (shoulder-offset ratio ${camera.oblique_ratio.toFixed(2)}), so 2D joint geometry is distorted`,
        "film from directly side-on, level with the hips, so both shoulders overlap",
      );
    }
    return resolve(ctx);
  };
}

function feetVisible(ctx: GateContext): Check | null {
  const t = ctx.telemetry;
  if (!t.camera.feet_visible) {
    return failed(
      `the feet are cropped or hard to see in ${Math.round((1 - t.feet_visible_fraction) * 100)}% of frames`,
      "keep both feet fully in frame, with some floor visible below them",
    );
  }
  return null;
}

const notInSideView = (what: string): Resolver => () =>
  failed(`${what} cannot be observed in a single side-view recording`, `record an additional ${what}`);

const FIX_HIP_KNEE = "keep the camera-side hip and knee clearly visible at the bottom (avoid baggy clothing and plates/rack parts blocking them)";
const FIX_SHOULDER = "film slightly lower or step the camera back so plates don't cover the camera-side shoulder";
const FIX_BAR = "make sure the near end of the barbell (plates or sleeve) stays in frame and unobstructed; AI bar anchoring also needs a configured API key";
const FIX_STATIONARY = "use a tripod or prop the phone so the camera does not move";

// ---------------------------------------------------------------------------
// Signal vocabulary
// ---------------------------------------------------------------------------

const RESOLVERS: Record<string, Resolver> = {
  // Landmarks at the bottom frame
  near_hip_at_bottom: profile(landmarkAtBottom("hip", "Near hip", FIX_HIP_KNEE)),
  near_knee_at_bottom: profile(landmarkAtBottom("knee", "Near knee", FIX_HIP_KNEE)),
  near_shoulder_at_bottom: profile((ctx) => {
    const base = landmarkAtBottom("shoulder", "Near shoulder", FIX_SHOULDER)(ctx);
    if (base.status === "ok" && ctx.telemetry.bar_tracking?.plates_occlude_near_shoulder) {
      return degraded("weight plates appear to cover the camera-side shoulder in the keyframes", base.measurement);
    }
    return base;
  }),
  near_toe_at_bottom: profile((ctx) => feetVisible(ctx) ?? landmarkAtBottom("foot_index", "Near toe", "keep both feet fully in frame")(ctx)),
  near_heel: profile((ctx) => feetVisible(ctx) ?? landmarkAtBottom("heel", "Near heel", "keep both feet fully in frame")(ctx)),
  near_toe: profile((ctx) => feetVisible(ctx) ?? landmarkAtBottom("foot_index", "Near toe", "keep both feet fully in frame")(ctx)),

  // Keyframe images
  bottom_frame_image: keyframe("bottom", "bottom", "degraded"),
  early_ascent_frame_image: keyframe("early_ascent", "early-ascent", "degraded"),
  standing_frame_image: keyframe("standing", "standing", "failed"),
  visible_back_contour: ({ rep, keyframes }) => {
    const want = rep ? rep.rep_number : "set_level";
    const has = keyframes.some((k) => k.rep_number === want && (k.kind === "bottom" || k.kind === "early_ascent"));
    return has
      ? ok("Back contour: judged visually from keyframes (no landmark measurement exists for spinal curvature)")
      : failed(`no bottom or early-ascent keyframe is available for ${rep ? `rep ${rep.rep_number}` : "the set"}`, "upload a shorter clip with fewer reps");
  },
  visible_rack_uprights: keyframe("standing", "standing", "failed"),

  // Barbell path
  bar_path_trajectory: profile(({ telemetry, rep }) => {
    const bt = telemetry.bar_tracking;
    if (!bt || bt.status !== "tracked") {
      return failed(`the barbell was not tracked${bt ? ` — ${bt.note}` : ""}`, FIX_BAR);
    }
    if (!rep) return ok(`Bar tracked in ${Math.round(bt.observed_fraction * 100)}% of frames`);
    const range = fromMeasured("Bar horizontal range over the rep", rep.bar_horizontal_range, FIX_BAR);
    const extra = [
      `Bar max offset from midfoot: ${formatMeasured(rep.bar_max_offset_from_midfoot)}`,
      `Bar tracking coverage over the rep: ${formatMeasured(rep.bar_tracking_coverage)}`,
    ].join("; ");
    return { ...range, measurement: [range.measurement, extra].filter(Boolean).join("; ") };
  }),
  stationary_camera: ({ telemetry }) =>
    telemetry.camera.stationary_camera
      ? ok()
      : failed("the camera appears to move during the clip, so positions cannot be compared across frames", FIX_STATIONARY),
  stationary_profile_camera: profile(({ telemetry }) =>
    telemetry.camera.stationary_camera
      ? ok()
      : failed("the camera appears to move during the clip", FIX_STATIONARY),
  ),

  // Ascent / turnaround kinematics
  back_angle_change_early_ascent: profile(({ rep }) =>
    fromMeasured("Back-angle change bottom → early ascent (+ = more upright)", rep?.back_angle_change_early_ascent, FIX_SHOULDER),
  ),
  hip_vertical_velocity: profile(({ rep }) => {
    const v = fromMeasured("Hip rise speed in early ascent", rep?.hip_vertical_velocity_early_ascent, FIX_HIP_KNEE);
    const shift = rep ? `Hip horizontal shift bottom → early ascent (+ = toward toes): ${formatMeasured(rep.hip_forward_shift_early_ascent)}` : "";
    return { ...v, measurement: [v.measurement, shift].filter(Boolean).join("; ") };
  }),
  bar_horizontal_drift_ascent: profile(({ rep }) =>
    fromMeasured("Bar horizontal drift during ascent (+ = toward toes)", rep?.bar_horizontal_drift_ascent, FIX_BAR, {
      failSoft: "Judged from torso angle and hip motion only.",
    }),
  ),
  bottom_dwell_duration_sec: ({ rep }) => fromMeasured("Time spent at the bottom", rep?.bottom_dwell, FIX_HIP_KNEE),
  hip_y_velocity_profile: ({ telemetry, rep }) => {
    const base = fromMeasured("Hip rise speed in early ascent", rep?.hip_vertical_velocity_early_ascent, FIX_HIP_KNEE);
    if (base.status === "ok" && telemetry.video.sample_fps < 10) {
      return degraded(`analysis ran at ${telemetry.video.sample_fps} fps, which can mask turnaround smoothness`, base.measurement);
    }
    return base;
  },

  // Feet
  near_heel_vertical_stability: profile((ctx) =>
    feetVisible(ctx) ?? fromMeasured("Max heel rise during the rep", ctx.rep?.heel_lift_max, "keep both feet fully in frame"),
  ),
  near_toe_vertical_stability: profile((ctx) =>
    feetVisible(ctx) ?? fromMeasured("Max toe rise during the rep", ctx.rep?.toe_lift_max, "keep both feet fully in frame"),
  ),

  // Head
  ear_nose_shoulder_head_pitch: profile(({ telemetry, rep }) => {
    if (telemetry.bar_tracking?.plates_occlude_head) {
      return failed("weight plates appear to cover the lifter's head in the keyframes", "film from slightly further back or lower so the head is not hidden behind the plates");
    }
    return fromMeasured("Head pitch proxy at bottom", rep?.head_pitch_at_bottom, "keep the head and face in frame");
  }),

  // Set-level setup
  bar_relative_to_shoulder_neck: profile(({ telemetry }) =>
    fromMeasured("Bar position relative to the near shoulder while standing (+ = in front)", telemetry.bar_standing_shoulder_offset, FIX_BAR, {
      failSoft: "Bar placement can only be judged visually from the standing keyframe.",
    }),
  ),
  near_elbow_wrist_shoulder: profile(({ telemetry }) => {
    const parts = [
      ["wrist", "Near wrist"],
      ["elbow", "Near elbow"],
      ["shoulder", "Near shoulder"],
    ] as const;
    const vis = parts.map(([p, label]) => [label, telemetry.standing_visibility[landmarkName(telemetry, p)]] as const);
    const measurement = vis.map(([l, v]) => `${l} visibility (standing): ${v === undefined ? "no pose" : v.toFixed(2)}`).join("; ");
    const low = vis.filter(([, v]) => v === undefined || v < LANDMARK_VISIBILITY_THRESHOLD);
    return low.length
      ? failed(
          `${low.map(([l]) => l.toLowerCase()).join(" and ")} ${low.length === 1 ? "is" : "are"} hidden or below the ${LANDMARK_VISIBILITY_THRESHOLD.toFixed(2)} confidence gate while standing (often covered by plates or the sleeve)`,
          "film from slightly behind the side so the hand and wrist on the bar are not covered by plates",
          measurement,
        )
      : ok(measurement);
  }),
  unrack_sequence_in_clip: ({ telemetry }) =>
    telemetry.unrack_detected
      ? ok("Foot stepping detected before the first rep (unrack/walkout present)")
      : failed("the unrack and walkout were not captured in the recording", "start recording before you unrack the bar"),
  rerack_sequence_in_clip: ({ telemetry }) =>
    telemetry.rerack_detected
      ? ok("Foot stepping detected after the last rep (re-rack present)")
      : failed("the re-rack was not captured in the recording", "keep recording until the bar is back on the hooks"),

  // Views a side-on camera can never provide
  frontal_or_overhead_camera_view: notInSideView("front or overhead view"),
  frontal_or_45deg_camera_view: notInSideView("front or front-45° view"),
  rear_camera_view: notInSideView("rear view"),
  non_visual_physiological_signal: () =>
    failed("this is not a visual signal and cannot be verified from video", "self-check this cue during your set"),
  close_up_hand_inspection: () =>
    failed("hands cannot be inspected closely in a side-view gym video", "self-check this before gripping the bar"),
};

export const KNOWN_SIGNALS = Object.freeze(Object.keys(RESOLVERS));

function resolveSignal(signal: string, ctx: GateContext): SignalCheck {
  const resolver = RESOLVERS[signal];
  if (!resolver) {
    return {
      signal,
      status: "degraded",
      reason: `no deterministic measurement exists for the signal '${signal}'; it can only be judged from the keyframes`,
    };
  }
  return { signal, ...resolver(ctx) };
}

/**
 * Evaluate all of a rule's required signals. For a set-level evaluation of a
 * per-rep signal, the signal is checked on every rep and the best result is
 * used (one clear rep is enough evidence for a set-level judgement).
 */
export function evaluateRuleGates(rule: SkillRule, ctx: GateContext): GateResult {
  const checks = rule.required_signals.map((signal) => {
    if (ctx.rep || !RESOLVERS[signal]) return resolveSignal(signal, ctx);
    const setLevel = resolveSignal(signal, ctx);
    if (setLevel.status === "ok" || !ctx.telemetry.reps.length) return setLevel;
    const perRep = ctx.telemetry.reps.map((rep) => resolveSignal(signal, { ...ctx, rep }));
    const best = perRep.reduce((a, b) => (RANK[b.status] < RANK[a.status] ? b : a));
    return RANK[best.status] < RANK[setLevel.status] ? best : setLevel;
  });
  const status = checks.reduce<SignalStatus>((s, c) => worst(s, c.status), "ok");
  return { status, checks };
}
