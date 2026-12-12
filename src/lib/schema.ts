/**
 * Shared Zod schemas: skill YAML, per-frame telemetry, per-rep kinematics,
 * and the final grounded assessment output.
 *
 * This file defines data SHAPES and CV signal-quality gates only. It must never
 * contain squat technique rules, pass/fail thresholds or coaching cues — those
 * live exclusively in skills/squat-standards.yaml.
 */
import { z } from "zod";

// ---------------------------------------------------------------------------
// CV signal-quality gates (from CLAUDE.md §5 — tracking confidence, not technique)
// ---------------------------------------------------------------------------

/** MediaPipe landmark visibility below this MUST NOT be marked "observed". */
export const LANDMARK_VISIBILITY_THRESHOLD = 0.6;
/**
 * Landmarks below this visibility (or outside the frame) are "occluded": the
 * model's coordinate is a guess with no visual support. Between this and
 * LANDMARK_VISIBILITY_THRESHOLD a landmark is "estimated".
 */
export const LANDMARK_OCCLUDED_VISIBILITY = 0.3;
/** Bar NCC correlation below this MUST NOT be marked "observed". */
export const BAR_NCC_THRESHOLD = 0.65;

// ---------------------------------------------------------------------------
// Primitives
// ---------------------------------------------------------------------------

const nonEmpty = z.string().trim().min(1);
const unit01 = z.number().min(0).max(1);
const finite = z.number().finite();
const frameIndex = z.number().int().nonnegative();
const timestampSec = z.number().nonnegative().finite();

export const ProvenanceSchema = z.enum(["observed", "estimated", "occluded"]);
export type Provenance = z.infer<typeof ProvenanceSchema>;

export const SideSchema = z.enum(["left", "right"]);
export type Side = z.infer<typeof SideSchema>;

// ===========================================================================
// 1. Skill YAML (skills/squat-standards.yaml)
// ===========================================================================

export const SideViewAssessabilitySchema = z.enum([
  "directly_measurable",
  "partially_estimable",
  "cannot_assess",
]);
export type SideViewAssessability = z.infer<typeof SideViewAssessabilitySchema>;

export const StandardTypeSchema = z.enum([
  "quantitative_binary",
  "qualitative",
  "approximate_quantitative",
]);
export type StandardType = z.infer<typeof StandardTypeSchema>;

export const RuleScopeSchema = z.enum(["per_rep", "set_level"]);
export type RuleScope = z.infer<typeof RuleScopeSchema>;

export const SkillMetadataSchema = z.strictObject({
  id: nonEmpty,
  version: nonEmpty,
  source_document: nonEmpty,
  target_movement: nonEmpty,
  strict_grounding_policy: nonEmpty,
});

export const AngleDefinitionSchema = z.strictObject({
  definition: nonEmpty,
  ref_pages: z.array(nonEmpty).min(1),
});

export const SkillRuleSchema = z
  .strictObject({
    id: z
      .string()
      .regex(/^[a-z0-9_]+$/, "rule id must be snake_case (a-z, 0-9, _)"),
    name: nonEmpty,
    scope: RuleScopeSchema,
    source_section: nonEmpty,
    ref_pages: z.array(nonEmpty).min(1, "every rule needs at least one ref_page"),
    side_view_assessability: SideViewAssessabilitySchema,
    standard_type: StandardTypeSchema,
    standard_text: nonEmpty,
    required_signals: z.array(nonEmpty).min(1),
    occlusion_and_uncertainty_rules: nonEmpty.optional(),
    cannot_assess_reason: nonEmpty.optional(),
    actionable_cues: z.array(nonEmpty).min(1),
  })
  .superRefine((rule, ctx) => {
    if (rule.side_view_assessability === "cannot_assess" && !rule.cannot_assess_reason) {
      ctx.addIssue({
        code: "custom",
        path: ["cannot_assess_reason"],
        message: "rules with side_view_assessability 'cannot_assess' must state a cannot_assess_reason",
      });
    }
    if (rule.side_view_assessability !== "cannot_assess" && !rule.occlusion_and_uncertainty_rules) {
      ctx.addIssue({
        code: "custom",
        path: ["occlusion_and_uncertainty_rules"],
        message: "assessable rules must state occlusion_and_uncertainty_rules",
      });
    }
  });
export type SkillRule = z.infer<typeof SkillRuleSchema>;

export const SkillSchema = z
  .strictObject({
    skill_metadata: SkillMetadataSchema,
    canonical_angle_definitions: z.record(z.string(), AngleDefinitionSchema),
    system_caveats: z.record(z.string(), nonEmpty),
    rules: z.array(SkillRuleSchema).min(1),
  })
  .superRefine((skill, ctx) => {
    const seen = new Map<string, number>();
    skill.rules.forEach((rule, i) => {
      const first = seen.get(rule.id);
      if (first !== undefined) {
        ctx.addIssue({
          code: "custom",
          path: ["rules", i, "id"],
          message: `duplicate rule id '${rule.id}' (first defined at rules[${first}])`,
        });
      } else {
        seen.set(rule.id, i);
      }
    });
  });
export type Skill = z.infer<typeof SkillSchema>;

// ===========================================================================
// 2. Per-frame pose & barbell telemetry
// ===========================================================================

/** Subset of MediaPipe BlazePose (33-point) landmarks used by the analyzer. */
export const LandmarkNameSchema = z.enum([
  "nose",
  "left_ear",
  "right_ear",
  "left_shoulder",
  "right_shoulder",
  "left_elbow",
  "right_elbow",
  "left_wrist",
  "right_wrist",
  "left_hip",
  "right_hip",
  "left_knee",
  "right_knee",
  "left_ankle",
  "right_ankle",
  "left_heel",
  "right_heel",
  "left_foot_index",
  "right_foot_index",
]);
export type LandmarkName = z.infer<typeof LandmarkNameSchema>;

/**
 * A tracked 2D point. x/y are normalized to frame width/height (MediaPipe may
 * return values slightly outside [0, 1] for off-frame joints, so only finiteness
 * is enforced). `confidence` is the gating score in [0, 1].
 */
export const LandmarkPointSchema = z
  .strictObject({
    x: finite,
    y: finite,
    z: finite.optional(),
    visibility: unit01,
    confidence: unit01,
    provenance: ProvenanceSchema,
  })
  .refine(
    (p) => p.provenance !== "observed" || p.visibility >= LANDMARK_VISIBILITY_THRESHOLD,
    {
      message: `landmarks with visibility < ${LANDMARK_VISIBILITY_THRESHOLD} cannot be 'observed'`,
      path: ["provenance"],
    },
  );
export type LandmarkPoint = z.infer<typeof LandmarkPointSchema>;

export const PoseFrameSchema = z.strictObject({
  /** Every landmark is present once a pose is detected; low-confidence ones carry estimated/occluded provenance. */
  landmarks: z.record(LandmarkNameSchema, LandmarkPointSchema),
});
export type PoseFrame = z.infer<typeof PoseFrameSchema>;

export const BarPointSourceSchema = z.enum(["vlm_anchor", "ncc_track", "interpolated"]);
export type BarPointSource = z.infer<typeof BarPointSourceSchema>;

export const BarPointSchema = z
  .strictObject({
    x: finite,
    y: finite,
    source: BarPointSourceSchema,
    /** Normalized cross-correlation score in [-1, 1]; null for VLM anchors / interpolated points. */
    ncc_score: z.number().min(-1).max(1).nullable(),
    confidence: unit01,
    provenance: ProvenanceSchema,
  })
  .superRefine((b, ctx) => {
    if (b.provenance !== "observed") return;
    if (b.source === "interpolated") {
      ctx.addIssue({
        code: "custom",
        path: ["provenance"],
        message: "interpolated bar points cannot be 'observed'",
      });
    }
    if (b.source === "ncc_track" && (b.ncc_score === null || b.ncc_score < BAR_NCC_THRESHOLD)) {
      ctx.addIssue({
        code: "custom",
        path: ["provenance"],
        message: `bar points with NCC < ${BAR_NCC_THRESHOLD} cannot be 'observed'`,
      });
    }
  });
export type BarPoint = z.infer<typeof BarPointSchema>;

export const FrameTelemetrySchema = z.strictObject({
  frame_index: frameIndex,
  timestamp_sec: timestampSec,
  /** null when no pose was detected in this frame. */
  pose: PoseFrameSchema.nullable(),
  /** null when the bar was not tracked in this frame. */
  bar: BarPointSchema.nullable(),
});
export type FrameTelemetry = z.infer<typeof FrameTelemetrySchema>;

export const VideoMetaSchema = z.strictObject({
  width_px: z.number().int().positive(),
  height_px: z.number().int().positive(),
  duration_sec: z.number().positive().finite(),
  /** Analysis sampling rate (target 15 fps). */
  sample_fps: z.number().positive().finite(),
});
export type VideoMeta = z.infer<typeof VideoMetaSchema>;

export const CameraQualitySchema = z.strictObject({
  /** |x_L_sh - x_R_sh| / torso_len, median over the clip. */
  oblique_ratio: z.number().nonnegative().finite(),
  is_oblique: z.boolean(),
  feet_visible: z.boolean(),
  stationary_camera: z.boolean(),
});
export type CameraQuality = z.infer<typeof CameraQualitySchema>;

export const BarTrackingStatusSchema = z.enum([
  /** NCC tracking ran from at least one VLM anchor. */
  "tracked",
  /** The VLM looked at the keyframes and saw no barbell. */
  "bar_not_visible",
  /** The anchor request failed (no API key, rate limit, network) — no bar points were produced. */
  "anchor_unavailable",
  /** Anchors were returned but no usable template could be built from them. */
  "tracking_failed",
]);
export type BarTrackingStatus = z.infer<typeof BarTrackingStatusSchema>;

/** Set-level summary of barbell tracking, sent alongside telemetry. */
export const BarTrackingSummarySchema = z.strictObject({
  status: BarTrackingStatusSchema,
  /** Plain-English explanation of the status (shown to the user). */
  note: nonEmpty,
  /** Sampled frames that seeded the tracker (VLM anchors that saw the bar). */
  anchor_frames: z.array(frameIndex),
  /** Fraction of all sampled frames with an 'observed' bar point. */
  observed_fraction: unit01,
  /** VLM judgement across keyframes; null when no VLM answer is available. */
  plates_occlude_near_shoulder: z.boolean().nullable(),
  plates_occlude_head: z.boolean().nullable(),
  /** Model that produced the anchors (for the pipeline footer). */
  anchor_model: nonEmpty.nullable(),
});
export type BarTrackingSummary = z.infer<typeof BarTrackingSummarySchema>;

export const TelemetrySchema = z
  .strictObject({
    video: VideoMetaSchema,
    /** Side of the body closest to the camera (used for all near_* measurements). */
    near_side: SideSchema,
    /** Direction the lifter faces in screen space. */
    facing: z.enum(["screen_left", "screen_right"]),
    camera: CameraQualitySchema,
    /** Barbell tracking outcome; absent only if the bar stage never ran. */
    bar_tracking: BarTrackingSummarySchema.optional(),
    frames: z.array(FrameTelemetrySchema).min(1),
  })
  .superRefine((t, ctx) => {
    for (let i = 1; i < t.frames.length; i++) {
      if (t.frames[i].frame_index <= t.frames[i - 1].frame_index) {
        ctx.addIssue({
          code: "custom",
          path: ["frames", i, "frame_index"],
          message: "frames must be strictly ordered by frame_index",
        });
        return;
      }
    }
  });
export type Telemetry = z.infer<typeof TelemetrySchema>;

// ===========================================================================
// 3. Per-rep kinematic summaries (computed deterministically in kinematics.ts)
// ===========================================================================

export const MeasurementUnitSchema = z.enum([
  "deg",
  "sec",
  "femur_lengths",
  "shoe_lengths",
  "fraction",
  "femur_lengths_per_sec",
  "torso_lengths",
]);
export type MeasurementUnit = z.infer<typeof MeasurementUnitSchema>;

/** A deterministic measurement plus how trustworthy it is. */
export const MeasuredValueSchema = z
  .strictObject({
    value: finite.nullable(),
    unit: MeasurementUnitSchema,
    provenance: ProvenanceSchema,
    confidence: unit01,
    frame_index: frameIndex.nullable(),
    note: nonEmpty.optional(),
  })
  .refine((m) => m.value !== null || m.provenance === "occluded", {
    message: "a null value must carry 'occluded' provenance",
    path: ["provenance"],
  });
export type MeasuredValue = z.infer<typeof MeasuredValueSchema>;

export const RepKinematicsSchema = z
  .strictObject({
    rep_number: z.number().int().positive(),
    start_frame: frameIndex,
    bottom_frame: frameIndex,
    end_frame: frameIndex,
    start_sec: timestampSec,
    bottom_sec: timestampSec,
    end_sec: timestampSec,

    // Canonical angles at the bottom frame (CLAUDE.md §3 geometry)
    hip_angle_at_bottom: MeasuredValueSchema,
    knee_angle_at_bottom: MeasuredValueSchema,
    back_angle_at_bottom: MeasuredValueSchema,

    /** (hip_y - knee_y) / femur length at bottom; positive = hip joint below knee joint (image y grows downward). */
    hip_below_knee_at_bottom: MeasuredValueSchema,
    bottom_dwell: MeasuredValueSchema,

    /** Signed bar-to-midfoot horizontal offset (positive = toward toes), max |offset| over the rep. */
    bar_max_offset_from_midfoot: MeasuredValueSchema,
    /** Horizontal range (max - min) of bar x over the rep. */
    bar_horizontal_range: MeasuredValueSchema,
    /** Fraction of rep frames with an observed bar point. */
    bar_tracking_coverage: MeasuredValueSchema,
    /**
     * Signed horizontal bar travel during the ascent relative to the bar's position at the
     * bottom frame (positive = toward the toes), largest |value| between bottom and lockout.
     */
    bar_horizontal_drift_ascent: MeasuredValueSchema,

    /** Signed knee-ahead-of-toe horizontal offset at bottom (positive = knee in front of toe). */
    knee_forward_of_toe_at_bottom: MeasuredValueSchema,
    /** Max heel rise above standing baseline during the rep. */
    heel_lift_max: MeasuredValueSchema,
    /** Max toe rise above standing baseline during the rep. */
    toe_lift_max: MeasuredValueSchema,

    /** First frame after the bottom where the hip has recovered 25% of the rep's vertical range. */
    early_ascent_frame: frameIndex,
    /** Back-angle change from bottom to early-ascent frame (positive = torso more upright). */
    back_angle_change_early_ascent: MeasuredValueSchema,
    /** Hip upward velocity in early ascent. */
    hip_vertical_velocity_early_ascent: MeasuredValueSchema,
    /** Hip horizontal displacement bottom -> early ascent (positive = toward the toes, i.e. hips moving forward). */
    hip_forward_shift_early_ascent: MeasuredValueSchema,
    /** Head pitch proxy from ear/nose relative to shoulder–hip line. */
    head_pitch_at_bottom: MeasuredValueSchema,

    /** Near-side landmark visibility at the bottom frame. */
    visibility_at_bottom: z.partialRecord(LandmarkNameSchema, unit01),
  })
  .refine(
    (r) =>
      r.start_frame <= r.bottom_frame &&
      r.bottom_frame <= r.early_ascent_frame &&
      r.early_ascent_frame <= r.end_frame,
    {
      message: "rep frames must satisfy start <= bottom <= early_ascent <= end",
      path: ["bottom_frame"],
    },
  )
  .refine((r) => r.start_sec <= r.bottom_sec && r.bottom_sec <= r.end_sec, {
    message: "rep timestamps must satisfy start <= bottom <= end",
    path: ["bottom_sec"],
  });
export type RepKinematics = z.infer<typeof RepKinematicsSchema>;

/** Resized JPEG keyframe sent to the server (max 640px wide, q≈0.75). */
export const KeyframeSchema = z.strictObject({
  rep_number: z.union([z.number().int().positive(), z.literal("set_level")]),
  kind: z.enum(["standing", "standing_end", "bottom", "early_ascent"]),
  frame_index: frameIndex,
  timestamp_sec: timestampSec,
  width_px: z.number().int().positive().max(640),
  height_px: z.number().int().positive(),
  /** Raw base64 JPEG bytes (no data: prefix). ~200 KB cap per frame keeps the whole payload < 1.5 MB. */
  jpeg_base64: z
    .string()
    .min(1)
    .max(200_000)
    .regex(/^[A-Za-z0-9+/]+={0,2}$/, "jpeg_base64 must be bare base64"),
});
export type Keyframe = z.infer<typeof KeyframeSchema>;

// ===========================================================================
// 3b. /api/bar-anchor request & response
// ===========================================================================

/** Hard cap on the bar-anchor request body (CLAUDE.md: total payload < 1.5 MB). */
export const BAR_ANCHOR_MAX_BODY_BYTES = 1_500_000;

export const BarAnchorKeyframeKindSchema = z.enum(["standing_start", "bottom", "standing_end"]);
export type BarAnchorKeyframeKind = z.infer<typeof BarAnchorKeyframeKindSchema>;

export const BarAnchorKeyframeSchema = KeyframeSchema.omit({ rep_number: true, kind: true }).extend({
  kind: BarAnchorKeyframeKindSchema,
});
export type BarAnchorKeyframe = z.infer<typeof BarAnchorKeyframeSchema>;

export const BarAnchorRequestSchema = z
  .strictObject({
    keyframes: z.array(BarAnchorKeyframeSchema).min(3).max(5),
    /** Context only (from deterministic kinematics) — helps the VLM pick the lifter's bar. */
    facing: z.enum(["screen_left", "screen_right"]).optional(),
  })
  .refine((r) => new Set(r.keyframes.map((k) => k.frame_index)).size === r.keyframes.length, {
    message: "keyframes must have distinct frame_index values",
    path: ["keyframes"],
  });
export type BarAnchorRequest = z.infer<typeof BarAnchorRequestSchema>;

/** One keyframe's anchor, already converted to normalized [0,1] image coordinates. */
export const BarAnchorSchema = z.strictObject({
  frame_index: frameIndex,
  bar_visible: z.boolean(),
  /** Normalized [x, y] centre of the near barbell sleeve / plate stack; null when not visible. */
  center: z.tuple([unit01, unit01]).nullable(),
  /** Normalized [x_min, y_min, x_max, y_max] of the near plate stack / sleeve end; null when not visible. */
  box: z.tuple([unit01, unit01, unit01, unit01]).nullable(),
  confidence: unit01,
  near_shoulder_occluded_by_plates: z.boolean(),
  head_occluded_by_plates: z.boolean(),
});
export type BarAnchor = z.infer<typeof BarAnchorSchema>;

export const BarAnchorResponseSchema = z.strictObject({
  ok: z.literal(true),
  /** True when at least one keyframe shows the barbell. */
  bar_visible: z.boolean(),
  anchors: z.array(BarAnchorSchema),
  plates_occlude_near_shoulder: z.boolean(),
  plates_occlude_head: z.boolean(),
  provider: nonEmpty,
  model: nonEmpty,
});
export type BarAnchorResponse = z.infer<typeof BarAnchorResponseSchema>;

export const ApiErrorCodeSchema = z.enum([
  "bad_request",
  "payload_too_large",
  "invalid_skill",
  "llm_not_configured",
  "llm_rate_limited",
  "llm_unavailable",
]);
export type ApiErrorCode = z.infer<typeof ApiErrorCodeSchema>;

export const ApiErrorResponseSchema = z.strictObject({
  ok: z.literal(false),
  code: ApiErrorCodeSchema,
  error: nonEmpty,
});
export type ApiErrorResponse = z.infer<typeof ApiErrorResponseSchema>;

// ===========================================================================
// 3c. /api/assess request
// ===========================================================================

/** Hard cap on the assess request body (CLAUDE.md: total payload strictly < 1.5 MB). */
export const ASSESS_MAX_BODY_BYTES = 1_500_000;
/** Keyframe bundle limits for /api/assess. */
export const ASSESS_MAX_KEYFRAMES = 12;
export const ASSESS_KEYFRAME_MAX_WIDTH = 512;
export const ASSESS_KEYFRAME_QUALITY = 0.65;

export const AssessKeyframeSchema = KeyframeSchema.extend({
  width_px: z.number().int().positive().max(ASSESS_KEYFRAME_MAX_WIDTH),
});
export type AssessKeyframe = z.infer<typeof AssessKeyframeSchema>;

/**
 * Deterministic per-rep + set-level telemetry sent to /api/assess. Per-frame
 * landmark arrays stay in the browser; only the summaries computed by
 * kinematics.ts (and the CV quality flags that gate them) are sent.
 */
export const AssessTelemetrySchema = z.strictObject({
  video: VideoMetaSchema,
  near_side: SideSchema,
  facing: z.enum(["screen_left", "screen_right"]),
  facing_confidence: unit01,
  camera: CameraQualitySchema,
  pose_coverage: unit01,
  feet_visible_fraction: unit01,
  bar_tracking: BarTrackingSummarySchema.nullable(),
  bar_standing_shoulder_offset: MeasuredValueSchema,
  /** Foot stepping detected before the first rep / after the last rep (walkout / re-rack proxy). */
  unrack_detected: z.boolean(),
  rerack_detected: z.boolean(),
  /** Frame used as the set-level standing reference, and the final frame of the last rep. */
  standing_frame: frameIndex,
  end_frame: frameIndex,
  /** Near-side landmark visibility in the standing reference frame. */
  standing_visibility: z.partialRecord(LandmarkNameSchema, unit01),
  reps: z.array(RepKinematicsSchema).min(1).max(40),
  /** Capture warnings / processing notes produced by kinematics.ts. */
  issues: z
    .array(z.strictObject({ code: nonEmpty, severity: z.enum(["warning", "info"]), message: nonEmpty }))
    .max(50),
});
export type AssessTelemetry = z.infer<typeof AssessTelemetrySchema>;

export const AssessRequestSchema = z
  .strictObject({
    telemetry: AssessTelemetrySchema,
    keyframes: z.array(AssessKeyframeSchema).max(ASSESS_MAX_KEYFRAMES),
    /** Live-edited YAML from the Skill Editor; omitted/empty = use skills/squat-standards.yaml on disk. */
    skillYamlOverride: z.string().max(256 * 1024).optional(),
  })
  .refine((r) => new Set(r.keyframes.map((k) => `${k.kind}:${k.frame_index}`)).size === r.keyframes.length, {
    message: "keyframes must be distinct",
    path: ["keyframes"],
  });
export type AssessRequest = z.infer<typeof AssessRequestSchema>;

// ===========================================================================
// 4. Final grounded assessment output
// ===========================================================================

export const VerdictSchema = z.enum(["meets_standard", "does_not_meet_standard", "cannot_assess"]);
export type Verdict = z.infer<typeof VerdictSchema>;

export const FindingSchema = z.strictObject({
  rep_number: z.union([z.number().int().positive(), z.literal("set_level")]),
  rule_id: nonEmpty,
  criterion_name: nonEmpty,
  /** Exact source_section string copied from the YAML rule. */
  source_section: nonEmpty,
  ref_pages: z.array(nonEmpty).min(1),
  verdict: VerdictSchema,
  /** null only when no frame is relevant (e.g. set-level cannot_assess rules). */
  timestamp_sec: timestampSec.nullable(),
  frame_index: frameIndex.nullable(),
  observed_measurement: nonEmpty,
  explanation: nonEmpty,
  actionable_feedback: nonEmpty,
  uncertainty_note: nonEmpty,
});
export type Finding = z.infer<typeof FindingSchema>;

export const NextStepSchema = z.strictObject({
  priority: z.number().int().positive(),
  action: nonEmpty,
  rule_id: nonEmpty,
  ref_pages: z.array(nonEmpty).min(1),
});
export type NextStep = z.infer<typeof NextStepSchema>;

export const AssessmentSchema = z.strictObject({
  overall_summary: nonEmpty,
  what_to_do_next: z.array(NextStepSchema),
  findings: z.array(FindingSchema).min(1),
});
export type Assessment = z.infer<typeof AssessmentSchema>;

/** Where a finding's verdict came from after deterministic post-processing. */
export const VerdictSourceSchema = z.enum([
  /** The LLM's verdict, kept after grounding checks. */
  "llm",
  /** Rule is side_view_assessability: cannot_assess in the loaded YAML. */
  "skill_cannot_assess",
  /** A required signal failed a visibility / camera-angle / tracking gate. */
  "signal_gate",
  /** The LLM did not return this (rule, rep) pair; reported as cannot_assess instead of guessed. */
  "llm_missing",
]);
export type VerdictSource = z.infer<typeof VerdictSourceSchema>;

export const FindingAuditSchema = z.strictObject({
  verdict_source: VerdictSourceSchema,
  /** True when an LLM verdict was replaced by a deterministic cannot_assess. */
  verdict_overridden: z.boolean(),
  /** Required signals that failed their gate (plain English). */
  gate_failures: z.array(nonEmpty),
  /** Required signals that were usable but low-confidence (plain English). */
  gate_warnings: z.array(nonEmpty),
  /** Finding fields corrected to match the YAML / telemetry (e.g. source_section, ref_pages, frame_index). */
  corrected_fields: z.array(nonEmpty),
  /** Rule metadata copied from the YAML, for UI grouping. */
  side_view_assessability: SideViewAssessabilitySchema,
  standard_type: StandardTypeSchema,
});
export type FindingAudit = z.infer<typeof FindingAuditSchema>;

export const AuditedFindingSchema = FindingSchema.extend({ audit: FindingAuditSchema });
export type AuditedFinding = z.infer<typeof AuditedFindingSchema>;

export const GuardrailReportSchema = z.strictObject({
  forced_cannot_assess: z.number().int().nonnegative(),
  verdicts_overridden: z.number().int().nonnegative(),
  citations_corrected: z.number().int().nonnegative(),
  frames_snapped: z.number().int().nonnegative(),
  findings_dropped: z.number().int().nonnegative(),
  findings_filled: z.number().int().nonnegative(),
  next_steps_dropped: z.number().int().nonnegative(),
  /** Human-readable log of every correction, for the transparency footer. */
  log: z.array(z.string()),
});
export type GuardrailReport = z.infer<typeof GuardrailReportSchema>;

export const AssessResponseSchema = z.strictObject({
  ok: z.literal(true),
  assessment: AssessmentSchema.extend({ findings: z.array(AuditedFindingSchema).min(1) }),
  skill: z.strictObject({
    source: z.enum(["default", "override"]),
    id: nonEmpty,
    version: nonEmpty,
    rule_count: z.number().int().positive(),
  }),
  guardrails: GuardrailReportSchema,
  llm: z.strictObject({
    provider: nonEmpty,
    model: nonEmpty,
    /** (rule, rep) pairs sent to the model; the rest were decided deterministically. */
    pairs_evaluated: z.number().int().nonnegative(),
    attempts: z.array(
      z.strictObject({
        provider: nonEmpty,
        model: nonEmpty,
        outcome: z.enum(["success", "fallback", "fatal"]),
        status: z.number().int().optional(),
        reason: z.string().optional(),
        durationMs: z.number().nonnegative(),
      }),
    ),
  }),
  input: z.strictObject({
    keyframes: z.number().int().nonnegative(),
    payload_bytes: z.number().int().nonnegative(),
  }),
});
export type AssessResponse = z.infer<typeof AssessResponseSchema>;

/**
 * Checks that every finding is grounded in the given skill: rule exists,
 * source_section/criterion match the YAML exactly, ref_pages are a subset of the
 * rule's ref_pages, and side_view_assessability 'cannot_assess' rules carry
 * a 'cannot_assess' verdict. Returns human-readable violations (empty = valid).
 */
export function findGroundingViolations(assessment: Assessment, skill: Skill): string[] {
  const rules = new Map(skill.rules.map((r) => [r.id, r]));
  const problems: string[] = [];
  assessment.findings.forEach((f, i) => {
    const where = `findings[${i}] (${f.rule_id})`;
    const rule = rules.get(f.rule_id);
    if (!rule) {
      problems.push(`${where}: rule_id not present in skill`);
      return;
    }
    if (f.source_section !== rule.source_section) {
      problems.push(`${where}: source_section does not match the skill verbatim`);
    }
    if (f.criterion_name !== rule.name) {
      problems.push(`${where}: criterion_name does not match the skill rule name`);
    }
    const allowed = new Set(rule.ref_pages);
    const stray = f.ref_pages.filter((p) => !allowed.has(p));
    if (stray.length) {
      problems.push(`${where}: ref_pages not listed on the rule: ${stray.join(", ")}`);
    }
    if (rule.side_view_assessability === "cannot_assess" && f.verdict !== "cannot_assess") {
      problems.push(`${where}: rule is side_view_assessability 'cannot_assess' but verdict is '${f.verdict}'`);
    }
    if (rule.scope === "set_level" && f.rep_number !== "set_level") {
      problems.push(`${where}: set_level rule reported against a rep`);
    }
    if (rule.scope === "per_rep" && f.rep_number === "set_level" && f.verdict !== "cannot_assess") {
      problems.push(`${where}: per_rep rule reported at set level with a definitive verdict`);
    }
  });
  return problems;
}
