/**
 * POST /api/assess — grounded, per-rep squat assessment.
 *
 * Input (JSON only, never video, < 1.5 MB): deterministic per-rep + set-level
 * telemetry from kinematics.ts, up to 12 small JPEG keyframes, and an optional
 * live-edited `skillYamlOverride` from the Skill Editor.
 *
 * Pipeline:
 *   1. Load skills/squat-standards.yaml from disk on every request (or parse the
 *      override). Nothing about the rules is hardcoded here.
 *   2. Deterministic gates (src/lib/assessmentGates.ts): every (rule, rep) pair
 *      whose rule is side_view_assessability: cannot_assess, or whose required
 *      signals failed visibility / camera-angle / tracking gates, is decided as
 *      cannot_assess HERE, and the LLM never sees it. Bar-path signals also get
 *      the app's ≥75% per-rep bar-tracking-coverage guardrail. The resulting
 *      locked list (with reasons) is passed INTO the prompt so the summary and
 *      checklist are written knowing every locked verdict.
 *   3. ONE batched structured-output LLM call (src/lib/llm.ts) for the remaining
 *      pairs. No temperature / top_p / top_k; contents end with a user turn.
 *   4. Deterministic post-processing: drop ungrounded rule ids, overwrite
 *      criterion_name / source_section from the YAML, filter ref_pages to the
 *      rule's own pages, snap frame_index to a real rep frame, compose
 *      observed_measurement from telemetry (never LLM numbers), map coaching to
 *      the YAML's actionable_cues, fill any missing pair with cannot_assess.
 */
import { z } from "zod";
import { generateStructured, LlmConfigError, LlmUnavailableError, type AttemptLog } from "@/lib/llm";
import { resolveSkill, SkillLoadError } from "@/lib/skillLoader";
import { evaluateRuleGates, type GateResult } from "@/lib/assessmentGates";
import {
  ASSESS_MAX_BODY_BYTES,
  AssessRequestSchema,
  type ApiErrorCode,
  type AssessKeyframe,
  type AssessRequest,
  type AssessResponse,
  type AssessTelemetry,
  type AuditedFinding,
  type FindingAudit,
  type GuardrailReport,
  type NextStep,
  type RepKinematics,
  type Skill,
  type SkillRule,
  type Verdict,
} from "@/lib/schema";

// Node.js runtime (the default). This Next.js version rejects an explicit
// `export const runtime = "nodejs"` while `cacheComponents` is enabled, so it is omitted.
export const maxDuration = 180;

const SET_LEVEL = 0; // LLM-side encoding of rep_number "set_level"
const MAX_NEXT_STEPS = 5;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

function errorResponse(code: ApiErrorCode, error: string, status: number, details?: string[]) {
  return Response.json(
    { ok: false, code, error, ...(details?.length ? { details } : {}) },
    { status, headers: { "Cache-Control": "no-store" } },
  );
}

// ---------------------------------------------------------------------------
// Pairs: one (rule, rep) evaluation unit
// ---------------------------------------------------------------------------

interface FrameOption {
  frame_index: number;
  timestamp_sec: number;
  label: string;
}

interface Pair {
  key: string;
  rule: SkillRule;
  rep: RepKinematics | null;
  gates: GateResult;
  frames: FrameOption[];
  /** Deterministic verdict source when the LLM must not decide this pair. */
  forced: "skill_cannot_assess" | "signal_gate" | null;
  /** Set when the lock comes from the bar-tracking coverage guardrail (observed coverage, 0–1; null = unknown). */
  coverageLock: { coverage: number | null } | null;
}

// ---------------------------------------------------------------------------
// Bar-path tracking-coverage guardrail
// ---------------------------------------------------------------------------
//
// Application tracking-confidence guardrail, NOT a technique threshold and NOT a
// number from the reference manual: a rep whose bar trace is confidently tracked
// (NCC ≥ gate) in fewer than 75% of its frames is too unreliable to grade. It
// implements the skill's own occlusion rule for bar-path signals ("bar tracking
// confidence drops below threshold across >25% of the rep → cannot_assess").
// Keyed on the `bar_path_trajectory` signal, never on a rule id.

const BAR_TRACKING_MIN_COVERAGE = 0.75;
const BAR_PATH_SIGNAL = "bar_path_trajectory";
/** Signals that only locate the midfoot reference (halfway between heel and toe). */
const MIDFOOT_REFERENCE_SIGNALS = new Set(["near_heel", "near_toe"]);
const pct = (v: number) => `${Math.round(v * 100)}%`;

function worstStatus(checks: GateResult["checks"]): GateResult["status"] {
  if (checks.some((c) => c.status === "failed")) return "failed";
  if (checks.some((c) => c.status === "degraded")) return "degraded";
  return "ok";
}

function applyBarCoverageGuardrail(
  rule: SkillRule,
  rep: RepKinematics | null,
  gates: GateResult,
): { gates: GateResult; coverageLock: Pair["coverageLock"] } {
  if (!rep || !rule.required_signals.includes(BAR_PATH_SIGNAL)) return { gates, coverageLock: null };
  const bar = gates.checks.find((c) => c.signal === BAR_PATH_SIGNAL);
  // Bar not tracked at all / oblique camera / range occluded: the existing gate failure already locks it.
  if (!bar || bar.status === "failed") return { gates, coverageLock: null };

  const coverage = rep.bar_tracking_coverage.value;
  if (coverage === null || coverage < BAR_TRACKING_MIN_COVERAGE) {
    const checks = gates.checks.map((c) =>
      c === bar
        ? {
            ...c,
            status: "failed" as const,
            reason: `the barbell was confidently tracked in only ${coverage === null ? "an unknown share" : pct(coverage)} of rep ${rep.rep_number}'s frames, below the app's ${pct(BAR_TRACKING_MIN_COVERAGE)} tracking-coverage guardrail`,
            fix: "keep the near end of the barbell (plates or sleeve) in frame and unobstructed for the whole rep, with steady lighting",
          }
        : c,
    );
    return { gates: { status: "failed", checks }, coverageLock: { coverage } };
  }

  // Coverage is sufficient: a hidden heel/toe only removes the midfoot reference.
  // Per the skill's occlusion rule, bar verticality may still be described, so this
  // is low-confidence evidence (degraded), not a lock.
  const checks = gates.checks.map((c) =>
    c.status === "failed" && MIDFOOT_REFERENCE_SIGNALS.has(c.signal)
      ? {
          ...c,
          status: "degraded" as const,
          reason: `${c.reason ?? `${c.signal} is unreliable`}, so the midfoot reference (halfway between heel and toe) is unreliable: midfoot alignment cannot be judged, but bar verticality (${pct(coverage)} tracking coverage) may still be described`,
        }
      : c,
  );
  return { gates: { status: worstStatus(checks), checks }, coverageLock: null };
}

const pairKey = (ruleId: string, rep: number) => `${ruleId}#${rep}`;

function repFrames(rep: RepKinematics, t: AssessTelemetry): FrameOption[] {
  const fps = t.video.sample_fps;
  return [
    { frame_index: rep.bottom_frame, timestamp_sec: rep.bottom_sec, label: "bottom" },
    { frame_index: rep.early_ascent_frame, timestamp_sec: round2(rep.early_ascent_frame / fps), label: "early ascent" },
    { frame_index: rep.start_frame, timestamp_sec: rep.start_sec, label: "rep start (standing)" },
    { frame_index: rep.end_frame, timestamp_sec: rep.end_sec, label: "rep end (lockout)" },
  ];
}

function setFrames(t: AssessTelemetry): FrameOption[] {
  const fps = t.video.sample_fps;
  return [
    { frame_index: t.standing_frame, timestamp_sec: round2(t.standing_frame / fps), label: "standing at start of set" },
    { frame_index: t.end_frame, timestamp_sec: round2(t.end_frame / fps), label: "standing at end of set" },
  ];
}

function buildPairs(skill: Skill, t: AssessTelemetry, keyframes: AssessKeyframe[]): Pair[] {
  const pairs: Pair[] = [];
  for (const rule of skill.rules) {
    // A per-rep rule the skill marks unassessable from a side view is reported once
    // at set level rather than duplicated on every rep.
    const perRep = rule.scope === "per_rep" && rule.side_view_assessability !== "cannot_assess";
    const reps: (RepKinematics | null)[] = perRep ? t.reps : [null];
    for (const rep of reps) {
      const { gates, coverageLock } = applyBarCoverageGuardrail(rule, rep, evaluateRuleGates(rule, { telemetry: t, rep, keyframes }));
      const forced =
        rule.side_view_assessability === "cannot_assess"
          ? "skill_cannot_assess"
          : gates.status === "failed"
            ? "signal_gate"
            : null;
      pairs.push({
        key: pairKey(rule.id, rep ? rep.rep_number : SET_LEVEL),
        rule,
        rep,
        gates,
        frames: rep ? repFrames(rep, t) : setFrames(t),
        forced,
        coverageLock: forced === "signal_gate" ? coverageLock : null,
      });
    }
  }
  return pairs;
}

// ---------------------------------------------------------------------------
// LLM contract
// ---------------------------------------------------------------------------

const LlmFindingSchema = z.object({
  rep: z.number().int().min(0),
  rule_id: z.string(),
  source_section: z.string(),
  ref_pages: z.array(z.string()),
  verdict: z.enum(["meets_standard", "does_not_meet_standard", "cannot_assess"]),
  frame_index: z.number().int(),
  visual_observation: z.string(),
  explanation: z.string(),
  cue_index: z.number().int(),
  uncertainty_note: z.string(),
});
type LlmFinding = z.infer<typeof LlmFindingSchema>;

const LlmOutputSchema = z.object({
  overall_summary: z.string(),
  what_to_do_next: z.array(z.object({ priority: z.number().int(), rule_id: z.string(), action: z.string() })),
  findings: z.array(LlmFindingSchema),
});
type LlmOutput = z.infer<typeof LlmOutputSchema>;

function llmJsonSchema(ruleIds: string[], allRuleIds: string[]): Record<string, unknown> {
  const str = { type: "string" };
  return {
    type: "object",
    additionalProperties: false,
    required: ["overall_summary", "what_to_do_next", "findings"],
    properties: {
      overall_summary: {
        type: "string",
        description:
          "3-5 plain-English sentences for a non-technical lifter, strictly consistent with the final verdicts (your findings + the LOCKED cannot_assess list). No '(Ref p. ...)' citations.",
      },
      what_to_do_next: {
        type: "array",
        maxItems: MAX_NEXT_STEPS,
        items: {
          type: "object",
          additionalProperties: false,
          required: ["priority", "rule_id", "action"],
          properties: {
            priority: { type: "integer", minimum: 1 },
            rule_id: { type: "string", enum: allRuleIds },
            action: {
              type: "string",
              description: "One direct plain-English coaching sentence paraphrasing that rule's actionable_cues, without any '(Ref p. ...)' citation.",
            },
          },
        },
      },
      findings: {
        type: "array",
        items: {
          type: "object",
          additionalProperties: false,
          required: [
            "rep",
            "rule_id",
            "source_section",
            "ref_pages",
            "verdict",
            "frame_index",
            "visual_observation",
            "explanation",
            "cue_index",
            "uncertainty_note",
          ],
          properties: {
            rep: { type: "integer", minimum: 0, description: "Rep number; 0 for set-level pairs." },
            rule_id: { type: "string", enum: ruleIds },
            source_section: { type: "string", description: "The rule's source_section copied verbatim from the YAML." },
            ref_pages: { type: "array", items: str, description: "Subset of the rule's ref_pages, copied verbatim." },
            verdict: { type: "string", enum: ["meets_standard", "does_not_meet_standard", "cannot_assess"] },
            frame_index: { type: "integer", description: "One of the pair's allowed_frames." },
            visual_observation: { type: "string", description: "What the keyframe shows, max 20 words; empty string if not used." },
            explanation: {
              type: "string",
              description:
                "The 'Why': max 2 short sentences in everyday coaching language for a non-technical lifter, grounded in standard_text and telemetry. Translate ratios into intuitive terms (e.g. 'roughly half a foot-length forward of midfoot', not '0.46 shoe lengths'). No '(Ref p. ...)' citations.",
            },
            cue_index: { type: "integer", minimum: 0, description: "0-based index into the rule's actionable_cues." },
            uncertainty_note: { type: "string", description: "Max 1 plain-English sentence on measurement / visual uncertainty. No '(Ref p. ...)' citations." },
          },
        },
      },
    },
  };
}

const TELEMETRY_FIELD_GUIDE = `Telemetry field guide (all values computed deterministically from the video; image y grows downward; "toward toes" = the direction the lifter faces):
- hip_below_knee_at_bottom: (hip_y - knee_y) / femur length at the bottom frame. Positive = hip JOINT CENTRE below knee JOINT CENTRE. Pose models track joint centres, not the shorts crease / top of patella.
- hip_angle_at_bottom, knee_angle_at_bottom, back_angle_at_bottom: degrees, per the skill's canonical_angle_definitions. back_angle is torso vs horizontal floor (camera tilt shifts it).
- back_angle_change_early_ascent: degrees, positive = torso became more upright between bottom and early ascent.
- hip_vertical_velocity_early_ascent: femur lengths/s upward. hip_forward_shift_early_ascent: + = hips moved toward toes.
- bottom_dwell: seconds the hip stayed within a small band of its lowest point.
- bar_max_offset_from_midfoot / bar_horizontal_drift_ascent / bar_horizontal_range: shoe lengths, + = toward toes. Midfoot = halfway between near heel and near toe.
- knee_forward_of_toe_at_bottom: shoe lengths, + = knee in front of toe.
- heel_lift_max / toe_lift_max: rise above standing baseline.
- head_pitch_at_bottom: head pitch proxy from ear/nose vs the torso line.
- Every measurement carries provenance: observed (visibility >= 0.60), estimated (low confidence), occluded (null, not visible).`;

interface LockedVerdict {
  rule_id: string;
  criterion_name: string;
  rep: number | "set_level";
  reason: string;
}

function describeLock(p: Pair): LockedVerdict {
  const reason =
    p.forced === "skill_cannot_assess"
      ? "the skill file marks this rule side_view_assessability: cannot_assess"
      : uniq(p.gates.checks.filter((c) => c.status === "failed" && c.reason).map((c) => c.reason!)).join("; ") ||
        "a required signal failed its deterministic gate";
  return { rule_id: p.rule.id, criterion_name: p.rule.name, rep: p.rep ? p.rep.rep_number : "set_level", reason };
}

/** Grading guidance for qualitative bar-path rules (those requiring the bar_path_trajectory signal), when present in the skill. */
function barPathGuidance(skill: Skill): string {
  const rules = skill.rules.filter(
    (r) => r.required_signals.includes(BAR_PATH_SIGNAL) && r.side_view_assessability !== "cannot_assess" && r.standard_type === "qualitative",
  );
  if (!rules.length) return "";
  const ids = rules.map((r) => `"${r.id}"`).join(", ");
  const caveat = skill.system_caveats?.light_load_com_shift ? "the skill's light_load_com_shift system caveat" : "any load-related caveat in the skill";
  return `
BAR PATH (${ids})
- This is a qualitative standard: the manual gives NO numeric horizontal-drift cutoff. Every rep you are asked to grade here has already passed the app's bar-tracking coverage guardrail (≥ ${pct(BAR_TRACKING_MIN_COVERAGE)} of frames confidently tracked).
- Load weight is unknown from video, so weigh ${caveat}: at light loads the bar may sit slightly forward of midfoot while still balanced. Do NOT invent a tight numeric cutoff to fail a mild forward offset. Return does_not_meet_standard only when horizontal bar drift / imbalance is clearly pronounced in the telemetry and keyframes; otherwise meets_standard with the caveat in uncertainty_note, or cannot_assess if the evidence is genuinely ambiguous.
- If a midfoot-reference signal (heel/toe) is listed as degraded, midfoot alignment cannot be judged; describe bar verticality only and say so.`;
}

function buildSystemPrompt(skill: Skill, locked: LockedVerdict[]): string {
  return `You are the evaluation component of a side-view barbell squat analyzer. You grade specific (rule, rep) pairs against a reference skill file and nothing else.

GROUNDING POLICY (verbatim from the skill file):
${skill.skill_metadata.strict_grounding_policy.trim()}

HOW TO GRADE
- Use ONLY the rules, standard_text, occlusion_and_uncertainty_rules, actionable_cues and system_caveats in the provided YAML. Never apply outside fitness advice.
- Joint angles, depth, timing and bar drift are already measured deterministically; use those numbers, never estimate your own from the images. Images are for visual-only standards and for resolving ambiguity the YAML explicitly tells you to inspect.
- Never invent a numeric cutoff. If the rule's standard_type is qualitative or approximate_quantitative, say plainly that the manual gives no exact numeric tolerance and only fail clear deviations.
- When evidence is ambiguous, conflicting, estimated-only or hidden, return "cannot_assess" and say why. An honest cannot_assess is always better than a guess.
- Pairs listed with degraded signals are usable but low confidence: account for that in uncertainty_note.
- frame_index MUST be one of the pair's allowed_frames: pick the frame that best shows the evidence.
- source_section and ref_pages MUST be copied verbatim from that rule in the YAML (ref_pages may be a subset).
- cue_index selects the most relevant entry of that rule's actionable_cues (0-based).
- Return exactly one finding per listed pair, no others. Be concise: explanation ≤ 2 short sentences, uncertainty_note ≤ 1 sentence, visual_observation ≤ 20 words.
${barPathGuidance(skill)}
WRITING STYLE (the reader is a non-technical lifter)
- explanation is the "Why": clear, everyday coaching language. Translate normalized ratios into intuitive terms — e.g. "+0.46 shoe lengths" → "roughly half a foot-length forward of midfoot", "+0.08 femur lengths below the knee" → "just below parallel". Do not quote raw decimal ratios; the exact normalized values are shown to the lifter separately from telemetry.
- Coaching text (what_to_do_next actions) gives direct cues ("Drive your hips straight up…").
- NEVER append parenthetical page citations such as "(Ref p. 32)" to explanation, uncertainty_note, overall_summary or what_to_do_next: source_section and ref_pages are dedicated fields.

LOCKED VERDICTS (decided deterministically in code BEFORE this call; final and not up for review)
${
  locked.length
    ? locked.map((l) => `- ${l.rule_id} (${l.criterion_name}), ${l.rep === "set_level" ? "set level" : `rep ${l.rep}`}: cannot_assess — ${l.reason}`).join("\n")
    : "- none"
}
- Do NOT return findings for locked pairs. Treat each as not assessed: never describe a locked standard as good, acceptable or faulty anywhere.

SUMMARY & CHECKLIST CONSISTENCY
- overall_summary: 3-5 plain-English sentences that are strictly consistent with the FINAL verdicts = your findings + the locked cannot_assess list above. If any rep of a rule is does_not_meet_standard, never call that fault "mild", "minor", "acceptable" or "fine" in the summary, and never imply a locked standard was checked. If standards could not be assessed (locked or your own cannot_assess), say so briefly.
- what_to_do_next: up to ${MAX_NEXT_STEPS} prioritised, plain-English actions, most important first, each tied to a rule_id with a does_not_meet_standard finding (or a cannot_assess rule the lifter could fix by re-filming). Paraphrase that rule's actionable_cues; add nothing the YAML does not say.`;
}

function compactTelemetry(t: AssessTelemetry) {
  return {
    video: t.video,
    near_side: t.near_side,
    facing: t.facing,
    camera: t.camera,
    pose_coverage: t.pose_coverage,
    feet_visible_fraction: t.feet_visible_fraction,
    bar_tracking: t.bar_tracking
      ? {
          status: t.bar_tracking.status,
          note: t.bar_tracking.note,
          observed_fraction: t.bar_tracking.observed_fraction,
          plates_occlude_near_shoulder: t.bar_tracking.plates_occlude_near_shoulder,
          plates_occlude_head: t.bar_tracking.plates_occlude_head,
        }
      : null,
    bar_standing_shoulder_offset: t.bar_standing_shoulder_offset,
    unrack_detected: t.unrack_detected,
    rerack_detected: t.rerack_detected,
    capture_notes: t.issues.map((i) => `${i.severity}: ${i.message}`),
    reps: t.reps,
  };
}

function describePair(p: Pair) {
  return {
    rep: p.rep ? p.rep.rep_number : SET_LEVEL,
    rule_id: p.rule.id,
    allowed_frames: p.frames,
    signal_checks: p.gates.checks.map((c) => ({
      signal: c.signal,
      status: c.status,
      ...(c.reason ? { note: c.reason } : {}),
      ...(c.measurement ? { measurement: c.measurement } : {}),
    })),
  };
}

function describeKeyframe(k: AssessKeyframe): string {
  const who = k.rep_number === "set_level" ? "set level" : `rep ${k.rep_number}`;
  const kind =
    k.kind === "standing"
      ? "standing at start of set"
      : k.kind === "standing_end"
        ? "standing at end of set"
        : k.kind === "bottom"
          ? "bottom of the rep"
          : "early ascent out of the bottom";
  return `Keyframe — ${who}, ${kind}, frame_index=${k.frame_index}, t=${k.timestamp_sec.toFixed(2)} s:`;
}

// ---------------------------------------------------------------------------
// Post-processing helpers
// ---------------------------------------------------------------------------

const round2 = (v: number) => Math.round(v * 100) / 100;
const sentence = (s: string) => {
  const t = s.trim();
  return t ? (/[.!?]$/.test(t) ? t : `${t}.`) : "";
};
const uniq = <T,>(xs: T[]) => [...new Set(xs)];
/**
 * Remove inline "(Ref p. …)" / "(Ref pp. …)" citations from coaching prose. Pages
 * stay in the finding's dedicated ref_pages field (with their "Ref p." prefix).
 */
const stripRefs = (s: string) =>
  s
    .replace(/\s*\(\s*Ref\.?\s*pp?\.[^()]*(?:\([^()]*\)[^()]*)*\)/gi, "")
    .replace(/\s+([.,;:!?])/g, "$1")
    .trim();

function standardTypeNote(rule: SkillRule): string {
  if (rule.standard_type === "qualitative") {
    return "The reference manual states this standard qualitatively, with no numeric pass/fail tolerance; measurements are reported as context only.";
  }
  if (rule.standard_type === "approximate_quantitative") {
    return "The reference manual gives only an approximate target for this standard, not a strict numeric tolerance.";
  }
  return "";
}

function deterministicMeasurement(p: Pair): string {
  const parts = p.gates.checks.map((c) => c.measurement).filter((m): m is string => !!m);
  return uniq(parts).join("; ");
}

function baseAudit(p: Pair): Omit<FindingAudit, "verdict_source" | "verdict_overridden" | "corrected_fields"> {
  return {
    gate_failures: uniq(p.gates.checks.filter((c) => c.status === "failed" && c.reason).map((c) => c.reason!)),
    gate_warnings: uniq(p.gates.checks.filter((c) => c.status === "degraded" && c.reason).map((c) => c.reason!)),
    side_view_assessability: p.rule.side_view_assessability,
    standard_type: p.rule.standard_type,
  };
}

function common(p: Pair) {
  const frame = p.rep ? p.frames[0] : null; // per-rep → bottom frame; set level → no single frame
  return {
    rep_number: p.rep ? p.rep.rep_number : ("set_level" as const),
    rule_id: p.rule.id,
    criterion_name: p.rule.name,
    source_section: p.rule.source_section,
    ref_pages: p.rule.ref_pages,
    timestamp_sec: frame ? frame.timestamp_sec : null,
    frame_index: frame ? frame.frame_index : null,
  };
}

function forcedFinding(p: Pair, source: "skill_cannot_assess" | "signal_gate" | "llm_missing", overridden: boolean): AuditedFinding {
  const audit = baseAudit(p);
  const measured = deterministicMeasurement(p);
  const cue = stripRefs(p.rule.actionable_cues[0]);
  if (source === "skill_cannot_assess") {
    return {
      ...common(p),
      verdict: "cannot_assess",
      observed_measurement: "Not measured — this standard is outside what a side-view camera can see.",
      explanation: sentence(p.rule.cannot_assess_reason ?? "The skill file marks this standard as not assessable from a side view."),
      actionable_feedback: sentence(cue),
      uncertainty_note:
        "The skill file marks this rule side_view_assessability: cannot_assess, so the verdict is fixed deterministically and the AI cannot override it.",
      audit: { ...audit, verdict_source: source, verdict_overridden: overridden, corrected_fields: [] },
    };
  }
  if (source === "signal_gate") {
    const fixes = uniq(p.gates.checks.filter((c) => c.status === "failed" && c.fix).map((c) => c.fix!));
    return {
      ...common(p),
      verdict: "cannot_assess",
      observed_measurement: measured || "Required signals were not reliably visible.",
      explanation: sentence(`Not assessed because ${audit.gate_failures.join("; ")}`),
      actionable_feedback: sentence(
        `${fixes.length ? `To get this assessed next time: ${fixes.join("; ")}. ` : ""}Meanwhile, from the manual: ${cue}`,
      ),
      uncertainty_note: p.coverageLock
        ? `Bar tracking covered ${p.coverageLock.coverage === null ? "an unknown share" : `only ${pct(p.coverageLock.coverage)}`} of this rep's frames. ` +
          `The < ${pct(BAR_TRACKING_MIN_COVERAGE)} coverage cutoff is an application tracking-confidence guardrail, not a threshold from the reference manual: ` +
          "it keeps an unreliable bar trace from being graded, as the skill's occlusion rule for this standard requires."
        : "Deterministic visibility / camera-angle / tracking checks failed for a required signal, so no verdict is given rather than guessed.",
      audit: { ...audit, verdict_source: source, verdict_overridden: overridden, corrected_fields: [] },
    };
  }
  return {
    ...common(p),
    verdict: "cannot_assess",
    observed_measurement: measured || "No deterministic measurement for this standard.",
    explanation: "The AI evaluator returned no finding for this rule on this rep, so no verdict is given rather than guessed.",
    actionable_feedback: sentence(cue),
    uncertainty_note: "Reported as cannot_assess because the evaluation output was incomplete for this pair.",
    audit: { ...audit, verdict_source: source, verdict_overridden: false, corrected_fields: [] },
  };
}

function groundLlmFinding(p: Pair, f: LlmFinding, g: GuardrailReport): AuditedFinding {
  const corrected: string[] = [];
  const rule = p.rule;

  if (f.source_section.trim() !== rule.source_section) {
    corrected.push("source_section");
    g.citations_corrected++;
    g.log.push(`${p.key}: source_section replaced with the YAML's verbatim value`);
  }

  const allowedPages = new Set(rule.ref_pages);
  const pages = uniq(f.ref_pages.map((r) => r.trim()).filter((r) => allowedPages.has(r)));
  const strays = f.ref_pages.filter((r) => !allowedPages.has(r.trim()));
  if (strays.length || !pages.length) {
    corrected.push("ref_pages");
    g.citations_corrected++;
    g.log.push(
      `${p.key}: ${strays.length ? `removed ref_pages not on the rule (${strays.join(", ")})` : "no ref_pages returned"}${pages.length ? "" : "; used the rule's full ref_pages"}`,
    );
  }

  let frame = p.frames.find((o) => o.frame_index === f.frame_index);
  if (!frame) {
    frame = p.frames[0];
    corrected.push("frame_index");
    g.frames_snapped++;
    g.log.push(`${p.key}: frame ${f.frame_index} is not a frame of this rep/set; snapped to ${frame.label} (frame ${frame.frame_index})`);
  }

  let rawCue = rule.actionable_cues[f.cue_index];
  if (rawCue === undefined) {
    rawCue = rule.actionable_cues[0];
    corrected.push("actionable_feedback");
    g.log.push(`${p.key}: cue_index ${f.cue_index} out of range; used the rule's first actionable cue`);
  }
  const cue = stripRefs(rawCue);

  const verdict: Verdict = f.verdict;
  const actionable =
    verdict === "meets_standard"
      ? `Meets the standard — keep reinforcing it: ${cue}`
      : verdict === "cannot_assess"
        ? `Not assessed in this video. From the manual: ${cue}`
        : cue;

  const measured = deterministicMeasurement(p);
  const visual = f.visual_observation.trim();
  const observed = [
    measured || "No deterministic measurement exists for this standard.",
    visual ? `Visual (AI, from keyframe): ${sentence(visual)}` : "",
  ]
    .filter(Boolean)
    .join(" ");

  const audit = baseAudit(p);
  const notes = [sentence(stripRefs(f.uncertainty_note))];
  if (audit.gate_warnings.length) notes.push(sentence(`Low-confidence signals: ${audit.gate_warnings.join("; ")}`));
  const typeNote = standardTypeNote(rule);
  if (typeNote && !/numeric|tolerance|threshold|cutoff/i.test(f.uncertainty_note)) notes.push(typeNote);

  return {
    rep_number: p.rep ? p.rep.rep_number : "set_level",
    rule_id: rule.id,
    criterion_name: rule.name,
    source_section: rule.source_section,
    ref_pages: pages.length ? pages : rule.ref_pages,
    verdict,
    // Set-level pairs only get a frame if the model tied the verdict to one of the standing frames.
    timestamp_sec: frame.timestamp_sec,
    frame_index: frame.frame_index,
    observed_measurement: observed,
    explanation: sentence(stripRefs(f.explanation)) || "No explanation was returned.",
    actionable_feedback: sentence(actionable),
    uncertainty_note: notes.filter(Boolean).join(" ") || "No additional uncertainty noted.",
    audit: { ...audit, verdict_source: "llm", verdict_overridden: false, corrected_fields: corrected },
  };
}

function buildNextSteps(
  llmSteps: LlmOutput["what_to_do_next"],
  findings: AuditedFinding[],
  skill: Skill,
  g: GuardrailReport,
): NextStep[] {
  const rules = new Map(skill.rules.map((r) => [r.id, r]));
  const failing = new Set(findings.filter((f) => f.verdict === "does_not_meet_standard").map((f) => f.rule_id));
  const fixable = new Set(
    findings.filter((f) => f.verdict === "cannot_assess" && f.audit.verdict_source !== "skill_cannot_assess").map((f) => f.rule_id),
  );
  const out: { action: string; rule_id: string }[] = [];
  const seen = new Set<string>();

  for (const s of [...llmSteps].sort((a, b) => a.priority - b.priority)) {
    const rule = rules.get(s.rule_id);
    const grounded = rule && (failing.has(s.rule_id) || fixable.has(s.rule_id));
    if (!grounded || !s.action.trim() || seen.has(s.rule_id)) {
      g.next_steps_dropped++;
      g.log.push(
        `what_to_do_next: dropped step for '${s.rule_id}' (${!rule ? "rule not in skill" : seen.has(s.rule_id) ? "duplicate" : !s.action.trim() ? "empty" : "no failing or fixable finding for this rule"})`,
      );
      continue;
    }
    seen.add(s.rule_id);
    out.push({ action: sentence(stripRefs(s.action)), rule_id: s.rule_id });
  }

  // Deterministic fallback: every failing rule gets a step from its first YAML cue,
  // most-failed first, so the checklist never silently omits a fault.
  const counts = new Map<string, number>();
  for (const f of findings) if (f.verdict === "does_not_meet_standard") counts.set(f.rule_id, (counts.get(f.rule_id) ?? 0) + 1);
  for (const [ruleId] of [...counts].sort((a, b) => b[1] - a[1])) {
    if (seen.has(ruleId)) continue;
    seen.add(ruleId);
    out.push({ action: sentence(stripRefs(rules.get(ruleId)!.actionable_cues[0])), rule_id: ruleId });
  }

  return out.slice(0, MAX_NEXT_STEPS).map((s, i) => ({
    priority: i + 1,
    action: s.action,
    rule_id: s.rule_id,
    ref_pages: rules.get(s.rule_id)!.ref_pages,
  }));
}

function deterministicSummary(findings: AuditedFinding[]): string {
  const gated = findings.filter((f) => f.audit.verdict_source === "signal_gate").length;
  return (
    `None of the side-view standards could be graded for this video: ${gated} check${gated === 1 ? "" : "s"} failed because required body landmarks, ` +
    "the barbell, or the camera angle did not pass quality checks. See the Cannot Assess panel for exactly what was hidden and how to re-film."
  );
}

// ---------------------------------------------------------------------------
// Handler
// ---------------------------------------------------------------------------

export async function POST(req: Request) {
  const declared = Number(req.headers.get("content-length") ?? "0");
  if (declared > ASSESS_MAX_BODY_BYTES) {
    return errorResponse("payload_too_large", "Assessment payload exceeds the 1.5 MB limit.", 413);
  }
  let raw: string;
  try {
    raw = await req.text();
  } catch {
    return errorResponse("bad_request", "Could not read the request body.", 400);
  }
  const payloadBytes = Buffer.byteLength(raw, "utf8");
  if (payloadBytes > ASSESS_MAX_BODY_BYTES) {
    return errorResponse("payload_too_large", "Assessment payload exceeds the 1.5 MB limit.", 413);
  }

  let json: unknown;
  try {
    json = JSON.parse(raw);
  } catch {
    return errorResponse("bad_request", "Request body must be JSON.", 400);
  }
  const parsed = AssessRequestSchema.safeParse(json);
  if (!parsed.success) {
    const details = parsed.error.issues.slice(0, 5).map((i) => `${i.path.join(".") || "(root)"}: ${i.message}`);
    return errorResponse("bad_request", "Invalid assessment payload.", 400, details);
  }
  const body: AssessRequest = parsed.data;
  const t = body.telemetry;

  // 1. Skill: fresh from disk, or the live-edited override.
  let skill: Skill;
  let skillYaml: string;
  let skillSource: "default" | "override";
  try {
    const resolved = await resolveSkill(body.skillYamlOverride);
    skill = resolved.skill;
    skillYaml = resolved.yaml;
    skillSource = resolved.source;
  } catch (e) {
    if (e instanceof SkillLoadError) {
      // A bad override is the user's to fix (422); a bad default file on disk is a server problem (500).
      const status = body.skillYamlOverride?.trim() ? 422 : 500;
      return errorResponse("invalid_skill", e.message, status, e.errors.slice(0, 10));
    }
    throw e;
  }

  // 2. Deterministic gates → pre-locked cannot_assess verdicts, computed BEFORE the LLM call
  //    and passed into its prompt so the summary is written knowing every locked verdict.
  //    Post-processing below still enforces them as a safety net.
  const pairs = buildPairs(skill, t, body.keyframes);
  const llmPairs = pairs.filter((p) => !p.forced);
  const locked = pairs.filter((p) => p.forced).map(describeLock);
  const g: GuardrailReport = {
    forced_cannot_assess: 0,
    verdicts_overridden: 0,
    citations_corrected: 0,
    frames_snapped: 0,
    findings_dropped: 0,
    findings_filled: 0,
    next_steps_dropped: 0,
    log: [],
  };
  for (const p of pairs) {
    if (p.coverageLock) {
      g.log.push(
        `${p.key}: locked cannot_assess — bar tracking coverage ${p.coverageLock.coverage === null ? "unknown" : pct(p.coverageLock.coverage)} < ${pct(BAR_TRACKING_MIN_COVERAGE)} app guardrail`,
      );
    }
  }

  // 3. One batched LLM call for the pairs that passed their gates.
  let llm: { data: LlmOutput; provider: string; model: string; attempts: AttemptLog[] } | null = null;
  if (llmPairs.length) {
    const llmRuleIds = uniq(llmPairs.map((p) => p.rule.id));
    const keyframes = [...body.keyframes].sort((a, b) => a.frame_index - b.frame_index);
    try {
      llm = await generateStructured({
        system: buildSystemPrompt(skill, locked),
        parts: [
          { type: "text", text: `SKILL FILE (authoritative; ${skillSource === "override" ? "live-edited by the user" : "default"}):\n${skillYaml}` },
          { type: "text", text: `${TELEMETRY_FIELD_GUIDE}\n\nTELEMETRY (deterministic):\n${JSON.stringify(compactTelemetry(t))}` },
          {
            type: "text",
            text:
              `PAIRS TO EVALUATE (${llmPairs.length}). Return exactly one finding for each:\n${JSON.stringify(llmPairs.map(describePair))}\n\n` +
              `LOCKED cannot_assess verdicts (${locked.length}; final — do NOT return findings for these, and keep overall_summary / what_to_do_next consistent with them):\n${JSON.stringify(locked)}`,
          },
          ...keyframes.flatMap((k) => [
            { type: "text" as const, text: describeKeyframe(k) },
            { type: "image" as const, mimeType: "image/jpeg" as const, base64: k.jpeg_base64 },
          ]),
          { type: "text", text: "Now return the JSON assessment for the listed pairs." },
        ],
        schema: LlmOutputSchema,
        schemaName: "squat_assessment",
        jsonSchema: llmJsonSchema(llmRuleIds, skill.rules.map((r) => r.id)),
        maxOutputTokens: 24_000,
        timeoutMs: 35_000,
        signal: req.signal,
      });
    } catch (e) {
      if (e instanceof LlmConfigError) return errorResponse("llm_not_configured", e.message, 503);
      if (e instanceof LlmUnavailableError) {
        return e.status === 429
          ? errorResponse("llm_rate_limited", e.message, 429)
          : errorResponse("llm_unavailable", e.message, 502);
      }
      return errorResponse("llm_unavailable", "Skill evaluation failed unexpectedly.", 502);
    }
  }

  // 4. Merge + deterministic post-processing.
  const byKey = new Map(pairs.map((p) => [p.key, p]));
  const llmByKey = new Map<string, LlmFinding>();
  for (const f of llm?.data.findings ?? []) {
    const key = pairKey(f.rule_id, f.rep);
    const pair = byKey.get(key);
    if (!pair) {
      g.findings_dropped++;
      g.log.push(`dropped finding for '${f.rule_id}' rep ${f.rep}: ${skill.rules.some((r) => r.id === f.rule_id) ? "no such rep for this rule" : "rule_id not in the skill"}`);
      continue;
    }
    if (llmByKey.has(key)) {
      g.findings_dropped++;
      g.log.push(`${key}: duplicate finding dropped (first kept)`);
      continue;
    }
    llmByKey.set(key, f);
  }

  const findings: AuditedFinding[] = pairs.map((p) => {
    const f = llmByKey.get(p.key);
    if (p.forced) {
      g.forced_cannot_assess++;
      const overridden = !!f && f.verdict !== "cannot_assess";
      if (overridden) {
        g.verdicts_overridden++;
        g.log.push(`${p.key}: AI verdict '${f.verdict}' overridden to cannot_assess (${p.forced === "skill_cannot_assess" ? "skill marks rule unassessable from side view" : "required signal failed its gate"})`);
      }
      return forcedFinding(p, p.forced, overridden);
    }
    if (!f) {
      g.findings_filled++;
      g.log.push(`${p.key}: no AI finding returned; filled as cannot_assess`);
      return forcedFinding(p, "llm_missing", false);
    }
    return groundLlmFinding(p, f, g);
  });

  // Order: reps ascending (YAML rule order within a rep), then set-level findings.
  const repOrder = (f: AuditedFinding) => (f.rep_number === "set_level" ? Number.MAX_SAFE_INTEGER : f.rep_number);
  findings.sort((a, b) => repOrder(a) - repOrder(b));

  const whatNext = buildNextSteps(llm?.data.what_to_do_next ?? [], findings, skill, g);
  let summary = stripRefs(llm?.data.overall_summary ?? "") || deterministicSummary(findings);
  if (g.verdicts_overridden) {
    summary += ` (${g.verdicts_overridden} AI verdict${g.verdicts_overridden === 1 ? " was" : "s were"} replaced with "cannot assess" by deterministic visibility checks.)`;
  }

  const response: AssessResponse = {
    ok: true,
    assessment: { overall_summary: summary, what_to_do_next: whatNext, findings },
    skill: {
      source: skillSource,
      id: skill.skill_metadata.id,
      version: skill.skill_metadata.version,
      rule_count: skill.rules.length,
    },
    guardrails: g,
    llm: {
      provider: llm?.provider ?? "none",
      model: llm?.model ?? "none (every pair decided deterministically)",
      pairs_evaluated: llmPairs.length,
      attempts: llm?.attempts ?? [],
    },
    input: { keyframes: body.keyframes.length, payload_bytes: payloadBytes },
  };
  return Response.json(response, { headers: { "Cache-Control": "no-store" } });
}
