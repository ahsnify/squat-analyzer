# Build Note — AI Side-View Barbell Squat Analyzer

- **Live Deployment:** https://squat-analyzer.vercel.app/
- **Repository:** https://github.com/ahsnify/squat-analyzer
- **Actual Time Spent:** ~5.0 hours (target time box: 4–6 hours)
- **Mocked Components / Manual Steps:** None. The upload -> pose extraction -> bar tracking -> kinematics -> grounded assessment loop runs live on every newly uploaded video.

---

## 1. Architecture & Key Engineering Trade-Offs

### Client-Side Computer Vision Instead of a Python GPU Backend

Running MediaPipe `PoseLandmarker` (WebGL/WASM) and the barbell tracker locally in the browser was the highest-leverage scoping decision for a 4–6 hour build:

- **Bypasses Vercel's 4.5 MB request body ceiling:** A 15-second phone video is 15–40 MB. Keeping video in browser memory (`URL.createObjectURL`) eliminates S3/R2 presigned uploads, Docker containers, FFmpeg transcoding, and GPU cold starts. Serverless API routes receive only `< 1.5 MB` payloads (deterministic JSON telemetry + downscaled 512–640px JPEG keyframes).
- **Single-pass decoding:** `src/lib/poseExtractor.ts` caches 320px-wide `Uint8Array` grayscale frames in RAM (~22 MB for the 8 s portrait sample; grows linearly with clip length) during the initial 15 fps MediaPipe pass so `src/lib/barTracker.ts` reuses them for Normalized Cross-Correlation (NCC) tracking without decoding the video twice.
- **Playable overlays without FFmpeg:** Pairing `<video>` with an intrinsic-aspect-ratio-locked `<canvas>` (`requestVideoFrameCallback` with `requestAnimationFrame` fallback) avoids portrait/letterbox coordinate drift, removes server re-encoding latency, and enables instant clickable timestamp seeking, 0.25x/0.5x playback, and frame stepping.

### Full Structured Skill Injection Over Vector RAG

I intentionally skipped Supabase/pgvector or chunked PDF retrieval for the 35-page manual:

- **Size & recall:** All 17 actionable rules, canonical angle definitions (Ref pp. 9, 11), and cross-cutting caveats distilled into `skills/squat-standards.yaml` (`v1.1.0`) take ~6–7k tokens (~27 KB; <1% of Gemini's context window). Passing the full skill on every call yields 100% rule visibility with zero retrieval misses.
- **Interrelated rules:** Ref p. 35 explicitly states squat faults are interdependent (e.g., high depth linking to gaze, stance, and knees out) and Ref p. 8 introduces a light-load center-of-mass caveat. Top-k chunking routinely drops cross-referenced caveats.
- **Instant live mutation:** Reading `skills/squat-standards.yaml` directly from disk (or accepting a browser-edited YAML override string) lets an evaluator change a rule and re-grade in ~2–4 seconds with no re-chunking or re-embedding pipeline. (I would introduce hybrid retrieval only when scaling across dozens of multi-exercise manuals.)

### Deterministic Math First, Qualitative LLM Reasoning Second

Joint angles (`hip_angle`, `knee_angle`, `back_angle` per Fig. 2-5), rep boundaries, bottom frames (`t_bottom`), dwell duration, normalized bar drift, and visibility/coverage rates are computed strictly in TypeScript (`src/lib/kinematics.ts` and `src/lib/barTracker.ts`) after median spike rejection and 5-frame smoothing. The LLM receives these verified measurements plus capped keyframes (max 12 frames: start/standing, end, bottom, early ascent) solely to evaluate visual-only cues (e.g., spinal silhouette, head pitch) and synthesize grounded coaching.

### Separating Manual Standards from Application Guardrails

To avoid inventing thresholds and presenting them as document rules, `skills/squat-standards.yaml` tags each criterion as `quantitative_binary` (depth relative to top of patella; rack safety direction), `approximate_quantitative` (`~45°` back angle, `~1 step` walkout), or `qualitative` (bar path verticality, hip drive, turnaround rebound, flat feet). For qualitative standards, normalized metrics (e.g., shoe-lengths) are shown as descriptive context with an explicit disclosure that the manual defines no numeric cutoff. Tracking gates (`visibility < 0.60`, `NCC < 0.65`, `< 75%` bar-tracking coverage) are documented in code and in the report's guardrail trace as **application tracking-confidence limits**, not manual requirements.

---

## 2. Documented Assumptions

| Area                          | Assumption & Rationale                                                                                                                                                                                                                                                                        |
| :---------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Anatomical proxy on depth** | MediaPipe estimates skeletal hip/knee joint centers rather than the shorts-crease apex (Point B) and top of patella (Point A, Ref p. 2) (~1–2 cm offset). Borderline reps within `±0.05` normalized femur lengths trigger visual bottom-frame inspection and explicit uncertainty disclosure. |
| **Unknown barbell load**      | Video does not reveal load-to-bodyweight ratio. Mild forward bar offsets surface the Ref pp. 7–8 light-load COM caveat rather than hard-failing automatically.                                                                                                                                |
| **Low-bar default scope**     | The manual defines "the squat" as the low-bar back squat (Ref pp. 2, 13). Front squats and high-bar ("Olympic") squats are flagged as style mismatches per Ref pp. 12–15 rather than silently re-graded under different rules.                                                                |
| **Camera & subject scope**    | MVP targets one primary lifter filmed by a stationary perpendicular camera, auto-selecting the near-side limbs by comparing left/right landmark visibility (MediaPipe depth breaks ties), with facing direction detected from nose/ear orientation.                                                                                                                                     |
| **Input constraints**         | `.mp4`, `.webm`, `.mov`, `<= 60s`, `<= 50 MB`, sampled at 15 fps—covering a full multi-rep working set while staying responsive in browser RAM.                                                                                                                                               |
| **Common sample video**       | Accessed directly via the clickable "View squat video on YouTube" link on assignment brief p. 1 (`810×1440`, `7.9s`, `119` frames at 15 fps, 2 reps).                                                                                                                                         |

---

## 3. Time Log & Cost Breakdown

### Actual Time Spent (~5.0 Hours)

| Block                               | Hours  | Work Completed                                                                                                                                                                                      |
| :---------------------------------- | :----: | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Spec & Skill Extraction             | ~1.0 h | Audited Ref pp. 1–35, authored `CLAUDE.md` and `skills/squat-standards.yaml` (`v1.1.0`, 17 rules with `source_section`, `ref_pages`, and side-view flags).                                          |
| Core Implementation                 | ~2.0 h | Built across 4 isolated Claude Code sessions: schemas/loader/LLM failover, MediaPipe + kinematics, VLM-seeded NCC bar tracker + canvas player, `/api/assess` + consumer report + live Skill Editor. |
| Verification & Grounding Fixes      | ~1.5 h | Caught and fixed the LLM summary-vs-verdict contradiction, `< 75%` bar-coverage bypass, frame-index drift, progressive disclosure UX, and Vercel 504 / OpenRouter 401 failover bugs.                |
| Multi-Video Testing & Edge-Case Fix | ~0.5 h | Tested common sample squat video and non-squat push-up clip; added deterministic non-squat gates in `src/lib/kinematics.ts` and re-verified both videos on production.                              |

### Approximate Build & Per-Video Costs

| Cost Category                        | Actual Spend                                                                  | Paid Equivalent / Notes                                                                                                                                                                                                           |
| :----------------------------------- | :---------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Build (Coding & Infra)**           | **$0 incremental API/hosting** (covered by existing Claude Code & Gemini subscriptions) | Vercel (free tier, $0), Google AI Studio free tier ($0), OpenRouter free tier ($0).                                                                                                                                     |
| **Per-Video Runtime (2 API calls)**  | **$0.00 / video** on free tier                                                | ~**$0.004–$0.016 / video** at paid Gemini Flash token rates (1× `/api/bar-anchor` with 3–5 640px frames + 1× `/api/assess` with ~6–7k-token YAML, JSON telemetry, and <= 12 512px frames). Pose + NCC tracking run locally at $0. |
| **Unsuitable / Non-Squat Rejection** | **$0.00 / video**                                                             | Rejected deterministically in browser kinematics before any LLM API call fires.                                                                                                                                                   |

---

## 4. How AI Was Used: Delegation, Inspection & Meaningful Failures Fixed

### Multi-AI Workflow: What I Delegated vs. What I Owned & Inspected

I split AI usage intentionally into two distinct roles—**planning/research** vs. **code execution**—while keeping architecture decisions, domain verification, and testing strictly human-owned:

- **Delegated to Gemini (Web App, Gemini 4 Neon — Research, Spec & Prompt Engineering):**
  - Initial deconstruction of the 38-page assignment and reference PDF to surface hidden evaluation traps and structure all 17 rules into `skills/squat-standards.yaml`.
  - Technical research across engineering forums and Reddit (e.g., Vercel's 4.5 MB request-body ceiling, client-side MediaPipe WASM bundling pitfalls, full skill injection vs. RAG trade-offs, and late-2026 free-tier vision API routing).
  - Drafting `CLAUDE.md` and structuring the build into 4 isolated, scope-locked implementation prompts for Claude Code, plus targeted fix prompts as bugs surfaced during testing.
- **Delegated to Claude Code (VS Code, Opus 5.5, 4 scoped sessions separated by `/clear`):**
  - Next.js scaffolding, Zod schemas (`src/lib/schema.ts`), MediaPipe WASM/WebGL extraction (`poseExtractor.ts`), NCC barbell tracking (`barTracker.ts`), canvas overlay math (`AnnotatedPlayer.tsx`), API routes, deterministic gates (`assessmentGates.ts`), responsive Dark Studio UI, and running `tsc --noEmit` / `npm run build` after each session.
- **Owned & Manually Inspected:**
  - Audited all 35 reference pages line-by-line to verify exact `source_section` titles, Fig. 2-10 depth taxonomy, and contrarian low-bar cues (preventing generic gym advice from leaking into the skill).
  - Enforced Gemini 3.x API constraints (`gemini-3.8-flash` / `gemini-3.5-flash-lite`, explicitly forbidding deprecated `temperature`/`top_p`/`top_k` params that trigger HTTP 400).
  - Caught 6 pre-flight architectural gaps before Sessions 2–4 (single-pass 320px grayscale caching, missing YAML metrics/standing-end keyframes, portrait aspect-ratio canvas locking, monotonic MediaPipe timestamps, Vercel `outputFileTracingIncludes` to prevent `ENOENT` on `skills/`, and 12-keyframe payload capping).
  - Ran real videos locally and on Vercel, manually cross-checking raw per-rep telemetry against rendered UI cards, timestamps, and visual overlays to catch grounding, edge-case, and failover failures.

### Meaningful AI Mistake Caught & Corrected (Headline Case)

- **What failed (Before):** On the 2-rep official common sample video, inspecting raw telemetry beside the `gemini-3.5-flash-lite` report exposed two simultaneous grounding failures:
  1. **Self-contradiction + bypassed low-confidence rule:** The **Overall Summary** called the bar path _"mild forward offset relative to the midfoot, which is common and acceptable under lighter loads,"_ while the model simultaneously graded both Rep 1 and Rep 2 as **`does_not_meet_standard`**—even though Rep 1 had only **74% bar-tracking coverage** (violating the skill's explicit `> 25%` low-confidence -> `cannot_assess` rule) and the manual specifies no numeric drift cutoff.
  2. **Drifted frame indices:** Even when handed verified CV timestamps in the prompt, the model hallucinated `frame_index` values that had to be snapped back in post-processing (`CORRECTED: FRAME_INDEX`, 11 deterministic checks applied).

  ![Before fix (Findings tab): Rep 1 bar path graded "Doesn't meet standard" at 74% bar-tracking coverage, tagged LOW-CONFIDENCE SIGNAL and CORRECTED: FRAME_INDEX](./docs/evidence/common-sample-before-fix.png)

- **Root cause:** Confidence gating was left partly to LLM prompt adherence and post-hoc overrides _after_ generation, allowing the model to fail a noisy trace and write a summary that contradicted post-processed verdicts.
- **Architectural fix (`src/app/api/assess/route.ts` & `src/lib/assessmentGates.ts`):**
  - Moved deterministic `cannot_assess` locks **upstream** (before calling the LLM) and keyed the `< 75%` coverage lock dynamically on the `bar_path_trajectory` signal in `required_signals`—zero hardcoded rule IDs in API routes, preserving live YAML mutability.
  - Passed pre-locked verdicts directly into the prompt so `overall_summary` and **What to Do Next** stay consistent with final per-rep cards, while retaining post-processing as a hard safety net.
  - Applied progressive disclosure in `AssessmentReport.tsx` and `page.tsx`: consumer coaching (`Why`, `What to do`, compact `Observed:` + `Note / Uncertainty:`, and `Manual: <source_section> · Ref p. ...`) stays visible up front while raw telemetry and guardrail traces sit inside a 1-click expandable drawer.
- **Verified result (After):** On re-run, low-coverage bar-path reps locked cleanly upstream (`bar_path_vertical_over_midfoot#2: locked cannot_assess · bar tracking coverage 71% < 75% app guardrail`), `AI verdicts overridden`, `Citations corrected`, and `Frames snapped` all dropped to `0`, and Summary counts (`3 fails, 15 meets, 8 cannot assess = 26 findings`) aligned exactly with per-rep cards.

### Curated Design Decision Trace

> **Signal-keyed guardrail decision:** When hardening the `< 75%` bar-tracking rule, I initially specified applying it to `bar_path_vertical_over_midfoot`. Because `CLAUDE.md` forbids hardcoding rule IDs inside API routes, the implementation keyed the lock on any rule declaring `bar_path_trajectory` in `required_signals`—so renaming or adding a bar-path rule in the YAML during a live review automatically inherits the coverage guardrail with zero code changes.

---

## 5. Verification Evidence Across 2 Recordings

### Test 1 — Official Common Sample Video (Side-View Barbell Squat)

- **Input:** Common sample from assignment brief p. 1 (`810×1440`, `7.9s`, `119` frames at 15 fps, 2 reps).
- **Landmark placement:** Near-side hip, knee, ankle, heel, toe, and shoulder markers tracked the lifter cleanly without aspect-ratio drift on the portrait frame; observed points rendered solid emerald while occluded/low-confidence segments switched to hollow dashed amber.
- **Bar path:** VLM anchors seeded the NCC tracker across both reps; vertical midfoot plumb line aligned with the arch midpoint (`midpoint(heel, toe)`). Rep 2 dropped to 71% NCC coverage and deterministically triggered the `< 75%` `cannot_assess` guardrail instead of guessing.
- **Source grounding:** Every finding cited valid `source_section` headings and `Ref pp. 1–35` pages matching `skills/squat-standards.yaml` (`0` citation corrections needed). Contrarian manual cues appeared accurately (rejecting undersurface-of-thigh parallel per Fig. 2-10; cueing thumbs on top with elevated elbows; locking all 5 frontal/non-visual rules to `cannot_assess`).
- **Final feedback:** Summary, prioritized **What to Do Next** checklist, and per-rep cards aligned without contradiction; clicking any timestamp pill sought and paused `<video>` on the exact proof frame.
- **Live skill mutation check:** Editing a rule in the Skill Editor drawer confirmed Zod validation rejects malformed overrides (e.g., setting `cannot_assess` without a `cannot_assess_reason`) before hitting `/api/assess`, and valid edits re-evaluate in ~2–4 seconds without re-running browser CV.

The screenshots below are from a later run of the same clip. In that run both reps cleared the 75% gate (Rep 1 at 79% coverage, 78% overall with 4 anchors), so bar path was graded on both reps instead of locked. That gave 2 fails, 17 meets, and 7 cannot assess (26 findings), compared with the 71% lock described above. This is the run-to-run anchor variance described in Limitation 1.

**Summary tab:** annotated player (Rep/Phase HUD, joint angles, midfoot line, bar path, observed vs. estimated legend), overall summary, and the What to Do Next checklist with a jump-to-frame pill.

![Common sample: annotated player and overall summary](./docs/evidence/common-sample-squat-1.png)

**Findings tab:** per-rep card with `Why` / `What to do`, the `Observed:` metrics tagged `(estimated)` where low-confidence, `Note / Uncertainty:` stating that the manual gives no numeric tolerance, and the `Manual: <source_section> · Ref p. ...` citation.

![Common sample: per-rep findings with citation](./docs/evidence/common-sample-squat-2.png)

**Measurements tab:** capture check (2 reps, left-facing, side-on ratio 0.19, feet 100% visible, bar tracked 78%) and Rep 1 bottom-frame telemetry (hip −0.15 FL below knee, back angle 58.1°, Back Δ early ascent 1.7°, bottom dwell 0.33 s).

![Common sample: capture check and per-rep telemetry](./docs/evidence/common-sample-squat-3.png)

### Test 2 — Non-Squat Push-Up Video (Unsuitable Recording — Edge Case Caught & Fixed)

- **Input:** `vidssave.com_Push_up_variations.mp4` (`720×1280`, `7.9s`, `119` frames at 15 fps) — horizontal floor exercise with legs partially cropped.
- **Initial failure caught:** Although the app did not crash, found no barbell, and locked 16/26 findings to `cannot_assess`, the initial rep detector tracked vertical hip drop alone (`hip_y`). As a result, it miscounted 2 push-ups as 2 squat reps, spent both API calls, and awarded **6 green `meets_standard` badges** alongside barbell squat cues.
- **Fix (`src/lib/kinematics.ts`):** Added three conservative physics gates _before_ `/api/bar-anchor` or `/api/assess`:
  1. **Upright standing check:** Rejects horizontal floor exercises if 90th-percentile torso angle never reaches upright (`< 45°`).
  2. **Lower-body visibility check:** Rejects clips where near-side knee visibility `< 0.60` in `> 85%` of frames and feet are absent (while still allowing real standing squats with cropped feet if knees are visible).
  3. **Hip-flexion check:** Candidate reps must start upright and close the hip angle (`< 150°`).
- **Verified post-fix result:** Re-running the exact same push-up clip stopped cleanly at **Detecting reps & kinematics** with measured proof (_"knees were hard to see in 98% of the video and your feet in 100%"_), clear re-filming guidance, and **0 API calls spent**. Re-running the official common sample confirmed zero regression on valid squats.

![Push-up clip deterministic rejection](./docs/evidence/non-squat-pushup-rejected.png)

---

## 6. Production Reliability Fixes & Known Limitations

### Production Reliability Hardening

- **Vercel `HTTP 504` timeouts & OpenRouter `HTTP 401` masking:** Under Gemini free-tier latency/429s, sequential retries initially exceeded Vercel's 60s cap (returning HTML 504) and fell through to an unconfigured OpenRouter placeholder (returning 401 and masking the real Gemini error). Fixed by raising `export const maxDuration = 180` on both API routes, enforcing strict per-attempt `AbortSignal.timeout` limits (`25s` bar-anchor, `35s` assess) with a 500 ms failover backoff (skipped after a timeout), gating OpenRouter strictly on trimmed keys starting with `sk-or-`, and surfacing per-model failure reasons when all providers fail.
- **Upload UX polish:** Added smooth auto-scrolling to the processing progress card on file selection (and back to top when results render) so progress is immediately visible below the recording checklist.

### Known Limitations & Honest Trade-Offs

1. **VLM bar-anchor variance near the 75% tracking gate:** Gemini 3.x models reject `temperature: 0`. Small run-to-run pixel shifts in `/api/bar-anchor` can move a borderline rep from ~76% (graded) to ~71% (locked `cannot_assess`). Replacing VLM anchor seeding with a lightweight client-side ONNX/YOLO plate detector would make bar tracking fully deterministic.
2. **Subtle qualitative phrasing drift:** On Rep 1 `Hip Drive`, deterministic telemetry recorded `Back Δ +1.7°` (torso held steady / slightly more upright during early ascent), yet the LLM still wrote _"as the torso tips forward"_ due to `-0.40 SL` horizontal bar drift. Surfacing the exact deterministic telemetry alongside the prose makes this inspectable, and tighter metric-to-cue constraints would eliminate it.
3. **2D monocular side-view geometry limits:** Frontal-plane mechanics (stance width, 30° toe-out, knees out, grip symmetry) and non-visual cues (Valsalva bracing, chalk) cannot be assessed from a single side view; full assessment would require a front-3/4 camera angle.
4. **Free-tier API quotas:** Google AI Studio free tier (`~5 RPM` on `gemini-3.8-flash`) can throttle back-to-back uploads during heavy testing; automatic failover to `gemini-3.5-flash-lite` (`~15 RPM`) and optional OpenRouter Gemma 4 mitigates this for live demos.
