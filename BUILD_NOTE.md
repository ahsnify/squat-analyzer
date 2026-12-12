# Build Note — AI Side-View Barbell Squat Analyzer

- **Live Deployment:** https://squat-analyzer.vercel.app/
- **Repository:** https://github.com/ahsnify/squat-analyzer
- **Total Time Spent:** ~5 hours (within the 4–6 hour time box)

---

## 1. Architecture & Key Design Decisions

### Why In-Browser CV + Full Skill Injection (No GPU Backend, No RAG)

- **Zero-GPU client processing:** Running MediaPipe `PoseLandmarker` and the NCC barbell tracker directly in the browser keeps raw user video private on-device, eliminates video upload latency/body-size limits on Vercel Hobby, and scales at `$0` compute cost.
- **Full structured skill injection over RAG:** The entire 35-page manual distilled cleanly into a 17-rule YAML specification (`skills/squat-standards.yaml`, v1.1.0) small enough to inject in full into `/api/assess`. Full injection prevents RAG retrieval misses, keeps `Ref p.` and `source_section` citations deterministic, and lets anyone edit the skill live in the UI and re-grade cached telemetry immediately.
- **Capped at 2 API calls per video:** One `/api/bar-anchor` call to seed the NCC tracker, and one batched `/api/assess` call for all reps. Re-evaluating after editing the YAML skill makes only 1 call and skips CV completely.
- **Deterministic math, qualitative LLM reasoning:** Joint angles, rep boundaries, timing, and tracking coverage are computed deterministically in TypeScript (`src/lib/kinematics.ts`, `src/lib/barTracker.ts`). The LLM grades qualitative standards using keyframes + telemetry and is strictly bounded by schema validation and deterministic guardrails.

### Separating Manual Standards from App Guardrails

Where the reference manual states a rule qualitatively without a numeric threshold (e.g., bar-path verticality, hip drive, approximate ~45° torso angle), the app explicitly discloses that measurements are context only—avoiding fabricated pass/fail cutoffs. Operational gates (such as `< 75%` bar-tracking coverage) are explicitly labeled as **application tracking-confidence guardrails**, never presented as rules from the manual.

---

## 2. Meaningful AI Mistake Caught & Fixed

### The Failure (Observed on the Official Common Sample Video)

During verification of the 2-rep common sample squat clip, inspecting the raw telemetry alongside the AI report exposed two simultaneous grounding errors from `gemini-3.5-flash-lite`:

1. **Self-contradiction + ignoring the low-confidence coverage rule:** In `Overall summary`, the model wrote that the bar path showed _"mild forward offset... common and acceptable under lighter loads."_ Yet in the `Findings` tab, it graded **both Rep 1 and Rep 2** as **`Doesn't meet standard`**—even though Rep 1's bar tracking coverage was only **74%** (`26%` low-confidence, violating the skill's `> 25%` low-confidence → `cannot_assess` rule).
2. **Hallucinated `frame_index` values:** Even with verified CV timestamps in the prompt, the model drifted on `frame_index` fields across both reps, triggering 11 post-hoc grounding checks (`CORRECTED: FRAME_INDEX`).

### Root Cause

Confidence gating relied too heavily on the LLM respecting the YAML threshold during generation and on post-hoc overrides _after_ the model had already drafted `overall_summary`. That allowed the model to fail a noisy bar trace and produce summary prose that contradicted its own verdicts.

### The Fix

- **Upstream deterministic pre-locking:** Moved `< 75%` coverage gating ahead of the LLM call—dynamically locking any rule whose required signal includes `bar_path_trajectory` (keyed on signal metadata in the YAML rather than hardcoded rule IDs) whenever bar coverage falls below `75%`.
- **Coherent prompt handoff:** Passed pre-locked `cannot_assess` verdicts into `/api/assess` so `overall_summary` and `What to Do Next` stay strictly consistent with per-rep grades.
- **Explicit audit trail:** Surfaced all deterministic locks, frame snaps, and model/fallback provenance inside the **Evaluation audit trail** and bottom pipeline footer.

### Verified Outcome

On re-run, low-coverage bar-path reps locked cleanly before LLM generation (`bar_path_vertical_over_midfoot#2: locked cannot_assess - bar tracking coverage 71% < 75% app guardrail`), `AI verdicts overridden` and `Frames snapped` dropped to `0`, and `Overall summary`, `What to Do Next`, and per-rep cards aligned cleanly.

---

## 3. Verification Evidence Across 3 Distinct Recordings

### Test 1: Official Common Sample Squat Video (Standard Side-View)

- **Input:** Official sample video from the assignment brief (`810×1440`, `7.9 s`, `119 frames` at `15 fps`, 2 reps).
- **Result:** Cleanly detected 2 reps, rendered live skeleton, depth line, vertical midfoot reference line, solid-vs-dashed bar path, and Rep/Phase HUD. Graded all 17 rules per rep/set (26 total grounded items) with clickable frame jumps and verified `Ref p.` + `source_section` citations. Correctly locked the 5 frontal-plane/non-visual rules and missing unrack/re-rack safety to `Cannot Assess`. Re-verified after the final kinematics guardrail update with zero regressions.

### Test 2: Non-Side-Angle Squat Video (Difficult Recording)

- **Input:** Alternate squat recording filmed off-axis (not a pure side profile).
- **Result:** Completed analysis cleanly without crashing, detected squat repetitions, and generated grounded assessment output while preserving browser-only processing.

### Test 3: Push-Up Video (Unsuitable / Non-Squat Recording — Caught & Fixed an Edge Case)

- **Input:** `vidssave.com Push up variations.mp4` (`720×1280`, `7.9 s`, `119 frames` at `15 fps`) — side-view horizontal push-ups with lower legs cropped out of frame.
- **Initial Failure Caught:** Because the initial rep detector tracked vertical hip displacement alone, it miscounted 2 push-ups as 2 squat reps, spent both API calls, and—although the LLM rightly identified _"a floor exercise rather than a low-bar back squat"_ and locked 16/26 findings to `Cannot Assess`—still awarded **6 `Meets standard` badges** and displayed squat coaching cues in `What to Do Next`.
- **Fix (`src/lib/kinematics.ts`):** Added conservative deterministic gates before `/api/bar-anchor` or `/api/assess`:
  1. **Upright torso check:** Rejects horizontal floor exercises where 90th-percentile torso angle never reaches upright (`< 45°`).
  2. **Lower-body visibility check:** Rejects clips where near-side knee visibility is `< 0.60` in `> 85%` of frames AND feet are invisible in `> 85%` of frames (while still allowing upright squats with cropped feet if knees are visible).
  3. **Hip-flexion check:** Candidate reps must start upright and close the hip angle (`< 150°`) when hip/knee landmarks are visible.
- **Verified Post-Fix Result:** Re-running the exact same push-up clip stopped cleanly at **Detecting reps & kinematics** with quantified user feedback (_"Your legs and knees are out of frame, so we can't verify any squat repetitions. Your knees were hard to see in 98% of the video and your feet in 100%."_) and skipped both `/api/bar-anchor` and `/api/assess` (`0` API calls spent).

---

## 4. Production Reliability & UX Fixes

- **Vercel `HTTP 504` timeouts & OpenRouter `HTTP 401` masking:** During live production testing under Gemini free-tier throttling, sequential model retries exceeded the 60s route cap (returning HTML `504`s), and an unauthenticated fallback key masked the real upstream Gemini error with OpenRouter `HTTP 401`. Fixed by raising `export const maxDuration = 180` on `/api/assess` and `/api/bar-anchor`, enforcing strict per-attempt timeouts (25s / 35s) with `<= 1s` failover delay in `src/lib/llm.ts`, gating OpenRouter on non-empty `sk-or-` keys, and reporting per-model failure reasons cleanly.
- **Upload progress visibility:** Added smooth auto-scrolling to the processing card on upload (and back to top when results mount) so users immediately see progress below the recording checklist.

---

## 5. Known Limitations & Honest Trade-Offs

1. **VLM bar-anchor variance near the 75% tracking gate:** Gemini 3.x models do not support `temperature: 0`, so `/api/bar-anchor` collar coordinates can vary by a few pixels across runs. On borderline clips where NCC coverage sits near `75%`, one run can land at `74%` (deterministically locked to `Cannot Assess`) while another lands above `75%` and gets graded.
2. **Single-camera 2D side-view limits:** Frontal-plane mechanics (stance width, toe-out angle, knee valgus, grip symmetry) and non-visual cues (breathing/bracing, chalk) are fundamentally unobservable from a side view and remain locked to `Cannot Assess`.
3. **Subtle qualitative phrasing drift:** On qualitative criteria without numeric cutoffs (e.g., `Hip Drive`), the VLM can occasionally over-index on visual bar drift rather than a small numeric angle delta (for example, noting forward torso tip when deterministic `Back Δ` measured `+1.7°`). Raw measured telemetry is always shown directly on each card so users and coaches can verify the exact numbers.
4. **High-bar vs. low-bar scope:** The reference manual specifies low-bar back squat mechanics; high-bar squats are surfaced with an explicit caveat rather than forcing low-bar torso-angle standards silently.
5. **Free-tier API quotas:** Running on Google AI Studio free tier (~5 RPM on `gemini-3.8-flash`) can trigger rate limits under rapid back-to-back testing; automatic failover to `gemini-3.5-flash-lite` and OpenRouter mitigates this in production.

---

## 6. Time Log (~5 Hours Total)

- **~1.0 hr:** Manual decomposition into `skills/squat-standards.yaml` (v1.1.0, 17 rules with `source_section` and `ref_pages`), architecture planning, and `CLAUDE.md` constraints.
- **~2.0 hrs:** Core implementation across 4 scoped sessions (MediaPipe pose extraction, NCC bar tracker + `/api/bar-anchor`, deterministic kinematics, `/api/assess` + guardrails, interactive `AnnotatedPlayer`, `AssessmentReport`, and live `SkillEditorDrawer`).
- **~1.5 hrs:** End-to-end verification, catching and fixing the LLM grounding/coverage-gate contradiction, Vercel deployment, fixing `504`/`401` failover handling, and upload auto-scroll polish.
- **~0.5 hr:** Multi-video testing (common sample, oblique squat, push-up clip), fixing the deterministic non-squat rejection in `kinematics.ts`, regression testing, and finalizing documentation.
