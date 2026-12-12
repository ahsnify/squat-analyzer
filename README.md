# Squat Analyzer — Side-View Barbell Squat Coaching App

<<<<<<< HEAD
A browser-first, evidence-grounded barbell squat analyzer built against a structured 35-page _Starting Strength_–based reference manual (`skills/squat-standards.yaml`, v1.1.0, 17 rules).
=======
A browser-first, evidence-grounded barbell squat analyzer built against a structured 35-page *Starting Strength*–based reference manual (`skills/squat-standards.yaml`, v1.1.0, 17 rules).
>>>>>>> da58ee96034e2fb6d4b211c7c761354e319176f8

- **Live App:** https://squat-analyzer.vercel.app/
- **Repository:** https://github.com/ahsnify/squat-analyzer

## What It Does

- **Private in-browser computer vision:** Video files never leave the user's device. MediaPipe `PoseLandmarker` (WebGL/WASM) runs client-side at 15 fps to extract 33 body landmarks per frame.
- **Hybrid barbell tracking:** A single `/api/bar-anchor` vision call locates the barbell end/collar on selected keyframes, seeding an in-browser Normalized Cross-Correlation (NCC) tracker across the set. Frames with weak tracking are rendered distinctly (dashed amber vs. solid) and never silently smoothed into false certainty.
- **Deterministic kinematics & rep segmentation:** TypeScript computes rep boundaries, standing vs. bottom phases, torso/back angle, hip angle, knee angle, hip-below-knee depth, hip rise speed, and midfoot alignment. Non-squat floor exercises and cropped lower-body clips are rejected locally before any API call is spent.
- **Skill-grounded per-rep grading:** One batched `/api/assess` call grades each rep against `skills/squat-standards.yaml` using compact keyframes and measured telemetry, returning plain-English coaching, clickable frame timestamps, and exact `Ref p.` + `source_section` manual citations.
- **Epistemic honesty (`Cannot Assess`):** Five frontal-plane or non-visual criteria (stance width/toe-out, knee valgus, grip width/symmetry, breathing/bracing, chalk) are locked as `cannot_assess` from side-view video. Criteria missing required signals (e.g., `< 75%` bar tracking coverage, cropped feet, missing unrack/re-rack) are deterministically locked before LLM evaluation.
- **Live editable agent skill:** Open the **Skill** drawer in the header to inspect or edit the YAML ruleset and re-run grading directly on the cached browser telemetry + keyframes (zero CV re-processing).

## Architecture Overview

```text
Browser (Video never uploaded)
  ├── 1. Validate video (.mp4 / .webm / .mov, <= 60s, <= 50MB)
  ├── 2. MediaPipe PoseLandmarker (WebGL/WASM, 15 fps)
  ├── 3. Preliminary rep detection + non-squat / visibility guardrails (kinematics.ts)
  ├── 4. Barbell tracking: 1x /api/bar-anchor seed -> in-browser NCC tracker (barTracker.ts)
  ├── 5. Deterministic per-rep kinematics & Zod telemetry validation (schema.ts)
  └── 6. 1x /api/assess call (keyframes + telemetry + skills/squat-standards.yaml)
            └── Deterministic upstream locks + post-check grounding audit
            └── Interactive AnnotatedPlayer + AssessmentReport + SkillEditorDrawer
```

**Zero mocked pipeline steps:** Every metric, overlay, and verdict is computed live from the uploaded video.

## Tech Stack

- **Frontend & Hosting:** Next.js (App Router), TypeScript, Tailwind CSS, Vercel Hobby (`maxDuration = 180`)
- **Client CV:** `@mediapipe/tasks-vision` (`PoseLandmarker`), custom NCC bar tracker
- **Agent Skill:** `skills/squat-standards.yaml` (`barbell_squat_reference_standards` v1.1.0, parsed via `yaml` + `zod`)
- **LLM Failover Chain (`src/lib/llm.ts`):**
  1. Primary: `gemini-3.8-flash` (Google AI Studio)
  2. Fallback 1: `gemini-3.5-flash-lite`
  3. Fallback 2 (optional): `google/gemma-4-26b-a4b-it:free` via OpenRouter (active only when a valid `sk-or-` key is configured)

## Local Setup

### 1. Install dependencies

```bash
npm install
```

### 2. Configure environment variables

Copy `.env.example` to `.env.local` and add your API key(s):

```bash
cp .env.example .env.local
```

```env
GEMINI_API_KEY=your_google_ai_studio_key
GEMINI_MODEL=gemini-3.8-flash
GEMINI_FALLBACK_MODEL=gemini-3.5-flash-lite

# Optional backup if Gemini free-tier quota throttles (must start with sk-or-)
OPENROUTER_API_KEY=
OPENROUTER_FALLBACK_MODEL=google/gemma-4-26b-a4b-it:free
```

### 3. Run locally

```bash
npm run dev
```

Open [http://localhost:3000](http://localhost:3000). To confirm the YAML skill loads cleanly, visit [http://localhost:3000/api/skill](http://localhost:3000/api/skill).

### 4. Typecheck & Production Build

```bash
npm run typecheck && npm run build
```

## Editing the Agent Skill

All domain standards live in `skills/squat-standards.yaml` (zero hardcoded rule IDs in API routes). Each rule defines its `source_section`, `ref_pages`, required kinematic signals, side-view assessability, qualitative/numeric grounding notes, and coaching cues. You can edit the file in the repo or test changes live in the UI via **Skill → Re-evaluate Assessment**.

See [`BUILD_NOTE.md`](./BUILD_NOTE.md) for architecture trade-offs, verification evidence across three test videos, AI failures caught and fixed, and known limitations.
