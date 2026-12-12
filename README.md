# Squat Analyzer

Browser-first side-view barbell squat analysis built against the 35-page low-bar back squat reference manual (`supplied Document_for_skill.pdf`, Ref pp. 1–35).

- **Live App:** https://squat-analyzer.vercel.app/
- **Repository:** https://github.com/ahsnify/squat-analyzer
- **Agent Skill:** [`skills/squat-standards.yaml`](./skills/squat-standards.yaml) (`v1.1.0`, 17 rules)
- **Engineering Write-Up:** [`BUILD_NOTE.md`](./BUILD_NOTE.md) (architecture, costs, AI debugging log, and 2-video verification evidence)

![Annotated player with overall summary on the common sample squat](./docs/evidence/common-sample-squat-1.png)

## How It Works

Uploaded videos stay in browser memory (`URL.createObjectURL`) and are never uploaded to a server. Every stage executes live on the uploaded clip with zero mocked steps.

```text
Browser (local video — never uploaded)
  1. Validate input (.mp4 / .webm / .mov, <= 60s, <= 50 MB)
  2. Sample frames at 15 fps + run MediaPipe PoseLandmarker (WebGL/WASM)
     └─ Caches 320px grayscale buffers in RAM (single decode pass)
  3. Run deterministic kinematics & non-squat gates (src/lib/kinematics.ts)
     └─ Facing detection, smoothing, canonical angles, hysteresis rep/bottom detection
  4. Track barbell path (1x POST /api/bar-anchor -> in-browser NCC patch tracker)
     └─ Frames below NCC 0.65 are marked occluded/estimated rather than fabricated
  5. Recompute final per-rep telemetry + validate with Zod (src/lib/schema.ts)
  6. Evaluate reps (1x POST /api/assess)
     └─ Injects full skills/squat-standards.yaml + deterministic telemetry + <= 12 keyframes
     └─ Upstream deterministic cannot_assess locks + post-check grounding audit
  7. Render synced <video> + <canvas> overlays, clickable timestamp findings & Skill Editor
```

## Key Behaviors Implemented

- **Document-driven assessment (not generic cues):** All 17 rules in `skills/squat-standards.yaml` map directly to Ref pp. 1–35 with exact `source_section` headings and `ref_pages` (e.g., rejecting "undersurface of thigh parallel" per Fig. 2-10, cueing thumbs-on-top straight wrists, ~45° inclined back angle, downward eye gaze, and hip drive straight up).
- **Observed vs. estimated provenance:** Every pose landmark (`visibility >= 0.60` = observed) and barbell point (`NCC >= 0.65` = observed) carries explicit provenance rendered as solid emerald vs. hollow dashed amber markers on the synchronized canvas overlay.
- **Explicit `cannot_assess` handling:** Five frontal-plane or non-visual criteria (stance width/toe-out, knee tracking, grip symmetry, breathing/Valsalva, chalk) lock deterministically to `cannot_assess`, alongside occluded joints, cropped feet, missing unrack/re-rack phases, and reps whose bar-tracking coverage falls below the 75% application guardrail.
- **Live rule mutation without code changes:** Open the **Skill** button in the top bar to inspect or edit `skills/squat-standards.yaml` in the browser and click **Re-evaluate Assessment** (~2–4s; reuses cached browser telemetry and keyframes without re-running CV). Editing the file on disk locally takes effect immediately on the next request.

## Stack & External Services

- **App & Hosting:** Next.js 16 (App Router), TypeScript, Tailwind CSS, deployed on Vercel Hobby (`maxDuration = 180` on the Node.js `/api/bar-anchor` and `/api/assess` routes; `outputFileTracingIncludes` bundles `skills/`).
- **Client CV:** `@mediapipe/tasks-vision@1.4.0` (`pose_landmarker_full` float16; WASM loaded from a jsDelivr CDN pinned to the same version), custom constrained-window NCC barbell tracker.
- **Skill Parsing & Schemas:** `js-yaml` + `zod` (strict 3-state verdict enum: `meets_standard` | `does_not_meet_standard` | `cannot_assess`).
- **Vision / Grading APIs (`src/lib/llm.ts`: Gemini via the `@google/genai` SDK with SDK retries disabled, OpenRouter via `fetch` to its chat-completions endpoint; capped at 2 calls/video):**
  1. Primary: Google AI Studio `gemini-3.8-flash`
  2. Fallback 1: Google AI Studio `gemini-3.5-flash-lite`
  3. Fallback 2 (optional): OpenRouter `google/gemma-4-26b-a4b-it:free` (enabled only when `OPENROUTER_API_KEY` starts with `sk-or-`)

## Local Setup

### Prerequisites

- Node.js 20+ and npm
- A free [Google AI Studio](https://aistudio.google.com/) API key (no credit card required)
- Optional: a free [OpenRouter](https://openrouter.ai/keys) API key as a rate-limit backup

### Install & Configure

```bash
git clone https://github.com/ahsnify/squat-analyzer.git
cd squat-analyzer
npm install
cp .env.example .env.local
```

Populate `.env.local` (never commit secrets):

```env
GEMINI_API_KEY=your_google_ai_studio_key
GEMINI_MODEL=gemini-3.8-flash
GEMINI_FALLBACK_MODEL=gemini-3.5-flash-lite

# Optional backup if Gemini free-tier quota throttles (must start with sk-or-)
OPENROUTER_API_KEY=
OPENROUTER_FALLBACK_MODEL=google/gemma-4-26b-a4b-it:free
```

### Run & Verify

```bash
npm run dev
```

1. Open `http://localhost:3000/api/skill` to verify `skills/squat-standards.yaml` loads and parses cleanly.
2. Open `http://localhost:3000` and upload a side-view barbell squat video (`.mp4`, `.webm`, or `.mov`, up to 60s / 50 MB).
3. Run static checks and production build verification:

```bash
npm run typecheck && npm run build
```

## Project Layout

```text
skills/
  squat-standards.yaml          # Standalone, live-editable 17-rule agent skill (Ref pp. 1–35)
docs/
  evidence/                     # Verification screenshots referenced in BUILD_NOTE.md
src/
  app/
    layout.tsx                  # Fonts + root layout
    page.tsx                    # Main upload -> process -> review flow + audit footer
    api/
      skill/route.ts            # GET parsed skill YAML
      bar-anchor/route.ts       # 1x VLM call: localize barbell sleeve/plate center on keyframes
      assess/route.ts           # 1x VLM call: grounded per-rep assessment + deterministic locks
  components/
    VideoUploader.tsx           # Format/limit specs, checklist, stepped progress, error states
    AnnotatedPlayer.tsx         # Aspect-locked <video> + synced <canvas>, slow-mo, frame step
    AssessmentReport.tsx        # Summary, clickable timestamp findings, Cannot Assess, telemetry
    SkillEditorDrawer.tsx       # Live YAML editor + Zod validation + Re-evaluate trigger
    TelemetryPanel.tsx          # Measurements tab: capture check + raw per-rep telemetry
  lib/
    poseExtractor.ts            # Single-pass 15 fps sampling, MediaPipe Pose, 320px gray cache
    kinematics.ts               # Smoothing, canonical angles, rep detector, non-squat gates
    barTracker.ts               # VLM anchor seeding + client NCC patch tracker + coverage gate
    assessClient.ts             # One-time telemetry + <= 12 keyframe bundle; reused on re-evaluate
    assessmentGates.ts          # Per-signal visibility/coverage gates -> deterministic cannot_assess
    llm.ts                      # Failover client with per-attempt timeouts & Gemini 3.x guardrails
    schema.ts                   # Zod schemas for skill, telemetry, and assessment payloads
    skillParse.ts               # Shared browser/server YAML + Zod validation
    skillLoader.ts              # Server-side YAML loader (read fresh from disk on every request)
    pipelineError.ts            # Typed consumer-facing pipeline errors
```
