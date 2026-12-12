# CLAUDE.md — AI Side-View Barbell Squat Analyzer

## Mission & Non-Negotiable Principles

We are building a consumer-facing Next.js (App Router, TypeScript) web app deployed on Vercel that accepts a newly uploaded side-view barbell squat video, tracks landmarks and barbell path, renders synchronized movement overlays, and produces structured per-rep coaching feedback grounded strictly in `skills/squat-standards.yaml`.

Accuracy, verifiable evidence, and epistemic honesty matter more than visual flash. An honest `cannot_assess` is ALWAYS better than invented precision or generic fitness advice.

---

## Hard Architecture Constraints (NEVER Violate)

1. **Zero Server Video Uploads (Vercel 4.5 MB Limit):**
   - NEVER `POST` raw video files to `/api/*`. Keep video local in browser memory (`URL.createObjectURL(file)`).
   - Server API routes may ONLY receive lightweight JSON telemetry + small resized JPEG keyframes (max width 640px, quality ~0.75, total payload strictly < 1.5 MB).
2. **Client-Side Computer Vision Only:**
   - Run `@mediapipe/tasks-vision` (`PoseLandmarker`, `pose_landmarker_full` or `heavy` float16) strictly in `"use client"` modules via WebGL/WASM.
   - NEVER import MediaPipe WASM binaries through Next.js bundling. Load WASM via a pinned jsDelivr CDN URL (e.g., `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm`) or from `public/wasm`.
3. **Deterministic Kinematics — Never Let LLMs Guess Timestamps or Angles:**
   - Rep boundaries, bottom frames (`t_bottom`), joint angles, bar horizontal drift, heel lift, and visibility scores MUST be computed deterministically in TypeScript (`src/lib/kinematics.ts`).
   - Smooth raw landmark trajectories (median spike rejection + 5-frame moving average or One-Euro filter) before computing derivatives or rep extrema.
   - Compute angles using the manual's exact geometry:
     - `hip_angle`: plane of torso (near shoulder → near hip) to femur (near hip → near knee)
     - `knee_angle`: femur (near hip → near knee) to tibia (near knee → near ankle)
     - `back_angle`: plane of torso (near shoulder → near hip) relative to horizontal floor
4. **Decoupled, Live-Editable Agent Skill:**
   - NEVER hardcode squat technique rules, pass/fail thresholds, or coaching cues inside TypeScript components or API routes.
   - `/api/assess` MUST dynamically load `skills/squat-standards.yaml` from disk (using `js-yaml`) OR accept a live-edited YAML override string from the UI Skill Editor so changing a rule immediately changes assessment output without touching app code or re-running CV.
5. **Observed vs. Estimated Provenance Everywhere:**
   - Every tracked point in telemetry MUST carry `provenance: "observed" | "estimated" | "occluded"`.
   - Landmarks with MediaPipe `visibility < 0.60` or bar frames with NCC correlation `< 0.65` MUST NOT be plotted as solid observed points. Render observed points as solid markers/lines and estimated/occluded points as hollow dashed amber markers/segments.
6. **Strict Grounding & Anti-Hallucination Policy:**
   - Use structured JSON outputs (Zod schema / Gemini `responseSchema`) locking every finding's verdict to:
     `"meets_standard" | "does_not_meet_standard" | "cannot_assess"`.
   - Every finding MUST include: `rep_number` (or `"set_level"`), `rule_id`, `criterion_name`, `source_section` (exact manual section heading from the YAML), `ref_pages`, `verdict`, `timestamp_sec`, `frame_index`, `observed_measurement`, `explanation`, `actionable_feedback`, and `uncertainty_note`.
   - NEVER invent numeric cutoffs (e.g., "bar drift > 3 cm fails") and attribute them to the reference document. For qualitative standards, report observed measurements as context and state explicitly when the reference document specifies no numeric tolerance.
   - Any rule marked `side_view_assessability: cannot_assess` in the YAML MUST deterministically output `cannot_assess`—never allow the LLM to override it.

---

## Repository Structure

    ├── skills/
    │   └── squat-standards.yaml          # Single source of truth for all squat rules (live-editable)
    ├── src/
    │   ├── app/
    │   │   ├── page.tsx                  # Main consumer flow: Upload -> Process -> Review & Scrub
    │   │   └── api/
    │   │       ├── bar-anchor/route.ts   # VLM via llm.ts: locate barbell sleeve/plate center on 3–5 keyframes
    │   │       ├── assess/route.ts       # Reads YAML skill + telemetry + rep keyframes -> structured JSON
    │   │       └── skill/route.ts        # GET default skills/squat-standards.yaml for UI Skill Inspector
    │   ├── components/
    │   │   ├── VideoUploader.tsx         # Formats (.mp4/.webm/.mov, ≤60s, ≤50MB), recording tips, progress/errors
    │   │   ├── AnnotatedPlayer.tsx       # <video> + synced <canvas> (requestVideoFrameCallback), Rep/Phase HUD, depth line, legend & layer toggles
    │   │   ├── AssessmentReport.tsx      # Summary + "What to Do Next" checklist, per-rep findings with clickable seek timestamps, Uncertainty disclosure card, Cannot Assess panel, pipeline footer
    │   │   └── SkillEditorDrawer.tsx     # Live YAML viewer/editor + "Re-evaluate Assessment" trigger
    │   └── lib/
    │       ├── llm.ts                    # Gemini primary -> Gemini fallback -> OpenRouter fallback wrapper
    │       ├── poseExtractor.ts          # Client-side frame sampling (15 fps) + MediaPipe PoseLandmarker
    │       ├── barTracker.ts             # VLM anchor seeding + client NCC patch tracker + confidence gating
    │       ├── kinematics.ts             # Facing detection, smoothing, angles, hysteresis rep & bottom detector
    │       ├── schema.ts                 # Shared Zod schemas for telemetry, skill YAML, and assessment output
    │       └── skillLoader.ts            # YAML parser + validator
    ├── CLAUDE.md
    ├── BUILD_NOTE.md
    └── README.md

---

## Visual Design & Responsive UI System

Build a sleek, modern consumer-grade sports-analytics interface (never a plain default dev form or generic SaaS template):

- **Theme & Palette (Dark Studio Mode):** Dark surfaces make video playback and pose/bar-path overlays dramatically clearer. Use deep obsidian/slate surfaces (`bg-zinc-950` canvas, `bg-zinc-900/70` elevated cards with subtle `border-white/10` and `backdrop-blur-md` glassmorphism), crisp high-contrast text (`text-zinc-100` primary, `text-zinc-400` secondary), and cohesive semantic accents:
  - Primary brand / interactive accent: Emerald-to-Sky (`#6ee7b7` / `#38bdf8`)
  - Observed CV markers & `meets_standard` badges: Emerald (`emerald-400`)
  - Estimated/uncertain CV markers & warnings: Amber (`amber-400`)
  - `does_not_meet_standard` badges: Rose (`rose-400`)
  - `cannot_assess` badges: Neutral Slate (`zinc-400`)
- **Typography:** Load a distinctive geometric display/UI font via `next/font/google` (`Bricolage Grotesque` or `Plus Jakarta Sans` for headings, `Inter` for coaching copy, and `JetBrains Mono` for timestamps, frame indices, and joint-angle readouts). Use tabular numerals (`tabular-nums`) for all live angles and timestamps.
- **Responsive Layout & Breakpoints:**
  - **Desktop (`lg:` 1024px+):** Two-column studio workspace—sticky annotated `<video>` + `<canvas>` player (~58% width) on the left, scrollable tabbed Summary / Per-Rep Findings / Cannot Assess panel (~42% width) on the right.
  - **Tablet & Mobile (`< 1024px`):** Clean single-column vertical stack—annotated video player pinned cleanly at top with full aspect-ratio preservation (never squished or overflowing horizontally), touch-friendly playback/overlay toggles (`min-h-[44px]`), and collapsible rep accordions below.
- **Polish & Micro-Interactions:**
  - Drag-and-drop upload dropzone with visual hover state, inline recording checklist pills, and an animated stepped progress tracker during processing.
  - Subtle hover highlights on clickable finding timestamps showing a "Jump to frame" affordance.
  - Keep animations lightweight (CSS transitions only; zero heavy animation bundles that could compete with video frame rendering).

---

## Required Consumer UX States

- Display supported formats (`.mp4`, `.webm`, `.mov`), max duration (`60s`), max size (`50 MB`), and side-view framing checklist on the upload screen.
- Show granular progress stages: `Validating video` → `Extracting pose landmarks` → `Tracking barbell path` → `Detecting reps & kinematics` → `Evaluating against skill`.
- Handle failures cleanly without crashing: non-squat videos, zero reps detected, cropped feet, oblique camera angles (`|x_L_sh - x_R_sh| / torso_len > 0.35`), or missing API keys must surface clear consumer explanations.
- Clicking any finding's timestamp MUST seek the `<video>` directly to that exact frame and pause so the user can inspect the visual proof on the canvas overlay.
- **Annotated Video Overlays (`AnnotatedPlayer.tsx`):** Render a live Rep & Phase HUD (e.g., `Rep N • BOTTOM`), a horizontal patella-to-hip depth reference line at bottom frames, and a clear `Observed (solid)` vs. `Estimated/Occluded (dashed amber)` legend.
- **Uncertainty & Qualitative Standards Disclosure (`AssessmentReport.tsx`):** Display a concise `"How Uncertainty & Qualitative Standards Work"` disclosure card in the report explaining how the app behaves when the video is occluded/cropped OR when the reference manual specifies a qualitative standard with no numeric threshold.
- **Actionable Overall Summary & Transparency (`AssessmentReport.tsx`):** In the Overall Summary, include a plain-English `"What to Do Next"` prioritized coaching checklist for non-technical users, plus a subtle footer disclosure noting zero mocked pipeline steps.

---

## Engineering & Verification Rules for Claude Code

- Use Tailwind CSS + clean minimal components (`lucide-react` icons). Keep UI legible, responsive, and clutter-free.
- Do not install heavy unneeded packages (no `ffmpeg.wasm`, no `@tensorflow/tfjs`, no database ORMs).
- Environment variables: `GEMINI_API_KEY` (free tier from Google AI Studio), `GEMINI_MODEL` (default `gemini-3.8-flash`), `GEMINI_FALLBACK_MODEL` (default `gemini-3.5-flash-lite`), and optional `OPENROUTER_API_KEY` + `OPENROUTER_FALLBACK_MODEL` (default `google/gemma-4-26b-a4b-it:free`). Never commit `.env.local`; maintain `.env.example`.
- Implement a clean wrapper `src/lib/llm.ts` that calls `GEMINI_MODEL` first and automatically falls back to `GEMINI_FALLBACK_MODEL` (and `OPENROUTER_FALLBACK_MODEL` if configured) on HTTP 429/503 errors with short backoff.
- **Gemini 3.6+/3.8 API Guardrail:** NEVER pass `temperature`, `top_p`, or `top_k` in Gemini API config (deprecated on Gemini 3.6+/3.8), and NEVER end `contents` with a prefilled `model` turn.
- Keep API calls strictly capped at 2 requests per uploaded video (1 batched call for `/api/bar-anchor`, 1 batched call for `/api/assess`) so free-tier RPM/RPD limits are never exhausted.
- After every module, run `npm run typecheck` (`tsc --noEmit`) and verify build integrity before moving on.
- Never fabricate test results or mock the upload-to-assessment pipeline. Every feature must execute live on a newly uploaded video.
