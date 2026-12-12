"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Activity, ChevronDown, FileCode, RotateCcw, ShieldCheck } from "lucide-react";
import VideoUploader, {
  PIPELINE_STAGES,
  type StageId,
  type StageState,
  type UploaderError,
} from "@/components/VideoUploader";
import AnnotatedPlayer, { type AnnotatedPlayerHandle } from "@/components/AnnotatedPlayer";
import AssessmentReport, { type AssessErrorView } from "@/components/AssessmentReport";
import SkillEditorDrawer from "@/components/SkillEditorDrawer";
import TelemetryPanel from "@/components/TelemetryPanel";
import { extractPose, preloadPoseModel, validateVideoFile, type PoseExtraction } from "@/lib/poseExtractor";
import { analyzeKinematics, buildTelemetry, type KinematicsResult } from "@/lib/kinematics";
import { runBarTracking } from "@/lib/barTracker";
import { isPipelineError } from "@/lib/pipelineError";
import {
  buildAssessBundle,
  buildAssessTelemetry,
  describeAssessError,
  requestAssessment,
  type AssessBundle,
} from "@/lib/assessClient";
import { TelemetrySchema, type AssessResponse, type BarTrackingSummary, type FrameTelemetry } from "@/lib/schema";

interface AnalysisResult {
  extraction: PoseExtraction;
  /** Telemetry frames: pose from extraction + bar points from the tracker. */
  frames: FrameTelemetry[];
  barTracking: BarTrackingSummary;
  kinematics: KinematicsResult;
  telemetryValid: boolean;
  telemetryIssues: string[];
}

const initialStages = (): StageState[] => PIPELINE_STAGES.map((s) => ({ ...s, status: "pending" }));

async function makeBundle(r: Pick<AnalysisResult, "extraction" | "frames" | "kinematics" | "barTracking">, onProgress?: (d: number, t: number) => void) {
  const telemetry = buildAssessTelemetry(r.frames, r.kinematics, r.barTracking, r.extraction.meta);
  return buildAssessBundle(r.extraction, telemetry, onProgress);
}

export default function Home() {
  const [stages, setStages] = useState<StageState[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<UploaderError | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [result, setResult] = useState<AnalysisResult | null>(null);

  // Skill-grounded assessment (decoupled from CV: re-evaluation reuses the bundle).
  const [assessment, setAssessment] = useState<AssessResponse | null>(null);
  const [assessing, setAssessing] = useState(false);
  const [assessError, setAssessError] = useState<AssessErrorView | null>(null);
  const [editorOpen, setEditorOpen] = useState(false);
  const bundleRef = useRef<AssessBundle | null>(null);
  const skillOverrideRef = useRef<string | null>(null);
  const assessAbortRef = useRef<AbortController | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const playerRef = useRef<AnnotatedPlayerHandle>(null);

  useEffect(() => {
    preloadPoseModel();
  }, []);

  // Release the object URL and hidden decoder when replaced / unmounted.
  useEffect(() => () => {
    if (videoUrl) URL.revokeObjectURL(videoUrl);
  }, [videoUrl]);
  useEffect(() => () => result?.extraction.dispose(), [result]);

  // When analysis finishes and the player + report mount, return to the top.
  const hasResult = result !== null;
  useEffect(() => {
    if (!hasResult) return;
    const reduce = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;
    window.scrollTo({ top: 0, behavior: reduce ? "auto" : "smooth" });
  }, [hasResult]);

  const patchStage = useCallback((id: StageId, patch: Partial<StageState>) => {
    setStages((prev) => prev?.map((s) => (s.id === id ? { ...s, ...patch } : s)) ?? prev);
  }, []);

  const reset = useCallback(() => {
    abortRef.current?.abort();
    assessAbortRef.current?.abort();
    bundleRef.current = null;
    setStages(null);
    setError(null);
    setFile(null);
    setVideoUrl(null);
    setResult(null);
    setAssessment(null);
    setAssessError(null);
    setAssessing(false);
    setBusy(false);
  }, []);

  const run = useCallback(
    async (f: File) => {
      abortRef.current?.abort();
      assessAbortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;

      const url = URL.createObjectURL(f);
      bundleRef.current = null;
      setFile(f);
      setVideoUrl(url);
      setResult(null);
      setAssessment(null);
      setAssessError(null);
      setError(null);
      setBusy(true);
      setStages(initialStages());

      let current: StageId = "validate";
      try {
        patchStage("validate", { status: "active" });
        const meta = await validateVideoFile(f, url);
        patchStage("validate", {
          status: "done",
          detail: `${meta.width_px}×${meta.height_px} · ${meta.duration_sec.toFixed(1)} s · ${(f.size / 1048576).toFixed(1)} MB`,
        });

        current = "pose";
        patchStage("pose", { status: "active", progress: 0, detail: "Loading pose model…" });
        const extraction = await extractPose(url, {
          signal: controller.signal,
          onProgress: (p) =>
            patchStage("pose", {
              progress: p.fraction,
              detail: `Frame ${p.frameIndex + 1} / ${p.totalFrames} · person found in ${p.posesDetected}`,
            }),
        });
        if (controller.signal.aborted) {
          extraction.dispose();
          return;
        }
        patchStage("pose", {
          status: "done",
          progress: undefined,
          detail: `${extraction.frames.length} frames at ${extraction.meta.sample_fps} fps · ${extraction.delegate} · person in ${extraction.posesDetected}`,
        });

        // Bar stage: a pose-only rep pass picks the keyframes, then one /api/bar-anchor call seeds the NCC tracker.
        current = "bar";
        patchStage("bar", { status: "active", detail: "Finding reps to choose keyframes…" });
        let preliminary: KinematicsResult;
        try {
          preliminary = analyzeKinematics(extraction.meta, extraction.frames);
        } catch (e) {
          extraction.dispose();
          patchStage("bar", { status: "skipped", detail: "Needs at least one detected rep." });
          current = "kinematics";
          throw e;
        }
        let bar: Awaited<ReturnType<typeof runBarTracking>>;
        try {
          bar = await runBarTracking({
            extraction,
            kinematics: preliminary,
            signal: controller.signal,
            onProgress: (p) => patchStage("bar", { detail: p.detail, progress: p.fraction }),
          });
        } catch (e) {
          extraction.dispose();
          throw e;
        }
        if (controller.signal.aborted) {
          extraction.dispose();
          return;
        }
        const tracked = bar.summary.status === "tracked";
        patchStage("bar", {
          status: tracked ? "done" : "skipped",
          progress: undefined,
          detail: tracked
            ? `${Math.round(bar.summary.observed_fraction * 100)}% of frames confidently tracked · ${bar.summary.anchor_frames.length} anchor${bar.summary.anchor_frames.length === 1 ? "" : "s"}`
            : bar.summary.note,
        });

        current = "kinematics";
        patchStage("kinematics", { status: "active" });
        let kinematics: KinematicsResult;
        try {
          kinematics = analyzeKinematics(extraction.meta, bar.frames, {
            barUnavailableNote: tracked ? undefined : bar.summary.note,
          });
        } catch (e) {
          extraction.dispose();
          throw e;
        }
        const parsed = TelemetrySchema.safeParse(
          buildTelemetry(extraction.meta, bar.frames, kinematics, bar.summary),
        );
        patchStage("kinematics", {
          status: "done",
          detail: `${kinematics.reps.length} rep${kinematics.reps.length === 1 ? "" : "s"} · facing ${kinematics.facing.replace("screen_", "")} · ${kinematics.near_side} side nearest camera`,
        });

        const analysis: AnalysisResult = {
          extraction,
          frames: bar.frames,
          barTracking: bar.summary,
          kinematics,
          telemetryValid: parsed.success,
          telemetryIssues: parsed.success
            ? []
            : parsed.error.issues.slice(0, 5).map((i) => `${i.path.join(".")}: ${i.message}`),
        };

        // Skill evaluation: one batched /api/assess call. A failure here (e.g. no API key)
        // still shows the measured results, with a clear explanation and a retry.
        current = "assess";
        patchStage("assess", { status: "active", progress: 0, detail: "Preparing keyframes…" });
        let evaluated: AssessResponse | null = null;
        let evalError: AssessErrorView | null = null;
        try {
          const bundle = await makeBundle(analysis, (d, t) =>
            patchStage("assess", { progress: (d / t) * 0.25, detail: `Preparing keyframe ${Math.min(d + 1, t)} / ${t}` }),
          );
          bundleRef.current = bundle;
          patchStage("assess", {
            progress: undefined,
            detail: `Grading ${kinematics.reps.length} rep${kinematics.reps.length === 1 ? "" : "s"} against the skill · ${bundle.keyframes.length} keyframes · ${(bundle.bytes / 1024).toFixed(0)} KB`,
          });
          evaluated = await requestAssessment(bundle, skillOverrideRef.current, controller.signal);
          if (controller.signal.aborted) return;
          patchStage("assess", {
            status: "done",
            detail: `${evaluated.assessment.findings.length} findings · ${evaluated.llm.model}`,
          });
        } catch (e) {
          if (controller.signal.aborted) return;
          evalError = describeAssessError(e);
          patchStage("assess", { status: "error", progress: undefined, detail: evalError.message });
        }

        setResult(analysis);
        setAssessment(evaluated);
        setAssessError(evalError);
      } catch (e) {
        if (isPipelineError(e) && e.code === "aborted") return;
        patchStage(current, { status: "error", progress: undefined });
        setError(
          isPipelineError(e)
            ? { message: e.message, hint: e.hint }
            : { message: "Something went wrong while analyzing this video.", hint: e instanceof Error ? e.message : undefined },
        );
      } finally {
        if (abortRef.current === controller) setBusy(false);
      }
    },
    [patchStage],
  );

  /** Re-run only the skill evaluation, reusing the browser telemetry + keyframes (zero CV re-run). */
  const evaluate = useCallback(
    async (override: string | null) => {
      if (!result) return;
      assessAbortRef.current?.abort();
      const controller = new AbortController();
      assessAbortRef.current = controller;
      setAssessing(true);
      setAssessError(null);
      try {
        const bundle = bundleRef.current ?? (bundleRef.current = await makeBundle(result));
        const r = await requestAssessment(bundle, override, controller.signal);
        if (controller.signal.aborted) return;
        skillOverrideRef.current = override;
        setAssessment(r);
      } catch (e) {
        if (controller.signal.aborted) return;
        setAssessError(describeAssessError(e));
      } finally {
        if (assessAbortRef.current === controller) setAssessing(false);
      }
    },
    [result],
  );

  const seekToFrame = useCallback((frame: number) => {
    playerRef.current?.seekToFrame(frame);
  }, []);
  const seekToTime = useCallback((sec: number) => {
    playerRef.current?.seekToTime(sec);
  }, []);
  const closeEditor = useCallback(() => setEditorOpen(false), []);

  return (
    <div className="mx-auto flex w-full max-w-7xl flex-1 flex-col gap-8 px-4 py-6 sm:px-6 lg:py-10">
      <header className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <span className="flex size-10 items-center justify-center rounded-xl bg-gradient-to-br from-brand-from to-brand-to">
            <Activity className="size-5 text-zinc-950" aria-hidden />
          </span>
          <div>
            <h1 className="font-display text-xl font-semibold tracking-tight">
              <span className="text-brand-gradient">Squat</span> Analyzer
            </h1>
            <p className="text-xs text-zinc-400">Side-view low-bar squat · grounded per-rep coaching</p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <span className="hidden items-center gap-1.5 rounded-full border border-emerald-400/20 bg-emerald-400/10 px-3 py-1.5 text-xs text-emerald-200 sm:flex">
            <ShieldCheck className="size-3.5" aria-hidden /> Video stays on your device
          </span>
          <button
            type="button"
            onClick={() => setEditorOpen(true)}
            className="flex min-h-[44px] items-center gap-2 rounded-xl border border-white/10 px-4 text-sm text-zinc-300 transition-colors hover:bg-white/5"
          >
            <FileCode className="size-4" aria-hidden /> Skill
            {assessment?.skill.source === "override" && <span className="size-1.5 rounded-full bg-amber-400" aria-label="edited" />}
          </button>
          {(result || error) && !busy && (
            <button
              type="button"
              onClick={reset}
              className="flex min-h-[44px] items-center gap-2 rounded-xl border border-white/10 px-4 text-sm text-zinc-300 transition-colors hover:bg-white/5"
            >
              <RotateCcw className="size-4" aria-hidden /> New video
            </button>
          )}
        </div>
      </header>

      {!result ? (
        <main className="mx-auto w-full max-w-2xl">
          <div className="mb-6">
            <h2 className="font-display text-3xl font-semibold tracking-tight sm:text-4xl">
              Coach every rep from a <span className="text-brand-gradient">side-view video</span>
            </h2>
            <p className="mt-2 text-zinc-400">
              Pose and bar tracking run privately in your browser. Each rep is measured, then graded against a reference
              squat manual, and we tell you plainly when something can&apos;t be seen.
            </p>
          </div>
          <VideoUploader
            busy={busy}
            stages={stages}
            error={error}
            fileName={file?.name}
            onFile={run}
            onCancel={reset}
          />
        </main>
      ) : (
        <AssessmentReport
          player={
            <div className="studio-card p-2 sm:p-3">
              {videoUrl && (
                <AnnotatedPlayer
                  ref={playerRef}
                  src={videoUrl}
                  meta={result.extraction.meta}
                  frames={result.frames}
                  kinematics={result.kinematics}
                  barTracking={result.barTracking}
                />
              )}
            </div>
          }
          measurements={<TelemetryPanel result={result} onSeek={seekToTime} />}
          assessment={assessment}
          assessing={assessing}
          error={assessError}
          onSeekFrame={seekToFrame}
          onRetry={() => void evaluate(skillOverrideRef.current)}
          onOpenSkillEditor={() => setEditorOpen(true)}
        />
      )}

      <PipelineFooter result={result} assessment={assessment} />

      <SkillEditorDrawer
        open={editorOpen}
        onClose={closeEditor}
        onReevaluate={(yaml) => {
          setEditorOpen(false);
          void evaluate(yaml);
        }}
        canReevaluate={!!result && !busy}
        busy={assessing}
        activeSource={assessment?.skill.source ?? null}
      />
    </div>
  );
}

// ---------------------------------------------------------------------------
// Transparency footer
// ---------------------------------------------------------------------------

function PipelineFooter({ result, assessment }: { result: AnalysisResult | null; assessment: AssessResponse | null }) {
  const g = assessment?.guardrails;
  const corrections = g ? g.forced_cannot_assess + g.citations_corrected + g.frames_snapped + g.findings_dropped + g.findings_filled : 0;
  const steps = [
    `Pose: MediaPipe PoseLandmarker in your browser${result ? ` (${result.extraction.delegate}, ${result.extraction.frames.length} frames)` : ""}`,
    `Bar path: ${result?.barTracking.anchor_model ? `${result.barTracking.anchor_model} anchors + ` : "AI anchors + "}NCC tracking in your browser`,
    "Reps, angles & timing: deterministic TypeScript",
    `Grading: ${assessment ? assessment.llm.model : "AI model"} against ${assessment ? `skill v${assessment.skill.version}${assessment.skill.source === "override" ? " (edited)" : ""}` : "skills/squat-standards.yaml"}, then deterministic grounding checks${g ? ` (${corrections} applied)` : ""}`,
  ];
  return (
    <footer className="mt-auto border-t border-white/5 pt-2 text-[11px] leading-relaxed text-zinc-500">
      <details className="group">
        <summary className="flex min-h-[44px] cursor-pointer list-none items-center gap-1.5 text-zinc-400 transition-colors hover:text-zinc-200">
          <span>Analyzed live in your browser · Zero mocked steps · Pipeline &amp; verification details</span>
          <ChevronDown className="size-3.5 shrink-0 transition-transform group-open:rotate-180" aria-hidden />
        </summary>
        <div className="pb-2">
          <p>
            <span className="text-zinc-400">Zero mocked pipeline steps.</span> Every result is computed live from the video
            you upload; the video itself never leaves your device, and only small keyframes and measurements are sent for
            grading.
          </p>
          <p className="mt-1">{steps.join(" → ")}</p>
        </div>
      </details>
    </footer>
  );
}
