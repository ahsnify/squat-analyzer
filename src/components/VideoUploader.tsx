"use client";

import { useCallback, useEffect, useId, useRef, useState, type Ref } from "react";
import {
  AlertTriangle,
  Camera,
  Check,
  Footprints,
  Loader2,
  Minus,
  Ruler,
  Sun,
  Upload,
  Video,
  X,
} from "lucide-react";
import { ACCEPTED_EXTENSIONS, ACCEPTED_MIME_TYPES } from "@/lib/poseExtractor";

export type StageId = "validate" | "pose" | "bar" | "kinematics" | "assess";
export type StageStatus = "pending" | "active" | "done" | "skipped" | "error";

export interface StageState {
  id: StageId;
  label: string;
  status: StageStatus;
  /** 0..1 for the active stage, when measurable. */
  progress?: number;
  detail?: string;
}

export const PIPELINE_STAGES: { id: StageId; label: string }[] = [
  { id: "validate", label: "Validating video" },
  { id: "pose", label: "Extracting pose landmarks" },
  { id: "bar", label: "Tracking barbell path" },
  { id: "kinematics", label: "Detecting reps & kinematics" },
  { id: "assess", label: "Evaluating against skill" },
];

export interface UploaderError {
  message: string;
  hint?: string;
}

interface VideoUploaderProps {
  busy: boolean;
  stages: StageState[] | null;
  error: UploaderError | null;
  fileName?: string | null;
  onFile: (file: File) => void;
  onCancel?: () => void;
}

const CHECKLIST = [
  { icon: Camera, text: "Camera exactly side-on, at hip height" },
  { icon: Footprints, text: "Whole body in frame — head to feet" },
  { icon: Video, text: "Camera fixed on a tripod or ledge" },
  { icon: Ruler, text: "Plates not hiding hips or knees" },
  { icon: Sun, text: "Good, even lighting" },
];

const ACCEPT_ATTR = [...ACCEPTED_EXTENSIONS, ...ACCEPTED_MIME_TYPES].join(",");

function scrollIntoViewSoon(el: HTMLElement | null) {
  if (!el) return;
  const reduce = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;
  const raf = requestAnimationFrame(() => {
    el.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "center" });
  });
  return () => cancelAnimationFrame(raf);
}

export default function VideoUploader({ busy, stages, error, fileName, onFile, onCancel }: VideoUploaderProps) {
  const inputId = useId();
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const progressRef = useRef<HTMLElement>(null);
  const errorRef = useRef<HTMLDivElement>(null);

  // Bring the progress card into view when processing starts.
  const tracking = busy && stages !== null;
  useEffect(() => {
    if (tracking) return scrollIntoViewSoon(progressRef.current);
  }, [tracking]);

  // Bring a newly surfaced error into view.
  useEffect(() => {
    if (error) return scrollIntoViewSoon(errorRef.current);
  }, [error]);

  const handleFiles = useCallback(
    (files: FileList | null) => {
      const file = files?.[0];
      if (file && !busy) onFile(file);
    },
    [busy, onFile],
  );

  return (
    <div className="flex flex-col gap-6">
      <label
        htmlFor={inputId}
        onDragOver={(e) => {
          e.preventDefault();
          if (!busy) setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          handleFiles(e.dataTransfer.files);
        }}
        aria-disabled={busy}
        className={`studio-card group relative flex min-h-56 flex-col items-center justify-center gap-4 border-dashed px-6 py-10 text-center transition-colors duration-200 ${
          busy
            ? "cursor-not-allowed opacity-60"
            : dragging
              ? "cursor-copy border-emerald-300/70 bg-emerald-400/10"
              : "cursor-pointer hover:border-white/25 hover:bg-zinc-900/90"
        }`}
      >
        <span
          className={`flex size-14 items-center justify-center rounded-2xl bg-gradient-to-br from-brand-from/20 to-brand-to/20 ring-1 ring-white/10 transition-transform duration-200 ${
            dragging ? "scale-110" : "group-hover:scale-105"
          }`}
        >
          <Upload className="size-6 text-emerald-300" aria-hidden />
        </span>
        <div className="flex flex-col gap-1">
          <p className="font-display text-lg font-semibold text-zinc-100">
            {dragging ? "Drop to analyze" : "Drop your side-view squat video"}
          </p>
          <p className="text-sm text-zinc-400">
            or <span className="text-emerald-300 underline-offset-4 group-hover:underline">browse files</span> — it
            never leaves your device
          </p>
        </div>
        <div className="flex flex-wrap items-center justify-center gap-2 font-mono text-xs text-zinc-400">
          {ACCEPTED_EXTENSIONS.map((ext) => (
            <span key={ext} className="rounded-full border border-white/10 bg-white/5 px-2.5 py-1">
              {ext}
            </span>
          ))}
          <span className="rounded-full border border-white/10 bg-white/5 px-2.5 py-1">≤ 60 s</span>
          <span className="rounded-full border border-white/10 bg-white/5 px-2.5 py-1">≤ 50 MB</span>
        </div>
        <input
          ref={inputRef}
          id={inputId}
          type="file"
          accept={ACCEPT_ATTR}
          className="sr-only"
          disabled={busy}
          onChange={(e) => {
            handleFiles(e.target.files);
            e.target.value = ""; // allow re-selecting the same file
          }}
        />
      </label>

      <div>
        <p className="mb-2 text-xs font-medium uppercase tracking-wider text-zinc-500">Recording checklist</p>
        <ul className="flex flex-wrap gap-2">
          {CHECKLIST.map(({ icon: Icon, text }) => (
            <li
              key={text}
              className="flex items-center gap-2 rounded-full border border-white/10 bg-zinc-900/60 px-3 py-1.5 text-sm text-zinc-300"
            >
              <Icon className="size-4 text-sky-300" aria-hidden />
              {text}
            </li>
          ))}
        </ul>
      </div>

      {error && (
        <div ref={errorRef} role="alert" className="flex gap-3 rounded-2xl border border-rose-400/30 bg-rose-400/10 p-4">
          <AlertTriangle className="mt-0.5 size-5 shrink-0 text-rose-300" aria-hidden />
          <div className="flex flex-col gap-1">
            <p className="font-medium text-rose-100">{error.message}</p>
            {error.hint && <p className="text-sm text-rose-200/80">{error.hint}</p>}
          </div>
        </div>
      )}

      {stages && <ProgressTracker ref={progressRef} stages={stages} fileName={fileName} busy={busy} onCancel={onCancel} />}
    </div>
  );
}

function ProgressTracker({
  ref,
  stages,
  fileName,
  busy,
  onCancel,
}: {
  ref?: Ref<HTMLElement>;
  stages: StageState[];
  fileName?: string | null;
  busy: boolean;
  onCancel?: () => void;
}) {
  return (
    <section ref={ref} className="studio-card p-5" aria-live="polite">
      <div className="mb-4 flex items-center justify-between gap-3">
        <p className="truncate text-sm text-zinc-400">
          {busy ? "Analyzing" : "Analysis"} <span className="font-mono text-zinc-200">{fileName}</span>
        </p>
        {busy && onCancel && (
          <button
            type="button"
            onClick={onCancel}
            className="flex min-h-[44px] items-center gap-1.5 rounded-xl px-3 text-sm text-zinc-400 transition-colors hover:bg-white/5 hover:text-zinc-100"
          >
            <X className="size-4" aria-hidden /> Cancel
          </button>
        )}
      </div>
      <ol className="flex flex-col gap-3">
        {stages.map((s, i) => (
          <li key={s.id} className="flex items-start gap-3">
            <StageIcon status={s.status} index={i + 1} />
            <div className="min-w-0 flex-1">
              <div className="flex items-baseline justify-between gap-3">
                <p
                  className={`text-sm ${
                    s.status === "active"
                      ? "font-medium text-zinc-100"
                      : s.status === "done"
                        ? "text-zinc-300"
                        : s.status === "error"
                          ? "text-rose-200"
                          : "text-zinc-500"
                  }`}
                >
                  {s.label}
                </p>
                {s.status === "active" && s.progress !== undefined && (
                  <span className="font-mono text-xs tabular-nums text-emerald-300">
                    {Math.round(s.progress * 100)}%
                  </span>
                )}
              </div>
              {s.status === "active" && s.progress !== undefined && (
                <div className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-white/5">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-brand-from to-brand-to transition-[width] duration-200 ease-out"
                    style={{ width: `${Math.max(2, s.progress * 100)}%` }}
                  />
                </div>
              )}
              {s.detail && <p className="mt-1 text-xs text-zinc-500">{s.detail}</p>}
            </div>
          </li>
        ))}
      </ol>
    </section>
  );
}

function StageIcon({ status, index }: { status: StageStatus; index: number }) {
  const base = "flex size-6 shrink-0 items-center justify-center rounded-full text-xs";
  switch (status) {
    case "done":
      return (
        <span className={`${base} bg-emerald-400/15 text-emerald-300`}>
          <Check className="size-3.5" aria-label="done" />
        </span>
      );
    case "active":
      return (
        <span className={`${base} bg-sky-400/15 text-sky-300`}>
          <Loader2 className="size-3.5 animate-spin" aria-label="in progress" />
        </span>
      );
    case "error":
      return (
        <span className={`${base} bg-rose-400/15 text-rose-300`}>
          <X className="size-3.5" aria-label="failed" />
        </span>
      );
    case "skipped":
      return (
        <span className={`${base} bg-white/5 text-zinc-500`}>
          <Minus className="size-3.5" aria-label="not run" />
        </span>
      );
    default:
      return (
        <span className={`${base} border border-white/10 font-mono text-zinc-500`}>
          {index}
        </span>
      );
  }
}
