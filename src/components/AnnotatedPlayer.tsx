"use client";

/**
 * Annotated video player: an HTML5 <video> with a pixel-aligned <canvas>
 * overlay, synced per presented frame via requestVideoFrameCallback
 * (requestAnimationFrame fallback).
 *
 * The wrapper is locked to the video's intrinsic aspect ratio, so normalized
 * landmark / bar coordinates map 1:1 onto the canvas with no letterbox offset
 * for landscape and portrait clips alike.
 *
 * Everything drawn here comes from the telemetry measured on the uploaded
 * video: observed points are solid, estimated/occluded points are hollow and
 * dashed amber. The player displays measurements; it never judges technique.
 */
import { useCallback, useEffect, useImperativeHandle, useMemo, useRef, useState, type Ref } from "react";
import {
  ChevronLeft,
  ChevronRight,
  Pause,
  Play,
} from "lucide-react";
import type { KinematicsResult, Phase } from "@/lib/kinematics";
import type {
  BarTrackingSummary,
  FrameTelemetry,
  LandmarkName,
  LandmarkPoint,
  Provenance,
  Side,
  VideoMeta,
} from "@/lib/schema";

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

export interface AnnotatedPlayerHandle {
  /** Pause and seek to the sampled analysis frame nearest `sec` (findings use this to show visual proof). */
  seekToTime(sec: number): void;
  /** Pause and seek to an exact sampled analysis frame. */
  seekToFrame(frameIndex: number): void;
  pause(): void;
  /** Currently displayed sampled frame index. */
  getCurrentFrame(): number;
}

export interface SeekRequest {
  sec: number;
  /** Change to re-trigger a seek to the same time. */
  nonce: number;
}

export interface AnnotatedPlayerProps {
  src: string;
  meta: VideoMeta;
  /** Telemetry frames with pose and (when tracked) bar points. */
  frames: FrameTelemetry[];
  kinematics: KinematicsResult;
  barTracking?: BarTrackingSummary | null;
  /** Prop-based alternative to the imperative handle: each new request seeks + pauses. */
  seekRequest?: SeekRequest | null;
  onFrameChange?: (frameIndex: number) => void;
  ref?: Ref<AnnotatedPlayerHandle>;
  className?: string;
}

// ---------------------------------------------------------------------------
// Drawing constants (display only)
// ---------------------------------------------------------------------------

const COLOR = {
  observed: "#34d399", // emerald-400
  estimated: "#fbbf24", // amber-400
  bar: "#38bdf8", // sky-400
  plumb: "rgba(244,244,245,0.75)", // zinc-100
  depth: "#6ee7b7",
  labelBg: "rgba(9,9,11,0.78)",
  hollowFill: "rgba(9,9,11,0.55)",
} as const;

const DASH = [6, 5];
const SPEEDS = [0.25, 0.5, 1] as const;
/** Trail length (frames) of bar path outside a rep. */
const IDLE_TRAIL_FRAMES = 30;

type NearPart = "ear" | "shoulder" | "elbow" | "wrist" | "hip" | "knee" | "ankle" | "heel" | "foot_index";
const SKELETON: [NearPart, NearPart][] = [
  ["ear", "shoulder"],
  ["shoulder", "elbow"],
  ["elbow", "wrist"],
  ["shoulder", "hip"],
  ["hip", "knee"],
  ["knee", "ankle"],
  ["ankle", "heel"],
  ["heel", "foot_index"],
  ["ankle", "foot_index"],
];
const JOINTS: NearPart[] = ["ear", "shoulder", "elbow", "wrist", "hip", "knee", "ankle", "heel", "foot_index"];
const lmName = (side: Side, part: NearPart) => `${side}_${part}` as LandmarkName;

interface Layers {
  skeleton: boolean;
  bar: boolean;
  midfoot: boolean;
  depth: boolean;
  hud: boolean;
}
const LAYER_LABELS: Record<keyof Layers, string> = {
  skeleton: "Skeleton",
  bar: "Bar path",
  midfoot: "Midfoot line",
  depth: "Depth line",
  hud: "HUD",
};

const PHASE_LABEL: Record<Phase, string> = {
  STANDING: "STANDING",
  DESCENDING: "DESCENT",
  BOTTOM: "BOTTOM",
  ASCENDING: "ASCENT",
  NO_POSE: "NO POSE",
};

// ---------------------------------------------------------------------------
// Overlay model (pure, memoized)
// ---------------------------------------------------------------------------

interface RepOverlay {
  rep_number: number;
  start: number;
  bottom: number;
  end: number;
  /** Median observed heel–toe midpoint (normalized x), or estimated fallback. */
  midfootX: number | null;
  midfootProv: Provenance;
}

function medianOf(values: number[]): number | null {
  if (!values.length) return null;
  const v = [...values].sort((a, b) => a - b);
  const m = v.length >> 1;
  return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
}

function buildRepOverlays(frames: FrameTelemetry[], kin: KinematicsResult): RepOverlay[] {
  const side = kin.near_side;
  return kin.reps.map((r) => {
    const observed: number[] = [];
    const any: number[] = [];
    for (let i = r.start_frame; i <= r.end_frame; i++) {
      const lm = frames[i]?.pose?.landmarks;
      if (!lm) continue;
      const heel = lm[lmName(side, "heel")];
      const toe = lm[lmName(side, "foot_index")];
      const mid = (heel.x + toe.x) / 2;
      if (heel.provenance === "observed" && toe.provenance === "observed") observed.push(mid);
      else if (heel.provenance !== "occluded" && toe.provenance !== "occluded") any.push(mid);
    }
    const obs = medianOf(observed);
    const est = medianOf(any);
    return {
      rep_number: r.rep_number,
      start: r.start_frame,
      bottom: r.bottom_frame,
      end: r.end_frame,
      midfootX: obs ?? est,
      midfootProv: obs !== null ? "observed" : est !== null ? "estimated" : "occluded",
    };
  });
}

const allObserved = (pts: (LandmarkPoint | undefined)[]) => pts.every((p) => p?.provenance === "observed");

// ---------------------------------------------------------------------------
// Component
// ---------------------------------------------------------------------------

export default function AnnotatedPlayer({
  src,
  meta,
  frames,
  kinematics,
  barTracking,
  seekRequest,
  onFrameChange,
  ref,
  className,
}: AnnotatedPlayerProps) {
  const wrapperRef = useRef<HTMLDivElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const sizeRef = useRef({ w: 0, h: 0, dpr: 1 });
  const frameRef = useRef(0);

  const [dims, setDims] = useState({ w: meta.width_px, h: meta.height_px });
  const [frameIdx, setFrameIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<(typeof SPEEDS)[number]>(1);
  const [layers, setLayers] = useState<Layers>({ skeleton: true, bar: true, midfoot: true, depth: true, hud: true });

  const fps = meta.sample_fps;
  const n = frames.length;
  const side = kinematics.near_side;
  const repOverlays = useMemo(() => buildRepOverlays(frames, kinematics), [frames, kinematics]);
  const repByNumber = useMemo(() => new Map(repOverlays.map((r) => [r.rep_number, r])), [repOverlays]);
  const repKin = useMemo(() => new Map(kinematics.reps.map((r) => [r.rep_number, r])), [kinematics]);
  const barTracked = useMemo(() => frames.some((f) => f.bar), [frames]);

  const clampFrame = useCallback((i: number) => Math.min(n - 1, Math.max(0, i)), [n]);

  // --- Drawing ---------------------------------------------------------------

  const draw = useCallback(
    (i: number) => {
      const canvas = canvasRef.current;
      const ctx = canvas?.getContext("2d");
      const { w: cw, h: ch, dpr } = sizeRef.current;
      if (!canvas || !ctx || !cw || !ch) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cw, ch);
      const frame = frames[i];
      if (!frame) return;

      const lw = Math.max(2, Math.min(4, cw / 260));
      const jointR = Math.max(3, Math.min(6, cw / 150));
      const monoFamily =
        getComputedStyle(document.documentElement).getPropertyValue("--font-jetbrains").trim() || "ui-monospace, monospace";
      const fontPx = Math.max(10, Math.min(13, cw / 55));
      const X = (x: number) => x * cw;
      const Y = (y: number) => y * ch;

      const strokeStyled = (observed: boolean, color: string, width = lw) => {
        ctx.lineWidth = width;
        ctx.strokeStyle = observed ? color : COLOR.estimated;
        ctx.setLineDash(observed ? [] : DASH);
      };
      const label = (text: string, x: number, y: number, color: string, align: CanvasTextAlign = "left") => {
        ctx.font = `600 ${fontPx}px ${monoFamily}`;
        ctx.textAlign = align;
        ctx.textBaseline = "middle";
        const tw = ctx.measureText(text).width;
        const padX = 5;
        const bx = align === "left" ? x : align === "right" ? x - tw : x - tw / 2;
        const bxClamped = Math.max(2, Math.min(cw - tw - 2 * padX - 2, bx - padX));
        const by = Math.max(2, Math.min(ch - fontPx - 8, y - fontPx / 2 - 3));
        ctx.setLineDash([]);
        ctx.fillStyle = COLOR.labelBg;
        ctx.beginPath();
        ctx.roundRect(bxClamped, by, tw + 2 * padX, fontPx + 6, 4);
        ctx.fill();
        ctx.fillStyle = color;
        ctx.textAlign = "left";
        ctx.fillText(text, bxClamped + padX, by + (fontPx + 6) / 2);
      };
      const marker = (x: number, y: number, observed: boolean, color: string, r = jointR) => {
        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        if (observed) {
          ctx.setLineDash([]);
          ctx.fillStyle = color;
          ctx.fill();
          ctx.lineWidth = 1.5;
          ctx.strokeStyle = "rgba(9,9,11,0.8)";
          ctx.stroke();
        } else {
          ctx.fillStyle = COLOR.hollowFill;
          ctx.fill();
          ctx.lineWidth = 2;
          ctx.setLineDash([3, 3]);
          ctx.strokeStyle = COLOR.estimated;
          ctx.stroke();
        }
      };

      const repNo = kinematics.series.rep[i];
      const rep = repNo !== null ? repByNumber.get(repNo) : undefined;
      const lm = frame.pose?.landmarks;

      // 1. Midfoot plumb line
      if (layers.midfoot) {
        let mx: number | null = null;
        let mprov: Provenance = "occluded";
        if (rep) {
          mx = rep.midfootX;
          mprov = rep.midfootProv;
        } else if (lm) {
          const heel = lm[lmName(side, "heel")];
          const toe = lm[lmName(side, "foot_index")];
          if (heel.provenance !== "occluded" && toe.provenance !== "occluded") {
            mx = (heel.x + toe.x) / 2;
            mprov = heel.provenance === "observed" && toe.provenance === "observed" ? "observed" : "estimated";
          }
        }
        if (mx !== null) {
          strokeStyled(mprov === "observed", COLOR.plumb, Math.max(1.5, lw * 0.6));
          ctx.beginPath();
          ctx.moveTo(X(mx), 0);
          ctx.lineTo(X(mx), ch);
          ctx.stroke();
          label("midfoot", X(mx) + 6, ch - fontPx - 6, mprov === "observed" ? "#e4e4e7" : COLOR.estimated);
        }
      }

      // 2. Bar path
      if (layers.bar && barTracked) {
        const from = rep ? rep.start : Math.max(0, i - IDLE_TRAIL_FRAMES);
        ctx.lineCap = "round";
        for (let k = from + 1; k <= i; k++) {
          const a = frames[k - 1]?.bar;
          const b = frames[k]?.bar;
          if (!a || !b) continue;
          strokeStyled(a.provenance === "observed" && b.provenance === "observed", COLOR.bar);
          ctx.beginPath();
          ctx.moveTo(X(a.x), Y(a.y));
          ctx.lineTo(X(b.x), Y(b.y));
          ctx.stroke();
        }
        const cur = frame.bar;
        if (cur) {
          const obs = cur.provenance === "observed";
          marker(X(cur.x), Y(cur.y), obs, COLOR.bar, jointR * 1.5);
          // crosshair
          ctx.setLineDash([]);
          ctx.lineWidth = 1.5;
          ctx.strokeStyle = obs ? COLOR.bar : COLOR.estimated;
          const c = jointR * 2.6;
          ctx.beginPath();
          ctx.moveTo(X(cur.x) - c, Y(cur.y));
          ctx.lineTo(X(cur.x) + c, Y(cur.y));
          ctx.moveTo(X(cur.x), Y(cur.y) - c);
          ctx.lineTo(X(cur.x), Y(cur.y) + c);
          ctx.stroke();
        }
      }

      // 3. Near-side skeleton
      if (layers.skeleton && lm) {
        ctx.lineCap = "round";
        for (const [a, b] of SKELETON) {
          const pa = lm[lmName(side, a)];
          const pb = lm[lmName(side, b)];
          strokeStyled(allObserved([pa, pb]), COLOR.observed);
          ctx.beginPath();
          ctx.moveTo(X(pa.x), Y(pa.y));
          ctx.lineTo(X(pb.x), Y(pb.y));
          ctx.stroke();
        }
        for (const part of JOINTS) {
          const p = lm[lmName(side, part)];
          marker(X(p.x), Y(p.y), p.provenance === "observed", COLOR.observed);
        }
      }

      // 4. Depth reference at bottom frames: horizontal line through the knee (patella proxy) vs hip joint
      if (layers.depth && lm && kinematics.series.phase[i] === "BOTTOM") {
        const hip = lm[lmName(side, "hip")];
        const knee = lm[lmName(side, "knee")];
        const obs = allObserved([hip, knee]);
        const x0 = Math.min(hip.x, knee.x);
        const x1 = Math.max(hip.x, knee.x);
        const pad = Math.max(0.04, (x1 - x0) * 0.35);
        strokeStyled(obs, COLOR.depth, Math.max(1.5, lw * 0.75));
        ctx.beginPath();
        ctx.moveTo(X(x0 - pad), Y(knee.y));
        ctx.lineTo(X(x1 + pad), Y(knee.y));
        ctx.stroke();
        // hip level tick + vertical connector
        ctx.beginPath();
        ctx.moveTo(X(hip.x) - jointR * 3, Y(hip.y));
        ctx.lineTo(X(hip.x) + jointR * 3, Y(hip.y));
        ctx.stroke();
        ctx.setLineDash([2, 3]);
        ctx.beginPath();
        ctx.moveTo(X(hip.x), Y(hip.y));
        ctx.lineTo(X(hip.x), Y(knee.y));
        ctx.stroke();

        const femurPx = kinematics.scale.femur_len_px;
        const delta = femurPx > 0 ? ((hip.y - knee.y) * meta.height_px) / femurPx : NaN;
        if (Number.isFinite(delta)) {
          const where = delta >= 0 ? "below" : "above";
          const isLowest = rep && i === rep.bottom;
          label(
            `hip ${Math.abs(delta).toFixed(2)} FL ${where} knee${isLowest ? " · lowest" : ""}${obs ? "" : " · est"}`,
            X(x1 + pad) + 4,
            Y(knee.y),
            obs ? COLOR.depth : COLOR.estimated,
          );
        }
      }
    },
    [frames, kinematics, repByNumber, side, layers, barTracked, meta.height_px],
  );

  const drawRef = useRef(draw);
  useEffect(() => {
    drawRef.current = draw;
    draw(frameRef.current);
  }, [draw]);

  const onFrameChangeRef = useRef(onFrameChange);
  useEffect(() => {
    onFrameChangeRef.current = onFrameChange;
  }, [onFrameChange]);

  const renderAt = useCallback(
    (t: number) => {
      const i = clampFrame(Math.round(t * fps));
      drawRef.current(i);
      if (i !== frameRef.current) {
        frameRef.current = i;
        setFrameIdx(i);
        onFrameChangeRef.current?.(i);
      }
    },
    [clampFrame, fps],
  );

  // --- Canvas sizing (match wrapper; device-pixel backing store) --------------

  useEffect(() => {
    const wrapper = wrapperRef.current;
    const canvas = canvasRef.current;
    if (!wrapper || !canvas) return;
    const ro = new ResizeObserver(() => {
      const rect = wrapper.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      sizeRef.current = { w: rect.width, h: rect.height, dpr };
      canvas.width = Math.max(1, Math.round(rect.width * dpr));
      canvas.height = Math.max(1, Math.round(rect.height * dpr));
      drawRef.current(frameRef.current);
    });
    ro.observe(wrapper);
    return () => ro.disconnect();
  }, []);

  // --- Frame sync -------------------------------------------------------------

  useEffect(() => {
    const v = videoRef.current;
    if (!v) return;
    const fromElement = () => renderAt(v.currentTime);
    const onMeta = () => {
      if (v.videoWidth && v.videoHeight) setDims({ w: v.videoWidth, h: v.videoHeight });
      fromElement();
    };
    const onPlay = () => setPlaying(true);
    const onPause = () => setPlaying(false);
    v.addEventListener("loadedmetadata", onMeta);
    v.addEventListener("loadeddata", fromElement);
    v.addEventListener("seeked", fromElement);
    v.addEventListener("play", onPlay);
    v.addEventListener("pause", onPause);
    v.addEventListener("ended", onPause);

    let cancel: () => void;
    if ("requestVideoFrameCallback" in HTMLVideoElement.prototype) {
      let handle = 0;
      const cb: VideoFrameRequestCallback = (_now, md) => {
        // When paused, currentTime is exactly what we seeked to (a sampled frame time).
        renderAt(v.paused ? v.currentTime : md.mediaTime);
        handle = v.requestVideoFrameCallback(cb);
      };
      handle = v.requestVideoFrameCallback(cb);
      cancel = () => v.cancelVideoFrameCallback(handle);
    } else {
      let raf = 0;
      const loop = () => {
        renderAt(v.currentTime);
        raf = requestAnimationFrame(loop);
      };
      raf = requestAnimationFrame(loop);
      cancel = () => cancelAnimationFrame(raf);
    }
    return () => {
      cancel();
      v.removeEventListener("loadedmetadata", onMeta);
      v.removeEventListener("loadeddata", fromElement);
      v.removeEventListener("seeked", fromElement);
      v.removeEventListener("play", onPlay);
      v.removeEventListener("pause", onPause);
      v.removeEventListener("ended", onPause);
    };
  }, [renderAt, src]);

  useEffect(() => {
    if (videoRef.current) videoRef.current.playbackRate = speed;
  }, [speed]);

  // --- Controls / imperative API ----------------------------------------------

  const seekToFrame = useCallback(
    (frameIndex: number) => {
      const v = videoRef.current;
      if (!v) return;
      const i = clampFrame(Math.round(frameIndex));
      v.pause();
      // Same clamp as the extraction pass, so the decoder shows the frame that was analyzed.
      const duration = Number.isFinite(v.duration) ? v.duration : meta.duration_sec;
      v.currentTime = Math.min(i / fps, Math.max(0, duration - 0.001));
      renderAt(i / fps);
    },
    [clampFrame, fps, meta.duration_sec, renderAt],
  );

  const seekToTime = useCallback(
    (sec: number) => {
      seekToFrame(Math.round(sec * fps));
      const el = wrapperRef.current;
      if (el) {
        const r = el.getBoundingClientRect();
        if (r.top < 0 || r.bottom > window.innerHeight) el.scrollIntoView({ block: "nearest", behavior: "smooth" });
      }
    },
    [fps, seekToFrame],
  );

  useImperativeHandle(
    ref,
    () => ({
      seekToTime,
      seekToFrame,
      pause: () => videoRef.current?.pause(),
      getCurrentFrame: () => frameRef.current,
    }),
    [seekToTime, seekToFrame],
  );

  useEffect(() => {
    if (seekRequest) seekToTime(seekRequest.sec);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- re-run only for a new request
  }, [seekRequest?.nonce, seekRequest?.sec]);

  const togglePlay = useCallback(() => {
    const v = videoRef.current;
    if (!v) return;
    if (v.paused || v.ended) void v.play().catch(() => {});
    else v.pause();
  }, []);

  // --- HUD data ----------------------------------------------------------------

  const hud = useMemo(() => {
    const repNo = kinematics.series.rep[frameIdx] ?? null;
    const phase = kinematics.series.phase[frameIdx] ?? "NO_POSE";
    const lm = frames[frameIdx]?.pose?.landmarks;
    const get = (p: NearPart) => lm?.[lmName(side, p)];
    const angle = (v: number | null | undefined, obs: boolean) => ({ value: v ?? null, observed: obs });
    return {
      repNo,
      phase,
      back: angle(kinematics.series.back_angle[frameIdx], allObserved([get("shoulder"), get("hip")])),
      hip: angle(kinematics.series.hip_angle[frameIdx], allObserved([get("shoulder"), get("hip"), get("knee")])),
      knee: angle(kinematics.series.knee_angle[frameIdx], allObserved([get("hip"), get("knee"), get("ankle")])),
    };
  }, [frameIdx, frames, kinematics, side]);

  const ratio = dims.w / dims.h;
  const t = frameIdx / fps;

  return (
    <div className={`flex flex-col gap-3 ${className ?? ""}`}>
      {/* Player — wrapper locked to the intrinsic aspect ratio */}
      <div className="flex justify-center rounded-xl bg-black">
        <div
          ref={wrapperRef}
          className="relative overflow-hidden rounded-xl"
          style={{ aspectRatio: `${dims.w} / ${dims.h}`, width: `min(100%, calc(68svh * ${ratio.toFixed(5)}))` }}
        >
          <video
            ref={videoRef}
            src={src}
            playsInline
            muted
            preload="auto"
            onClick={togglePlay}
            className="absolute inset-0 h-full w-full cursor-pointer object-fill"
          />
          <canvas ref={canvasRef} className="pointer-events-none absolute inset-0 h-full w-full" aria-hidden />

          {layers.hud && (
            <div className="pointer-events-none absolute left-2 top-2 flex max-w-[calc(100%-1rem)] flex-col gap-1.5 sm:left-3 sm:top-3">
              <span className="w-fit rounded-lg border border-white/10 bg-zinc-950/80 px-2.5 py-1 font-display text-xs font-semibold tracking-wide text-zinc-100 backdrop-blur-sm sm:text-sm">
                {hud.repNo !== null ? `Rep ${hud.repNo}` : "Between reps"} <span className="text-zinc-500">•</span>{" "}
                <span className={hud.phase === "BOTTOM" ? "text-emerald-300" : "text-sky-300"}>{PHASE_LABEL[hud.phase]}</span>
              </span>
              <span className="flex w-fit gap-2.5 rounded-lg border border-white/10 bg-zinc-950/80 px-2.5 py-1 font-mono text-[11px] tabular-nums backdrop-blur-sm sm:text-xs">
                <HudAngle label="Back" a={hud.back} />
                <HudAngle label="Hip" a={hud.hip} />
                <HudAngle label="Knee" a={hud.knee} />
              </span>
            </div>
          )}
        </div>
      </div>

      {/* Transport */}
      <div className="flex flex-col gap-2">
        <Scrubber
          n={n}
          value={frameIdx}
          reps={repOverlays}
          onChange={seekToFrame}
          repLabel={(r) => {
            const k = repKin.get(r.rep_number);
            return k ? `Rep ${r.rep_number} bottom · ${k.bottom_sec.toFixed(2)} s` : `Rep ${r.rep_number}`;
          }}
        />
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => seekToFrame(frameIdx - 1)}
            disabled={frameIdx <= 0}
            className="flex min-h-[44px] min-w-[44px] items-center justify-center rounded-xl border border-white/10 text-zinc-200 transition-colors hover:bg-white/5 disabled:opacity-40"
            aria-label="Previous frame"
            title="Previous analysed frame"
          >
            <ChevronLeft className="size-5" aria-hidden />
          </button>
          <button
            type="button"
            onClick={togglePlay}
            className="flex min-h-[44px] min-w-[52px] items-center justify-center rounded-xl bg-gradient-to-br from-brand-from to-brand-to text-zinc-950 transition-opacity hover:opacity-90"
            aria-label={playing ? "Pause" : "Play"}
          >
            {playing ? <Pause className="size-5" aria-hidden /> : <Play className="size-5" aria-hidden />}
          </button>
          <button
            type="button"
            onClick={() => seekToFrame(frameIdx + 1)}
            disabled={frameIdx >= n - 1}
            className="flex min-h-[44px] min-w-[44px] items-center justify-center rounded-xl border border-white/10 text-zinc-200 transition-colors hover:bg-white/5 disabled:opacity-40"
            aria-label="Next frame"
            title="Next analysed frame"
          >
            <ChevronRight className="size-5" aria-hidden />
          </button>

          <div className="flex overflow-hidden rounded-xl border border-white/10" role="group" aria-label="Playback speed">
            {SPEEDS.map((s) => (
              <button
                key={s}
                type="button"
                onClick={() => setSpeed(s)}
                aria-pressed={speed === s}
                className={`min-h-[44px] px-3 font-mono text-xs tabular-nums transition-colors ${
                  speed === s ? "bg-white/10 text-emerald-300" : "text-zinc-400 hover:bg-white/5"
                }`}
              >
                {s}×
              </button>
            ))}
          </div>

          <span className="ml-auto font-mono text-xs text-zinc-400 tabular-nums">
            {t.toFixed(2)} s · f{frameIdx}
            <span className="text-zinc-600"> / {n - 1}</span>
          </span>
        </div>
      </div>

      {/* Layers + legend */}
      <div className="flex flex-col gap-2 sm:flex-row sm:items-start sm:justify-between">
        <div className="flex flex-wrap gap-1.5" role="group" aria-label="Overlay layers">
          {(Object.keys(LAYER_LABELS) as (keyof Layers)[]).map((key) => (
            <button
              key={key}
              type="button"
              aria-pressed={layers[key]}
              onClick={() => setLayers((l) => ({ ...l, [key]: !l[key] }))}
              className={`min-h-[44px] rounded-full border px-3 text-xs transition-colors ${
                layers[key]
                  ? "border-emerald-400/30 bg-emerald-400/10 text-emerald-200"
                  : "border-white/10 text-zinc-500 hover:bg-white/5"
              }`}
            >
              {LAYER_LABELS[key]}
            </button>
          ))}
        </div>
        <Legend />
      </div>
      {!barTracked && (
        <p className="rounded-xl border border-white/10 bg-white/[0.03] px-3 py-2 text-xs text-zinc-400">
          <span className="text-zinc-300">No bar path drawn.</span>{" "}
          {barTracking?.note ?? "The barbell was not tracked for this video."}
        </p>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Sub-components
// ---------------------------------------------------------------------------

function HudAngle({ label, a }: { label: string; a: { value: number | null; observed: boolean } }) {
  if (a.value === null) {
    return (
      <span className="text-zinc-500">
        {label} <span>—</span>
      </span>
    );
  }
  return (
    <span className={a.observed ? "text-zinc-100" : "text-amber-300"}>
      <span className="text-zinc-500">{label}</span> {a.value.toFixed(0).padStart(3, " ")}°
      {!a.observed && <span className="ml-0.5 text-[9px] uppercase">est</span>}
    </span>
  );
}

function Scrubber({
  n,
  value,
  reps,
  onChange,
  repLabel,
}: {
  n: number;
  value: number;
  reps: RepOverlay[];
  onChange: (i: number) => void;
  repLabel: (r: RepOverlay) => string;
}) {
  const pct = (i: number) => (n > 1 ? (i / (n - 1)) * 100 : 0);
  return (
    <div className="relative flex min-h-[44px] items-center">
      {/* rep spans */}
      <div className="pointer-events-none absolute inset-x-0 top-1/2 h-1.5 -translate-y-1/2 rounded-full bg-white/10">
        {reps.map((r) => (
          <span
            key={r.rep_number}
            className="absolute inset-y-0 rounded-full bg-sky-400/30"
            style={{ left: `${pct(r.start)}%`, width: `${Math.max(0.5, pct(r.end) - pct(r.start))}%` }}
          />
        ))}
        <span className="absolute inset-y-0 left-0 rounded-full bg-emerald-400/70" style={{ width: `${pct(value)}%` }} />
      </div>
      <input
        type="range"
        min={0}
        max={Math.max(0, n - 1)}
        step={1}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        aria-label="Seek analysed frame"
        className="relative z-10 h-11 w-full cursor-pointer appearance-none bg-transparent [&::-moz-range-thumb]:size-4 [&::-moz-range-thumb]:rounded-full [&::-moz-range-thumb]:border-0 [&::-moz-range-thumb]:bg-zinc-100 [&::-webkit-slider-thumb]:size-4 [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:rounded-full [&::-webkit-slider-thumb]:bg-zinc-100"
      />
      {/* rep bottom ticks (click to jump) */}
      {reps.map((r) => (
        <button
          key={r.rep_number}
          type="button"
          onClick={() => onChange(r.bottom)}
          title={`${repLabel(r)} — Jump to frame`}
          aria-label={`${repLabel(r)} — jump to frame`}
          className="absolute top-0 z-20 -translate-x-1/2 rounded px-1 font-mono text-[10px] leading-4 text-sky-300 transition-colors hover:bg-sky-400/15 hover:text-sky-200"
          style={{ left: `${pct(r.bottom)}%` }}
        >
          ▾{r.rep_number}
        </button>
      ))}
    </div>
  );
}

function Legend() {
  return (
    <ul className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-xs text-zinc-400" aria-label="Overlay legend">
      <li className="flex items-center gap-1.5">
        <svg width="34" height="10" aria-hidden>
          <line x1="2" y1="5" x2="26" y2="5" stroke="#34d399" strokeWidth="2.5" strokeLinecap="round" />
          <circle cx="29" cy="5" r="3.5" fill="#34d399" />
        </svg>
        Observed (solid)
      </li>
      <li className="flex items-center gap-1.5">
        <svg width="34" height="10" aria-hidden>
          <line x1="2" y1="5" x2="24" y2="5" stroke="#fbbf24" strokeWidth="2.5" strokeDasharray="5 4" />
          <circle cx="29" cy="5" r="3.5" fill="none" stroke="#fbbf24" strokeWidth="1.5" strokeDasharray="2 2" />
        </svg>
        Estimated / occluded (dashed amber)
      </li>
      <li className="flex items-center gap-1.5">
        <svg width="22" height="10" aria-hidden>
          <line x1="2" y1="5" x2="20" y2="5" stroke="#38bdf8" strokeWidth="2.5" strokeLinecap="round" />
        </svg>
        Bar path
      </li>
    </ul>
  );
}
