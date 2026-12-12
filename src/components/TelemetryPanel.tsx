"use client";

/**
 * Measurements tab: the deterministic capture check and per-rep kinematics
 * exactly as computed in the browser (no AI involved).
 */
import { useEffect, useState } from "react";
import { Info, TriangleAlert } from "lucide-react";
import type { PoseExtraction } from "@/lib/poseExtractor";
import type { KinematicsResult } from "@/lib/kinematics";
import type { BarTrackingSummary, MeasuredValue, RepKinematics } from "@/lib/schema";

export interface TelemetryPanelData {
  extraction: PoseExtraction;
  barTracking: BarTrackingSummary;
  kinematics: KinematicsResult;
  telemetryValid: boolean;
  telemetryIssues: string[];
}

// ---------------------------------------------------------------------------
// Diagnostic telemetry preview
// ---------------------------------------------------------------------------

export default function TelemetryPanel({ result, onSeek }: { result: TelemetryPanelData; onSeek: (sec: number) => void }) {
  const { kinematics: k, extraction: x, barTracking: b } = result;
  const warnings = k.issues.filter((i) => i.severity === "warning");
  const infos = k.issues.filter((i) => i.severity === "info");

  return (
    <>
      <div className="studio-card p-5">
        <h3 className="font-display text-base font-semibold">Capture check</h3>
        <dl className="mt-3 grid grid-cols-2 gap-3 text-sm sm:grid-cols-3">
          <Stat label="Reps found" value={String(k.reps.length)} />
          <Stat label="Facing" value={k.facing.replace("screen_", "")} sub={`${Math.round(k.facing_confidence * 100)}% agree`} />
          <Stat label="Near side" value={k.near_side} />
          <Stat
            label="Camera angle"
            value={k.camera.is_oblique ? "Oblique" : "Side-on"}
            sub={`ratio ${k.camera.oblique_ratio.toFixed(2)}`}
            tone={k.camera.is_oblique ? "warn" : "ok"}
          />
          <Stat
            label="Feet visible"
            value={`${Math.round(k.feet_visible_fraction * 100)}%`}
            tone={k.camera.feet_visible ? "ok" : "warn"}
          />
          <Stat label="Person detected" value={`${Math.round(k.pose_coverage * 100)}%`} sub={`${x.frames.length} frames`} />
          <Stat
            label="Bar tracked"
            value={b.status === "tracked" ? `${Math.round(b.observed_fraction * 100)}%` : "No"}
            sub={b.status === "tracked" ? `${b.anchor_frames.length} anchor${b.anchor_frames.length === 1 ? "" : "s"}` : b.status.replaceAll("_", " ")}
            tone={b.status === "tracked" ? "ok" : "warn"}
          />
          <Stat
            label="Plates hide shoulder"
            value={b.plates_occlude_near_shoulder === null ? "—" : b.plates_occlude_near_shoulder ? "Yes" : "No"}
            sub={b.plates_occlude_head ? "head hidden too" : undefined}
            tone={b.plates_occlude_near_shoulder ? "warn" : undefined}
          />
          <div className="rounded-xl border border-white/5 bg-white/[0.03] px-3 py-2" title={k.bar_standing_shoulder_offset.note}>
            <dt className="text-xs text-zinc-500">Bar vs shoulder (standing)</dt>
            <dd className="text-base">
              <MeasuredCell m={k.bar_standing_shoulder_offset} />
            </dd>
          </div>
        </dl>
        {b.status !== "tracked" && <p className="mt-3 text-xs text-zinc-400">{b.note}</p>}
      </div>

      {warnings.length > 0 && (
        <div className="flex flex-col gap-2">
          {warnings.map((w) => (
            <div key={w.code + w.message} className="flex gap-3 rounded-2xl border border-amber-400/25 bg-amber-400/10 p-4 text-sm">
              <TriangleAlert className="mt-0.5 size-4 shrink-0 text-amber-300" aria-hidden />
              <p className="text-amber-100">{w.message}</p>
            </div>
          ))}
        </div>
      )}

      <div className="flex flex-col gap-3">
        {k.reps.map((r) => (
          <RepCard key={r.rep_number} rep={r} extraction={x} onSeek={onSeek} />
        ))}
      </div>

      {infos.length > 0 && (
        <details className="studio-card p-4 text-sm">
          <summary className="flex min-h-[44px] cursor-pointer items-center gap-2 text-zinc-300">
            <Info className="size-4 text-sky-300" aria-hidden /> Processing notes ({infos.length})
          </summary>
          <ul className="mt-2 flex list-disc flex-col gap-1.5 pl-5 text-zinc-400">
            {infos.map((n, i) => (
              <li key={i}>{n.message}</li>
            ))}
          </ul>
        </details>
      )}

      <details className="studio-card p-4 text-sm">
        <summary className="flex min-h-[44px] cursor-pointer items-center gap-2 text-zinc-300">
          Telemetry integrity
        </summary>
        <ul className="mt-2 flex flex-col gap-1 font-mono text-xs text-zinc-400">
          <li>
            schema:{" "}
            <span className={result.telemetryValid ? "text-emerald-300" : "text-rose-300"}>
              {result.telemetryValid ? "valid" : "INVALID"}
            </span>
          </li>
          {result.telemetryIssues.map((t) => (
            <li key={t} className="text-rose-300">
              {t}
            </li>
          ))}
          <li>
            femur {k.scale.femur_len_px}px · shoe {k.scale.shoe_len_px ?? "—"}px · torso {k.scale.torso_len_px}px
          </li>
          <li>
            gray frames {x.gray.frames.length} × {x.gray.width}×{x.gray.height} (
            {((x.gray.frames.length * x.gray.width * x.gray.height) / 1048576).toFixed(1)} MB in memory)
          </li>
          <li>stationary camera (foot-drift proxy): {String(k.camera.stationary_camera)}</li>
          <li>
            bar: {b.status}
            {b.anchor_model ? ` · anchors by ${b.anchor_model}` : ""}
            {b.anchor_frames.length ? ` · seed frames ${b.anchor_frames.join(", ")}` : ""}
          </li>
        </ul>
      </details>

      <p className="text-xs text-zinc-500">
        Every number above was measured from your uploaded video in this browser session — nothing is mocked. Values
        tagged <span className="text-amber-300">estimated</span> or <span className="text-zinc-300">not visible</span>{" "}
        came from low-confidence or hidden landmarks.
      </p>
    </>
  );
}

function Stat({ label, value, sub, tone }: { label: string; value: string; sub?: string; tone?: "ok" | "warn" }) {
  return (
    <div className="rounded-xl border border-white/5 bg-white/[0.03] px-3 py-2">
      <dt className="text-xs text-zinc-500">{label}</dt>
      <dd
        className={`font-mono text-base capitalize tabular-nums ${
          tone === "warn" ? "text-amber-300" : tone === "ok" ? "text-emerald-300" : "text-zinc-100"
        }`}
      >
        {value}
      </dd>
      {sub && <dd className="font-mono text-[11px] text-zinc-500 tabular-nums">{sub}</dd>}
    </div>
  );
}

function RepCard({
  rep,
  extraction,
  onSeek,
}: {
  rep: RepKinematics;
  extraction: PoseExtraction;
  onSeek: (sec: number) => void;
}) {
  const [thumb, setThumb] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    extraction
      .grabKeyframe(rep.bottom_frame)
      .then((k) => live && setThumb(`data:image/jpeg;base64,${k.jpeg_base64}`))
      .catch(() => {});
    return () => {
      live = false;
    };
  }, [extraction, rep.bottom_frame]);

  const rows: [string, MeasuredValue][] = [
    ["Hip below knee", rep.hip_below_knee_at_bottom],
    ["Hip angle", rep.hip_angle_at_bottom],
    ["Knee angle", rep.knee_angle_at_bottom],
    ["Back angle", rep.back_angle_at_bottom],
    ["Back Δ early ascent", rep.back_angle_change_early_ascent],
    ["Hip rise speed", rep.hip_vertical_velocity_early_ascent],
    ["Hip fwd shift", rep.hip_forward_shift_early_ascent],
    ["Bottom dwell", rep.bottom_dwell],
    ["Knee ahead of toe", rep.knee_forward_of_toe_at_bottom],
    ["Heel lift", rep.heel_lift_max],
    ["Toe lift", rep.toe_lift_max],
    ["Head pitch", rep.head_pitch_at_bottom],
    ["Bar offset from midfoot", rep.bar_max_offset_from_midfoot],
    ["Bar drift (ascent)", rep.bar_horizontal_drift_ascent],
    ["Bar horizontal range", rep.bar_horizontal_range],
    ["Bar tracked", rep.bar_tracking_coverage],
  ];

  return (
    <details className="studio-card group overflow-hidden" open={rep.rep_number === 1}>
      <summary className="flex min-h-[44px] cursor-pointer items-center justify-between gap-3 px-4 py-3">
        <span className="font-display font-semibold">Rep {rep.rep_number}</span>
        <span className="font-mono text-xs text-zinc-400 tabular-nums">
          {rep.start_sec.toFixed(2)}–{rep.end_sec.toFixed(2)} s
        </span>
      </summary>
      <div className="flex flex-col gap-3 border-t border-white/5 p-4 sm:flex-row">
        <button
          type="button"
          onClick={() => onSeek(rep.bottom_sec)}
          className="group/seek relative w-full shrink-0 overflow-hidden rounded-xl border border-white/10 bg-black sm:w-40"
          title="Jump to bottom frame"
        >
          {thumb ? (
            // eslint-disable-next-line @next/next/no-img-element
            <img src={thumb} alt={`Rep ${rep.rep_number} bottom frame`} className="w-full object-contain" />
          ) : (
            <div className="aspect-video w-full animate-pulse bg-white/5" />
          )}
          <span className="absolute inset-x-0 bottom-0 bg-zinc-950/80 px-2 py-1 font-mono text-[11px] text-zinc-200 tabular-nums transition-colors group-hover/seek:text-emerald-300">
            BOTTOM {rep.bottom_sec.toFixed(2)} s · f{rep.bottom_frame} · Jump to frame
          </span>
        </button>
        <table className="w-full text-sm">
          <tbody>
            {rows.map(([label, m]) => (
              <tr key={label} className="border-b border-white/5 last:border-0">
                <td className="py-1 pr-2 text-zinc-400">{label}</td>
                <td className="py-1 text-right" title={m.note}>
                  <MeasuredCell m={m} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}

const UNIT_LABEL: Record<MeasuredValue["unit"], string> = {
  deg: "°",
  sec: " s",
  femur_lengths: " FL",
  shoe_lengths: " SL",
  fraction: "",
  femur_lengths_per_sec: " FL/s",
  torso_lengths: " TL",
};

function MeasuredCell({ m }: { m: MeasuredValue }) {
  if (m.value === null) return <span className="text-xs text-zinc-500">not visible</span>;
  const digits = m.unit === "deg" ? 1 : 2;
  const cls =
    m.provenance === "observed"
      ? "text-zinc-100"
      : "text-amber-300 underline decoration-dashed decoration-amber-400/60 underline-offset-4";
  return (
    <span className={`font-mono tabular-nums ${cls}`}>
      {m.value.toFixed(digits)}
      {UNIT_LABEL[m.unit]}
      {m.provenance !== "observed" && <span className="ml-1 text-[10px] uppercase">est</span>}
    </span>
  );
}
