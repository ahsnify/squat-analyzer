"use client";

/**
 * Studio layout + grounded assessment report.
 *
 * Desktop (lg+): sticky annotated player (58%) | tabbed report (42%).
 * Mobile/tablet: player first, report stacked below, rep accordions.
 *
 * Everything shown here comes from /api/assess after deterministic
 * post-processing: verdicts, citations and frames are already validated
 * against the loaded skill YAML and the telemetry.
 */
import { useMemo, useState, type ReactNode } from "react";
import {
  Ban,
  BookOpen,
  Camera,
  Check,
  ChevronDown,
  CircleCheck,
  CircleQuestionMark,
  CircleX,
  Crosshair,
  EyeOff,
  FileCode,
  Info,
  ListChecks,
  LoaderCircle,
  RefreshCw,
  ScanEye,
  ShieldCheck,
} from "lucide-react";
import type { AssessResponse, AuditedFinding, Verdict } from "@/lib/schema";

export interface AssessErrorView {
  message: string;
  hint?: string;
  details: string[];
  code: string;
}

export interface AssessmentReportProps {
  /** The annotated player element (rendered in the sticky left column). */
  player: ReactNode;
  /** Deterministic measurements panel (Measurements tab). */
  measurements: ReactNode;
  assessment: AssessResponse | null;
  assessing: boolean;
  error: AssessErrorView | null;
  /** Seek the player to an exact sampled frame and pause. */
  onSeekFrame: (frameIndex: number) => void;
  onRetry: () => void;
  onOpenSkillEditor: () => void;
}

type Tab = "summary" | "findings" | "cannot" | "measurements";

// ---------------------------------------------------------------------------
// Small presentational pieces
// ---------------------------------------------------------------------------

const VERDICT_UI: Record<Verdict, { label: string; cls: string; Icon: typeof CircleCheck }> = {
  meets_standard: {
    label: "Meets standard",
    cls: "border-emerald-400/25 bg-emerald-400/10 text-emerald-300",
    Icon: CircleCheck,
  },
  does_not_meet_standard: {
    label: "Doesn't meet standard",
    cls: "border-rose-400/25 bg-rose-400/10 text-rose-300",
    Icon: CircleX,
  },
  cannot_assess: {
    label: "Cannot assess",
    cls: "border-zinc-400/25 bg-zinc-400/10 text-zinc-300",
    Icon: CircleQuestionMark,
  },
};

function VerdictBadge({ verdict }: { verdict: Verdict }) {
  const { label, cls, Icon } = VERDICT_UI[verdict];
  return (
    <span className={`inline-flex shrink-0 items-center gap-1 rounded-full border px-2.5 py-1 text-xs font-medium ${cls}`}>
      <Icon className="size-3.5" aria-hidden /> {label}
    </span>
  );
}

export function formatClock(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = sec - m * 60;
  return `${String(m).padStart(2, "0")}:${s.toFixed(1).padStart(4, "0")}`;
}

// ---------------------------------------------------------------------------
// Display-only text helpers (no grading logic: they only reformat server output)
// ---------------------------------------------------------------------------

/** Drop inline "(Ref p. …)" / "(Ref pp. …)" from coaching prose; pages are shown in the citation line. */
function stripRefs(s: string): string {
  return s
    .replace(/\s*\(\s*Ref\.?\s*pp?\.[^()]*(?:\([^()]*\)[^()]*)*\)/gi, "")
    .replace(/\s+([.,;:!?])/g, "$1")
    .trim();
}

const VISUAL_PREFIX = "Visual (AI, from keyframe):";

interface ObservedItem {
  label: string;
  value: string;
  provenance: "observed" | "estimated" | "occluded" | null;
}

/** Split the server's observed_measurement string into its deterministic parts. */
function parseObserved(text: string) {
  const at = text.indexOf(VISUAL_PREFIX);
  const visual = at >= 0 ? text.slice(at + VISUAL_PREFIX.length).trim() : null;
  const body = (at >= 0 ? text.slice(0, at) : text).trim();
  const items: ObservedItem[] = [];
  const other: string[] = [];
  for (const raw of body.split(/;\s+/)) {
    const part = raw.trim().replace(/\.$/, "");
    if (!part) continue;
    const m = part.match(/^([^:]+):\s*(.+?)(?:\s*\((observed|estimated|occluded)\))?$/);
    if (m && /\d|not visible/.test(m[2])) {
      items.push({ label: m[1].trim(), value: m[2].trim(), provenance: (m[3] as ObservedItem["provenance"]) ?? null });
    } else {
      other.push(part);
    }
  }
  return { items, other, visual };
}

const isVisibility = (i: ObservedItem) => /visibility/i.test(i.label);
const shortLabel = (label: string) => label.replace(/\s+(over|during) the rep$/i, "");

function splitSentences(s: string): string[] {
  return s
    .split(/(?<=[.!?])\s+(?=[A-Z"“])/)
    .map((x) => x.trim())
    .filter(Boolean);
}

/** The material, consumer-facing part of the uncertainty note (debug-style signal lists go to the drawer). */
function conciseUncertainty(f: AuditedFinding): string {
  const kept = splitSentences(f.uncertainty_note).filter(
    (s) => !/^Low-confidence signals:/i.test(s) && !/^No additional uncertainty noted\.?$/i.test(s),
  );
  if (f.audit.gate_warnings.length && !kept.some((s) => /confiden|occlu|hidden|estimated|tracking/i.test(s))) {
    kept.push("Partly based on low-confidence tracking.");
  }
  return kept.join(" ");
}

function TimestampPill({
  sec,
  frame,
  onSeek,
  label,
}: {
  sec: number;
  frame: number;
  onSeek: (frame: number) => void;
  label?: string;
}) {
  return (
    <button
      type="button"
      onClick={() => onSeek(frame)}
      title="Jump to this frame and pause"
      className="group/ts inline-flex min-h-[32px] items-center gap-1.5 rounded-full border border-white/10 bg-zinc-950/60 px-3 py-1 font-mono text-xs text-zinc-200 tabular-nums transition-colors hover:border-emerald-400/40 hover:bg-emerald-400/10 hover:text-emerald-200 focus-visible:outline-2 focus-visible:outline-emerald-400"
    >
      <Crosshair className="size-3.5 text-zinc-500 transition-colors group-hover/ts:text-emerald-300" aria-hidden />
      {label && <span className="font-sans text-zinc-400 group-hover/ts:text-emerald-200">{label} ·</span>}
      <span className="font-sans text-zinc-400 transition-colors group-hover/ts:text-emerald-200">Jump to</span>
      {formatClock(sec)} · Frame {frame}
    </button>
  );
}

/** "Manual: <source_section> · <ref_pages>" — ref_pages keep their exact "Ref p." / "Ref pp." prefix. */
function Citation({ f }: { f: AuditedFinding }) {
  return (
    <p className="flex items-start gap-1.5 text-[11px] leading-relaxed text-zinc-500">
      <BookOpen className="mt-0.5 size-3 shrink-0" aria-hidden />
      <span>
        <span className="text-zinc-400">Manual:</span> {f.source_section} ·{" "}
        <span className="font-mono">{f.ref_pages.join(", ")}</span>
      </span>
    </p>
  );
}

function AuditChips({ f }: { f: AuditedFinding }) {
  const chips: { text: string; cls: string; title?: string }[] = [];
  const a = f.audit;
  if (a.verdict_source === "skill_cannot_assess") chips.push({ text: "Fixed by skill: not visible from side view", cls: "text-zinc-400" });
  if (a.verdict_source === "signal_gate") chips.push({ text: "Visibility gate", cls: "text-amber-300", title: a.gate_failures.join("; ") });
  if (a.verdict_source === "llm_missing") chips.push({ text: "AI returned no finding", cls: "text-zinc-400" });
  if (a.verdict_overridden) chips.push({ text: "AI verdict overridden", cls: "text-amber-300" });
  if (a.gate_warnings.length) chips.push({ text: "Low-confidence signal", cls: "text-amber-300", title: a.gate_warnings.join("; ") });
  if (a.corrected_fields.length) chips.push({ text: `Corrected: ${a.corrected_fields.join(", ")}`, cls: "text-sky-300" });
  if (!chips.length) return null;
  return (
    <div className="flex flex-wrap gap-1.5">
      {chips.map((c) => (
        <span key={c.text} title={c.title} className={`rounded-md border border-white/10 bg-white/[0.03] px-1.5 py-0.5 text-[10px] uppercase tracking-wide ${c.cls}`}>
          {c.text}
        </span>
      ))}
    </div>
  );
}

/** Compact, always-visible observed measurement (concise form of observed_measurement). */
function ObservedSummary({ f }: { f: AuditedFinding }) {
  const { items, other, visual } = useMemo(() => parseObserved(f.observed_measurement), [f.observed_measurement]);
  const key = items.filter((i) => !isVisibility(i)).slice(0, 3);
  if (key.length) {
    return (
      <span className="font-mono tabular-nums">
        {key.map((i, n) => (
          <span key={i.label}>
            {n > 0 && <span className="text-zinc-600"> · </span>}
            <span className="font-sans text-zinc-400">{shortLabel(i.label)}</span> {i.value}
            {i.provenance && i.provenance !== "observed" && <span className="text-amber-300"> ({i.provenance})</span>}
          </span>
        ))}
      </span>
    );
  }
  if (visual) return <span>Judged visually from the keyframe: {visual}</span>;
  if (other.length) return <span>{other[0]}</span>;
  const lowest = [...items].sort((a, b) => parseFloat(a.value) - parseFloat(b.value))[0];
  if (lowest) return <span className="font-mono tabular-nums">{lowest.label} {lowest.value}</span>;
  return <span>{f.observed_measurement}</span>;
}

/** Collapsed-by-default raw telemetry + internal guardrail trace. */
function RawTrace({ f }: { f: AuditedFinding }) {
  const { items, other, visual } = useMemo(() => parseObserved(f.observed_measurement), [f.observed_measurement]);
  const a = f.audit;
  return (
    <details className="group/raw rounded-lg border border-white/5 bg-zinc-950/40">
      <summary className="flex min-h-[44px] cursor-pointer list-none items-center justify-between gap-2 px-3 text-xs text-zinc-400 transition-colors hover:text-zinc-200">
        Raw telemetry &amp; guardrail trace
        <ChevronDown className="size-3.5 transition-transform group-open/raw:rotate-180" aria-hidden />
      </summary>
      <div className="flex flex-col gap-3 border-t border-white/5 px-3 py-3 text-[11px] leading-relaxed">
        <div>
          <p className="font-medium uppercase tracking-wide text-zinc-500">Observed measurement (full, deterministic)</p>
          <ul className="mt-1 flex flex-col gap-0.5 font-mono text-zinc-300 tabular-nums">
            {items.map((i) => (
              <li key={i.label}>
                {i.label}: {i.value}
                {i.provenance && <span className={i.provenance === "observed" ? "text-emerald-300" : "text-amber-300"}> ({i.provenance})</span>}
              </li>
            ))}
            {other.map((o) => (
              <li key={o}>{o}</li>
            ))}
          </ul>
        </div>
        {visual && (
          <div>
            <p className="font-medium uppercase tracking-wide text-zinc-500">AI visual note (from keyframe)</p>
            <p className="mt-1 font-mono text-zinc-300">{visual}</p>
          </div>
        )}
        <div>
          <p className="font-medium uppercase tracking-wide text-zinc-500">Full uncertainty note</p>
          <p className="mt-1 text-zinc-400">{f.uncertainty_note}</p>
        </div>
        {(a.gate_warnings.length > 0 || a.gate_failures.length > 0) && (
          <div>
            <p className="font-medium uppercase tracking-wide text-zinc-500">Signal gates</p>
            <ul className="mt-1 flex flex-col gap-0.5 font-mono">
              {a.gate_failures.map((r) => (
                <li key={`f-${r}`} className="text-rose-300">failed: {r}</li>
              ))}
              {a.gate_warnings.map((r) => (
                <li key={`w-${r}`} className="text-amber-300">low-confidence: {r}</li>
              ))}
            </ul>
          </div>
        )}
        <p className="font-mono text-zinc-500">
          rule_id={f.rule_id} · verdict_source={a.verdict_source} · standard_type={a.standard_type} · side_view={a.side_view_assessability}
        </p>
        <AuditChips f={f} />
      </div>
    </details>
  );
}

function FindingCard({ f, onSeek }: { f: AuditedFinding; onSeek: (frame: number) => void }) {
  const note = conciseUncertainty(f);
  return (
    <article className="flex flex-col gap-3 rounded-xl border border-white/10 bg-white/[0.03] p-4">
      {/* a) Header: criterion, verdict, jump-to-frame */}
      <header className="flex flex-col gap-2">
        <div className="flex flex-wrap items-start justify-between gap-2">
          <h4 className="font-display text-[15px] font-semibold leading-snug">{f.criterion_name}</h4>
          <VerdictBadge verdict={f.verdict} />
        </div>
        {f.frame_index !== null && f.timestamp_sec !== null && (
          <div>
            <TimestampPill sec={f.timestamp_sec} frame={f.frame_index} onSeek={onSeek} />
          </div>
        )}
      </header>

      {/* b) Primary coaching copy */}
      <dl className="flex flex-col gap-2.5 text-sm">
        <div>
          <dt className="text-[11px] font-medium uppercase tracking-wide text-zinc-500">Why</dt>
          <dd className="mt-0.5 leading-relaxed text-zinc-200">{f.explanation}</dd>
        </div>
        <div>
          <dt className="text-[11px] font-medium uppercase tracking-wide text-zinc-500">What to do</dt>
          <dd className="mt-0.5 leading-relaxed text-zinc-100">{stripRefs(f.actionable_feedback)}</dd>
        </div>
      </dl>

      {/* c) Always-visible evidence strip */}
      <dl className="flex flex-col gap-1 rounded-lg border border-white/5 bg-white/[0.02] px-3 py-2 text-xs leading-relaxed">
        <div className="flex gap-1.5">
          <dt className="shrink-0 font-medium text-zinc-500">Observed:</dt>
          <dd className="min-w-0 text-zinc-200">
            <ObservedSummary f={f} />
          </dd>
        </div>
        {note && (
          <div className="flex gap-1.5">
            <dt className="shrink-0 font-medium text-zinc-500">Note / Uncertainty:</dt>
            <dd className="min-w-0 text-zinc-400">{note}</dd>
          </div>
        )}
      </dl>

      {/* d) Raw telemetry + debug badges, collapsed by default */}
      <RawTrace f={f} />

      <footer className="border-t border-white/5 pt-3">
        <Citation f={f} />
      </footer>
    </article>
  );
}

function Tally({ findings }: { findings: AuditedFinding[] }) {
  const n = (v: Verdict) => findings.filter((f) => f.verdict === v).length;
  return (
    <div className="flex flex-wrap gap-1.5">
      {(["does_not_meet_standard", "meets_standard", "cannot_assess"] as const).map((v) => {
        const { cls, Icon, label } = VERDICT_UI[v];
        return (
          <span key={v} className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 font-mono text-xs tabular-nums ${cls}`} title={label}>
            <Icon className="size-3" aria-hidden /> {n(v)}
            <span className="sr-only">{label}</span>
          </span>
        );
      })}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Tabs
// ---------------------------------------------------------------------------

function SummaryTab({
  data,
  onSeek,
  onShowTab,
}: {
  data: AssessResponse;
  onSeek: (frame: number) => void;
  onShowTab: (t: Tab) => void;
}) {
  const { assessment: a, skill } = data;
  const [done, setDone] = useState<Set<number>>(new Set());
  const rules = useMemo(() => {
    const m = new Map<string, AuditedFinding[]>();
    for (const f of a.findings) m.set(f.rule_id, [...(m.get(f.rule_id) ?? []), f]);
    return m;
  }, [a.findings]);
  const cannot = a.findings.filter((f) => f.verdict === "cannot_assess").length;

  return (
    <div className="flex flex-col gap-4">
      <section className="studio-card p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h3 className="font-display text-lg font-semibold">Overall summary</h3>
          <Tally findings={a.findings} />
        </div>
        <p className="mt-3 leading-relaxed text-zinc-200">{stripRefs(a.overall_summary)}</p>
        <p className="mt-3 flex items-center gap-1.5 text-xs text-zinc-500">
          <FileCode className="size-3.5" aria-hidden />
          Graded against <span className="font-mono">{skill.id}</span> v{skill.version} ·{" "}
          {skill.source === "override" ? <span className="text-amber-300">live-edited skill</span> : "default skill file"} ·{" "}
          {skill.rule_count} rules
        </p>
      </section>

      <section className="studio-card p-5">
        <h3 className="flex items-center gap-2 font-display text-lg font-semibold">
          <ListChecks className="size-5 text-emerald-300" aria-hidden /> What to Do Next
        </h3>
        {a.what_to_do_next.length === 0 ? (
          <p className="mt-3 rounded-xl border border-emerald-400/20 bg-emerald-400/10 p-3 text-sm text-emerald-100">
            No faults were found in the standards that could be graded from this video. Keep training the same way
            {cannot > 0 ? " — and see Cannot Assess for what a side view couldn't check." : "."}
          </p>
        ) : (
          <ol className="mt-3 flex flex-col gap-2">
            {a.what_to_do_next.map((s) => {
              const ticked = done.has(s.priority);
              const evidence = rules.get(s.rule_id)?.find((f) => f.verdict === "does_not_meet_standard" && f.frame_index !== null);
              const name = rules.get(s.rule_id)?.[0]?.criterion_name ?? s.rule_id;
              return (
                <li key={s.priority} className="flex gap-3 rounded-xl border border-white/5 bg-white/[0.03] p-3">
                  <button
                    type="button"
                    aria-pressed={ticked}
                    aria-label={ticked ? `Mark step ${s.priority} as not done` : `Mark step ${s.priority} as done`}
                    onClick={() =>
                      setDone((prev) => {
                        const next = new Set(prev);
                        if (next.has(s.priority)) next.delete(s.priority);
                        else next.add(s.priority);
                        return next;
                      })
                    }
                    className={`flex size-11 shrink-0 items-center justify-center rounded-lg border transition-colors sm:size-8 ${
                      ticked ? "border-emerald-400/50 bg-emerald-400/20 text-emerald-300" : "border-white/15 text-transparent hover:border-emerald-400/40"
                    }`}
                  >
                    <Check className="size-4" aria-hidden />
                  </button>
                  <div className="flex min-w-0 flex-col gap-1.5">
                    <p className={`leading-relaxed ${ticked ? "text-zinc-500 line-through" : "text-zinc-100"}`}>
                      <span className="mr-1.5 font-mono text-xs text-emerald-300">{s.priority}.</span>
                      {stripRefs(s.action)}
                    </p>
                    <p className="text-xs text-zinc-500">
                      {name} · <span className="font-mono">{s.ref_pages.join(", ")}</span>
                    </p>
                    {evidence && evidence.timestamp_sec !== null && evidence.frame_index !== null && (
                      <div>
                        <TimestampPill
                          sec={evidence.timestamp_sec}
                          frame={evidence.frame_index}
                          onSeek={onSeek}
                          label={evidence.rep_number === "set_level" ? "Set" : `Rep ${evidence.rep_number}`}
                        />
                      </div>
                    )}
                  </div>
                </li>
              );
            })}
          </ol>
        )}
        <div className="mt-3 flex flex-wrap gap-2 text-xs">
          <button type="button" onClick={() => onShowTab("findings")} className="min-h-[44px] rounded-lg px-3 text-sky-300 transition-colors hover:bg-white/5">
            See every rep&apos;s findings →
          </button>
          {cannot > 0 && (
            <button type="button" onClick={() => onShowTab("cannot")} className="min-h-[44px] rounded-lg px-3 text-zinc-400 transition-colors hover:bg-white/5">
              {cannot} check{cannot === 1 ? "" : "s"} couldn&apos;t be assessed →
            </button>
          )}
        </div>
      </section>

      <UncertaintyDisclosure />
      <AuditTrail data={data} />
    </div>
  );
}

function UncertaintyDisclosure() {
  return (
    <details className="studio-card group">
      <summary className="flex min-h-[44px] cursor-pointer list-none items-center justify-between gap-2 px-5 py-3">
        <span className="flex items-center gap-2 font-display font-semibold">
          <Info className="size-4 text-sky-300" aria-hidden /> How Uncertainty &amp; Qualitative Standards Work
        </span>
        <ChevronDown className="size-4 text-zinc-400 transition-transform group-open:rotate-180" aria-hidden />
      </summary>
      <div className="flex flex-col gap-3 border-t border-white/5 px-5 py-4 text-sm leading-relaxed text-zinc-300">
        <p>
          <strong className="text-zinc-100">When the video hides something.</strong> Every tracked point carries a
          confidence score. Points below 0.60 confidence (hidden by plates, rack parts, baggy clothing, or cropped out of
          frame) are drawn as <span className="text-amber-300">dashed amber</span> in the player and are never treated as
          observed. If a check depends on a hidden point, a cropped foot, an untracked barbell, or an angled (non side-on)
          camera, it is reported as <em>Cannot assess</em> automatically, before any AI is involved, and the AI cannot
          overrule it.
        </p>
        <p>
          <strong className="text-zinc-100">When the manual gives no number.</strong> Many standards in the reference
          manual are qualitative (e.g. &ldquo;keep the bar over midfoot&rdquo;) or give only an approximate target. For
          those, the measured numbers are shown as context only, the report says plainly that no exact tolerance exists,
          and only clear deviations are marked as not meeting the standard. No pass/fail cutoff is ever invented.
        </p>
        <p>
          <strong className="text-zinc-100">What a side view can never show.</strong> Things like stance width, knee
          tracking or breathing happen outside the side-view plane. The skill file marks them unassessable, so they are
          always listed under Cannot Assess with a tip on how to check them yourself.
        </p>
        <p>
          <strong className="text-zinc-100">Where the numbers come from.</strong> Angles, depth, timing and bar drift are
          measured by deterministic code in your browser. The AI only interprets them against the skill file, and every
          rule name, manual section and page reference it returns is checked against that file before you see it.
        </p>
      </div>
    </details>
  );
}

function AuditTrail({ data }: { data: AssessResponse }) {
  const g = data.guardrails;
  const stats: [string, number][] = [
    ["Forced cannot assess", g.forced_cannot_assess],
    ["AI verdicts overridden", g.verdicts_overridden],
    ["Citations corrected", g.citations_corrected],
    ["Frames snapped", g.frames_snapped],
    ["Ungrounded findings dropped", g.findings_dropped],
    ["Missing findings filled", g.findings_filled],
    ["Next steps dropped", g.next_steps_dropped],
  ];
  return (
    <details className="studio-card group text-sm">
      <summary className="flex min-h-[44px] cursor-pointer list-none items-center justify-between gap-2 px-5 py-3 text-zinc-300">
        <span className="flex items-center gap-2">
          <ShieldCheck className="size-4 text-emerald-300" aria-hidden /> Evaluation audit trail
        </span>
        <ChevronDown className="size-4 text-zinc-400 transition-transform group-open:rotate-180" aria-hidden />
      </summary>
      <div className="flex flex-col gap-3 border-t border-white/5 px-5 py-4">
        <p className="text-xs text-zinc-400">
          {data.llm.pairs_evaluated} rule×rep checks sent to <span className="font-mono">{data.llm.model}</span>
          {data.llm.attempts.length > 1 && ` (after ${data.llm.attempts.length - 1} fallback${data.llm.attempts.length > 2 ? "s" : ""})`} ·{" "}
          {data.input.keyframes} keyframes · {(data.input.payload_bytes / 1024).toFixed(0)} KB payload
        </p>
        <dl className="grid grid-cols-2 gap-2 sm:grid-cols-3">
          {stats.map(([label, n]) => (
            <div key={label} className="rounded-lg border border-white/5 bg-white/[0.03] px-2.5 py-1.5">
              <dt className="text-[11px] text-zinc-500">{label}</dt>
              <dd className={`font-mono tabular-nums ${n ? "text-zinc-100" : "text-zinc-500"}`}>{n}</dd>
            </div>
          ))}
        </dl>
        {g.log.length > 0 && (
          <ul className="flex max-h-48 flex-col gap-1 overflow-y-auto font-mono text-[11px] text-zinc-400">
            {g.log.map((l, i) => (
              <li key={i}>{l}</li>
            ))}
          </ul>
        )}
      </div>
    </details>
  );
}

function FindingsTab({
  findings,
  onSeek,
  onShowTab,
}: {
  findings: AuditedFinding[];
  onSeek: (frame: number) => void;
  onShowTab: (t: Tab) => void;
}) {
  const [issuesOnly, setIssuesOnly] = useState(false);
  const groups = useMemo(() => {
    const m = new Map<number | "set_level", AuditedFinding[]>();
    for (const f of findings) m.set(f.rep_number, [...(m.get(f.rep_number) ?? []), f]);
    return [...m.entries()];
  }, [findings]);
  const order: Record<Verdict, number> = { does_not_meet_standard: 0, meets_standard: 1, cannot_assess: 2 };

  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-center justify-between gap-2">
        <p className="text-xs text-zinc-500">Click a timestamp to jump the video to that exact frame.</p>
        <label className="flex min-h-[44px] cursor-pointer items-center gap-2 text-xs text-zinc-300">
          <input type="checkbox" checked={issuesOnly} onChange={(e) => setIssuesOnly(e.target.checked)} className="size-4 accent-rose-400" />
          Issues only
        </label>
      </div>
      {groups.map(([rep, fs], idx) => {
        const graded = fs.filter((f) => f.verdict !== "cannot_assess").sort((a, b) => order[a.verdict] - order[b.verdict]);
        const shown = issuesOnly ? graded.filter((f) => f.verdict === "does_not_meet_standard") : graded;
        const ungraded = fs.length - graded.length;
        return (
          <details key={String(rep)} open={idx === 0} className="studio-card group overflow-hidden">
            <summary className="flex min-h-[48px] cursor-pointer list-none items-center justify-between gap-3 px-4 py-3">
              <span className="flex items-center gap-2 font-display font-semibold">
                <ChevronDown className="size-4 text-zinc-400 transition-transform group-open:rotate-180" aria-hidden />
                {rep === "set_level" ? "Whole set" : `Rep ${rep}`}
              </span>
              <Tally findings={fs} />
            </summary>
            <div className="flex flex-col gap-3 border-t border-white/5 p-3 sm:p-4">
              {shown.length === 0 && (
                <p className="text-sm text-zinc-400">
                  {graded.length === 0 ? "Nothing here could be graded from this video." : "No issues found here."}
                </p>
              )}
              {shown.map((f) => (
                <FindingCard key={`${f.rule_id}-${String(f.rep_number)}`} f={f} onSeek={onSeek} />
              ))}
              {ungraded > 0 && (
                <button
                  type="button"
                  onClick={() => onShowTab("cannot")}
                  className="flex min-h-[44px] items-center gap-2 rounded-xl border border-dashed border-white/10 px-3 text-left text-xs text-zinc-400 transition-colors hover:bg-white/5"
                >
                  <CircleQuestionMark className="size-4 shrink-0" aria-hidden />
                  {ungraded} standard{ungraded === 1 ? "" : "s"} couldn&apos;t be assessed {rep === "set_level" ? "for the set" : "for this rep"} → see why
                </button>
              )}
            </div>
          </details>
        );
      })}
    </div>
  );
}

function CannotAssessTab({ findings, onSeek }: { findings: AuditedFinding[]; onSeek: (frame: number) => void }) {
  const cannot = findings.filter((f) => f.verdict === "cannot_assess");
  const sideView = cannot.filter((f) => f.audit.verdict_source === "skill_cannot_assess");
  const hiddenByRule = new Map<string, AuditedFinding[]>();
  for (const f of cannot) {
    if (f.audit.verdict_source === "skill_cannot_assess") continue;
    hiddenByRule.set(f.rule_id, [...(hiddenByRule.get(f.rule_id) ?? []), f]);
  }
  const hidden = [...hiddenByRule.values()];

  if (!cannot.length) {
    return (
      <p className="studio-card p-5 text-sm text-zinc-300">
        Every standard in the skill file was assessed for this video. Nothing was hidden or out of view.
      </p>
    );
  }

  return (
    <div className="flex flex-col gap-4">
      <p className="text-sm leading-relaxed text-zinc-400">
        These checks have no verdict on purpose. Reporting &ldquo;cannot assess&rdquo; is more honest than guessing from a
        hidden or out-of-plane view.
      </p>

      {hidden.length > 0 && (
        <section className="studio-card p-5">
          <h3 className="flex items-center gap-2 font-display font-semibold">
            <EyeOff className="size-4 text-amber-300" aria-hidden /> Hidden or unclear in this video
          </h3>
          <p className="mt-1 text-xs text-zinc-500">A required body point, the barbell, or the camera angle didn&apos;t pass quality checks.</p>
          <ul className="mt-3 flex flex-col gap-3">
            {hidden.map((fs) => (
              <li key={fs[0].rule_id} className="rounded-xl border border-white/5 bg-white/[0.03] p-3">
                <p className="font-medium text-zinc-100">{fs[0].criterion_name}</p>
                <ul className="mt-2 flex flex-col gap-2">
                  {fs.map((f) => (
                    <li key={String(f.rep_number)} className="flex flex-col gap-1.5 text-sm">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="text-xs font-medium text-zinc-400">
                          {f.rep_number === "set_level" ? "Whole set" : `Rep ${f.rep_number}`}
                        </span>
                        {f.frame_index !== null && f.timestamp_sec !== null && (
                          <TimestampPill sec={f.timestamp_sec} frame={f.frame_index} onSeek={onSeek} />
                        )}
                      </div>
                      <p className="leading-relaxed text-zinc-300">{f.explanation}</p>
                    </li>
                  ))}
                </ul>
                <p className="mt-2 flex items-start gap-1.5 text-xs leading-relaxed text-emerald-200/90">
                  <Camera className="mt-0.5 size-3.5 shrink-0" aria-hidden /> {stripRefs(fs[0].actionable_feedback)}
                </p>
                <div className="mt-2">
                  <Citation f={fs[0]} />
                </div>
              </li>
            ))}
          </ul>
        </section>
      )}

      {sideView.length > 0 && (
        <section className="studio-card p-5">
          <h3 className="flex items-center gap-2 font-display font-semibold">
            <Ban className="size-4 text-zinc-400" aria-hidden /> Not visible from a side view
          </h3>
          <p className="mt-1 text-xs text-zinc-500">
            The skill file marks these as unassessable from a side-view camera. This is fixed and the AI cannot override it.
          </p>
          <ul className="mt-3 flex flex-col gap-3">
            {sideView.map((f) => (
              <li key={f.rule_id} className="rounded-xl border border-white/5 bg-white/[0.03] p-3 text-sm">
                <p className="font-medium text-zinc-100">{f.criterion_name}</p>
                <p className="mt-1 leading-relaxed text-zinc-400">{f.explanation}</p>
                <p className="mt-2 flex items-start gap-1.5 text-xs leading-relaxed text-zinc-300">
                  <ScanEye className="mt-0.5 size-3.5 shrink-0 text-sky-300" aria-hidden /> How to check it: {stripRefs(f.actionable_feedback)}
                </p>
                <div className="mt-2">
                  <Citation f={f} />
                </div>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Report shell
// ---------------------------------------------------------------------------

function StatusCard({
  assessing,
  error,
  onRetry,
  onOpenSkillEditor,
}: Pick<AssessmentReportProps, "assessing" | "error" | "onRetry" | "onOpenSkillEditor">) {
  if (assessing) {
    return (
      <div className="studio-card flex items-center gap-3 p-5 text-sm text-zinc-300" role="status">
        <LoaderCircle className="size-5 animate-spin text-emerald-300" aria-hidden />
        Evaluating your reps against the skill file…
      </div>
    );
  }
  if (!error) return null;
  return (
    <div className="flex flex-col gap-3 rounded-2xl border border-rose-400/25 bg-rose-400/10 p-5 text-sm" role="alert">
      <p className="font-medium text-rose-100">{error.message}</p>
      {error.hint && <p className="text-rose-100/80">{error.hint}</p>}
      {error.details.length > 0 && (
        <ul className="list-disc pl-5 font-mono text-xs text-rose-200/80">
          {error.details.map((d) => (
            <li key={d}>{d}</li>
          ))}
        </ul>
      )}
      <div className="flex flex-wrap gap-2">
        <button
          type="button"
          onClick={onRetry}
          className="flex min-h-[44px] items-center gap-2 rounded-xl border border-white/15 px-4 text-zinc-100 transition-colors hover:bg-white/10"
        >
          <RefreshCw className="size-4" aria-hidden /> Retry evaluation
        </button>
        {error.code === "invalid_skill" && (
          <button
            type="button"
            onClick={onOpenSkillEditor}
            className="flex min-h-[44px] items-center gap-2 rounded-xl border border-white/15 px-4 text-zinc-100 transition-colors hover:bg-white/10"
          >
            <FileCode className="size-4" aria-hidden /> Open Skill Editor
          </button>
        )}
      </div>
      <p className="text-xs text-rose-100/70">Your measurements are kept in the Measurements tab; nothing needs re-processing.</p>
    </div>
  );
}

export default function AssessmentReport({
  player,
  measurements,
  assessment,
  assessing,
  error,
  onSeekFrame,
  onRetry,
  onOpenSkillEditor,
}: AssessmentReportProps) {
  const [tab, setTab] = useState<Tab>("summary");
  const findings = assessment?.assessment.findings ?? [];
  const reps = new Set(findings.filter((f) => f.rep_number !== "set_level").map((f) => f.rep_number)).size;
  const cannotCount = findings.filter((f) => f.verdict === "cannot_assess").length;
  const failCount = findings.filter((f) => f.verdict === "does_not_meet_standard").length;

  const tabs: { id: Tab; label: string; badge?: string; tone?: string; disabled?: boolean }[] = [
    { id: "summary", label: "Summary" },
    { id: "findings", label: "Findings", badge: assessment ? String(failCount) : undefined, tone: "text-rose-300", disabled: !assessment },
    { id: "cannot", label: "Cannot Assess", badge: assessment ? String(cannotCount) : undefined, tone: "text-zinc-400", disabled: !assessment },
    { id: "measurements", label: "Measurements" },
  ];
  const active = !assessment && (tab === "findings" || tab === "cannot") ? "summary" : tab;

  return (
    <main className="grid grid-cols-1 gap-6 lg:grid-cols-[58fr_42fr]">
      <section className="min-w-0 lg:sticky lg:top-6 lg:self-start">{player}</section>

      <section className="flex min-w-0 flex-col gap-4">
        <div className="flex items-center justify-between gap-3">
          <div>
            <h2 className="font-display text-xl font-semibold tracking-tight">Assessment</h2>
            <p className="text-xs text-zinc-500">
              {assessment ? `${reps} rep${reps === 1 ? "" : "s"} · ${findings.length} grounded findings` : "Per-rep findings grounded in the skill file"}
            </p>
          </div>
          {assessment && assessing && (
            <span className="flex items-center gap-1.5 text-xs text-emerald-300" role="status">
              <LoaderCircle className="size-4 animate-spin" aria-hidden /> Re-evaluating…
            </span>
          )}
        </div>

        <div role="tablist" aria-label="Report sections" className="grid grid-cols-4 gap-1 rounded-xl border border-white/10 bg-zinc-900/70 p-1 backdrop-blur-md">
          {tabs.map((t) => (
            <button
              key={t.id}
              role="tab"
              type="button"
              id={`tab-${t.id}`}
              aria-selected={active === t.id}
              aria-controls={`panel-${t.id}`}
              disabled={t.disabled}
              onClick={() => setTab(t.id)}
              className={`flex min-h-[44px] items-center justify-center gap-1.5 rounded-lg px-1 text-xs font-medium transition-colors sm:text-sm ${
                active === t.id ? "bg-white/10 text-zinc-100" : "text-zinc-400 hover:text-zinc-200 disabled:opacity-40 disabled:hover:text-zinc-400"
              }`}
            >
              <span className="truncate">{t.label}</span>
              {t.badge !== undefined && <span className={`font-mono text-[11px] tabular-nums ${t.tone}`}>{t.badge}</span>}
            </button>
          ))}
        </div>

        <div role="tabpanel" id={`panel-${active}`} aria-labelledby={`tab-${active}`} className={`flex flex-col gap-4 transition-opacity ${assessing && assessment ? "opacity-60" : ""}`}>
          {active === "summary" && (
            <>
              {(!assessment || error) && (
                <StatusCard assessing={assessing && !assessment} error={error} onRetry={onRetry} onOpenSkillEditor={onOpenSkillEditor} />
              )}
              {assessment && <SummaryTab data={assessment} onSeek={onSeekFrame} onShowTab={setTab} />}
              {!assessment && !assessing && <UncertaintyDisclosure />}
            </>
          )}
          {active === "findings" && assessment && <FindingsTab findings={findings} onSeek={onSeekFrame} onShowTab={setTab} />}
          {active === "cannot" && assessment && <CannotAssessTab findings={findings} onSeek={onSeekFrame} />}
          {active === "measurements" && measurements}
        </div>
      </section>
    </main>
  );
}
