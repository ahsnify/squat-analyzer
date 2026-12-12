"use client";

/**
 * Live skill YAML viewer/editor.
 *
 * Loads the default skills/squat-standards.yaml from GET /api/skill, validates
 * edits in the browser with the SAME parser + Zod schema the server uses, and
 * re-runs /api/assess with `skillYamlOverride` using the telemetry already
 * measured in this browser session (computer vision is never re-run).
 */
import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent } from "react";
import { CircleCheck, CircleX, FileCode, LoaderCircle, RefreshCw, RotateCcw, X } from "lucide-react";
import { parseSkillYaml, type SkillParseResult } from "@/lib/skillParse";

export interface SkillEditorDrawerProps {
  open: boolean;
  onClose: () => void;
  /** Re-evaluate with this YAML; `null` means "use the default file on disk". */
  onReevaluate: (yamlOverride: string | null) => void;
  /** False until browser telemetry exists to re-evaluate against. */
  canReevaluate: boolean;
  busy: boolean;
  /** Which skill the currently displayed assessment used. */
  activeSource: "default" | "override" | null;
}

type Load = { state: "idle" | "loading" } | { state: "error"; message: string } | { state: "ready" };

export default function SkillEditorDrawer({ open, onClose, onReevaluate, canReevaluate, busy, activeSource }: SkillEditorDrawerProps) {
  const [load, setLoad] = useState<Load>({ state: "idle" });
  const [defaultYaml, setDefaultYaml] = useState("");
  const [text, setText] = useState("");
  const [validation, setValidation] = useState<SkillParseResult | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const requestedRef = useRef(false);

  // State is only set after the network await, so this is safe to start from an effect.
  const fetchDefault = useCallback(async () => {
    try {
      const res = await fetch("/api/skill", { cache: "no-store" });
      const json = (await res.json()) as { ok: boolean; yaml?: string; error?: string; details?: string[] };
      if (!res.ok || !json.ok || typeof json.yaml !== "string") {
        throw new Error([json.error, ...(json.details ?? [])].filter(Boolean).join(" — ") || `HTTP ${res.status}`);
      }
      setDefaultYaml(json.yaml);
      setText((cur) => cur || json.yaml!);
      setLoad({ state: "ready" });
    } catch (e) {
      setLoad({ state: "error", message: e instanceof Error ? e.message : String(e) });
    }
  }, []);

  // Fetch the default skill the first time the drawer opens.
  useEffect(() => {
    if (!open || requestedRef.current) return;
    requestedRef.current = true;
    void fetchDefault();
  }, [open, fetchDefault]);

  const retryFetch = () => {
    setLoad({ state: "loading" });
    void fetchDefault();
  };

  // Debounced live validation (same parser + schema as the server).
  useEffect(() => {
    if (!text) return;
    const id = window.setTimeout(() => setValidation(parseSkillYaml(text)), 250);
    return () => window.clearTimeout(id);
  }, [text]);

  // Escape closes; focus the close button on open for keyboard users.
  useEffect(() => {
    if (!open) return;
    closeRef.current?.focus();
    const onKey = (e: globalThis.KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  // Derived view of validation: an empty editor is an explicit error, never "validating".
  const v = useMemo<SkillParseResult | null>(
    () => (text ? validation : { ok: false, errors: ["The skill YAML is empty."], yaml: "" }),
    [text, validation],
  );
  const dirty = load.state === "ready" && text !== defaultYaml;
  const stats = useMemo(() => {
    if (!v?.ok) return null;
    const rules = v.skill.rules;
    const count = (v: string) => rules.filter((r) => r.side_view_assessability === v).length;
    return {
      version: v.skill.skill_metadata.version,
      total: rules.length,
      direct: count("directly_measurable"),
      partial: count("partially_estimable"),
      cannot: count("cannot_assess"),
    };
  }, [v]);
  const pending = !!text && text !== validation?.yaml;
  const valid = !!v?.ok && !pending;

  // Tab inserts two spaces instead of leaving the textarea (YAML is indentation-sensitive).
  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key !== "Tab" || e.shiftKey) return;
    e.preventDefault();
    const el = e.currentTarget;
    const { selectionStart: s, selectionEnd: end } = el;
    const next = `${text.slice(0, s)}  ${text.slice(end)}`;
    setText(next);
    requestAnimationFrame(() => {
      el.selectionStart = el.selectionEnd = s + 2;
    });
  };

  return (
    <div className={`fixed inset-0 z-50 ${open ? "" : "pointer-events-none"}`} aria-hidden={!open}>
      <div
        className={`absolute inset-0 bg-zinc-950/70 backdrop-blur-sm transition-opacity duration-200 ${open ? "opacity-100" : "opacity-0"}`}
        onClick={onClose}
      />
      <aside
        role="dialog"
        aria-modal="true"
        aria-labelledby="skill-editor-title"
        inert={!open}
        className={`absolute inset-y-0 right-0 flex w-full max-w-2xl flex-col border-l border-white/10 bg-zinc-900/95 shadow-2xl backdrop-blur-md transition-transform duration-200 ${
          open ? "translate-x-0" : "translate-x-full"
        }`}
      >
        <header className="flex items-start justify-between gap-3 border-b border-white/10 px-5 py-4">
          <div>
            <h2 id="skill-editor-title" className="flex items-center gap-2 font-display text-lg font-semibold">
              <FileCode className="size-5 text-emerald-300" aria-hidden /> Skill Editor
            </h2>
            <p className="mt-0.5 text-xs text-zinc-400">
              <span className="font-mono">skills/squat-standards.yaml</span> is the single source of truth for every rule.
              Edits apply to this session only and never re-run video analysis.
            </p>
          </div>
          <button
            ref={closeRef}
            type="button"
            onClick={onClose}
            aria-label="Close skill editor"
            className="flex size-11 shrink-0 items-center justify-center rounded-xl text-zinc-400 transition-colors hover:bg-white/5 hover:text-zinc-100"
          >
            <X className="size-5" aria-hidden />
          </button>
        </header>

        <div className="flex min-h-0 flex-1 flex-col gap-3 p-4">
          {(load.state === "loading" || load.state === "idle") && (
            <p className="flex items-center gap-2 text-sm text-zinc-400">
              <LoaderCircle className="size-4 animate-spin" aria-hidden /> Loading skill file…
            </p>
          )}
          {load.state === "error" && (
            <div className="rounded-xl border border-rose-400/25 bg-rose-400/10 p-3 text-sm text-rose-100">
              <p>Could not load the skill file: {load.message}</p>
              <button type="button" onClick={retryFetch} className="mt-2 min-h-[44px] rounded-lg px-3 text-rose-50 underline">
                Try again
              </button>
            </div>
          )}

          {load.state === "ready" && (
            <>
              <div className="flex flex-wrap items-center gap-2 text-xs">
                {pending ? (
                  <span className="flex items-center gap-1.5 text-zinc-400">
                    <LoaderCircle className="size-3.5 animate-spin" aria-hidden /> Validating…
                  </span>
                ) : v?.ok ? (
                  <span className="flex items-center gap-1.5 text-emerald-300">
                    <CircleCheck className="size-3.5" aria-hidden /> Valid skill
                  </span>
                ) : (
                  <span className="flex items-center gap-1.5 text-rose-300">
                    <CircleX className="size-3.5" aria-hidden /> {v?.ok === false ? v.errors.length : 0} problem
                    {v?.ok === false && v.errors.length === 1 ? "" : "s"}
                  </span>
                )}
                {stats && !pending && (
                  <span className="font-mono text-zinc-500 tabular-nums">
                    v{stats.version} · {stats.total} rules · {stats.direct} measurable · {stats.partial} estimable · {stats.cannot} cannot assess
                  </span>
                )}
                {dirty && <span className="rounded-full bg-amber-400/15 px-2 py-0.5 text-amber-300">edited</span>}
                {activeSource && (
                  <span className="ml-auto text-zinc-500">
                    Current report used the {activeSource === "override" ? "edited" : "default"} skill
                  </span>
                )}
              </div>

              <textarea
                ref={textareaRef}
                value={text}
                onChange={(e) => setText(e.target.value)}
                onKeyDown={onKeyDown}
                spellCheck={false}
                autoCapitalize="off"
                autoCorrect="off"
                wrap="off"
                aria-label="Skill YAML"
                aria-invalid={v?.ok === false}
                className={`min-h-0 flex-1 resize-none rounded-xl border bg-zinc-950/80 p-3 font-mono text-xs leading-relaxed text-zinc-200 outline-none transition-colors focus:border-emerald-400/50 ${
                  v?.ok === false && !pending ? "border-rose-400/40" : "border-white/10"
                }`}
              />

              {v?.ok === false && !pending && (
                <ul className="max-h-32 overflow-y-auto rounded-xl border border-rose-400/25 bg-rose-400/10 p-3 font-mono text-[11px] leading-relaxed text-rose-100">
                  {v.errors.slice(0, 20).map((err) => (
                    <li key={err} className="whitespace-pre-wrap">
                      {err}
                    </li>
                  ))}
                </ul>
              )}
            </>
          )}
        </div>

        <footer className="flex flex-wrap items-center justify-between gap-2 border-t border-white/10 px-4 py-3">
          <button
            type="button"
            onClick={() => setText(defaultYaml)}
            disabled={!dirty}
            className="flex min-h-[44px] items-center gap-2 rounded-xl px-3 text-sm text-zinc-300 transition-colors hover:bg-white/5 disabled:opacity-40"
          >
            <RotateCcw className="size-4" aria-hidden /> Reset to default
          </button>
          <div className="flex flex-col items-end gap-1">
            <button
              type="button"
              onClick={() => onReevaluate(dirty ? text : null)}
              disabled={!valid || !canReevaluate || busy}
              className="flex min-h-[44px] items-center gap-2 rounded-xl bg-gradient-to-r from-brand-from to-brand-to px-5 text-sm font-semibold text-zinc-950 transition-opacity hover:opacity-90 disabled:opacity-40"
            >
              {busy ? <LoaderCircle className="size-4 animate-spin" aria-hidden /> : <RefreshCw className="size-4" aria-hidden />}
              Re-evaluate Assessment
            </button>
            {!canReevaluate && <span className="text-[11px] text-zinc-500">Analyze a video first.</span>}
          </div>
        </footer>
      </aside>
    </div>
  );
}
