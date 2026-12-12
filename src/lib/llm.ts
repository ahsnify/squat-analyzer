/**
 * Structured-output LLM wrapper (server-only).
 *
 * Chain: GEMINI_MODEL → GEMINI_FALLBACK_MODEL → OPENROUTER_FALLBACK_MODEL (if
 * OPENROUTER_API_KEY is a real `sk-or-` key). A call moves to the next model on
 * HTTP 429/503 (plus other transient 5xx / network failures, per-attempt
 * timeouts, or output that fails schema validation) after a short (<= 1 s)
 * backoff. Each model gets exactly one attempt with a hard per-attempt timeout,
 * and SDK-level retries are disabled, so a stalled upstream fails over quickly
 * instead of hanging until the platform returns HTTP 504.
 *
 * Gemini 3.6+/3.8 guardrail: this module NEVER sends temperature / topP / topK,
 * and `contents` always ends with a user turn (no prefilled model turn).
 */
import { ApiError, GoogleGenAI, type Part } from "@google/genai";
import { z } from "zod";

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

const DEFAULT_GEMINI_MODEL = "gemini-3.8-flash";
const DEFAULT_GEMINI_FALLBACK_MODEL = "gemini-3.5-flash-lite";
const DEFAULT_OPENROUTER_MODEL = "google/gemma-4-26b-a4b-it:free";
const OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions";

const FALLBACK_STATUSES = new Set([429, 503]);
const TRANSIENT_STATUSES = new Set([500, 502, 504]);
const DEFAULT_TIMEOUT_MS = 30_000;
/** Pause before failing over after a 429/503/5xx. Kept <= 1 s on purpose. */
const FAILOVER_BACKOFF_MS = 500;

type Provider = "gemini" | "openrouter";

interface ModelTarget {
  provider: Provider;
  model: string;
  apiKey: string;
}

function envOr(name: string, fallback: string): string {
  const v = process.env[name]?.trim();
  return v ? v : fallback;
}

/** Ordered, de-duplicated list of models to try, based on environment. */
export function resolveModelChain(): ModelTarget[] {
  const chain: ModelTarget[] = [];
  const geminiKey = process.env.GEMINI_API_KEY?.trim();
  if (geminiKey) {
    const primary = envOr("GEMINI_MODEL", DEFAULT_GEMINI_MODEL);
    const fallback = envOr("GEMINI_FALLBACK_MODEL", DEFAULT_GEMINI_FALLBACK_MODEL);
    chain.push({ provider: "gemini", model: primary, apiKey: geminiKey });
    if (fallback !== primary) chain.push({ provider: "gemini", model: fallback, apiKey: geminiKey });
  }
  // Only a real OpenRouter key enables the fallback; blank values and
  // placeholders such as "your_openrouter_key_optional" are ignored so a
  // misconfigured last hop cannot fail with HTTP 401 and mask Gemini's error.
  const orKey = process.env.OPENROUTER_API_KEY?.trim() ?? "";
  if (orKey.startsWith("sk-or-")) {
    chain.push({
      provider: "openrouter",
      model: envOr("OPENROUTER_FALLBACK_MODEL", DEFAULT_OPENROUTER_MODEL),
      apiKey: orKey,
    });
  }
  return chain;
}

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

export type LlmPart =
  | { type: "text"; text: string }
  | { type: "image"; mimeType: "image/jpeg" | "image/png"; base64: string };

export interface StructuredRequest<T> {
  /** System instruction (grounding policy, task description). */
  system: string;
  /** User-turn content: text and inline images. */
  parts: LlmPart[];
  /** Zod schema the response must satisfy; also converted to JSON Schema for the provider. */
  schema: z.ZodType<T>;
  /** Short identifier for the schema (OpenRouter json_schema.name). */
  schemaName: string;
  /** Optional hand-tuned JSON Schema to send instead of z.toJSONSchema(schema). */
  jsonSchema?: Record<string, unknown>;
  maxOutputTokens?: number;
  /** Hard per-attempt (per-model) timeout. Default 30 s. */
  timeoutMs?: number;
  signal?: AbortSignal;
}

export interface AttemptLog {
  provider: Provider;
  model: string;
  outcome: "success" | "fallback" | "fatal";
  status?: number;
  reason?: string;
  durationMs: number;
}

export interface StructuredResult<T> {
  data: T;
  provider: Provider;
  model: string;
  attempts: AttemptLog[];
}

/** No API key configured at all — surface as a clear consumer message. */
export class LlmConfigError extends Error {
  constructor() {
    super(
      "AI evaluation is not configured: set GEMINI_API_KEY (free from Google AI Studio) " +
        "or OPENROUTER_API_KEY in .env.local.",
    );
    this.name = "LlmConfigError";
  }
}

/** Every model in the chain failed. */
export class LlmUnavailableError extends Error {
  constructor(
    message: string,
    readonly attempts: AttemptLog[],
    readonly status?: number,
  ) {
    super(message);
    this.name = "LlmUnavailableError";
  }
}

// ---------------------------------------------------------------------------
// Internal error classification
// ---------------------------------------------------------------------------

class AttemptError extends Error {
  constructor(
    message: string,
    readonly fallbackable: boolean,
    readonly status?: number,
  ) {
    super(message);
  }
}

function classifyStatus(status: number, message: string): AttemptError {
  const fallbackable = FALLBACK_STATUSES.has(status) || TRANSIENT_STATUSES.has(status);
  return new AttemptError(`HTTP ${status}: ${message}`, fallbackable, status);
}

class AttemptTimeoutError extends AttemptError {
  constructor(readonly timeoutMs: number) {
    super(`timed out after ${Math.round(timeoutMs / 1000)}s`, true);
  }
}

function classifyUnknown(
  err: unknown,
  callerSignal: AbortSignal | undefined,
  timeoutSignal: AbortSignal,
  timeoutMs: number,
): AttemptError {
  if (err instanceof AttemptError) return err;
  if (callerSignal?.aborted) return new AttemptError("request aborted by caller", false);
  if (timeoutSignal.aborted) return new AttemptTimeoutError(timeoutMs);
  if (err instanceof ApiError) return classifyStatus(err.status, err.message);
  const message = err instanceof Error ? err.message : String(err);
  // Network failures and per-attempt timeouts are transient → try the next model.
  return new AttemptError(message, true);
}

// ---------------------------------------------------------------------------
// Output parsing
// ---------------------------------------------------------------------------

function parseJsonOutput<T>(text: string | undefined, schema: z.ZodType<T>): T {
  if (!text || !text.trim()) throw new AttemptError("empty model response", true);
  // Defensive: strip markdown fences if a model wraps JSON despite JSON mode.
  const cleaned = text
    .trim()
    .replace(/^```(?:json)?\s*/i, "")
    .replace(/\s*```$/, "");
  let raw: unknown;
  try {
    raw = JSON.parse(cleaned);
  } catch {
    throw new AttemptError("model returned invalid JSON", true);
  }
  const parsed = schema.safeParse(raw);
  if (!parsed.success) {
    const summary = parsed.error.issues
      .slice(0, 5)
      .map((i) => `${i.path.join(".") || "(root)"}: ${i.message}`)
      .join("; ");
    throw new AttemptError(`model output failed schema validation: ${summary}`, true);
  }
  return parsed.data;
}

// ---------------------------------------------------------------------------
// Providers
// ---------------------------------------------------------------------------

async function callGemini<T>(
  target: ModelTarget,
  req: StructuredRequest<T>,
  jsonSchema: Record<string, unknown>,
  signal: AbortSignal,
  timeoutMs: number,
): Promise<T> {
  const ai = new GoogleGenAI({
    apiKey: target.apiKey,
    // Disable SDK retries: fallback/backoff is owned by this wrapper.
    httpOptions: { retryOptions: { attempts: 1 } },
  });

  const parts: Part[] = req.parts.map((p) =>
    p.type === "text" ? { text: p.text } : { inlineData: { mimeType: p.mimeType, data: p.base64 } },
  );

  const response = await ai.models.generateContent({
    model: target.model,
    // Single user turn — never a trailing prefilled model turn.
    contents: [{ role: "user", parts }],
    config: {
      // NOTE: no temperature / topP / topK (deprecated on Gemini 3.6+/3.8).
      systemInstruction: req.system,
      responseMimeType: "application/json",
      responseJsonSchema: jsonSchema,
      ...(req.maxOutputTokens ? { maxOutputTokens: req.maxOutputTokens } : {}),
      httpOptions: { timeout: timeoutMs },
      abortSignal: signal,
    },
  });

  return parseJsonOutput(response.text, req.schema);
}

async function callOpenRouter<T>(
  target: ModelTarget,
  req: StructuredRequest<T>,
  jsonSchema: Record<string, unknown>,
  signal: AbortSignal,
): Promise<T> {
  const content = req.parts.map((p) =>
    p.type === "text"
      ? { type: "text", text: p.text }
      : { type: "image_url", image_url: { url: `data:${p.mimeType};base64,${p.base64}` } },
  );

  const res = await fetch(OPENROUTER_URL, {
    method: "POST",
    headers: {
      Authorization: "Bearer " + target.apiKey,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      model: target.model,
      messages: [
        { role: "system", content: req.system },
        { role: "user", content },
      ],
      response_format: {
        type: "json_schema",
        json_schema: { name: req.schemaName, strict: true, schema: jsonSchema },
      },
      ...(req.maxOutputTokens ? { max_tokens: req.maxOutputTokens } : {}),
    }),
    signal,
  });

  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw classifyStatus(res.status, body.slice(0, 300) || res.statusText);
  }

  const json = (await res.json()) as {
    choices?: { message?: { content?: string | null } }[];
    error?: { code?: number; message?: string };
  };
  // OpenRouter can return 200 with an embedded upstream error.
  if (json.error) {
    throw classifyStatus(json.error.code ?? 502, json.error.message ?? "upstream error");
  }
  return parseJsonOutput(json.choices?.[0]?.message?.content ?? undefined, req.schema);
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

/**
 * Reject as soon as `signal` aborts, even if the underlying SDK ignores it
 * (e.g. while still reading a response body), so a stalled model can never
 * hold the request past its per-attempt budget.
 */
function raceAbort<T>(work: Promise<T>, signal: AbortSignal): Promise<T> {
  if (signal.aborted) return Promise.reject(signal.reason);
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => reject(signal.reason);
    signal.addEventListener("abort", onAbort, { once: true });
    work.then(
      (v) => {
        signal.removeEventListener("abort", onAbort);
        resolve(v);
      },
      (e) => {
        signal.removeEventListener("abort", onAbort);
        reject(e);
      },
    );
  });
}

function describeAttempt(a: AttemptLog): string {
  return `${a.model} (${a.provider}): ${a.reason ?? "failed"}`;
}

/** Message that names the real failure of EVERY attempted model. */
function summarizeFailure(attempts: AttemptLog[], rateLimited: boolean): string {
  const lead = rateLimited
    ? "The AI service is rate-limited right now. Please wait a minute and try again."
    : "AI evaluation failed on every configured model.";
  const details = attempts.map((a) => describeAttempt({ ...a, reason: a.reason?.slice(0, 160) })).join(" | ");
  return `${lead} Attempts: ${details}`;
}

/**
 * Run one structured-output request through the fallback chain.
 * Throws LlmConfigError (no keys) or LlmUnavailableError (all models failed).
 */
export async function generateStructured<T>(req: StructuredRequest<T>): Promise<StructuredResult<T>> {
  const chain = resolveModelChain();
  if (chain.length === 0) throw new LlmConfigError();

  const jsonSchema = req.jsonSchema ?? (z.toJSONSchema(req.schema) as Record<string, unknown>);
  const timeoutMs = req.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const attempts: AttemptLog[] = [];

  for (let i = 0; i < chain.length; i++) {
    const target = chain[i];
    const started = Date.now();
    // Fresh per-attempt deadline, combined with the caller's signal (if any).
    const timeoutSignal = AbortSignal.timeout(timeoutMs);
    const signal = req.signal ? AbortSignal.any([req.signal, timeoutSignal]) : timeoutSignal;
    try {
      const work =
        target.provider === "gemini"
          ? callGemini(target, req, jsonSchema, signal, timeoutMs)
          : callOpenRouter(target, req, jsonSchema, signal);
      const data = await raceAbort(work, signal);
      attempts.push({ provider: target.provider, model: target.model, outcome: "success", durationMs: Date.now() - started });
      return { data, provider: target.provider, model: target.model, attempts };
    } catch (err) {
      const e = classifyUnknown(err, req.signal, timeoutSignal, timeoutMs);
      const isLast = i === chain.length - 1;
      attempts.push({
        provider: target.provider,
        model: target.model,
        outcome: e.fallbackable && !isLast ? "fallback" : "fatal",
        status: e.status,
        reason: e.message.slice(0, 300),
        durationMs: Date.now() - started,
      });
      if (!e.fallbackable || isLast) {
        // Report 429 if any model was rate-limited, so a later hop's different
        // error (e.g. a timeout) does not hide that the quota was the cause.
        const rateLimited = attempts.some((a) => a.status === 429);
        const status = rateLimited ? 429 : e.status ?? attempts.findLast((a) => a.status)?.status;
        throw new LlmUnavailableError(summarizeFailure(attempts, rateLimited), attempts, status);
      }
      // Timeouts already consumed their budget: fail over immediately.
      if (!(e instanceof AttemptTimeoutError)) await sleep(FAILOVER_BACKOFF_MS);
    }
  }

  // Unreachable: the loop either returns or throws.
  throw new LlmUnavailableError("AI evaluation failed.", attempts);
}
