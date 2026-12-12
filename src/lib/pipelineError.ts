/**
 * Typed pipeline failure with a consumer-safe message. UI code switches on
 * `code`; `message` is plain English suitable to show to a non-technical user.
 */
export type PipelineErrorCode =
  | "unsupported_format"
  | "file_too_large"
  | "too_long"
  | "corrupt_video"
  | "model_load_failed"
  | "no_person_detected"
  | "no_reps_detected"
  | "aborted";

export class PipelineError extends Error {
  readonly code: PipelineErrorCode;
  /** Optional extra context (e.g. a likely cause) shown under the main message. */
  readonly hint?: string;

  constructor(code: PipelineErrorCode, message: string, hint?: string) {
    super(message);
    this.name = "PipelineError";
    this.code = code;
    this.hint = hint;
  }
}

export function isPipelineError(e: unknown): e is PipelineError {
  return e instanceof PipelineError;
}
