"use client";

/**
 * Client-side video decoding + MediaPipe PoseLandmarker extraction.
 *
 * The video never leaves the browser: it is decoded from an object URL by a
 * hidden <video>, seeked frame-by-frame at SAMPLE_FPS, drawn to an offscreen
 * canvas and fed to PoseLandmarker in VIDEO mode with strictly increasing
 * integer timestamps. During the same single pass we keep small grayscale
 * frames (for the Session 3 NCC bar tracker) so the video is decoded once.
 *
 * WASM is loaded from a pinned jsDelivr URL (never bundled); the model is
 * loaded from Google's official model storage.
 */
import type { NormalizedLandmark, PoseLandmarker } from "@mediapipe/tasks-vision";
import { PipelineError } from "./pipelineError";
import {
  LANDMARK_OCCLUDED_VISIBILITY,
  LANDMARK_VISIBILITY_THRESHOLD,
  type FrameTelemetry,
  type LandmarkName,
  type LandmarkPoint,
  type PoseFrame,
  type Provenance,
  type VideoMeta,
} from "./schema";

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/** Must match the installed @mediapipe/tasks-vision JS version exactly (JS and WASM ship as a pair). */
export const MEDIAPIPE_VERSION = "1.4.0";
export const MEDIAPIPE_WASM_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}/wasm`;
export const POSE_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task";

export const SAMPLE_FPS = 15;
export const MAX_DURATION_SEC = 60;
export const MAX_FILE_BYTES = 50 * 1024 * 1024;
export const ACCEPTED_EXTENSIONS = [".mp4", ".webm", ".mov"] as const;
export const ACCEPTED_MIME_TYPES = ["video/mp4", "video/webm", "video/quicktime"] as const;

/** Frames are downscaled to this width before pose detection (the model works at 256px internally). */
const DETECT_MAX_WIDTH = 960;
/** Grayscale frames retained for the bar tracker. */
export const GRAY_MAX_WIDTH = 320;
/** On-demand JPEG keyframes. */
export const KEYFRAME_MAX_WIDTH = 512;
export const KEYFRAME_QUALITY = 0.65;

const METADATA_TIMEOUT_MS = 15_000;
const SEEK_TIMEOUT_MS = 8_000;
/** Allow a little container-rounding slack over the 60 s limit. */
const DURATION_SLACK_SEC = 0.5;

/** BlazePose 33-point indices for the landmarks the analyzer uses. */
const LANDMARK_INDEX: Record<LandmarkName, number> = {
  nose: 0,
  left_ear: 7,
  right_ear: 8,
  left_shoulder: 11,
  right_shoulder: 12,
  left_elbow: 13,
  right_elbow: 14,
  left_wrist: 15,
  right_wrist: 16,
  left_hip: 23,
  right_hip: 24,
  left_knee: 25,
  right_knee: 26,
  left_ankle: 27,
  right_ankle: 28,
  left_heel: 29,
  right_heel: 30,
  left_foot_index: 31,
  right_foot_index: 32,
};
const LANDMARK_NAMES = Object.keys(LANDMARK_INDEX) as LandmarkName[];

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface ExtractionProgress {
  /** 0..1 over frame extraction. */
  fraction: number;
  frameIndex: number;
  totalFrames: number;
  posesDetected: number;
}

export interface GrayFrames {
  width: number;
  height: number;
  /** One luminance buffer (width*height bytes) per sampled frame, indexed by frame_index. */
  frames: Uint8Array[];
}

export interface JpegKeyframe {
  frame_index: number;
  timestamp_sec: number;
  width_px: number;
  height_px: number;
  /** Bare base64 (no data: prefix). */
  jpeg_base64: string;
  /** Decoded JPEG size in bytes. */
  bytes: number;
}

export interface PoseExtraction {
  meta: VideoMeta;
  frames: FrameTelemetry[];
  gray: GrayFrames;
  posesDetected: number;
  delegate: "GPU" | "CPU";
  /** Grab a compressed JPEG of a sampled frame, reusing the already-loaded video. */
  grabKeyframe(
    frameIndex: number,
    opts?: { maxWidth?: number; quality?: number },
  ): Promise<JpegKeyframe>;
  /** Release the hidden video element. Does not revoke the caller's object URL. */
  dispose(): void;
}

// ---------------------------------------------------------------------------
// Provenance
// ---------------------------------------------------------------------------

/**
 * observed  = visibility >= 0.60 and inside the frame
 * occluded  = outside the frame, or visibility < LANDMARK_OCCLUDED_VISIBILITY
 * estimated = everything in between (model guess with partial support)
 */
export function classifyProvenance(visibility: number, x: number, y: number): Provenance {
  const inFrame = x >= 0 && x <= 1 && y >= 0 && y <= 1;
  if (inFrame && visibility >= LANDMARK_VISIBILITY_THRESHOLD) return "observed";
  if (!inFrame || visibility < LANDMARK_OCCLUDED_VISIBILITY) return "occluded";
  return "estimated";
}

const clamp01 = (v: number) => (Number.isFinite(v) ? Math.min(1, Math.max(0, v)) : 0);

function toPoseFrame(landmarks: NormalizedLandmark[] | undefined): PoseFrame | null {
  if (!landmarks || landmarks.length < 33) return null;
  const out = {} as Record<LandmarkName, LandmarkPoint>;
  for (const name of LANDMARK_NAMES) {
    const lm = landmarks[LANDMARK_INDEX[name]];
    const visibility = clamp01(lm.visibility ?? 0);
    const presence = lm.presence === undefined ? 1 : clamp01(lm.presence);
    out[name] = {
      x: lm.x,
      y: lm.y,
      z: lm.z,
      visibility,
      confidence: Math.min(visibility, presence),
      provenance: classifyProvenance(visibility, lm.x, lm.y),
    };
  }
  return { landmarks: out };
}

// ---------------------------------------------------------------------------
// Video helpers
// ---------------------------------------------------------------------------

function hasAcceptedExtension(name: string): boolean {
  const lower = name.toLowerCase();
  return ACCEPTED_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

/** Cheap synchronous checks before touching the decoder. Throws PipelineError. */
export function checkFileBasics(file: File): void {
  const mimeOk = !file.type || (ACCEPTED_MIME_TYPES as readonly string[]).includes(file.type);
  if (!hasAcceptedExtension(file.name) || !mimeOk) {
    throw new PipelineError(
      "unsupported_format",
      "That file type isn't supported. Please upload an .mp4, .webm or .mov video.",
    );
  }
  if (file.size > MAX_FILE_BYTES) {
    const mb = (file.size / (1024 * 1024)).toFixed(1);
    throw new PipelineError(
      "file_too_large",
      `This video is ${mb} MB — the limit is 50 MB.`,
      "Trim the clip to just your working set, or export at 1080p or lower.",
    );
  }
  if (file.size === 0) {
    throw new PipelineError("corrupt_video", "This file is empty. Please choose another video.");
  }
}

function once<K extends keyof HTMLVideoElementEventMap>(
  video: HTMLVideoElement,
  event: K,
  timeoutMs: number,
): Promise<void> {
  return new Promise((resolve, reject) => {
    const cleanup = () => {
      clearTimeout(timer);
      video.removeEventListener(event, onEvent);
      video.removeEventListener("error", onError);
    };
    const onEvent = () => {
      cleanup();
      resolve();
    };
    const onError = () => {
      cleanup();
      reject(new Error(`video error ${video.error?.code ?? "?"}`));
    };
    const timer = setTimeout(() => {
      cleanup();
      reject(new Error(`timed out waiting for ${event}`));
    }, timeoutMs);
    video.addEventListener(event, onEvent);
    video.addEventListener("error", onError);
  });
}

const CORRUPT_MESSAGE =
  "We couldn't decode this video in your browser. The file may be damaged or use a codec your browser can't play.";
const CORRUPT_HINT =
  "iPhone .mov files recorded in HEVC often fail outside Safari — export or convert the clip to H.264 .mp4 and try again.";

/** Load a video element from an object URL and resolve once its first frame is decodable. */
async function loadVideoElement(url: string): Promise<HTMLVideoElement> {
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  const ready = once(video, "loadeddata", METADATA_TIMEOUT_MS);
  video.src = url;
  try {
    await ready;
  } catch {
    video.removeAttribute("src");
    video.load();
    throw new PipelineError("corrupt_video", CORRUPT_MESSAGE, CORRUPT_HINT);
  }

  // MediaRecorder WebM files often report Infinity until forced to the end.
  if (!Number.isFinite(video.duration)) {
    try {
      const settled = once(video, "durationchange", METADATA_TIMEOUT_MS);
      video.currentTime = 1e101;
      await settled;
      video.currentTime = 0;
      await once(video, "seeked", SEEK_TIMEOUT_MS);
    } catch {
      /* fall through to validation below */
    }
  }

  if (!video.videoWidth || !video.videoHeight || !Number.isFinite(video.duration) || video.duration <= 0) {
    throw new PipelineError("corrupt_video", CORRUPT_MESSAGE, CORRUPT_HINT);
  }
  return video;
}

async function seekTo(video: HTMLVideoElement, t: number): Promise<void> {
  if (Math.abs(video.currentTime - t) < 1e-4 && video.readyState >= 2) return;
  const done = once(video, "seeked", SEEK_TIMEOUT_MS);
  video.currentTime = t;
  try {
    await done;
  } catch {
    throw new PipelineError(
      "corrupt_video",
      "The video stopped decoding partway through. It may be damaged.",
      CORRUPT_HINT,
    );
  }
}

function fitWidth(w: number, h: number, maxW: number): { w: number; h: number } {
  if (w <= maxW) return { w, h };
  const s = maxW / w;
  return { w: maxW, h: Math.max(1, Math.round(h * s)) };
}

function make2d(canvas: HTMLCanvasElement, willReadFrequently = false): CanvasRenderingContext2D {
  const ctx = canvas.getContext("2d", { willReadFrequently, alpha: false });
  if (!ctx) throw new PipelineError("model_load_failed", "Your browser blocked canvas access needed for analysis.");
  return ctx;
}

/**
 * Validate a user-selected file: format, size, decodability, duration.
 * Returns the loaded metadata; throws PipelineError with a consumer message.
 */
export async function validateVideoFile(
  file: File,
  url: string,
): Promise<{ width_px: number; height_px: number; duration_sec: number }> {
  checkFileBasics(file);
  const video = await loadVideoElement(url);
  try {
    const meta = {
      width_px: video.videoWidth,
      height_px: video.videoHeight,
      duration_sec: video.duration,
    };
    if (meta.duration_sec > MAX_DURATION_SEC + DURATION_SLACK_SEC) {
      throw new PipelineError(
        "too_long",
        `This video is ${Math.round(meta.duration_sec)} s long — the limit is 60 s.`,
        "Trim it to just the set you want analyzed.",
      );
    }
    return meta;
  } finally {
    video.removeAttribute("src");
    video.load();
  }
}

// ---------------------------------------------------------------------------
// MediaPipe loading (fileset + model bytes cached; landmarker created per run)
// ---------------------------------------------------------------------------

type VisionModule = typeof import("@mediapipe/tasks-vision");
type WasmFileset = Awaited<ReturnType<VisionModule["FilesetResolver"]["forVisionTasks"]>>;

let visionPromise: Promise<{ vision: VisionModule; fileset: WasmFileset }> | null = null;
let modelPromise: Promise<Uint8Array> | null = null;

function loadVision() {
  visionPromise ??= (async () => {
    const vision = await import("@mediapipe/tasks-vision");
    const fileset = await vision.FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_URL);
    return { vision, fileset };
  })().catch((e) => {
    visionPromise = null;
    throw e;
  });
  return visionPromise;
}

function loadModelBytes() {
  modelPromise ??= fetch(POSE_MODEL_URL)
    .then(async (res) => {
      if (!res.ok) throw new Error(`model HTTP ${res.status}`);
      return new Uint8Array(await res.arrayBuffer());
    })
    .catch((e) => {
      modelPromise = null;
      throw e;
    });
  return modelPromise;
}

/**
 * VIDEO mode keeps timestamp + tracking state, so each video gets a fresh
 * landmarker. GPU is tried first, CPU is the fallback.
 */
async function createLandmarker(): Promise<{ landmarker: PoseLandmarker; delegate: "GPU" | "CPU" }> {
  let vision: VisionModule, fileset: WasmFileset, model: Uint8Array;
  try {
    [{ vision, fileset }, model] = await Promise.all([loadVision(), loadModelBytes()]);
  } catch {
    throw new PipelineError(
      "model_load_failed",
      "We couldn't download the pose-tracking model.",
      "Check your internet connection (the model is fetched once, then cached) and try again.",
    );
  }
  for (const delegate of ["GPU", "CPU"] as const) {
    try {
      const landmarker = await vision.PoseLandmarker.createFromOptions(fileset, {
        // A copy per attempt: some runtimes transfer/detach the buffer.
        baseOptions: { modelAssetBuffer: model.slice(), delegate },
        runningMode: "VIDEO",
        numPoses: 1,
        minPoseDetectionConfidence: 0.5,
        minPosePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
        outputSegmentationMasks: false,
      });
      return { landmarker, delegate };
    } catch {
      /* try next delegate */
    }
  }
  throw new PipelineError(
    "model_load_failed",
    "Your browser couldn't start the pose-tracking engine.",
    "Try an up-to-date Chrome, Edge, Firefox or Safari with hardware acceleration enabled.",
  );
}

/** Start fetching WASM + model early (e.g. when the upload screen mounts). Errors are swallowed here. */
export function preloadPoseModel(): void {
  loadVision().catch(() => {});
  loadModelBytes().catch(() => {});
}

// ---------------------------------------------------------------------------
// Keyframe JPEG helper
// ---------------------------------------------------------------------------

function base64ByteLength(b64: string): number {
  const pad = b64.endsWith("==") ? 2 : b64.endsWith("=") ? 1 : 0;
  return Math.floor((b64.length * 3) / 4) - pad;
}

function makeKeyframeGrabber(video: HTMLVideoElement, meta: VideoMeta, frameCount: number) {
  let queue: Promise<unknown> = Promise.resolve();
  const canvas = document.createElement("canvas");

  return (frameIndex: number, opts?: { maxWidth?: number; quality?: number }): Promise<JpegKeyframe> => {
    const job = queue.then(async () => {
      if (!Number.isInteger(frameIndex) || frameIndex < 0 || frameIndex >= frameCount) {
        throw new RangeError(`frameIndex ${frameIndex} out of range`);
      }
      const t = Math.min(frameIndex / meta.sample_fps, Math.max(0, meta.duration_sec - 0.001));
      await seekTo(video, t);
      const { w, h } = fitWidth(meta.width_px, meta.height_px, opts?.maxWidth ?? KEYFRAME_MAX_WIDTH);
      canvas.width = w;
      canvas.height = h;
      make2d(canvas).drawImage(video, 0, 0, w, h);
      const dataUrl = canvas.toDataURL("image/jpeg", opts?.quality ?? KEYFRAME_QUALITY);
      const jpeg_base64 = dataUrl.slice(dataUrl.indexOf(",") + 1);
      return {
        frame_index: frameIndex,
        timestamp_sec: t,
        width_px: w,
        height_px: h,
        jpeg_base64,
        bytes: base64ByteLength(jpeg_base64),
      } satisfies JpegKeyframe;
    });
    queue = job.catch(() => {});
    return job;
  };
}

// ---------------------------------------------------------------------------
// Main extraction pass
// ---------------------------------------------------------------------------

export interface ExtractOptions {
  onProgress?: (p: ExtractionProgress) => void;
  signal?: AbortSignal;
}

export async function extractPose(url: string, opts: ExtractOptions = {}): Promise<PoseExtraction> {
  const { onProgress, signal } = opts;
  const throwIfAborted = () => {
    if (signal?.aborted) throw new PipelineError("aborted", "Analysis was cancelled.");
  };

  const [video, { landmarker, delegate }] = await Promise.all([loadVideoElement(url), createLandmarker()]);
  let disposed = false;
  const dispose = () => {
    if (disposed) return;
    disposed = true;
    video.removeAttribute("src");
    video.load();
  };

  try {
    const duration = Math.min(video.duration, MAX_DURATION_SEC);
    const meta: VideoMeta = {
      width_px: video.videoWidth,
      height_px: video.videoHeight,
      duration_sec: duration,
      sample_fps: SAMPLE_FPS,
    };

    const total = Math.max(1, Math.floor(duration * SAMPLE_FPS) + 1);
    const lastSeekable = Math.max(0, video.duration - 0.001);

    const detectSize = fitWidth(meta.width_px, meta.height_px, DETECT_MAX_WIDTH);
    const detectCanvas = document.createElement("canvas");
    detectCanvas.width = detectSize.w;
    detectCanvas.height = detectSize.h;
    const detectCtx = make2d(detectCanvas);

    const graySize = fitWidth(meta.width_px, meta.height_px, GRAY_MAX_WIDTH);
    const grayCanvas = document.createElement("canvas");
    grayCanvas.width = graySize.w;
    grayCanvas.height = graySize.h;
    const grayCtx = make2d(grayCanvas, true);

    const frames: FrameTelemetry[] = [];
    const grayFrames: Uint8Array[] = [];
    let posesDetected = 0;
    let lastTs = -1;

    for (let i = 0; i < total; i++) {
      throwIfAborted();
      const t = Math.min(i / SAMPLE_FPS, lastSeekable);
      await seekTo(video, t);

      detectCtx.drawImage(video, 0, 0, detectSize.w, detectSize.h);

      // Strictly increasing integer timestamps (required by VIDEO mode).
      const ts = Math.max(lastTs + 1, Math.round(t * 1000));
      lastTs = ts;
      const result = landmarker.detectForVideo(detectCanvas, ts);
      const pose = toPoseFrame(result.landmarks[0]);
      if (pose) posesDetected++;

      grayCtx.drawImage(detectCanvas, 0, 0, graySize.w, graySize.h);
      const rgba = grayCtx.getImageData(0, 0, graySize.w, graySize.h).data;
      const gray = new Uint8Array(graySize.w * graySize.h);
      for (let p = 0, q = 0; q < gray.length; p += 4, q++) {
        gray[q] = (rgba[p] * 77 + rgba[p + 1] * 150 + rgba[p + 2] * 29) >> 8;
      }
      grayFrames.push(gray);

      frames.push({ frame_index: i, timestamp_sec: Number(t.toFixed(4)), pose, bar: null });
      onProgress?.({ fraction: (i + 1) / total, frameIndex: i, totalFrames: total, posesDetected });
    }

    return {
      meta,
      frames,
      gray: { width: graySize.w, height: graySize.h, frames: grayFrames },
      posesDetected,
      delegate,
      grabKeyframe: makeKeyframeGrabber(video, meta, total),
      dispose,
    };
  } catch (e) {
    dispose();
    throw e;
  } finally {
    landmarker.close();
  }
}
