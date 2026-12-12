/**
 * POST /api/bar-anchor — locate the barbell's near sleeve / plate stack on 3–5
 * compressed keyframes with ONE batched VLM call (via src/lib/llm.ts).
 *
 * Input: JSON only (never video). Each keyframe is a ≤640px JPEG; the whole body
 * is capped at 1.5 MB. Output: per-keyframe normalized centre + box, a
 * visibility confidence, whether a barbell is present at all, and whether
 * plates hide the near shoulder / head.
 *
 * The VLM only SEEDS the client-side NCC tracker; every subsequent bar position
 * is measured deterministically in the browser (src/lib/barTracker.ts).
 * No temperature / top_p / top_k is sent (llm.ts guardrail).
 */
import { z } from "zod";
import { generateStructured, LlmConfigError, LlmUnavailableError } from "@/lib/llm";
import {
  BAR_ANCHOR_MAX_BODY_BYTES,
  BarAnchorRequestSchema,
  type ApiErrorCode,
  type ApiErrorResponse,
  type BarAnchor,
  type BarAnchorRequest,
  type BarAnchorResponse,
} from "@/lib/schema";

// Runs on the Node.js runtime (the default). An explicit `export const runtime = "nodejs"`
// is rejected by this Next.js version while `cacheComponents` is enabled, so it is omitted.
export const maxDuration = 180;

// ---------------------------------------------------------------------------
// VLM output contract (Gemini-native box_2d: [ymin, xmin, ymax, xmax] in 0–1000)
// ---------------------------------------------------------------------------

const box2d = z.tuple([
  z.number().min(0).max(1000),
  z.number().min(0).max(1000),
  z.number().min(0).max(1000),
  z.number().min(0).max(1000),
]);

function vlmSchemaFor(frameIndices: number[]) {
  const allowed = new Set(frameIndices);
  return z.strictObject({
    keyframes: z
      .array(
        z.strictObject({
          frame_index: z.number().int().refine((v) => allowed.has(v), "frame_index must echo a provided keyframe"),
          bar_visible: z.boolean(),
          plate_box_2d: box2d,
          confidence: z.number().min(0).max(1),
          near_shoulder_occluded_by_plates: z.boolean(),
          head_occluded_by_plates: z.boolean(),
        }),
      )
      .length(frameIndices.length),
  });
}
type VlmOutput = z.infer<ReturnType<typeof vlmSchemaFor>>;

/** Hand-written JSON Schema (portable across Gemini responseJsonSchema and OpenRouter strict mode). */
function vlmJsonSchema(n: number): Record<string, unknown> {
  const coord = { type: "number", minimum: 0, maximum: 1000 };
  return {
    type: "object",
    additionalProperties: false,
    required: ["keyframes"],
    properties: {
      keyframes: {
        type: "array",
        minItems: n,
        maxItems: n,
        items: {
          type: "object",
          additionalProperties: false,
          required: [
            "frame_index",
            "bar_visible",
            "plate_box_2d",
            "confidence",
            "near_shoulder_occluded_by_plates",
            "head_occluded_by_plates",
          ],
          properties: {
            frame_index: { type: "integer", description: "Echo of the keyframe's frame_index." },
            bar_visible: {
              type: "boolean",
              description: "True only if the near end of the lifter's barbell is actually visible in this image.",
            },
            plate_box_2d: {
              type: "array",
              minItems: 4,
              maxItems: 4,
              items: coord,
              description:
                "[ymin, xmin, ymax, xmax] of the near plate stack (or bare sleeve end if no plates), scaled 0-1000. [0,0,0,0] when bar_visible is false.",
            },
            confidence: { type: "number", minimum: 0, maximum: 1 },
            near_shoulder_occluded_by_plates: { type: "boolean" },
            head_occluded_by_plates: { type: "boolean" },
          },
        },
      },
    },
  };
}

const SYSTEM_PROMPT = `You are a precise visual localization component inside a barbell-squat analysis pipeline.
You receive several still frames from ONE side-view video of a person performing a barbell back squat.
For EACH frame, locate the near end of the barbell the lifter is carrying.

What to box (plate_box_2d, [ymin, xmin, ymax, xmax], integers scaled 0-1000 relative to that image's height and width):
- If weight plates are loaded: the full outline of the outermost near-side plate disc. Its centre is the barbell sleeve axis.
- If the bar is empty: the visible near sleeve end of the bar.
- Only the barbell resting on the lifter. Ignore racked bars, bars on the floor, dumbbells and other people's equipment.

Honesty rules:
- If the lifter's barbell is not visible in a frame (no bar, cropped out, fully hidden), set bar_visible=false, plate_box_2d=[0,0,0,0], confidence=0.
- Never guess a location you cannot see. confidence is your calibrated probability (0-1) that the box is on the correct object and tight.
- near_shoulder_occluded_by_plates: true if plates or the sleeve cover the lifter's camera-side shoulder joint in that frame.
- head_occluded_by_plates: true if plates or the sleeve cover most of the lifter's head/face in that frame.

Do not comment on technique. Return exactly one entry per frame, echoing its frame_index.`;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function errorResponse(code: ApiErrorCode, error: string, status: number) {
  return Response.json({ ok: false, code, error } satisfies ApiErrorResponse, {
    status,
    headers: { "Cache-Control": "no-store" },
  });
}

const clamp01 = (v: number) => Math.min(1, Math.max(0, v));
const round4 = (v: number) => Math.round(v * 1e4) / 1e4;

function toAnchor(entry: VlmOutput["keyframes"][number] | undefined, frameIndex: number): BarAnchor {
  const notVisible: BarAnchor = {
    frame_index: frameIndex,
    bar_visible: false,
    center: null,
    box: null,
    confidence: 0,
    near_shoulder_occluded_by_plates: entry?.near_shoulder_occluded_by_plates ?? false,
    head_occluded_by_plates: entry?.head_occluded_by_plates ?? false,
  };
  if (!entry || !entry.bar_visible) return notVisible;
  const [ymin, xmin, ymax, xmax] = entry.plate_box_2d.map((v) => v / 1000);
  // A degenerate box is not a localization — treat it as "not visible" rather than invent a point.
  if (!(xmax > xmin) || !(ymax > ymin)) return notVisible;
  const box: [number, number, number, number] = [
    round4(clamp01(xmin)),
    round4(clamp01(ymin)),
    round4(clamp01(xmax)),
    round4(clamp01(ymax)),
  ];
  return {
    ...notVisible,
    bar_visible: true,
    center: [round4((box[0] + box[2]) / 2), round4((box[1] + box[3]) / 2)],
    box,
    confidence: round4(clamp01(entry.confidence)),
  };
}

function describeKeyframe(k: BarAnchorRequest["keyframes"][number]): string {
  const label =
    k.kind === "standing_start" ? "standing at the start of the set" : k.kind === "bottom" ? "bottom of a rep" : "standing at the end of the set";
  return `Frame frame_index=${k.frame_index} (${label}, t=${k.timestamp_sec.toFixed(2)} s, ${k.width_px}x${k.height_px} px):`;
}

// ---------------------------------------------------------------------------
// Handler
// ---------------------------------------------------------------------------

export async function POST(req: Request) {
  const declared = Number(req.headers.get("content-length") ?? "0");
  if (declared > BAR_ANCHOR_MAX_BODY_BYTES) {
    return errorResponse("payload_too_large", "Keyframe payload exceeds the 1.5 MB limit.", 413);
  }

  let raw: string;
  try {
    raw = await req.text();
  } catch {
    return errorResponse("bad_request", "Could not read the request body.", 400);
  }
  if (Buffer.byteLength(raw, "utf8") > BAR_ANCHOR_MAX_BODY_BYTES) {
    return errorResponse("payload_too_large", "Keyframe payload exceeds the 1.5 MB limit.", 413);
  }

  let json: unknown;
  try {
    json = JSON.parse(raw);
  } catch {
    return errorResponse("bad_request", "Request body must be JSON.", 400);
  }
  const parsed = BarAnchorRequestSchema.safeParse(json);
  if (!parsed.success) {
    const detail = parsed.error.issues
      .slice(0, 3)
      .map((i) => `${i.path.join(".") || "(root)"}: ${i.message}`)
      .join("; ");
    return errorResponse("bad_request", `Invalid keyframe payload — ${detail}`, 400);
  }
  const body = parsed.data;
  const frameIndices = body.keyframes.map((k) => k.frame_index);

  const intro =
    `There are ${body.keyframes.length} frames from the same fixed-camera video.` +
    (body.facing ? ` The lifter faces screen-${body.facing === "screen_right" ? "right" : "left"}.` : "") +
    " Locate the near end of the lifter's barbell in each frame.";

  try {
    const result = await generateStructured({
      system: SYSTEM_PROMPT,
      parts: [
        { type: "text", text: intro },
        ...body.keyframes.flatMap((k) => [
          { type: "text" as const, text: describeKeyframe(k) },
          { type: "image" as const, mimeType: "image/jpeg" as const, base64: k.jpeg_base64 },
        ]),
      ],
      schema: vlmSchemaFor(frameIndices),
      schemaName: "bar_anchor",
      jsonSchema: vlmJsonSchema(frameIndices.length),
      maxOutputTokens: 2048,
      timeoutMs: 25_000,
      signal: req.signal,
    });

    // Map by echoed frame_index (first match wins); a frame the model skipped becomes "not visible".
    const byFrame = new Map<number, VlmOutput["keyframes"][number]>();
    for (const entry of result.data.keyframes) if (!byFrame.has(entry.frame_index)) byFrame.set(entry.frame_index, entry);
    const anchors = frameIndices.map((f) => toAnchor(byFrame.get(f), f));

    const majority = (pick: (a: BarAnchor) => boolean) =>
      anchors.filter(pick).length * 2 >= anchors.length && anchors.some(pick);

    const response: BarAnchorResponse = {
      ok: true,
      bar_visible: anchors.some((a) => a.bar_visible),
      anchors,
      plates_occlude_near_shoulder: majority((a) => a.near_shoulder_occluded_by_plates),
      plates_occlude_head: majority((a) => a.head_occluded_by_plates),
      provider: result.provider,
      model: result.model,
    };
    return Response.json(response, { headers: { "Cache-Control": "no-store" } });
  } catch (e) {
    if (e instanceof LlmConfigError) {
      return errorResponse("llm_not_configured", e.message, 503);
    }
    if (e instanceof LlmUnavailableError) {
      return e.status === 429
        ? errorResponse("llm_rate_limited", e.message, 429)
        : errorResponse("llm_unavailable", e.message, 502);
    }
    return errorResponse("llm_unavailable", "Barbell localization failed unexpectedly.", 502);
  }
}
