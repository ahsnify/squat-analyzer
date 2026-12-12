import { connection } from "next/server";
import { loadDefaultSkill } from "@/lib/skillLoader";

/**
 * GET /api/skill — returns the default skills/squat-standards.yaml (raw text for
 * the Skill Editor) plus the validated, parsed skill.
 *
 * `connection()` opts out of build-time prerendering (Cache Components), so the
 * file is re-read from disk on every request and edits show up immediately.
 */
export async function GET() {
  await connection();

  const result = await loadDefaultSkill();
  if (!result.ok) {
    return Response.json(
      { ok: false, error: "The default skill file is missing or invalid.", details: result.errors, yaml: result.yaml },
      { status: 500, headers: { "Cache-Control": "no-store" } },
    );
  }

  return Response.json(
    { ok: true, yaml: result.yaml, skill: result.skill },
    { headers: { "Cache-Control": "no-store" } },
  );
}
