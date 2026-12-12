/**
 * Skill YAML parser + validator with no Node.js dependencies, so the same
 * validation runs in the browser (Skill Editor live syntax check) and on the
 * server (/api/assess, /api/skill via skillLoader.ts).
 */
import { load, YAMLException } from "js-yaml";
import { SkillSchema, type Skill } from "./schema";

/** Upper bound on a live-edited YAML override (the default file is ~25 KB). */
export const MAX_SKILL_YAML_BYTES = 256 * 1024;

export type SkillParseResult =
  | { ok: true; skill: Skill; yaml: string }
  | { ok: false; errors: string[]; yaml: string };

/** Parse and validate YAML text. Never throws for bad input; returns readable errors instead. */
export function parseSkillYaml(yamlText: string): SkillParseResult {
  if (new TextEncoder().encode(yamlText).byteLength > MAX_SKILL_YAML_BYTES) {
    return {
      ok: false,
      errors: [`Skill YAML exceeds ${MAX_SKILL_YAML_BYTES / 1024} KB limit`],
      yaml: yamlText,
    };
  }

  let raw: unknown;
  try {
    // js-yaml v5 defaults to CORE_SCHEMA: no custom tags, no implicit timestamps.
    raw = load(yamlText);
  } catch (err) {
    const message =
      err instanceof YAMLException ? err.message : err instanceof Error ? err.message : String(err);
    return { ok: false, errors: [`YAML syntax error: ${message}`], yaml: yamlText };
  }

  const result = SkillSchema.safeParse(raw);
  if (!result.success) {
    const errors = result.error.issues.map((issue) => {
      const where = issue.path.length ? issue.path.join(".") : "(root)";
      return `${where}: ${issue.message}`;
    });
    return { ok: false, errors, yaml: yamlText };
  }
  return { ok: true, skill: result.data, yaml: yamlText };
}
