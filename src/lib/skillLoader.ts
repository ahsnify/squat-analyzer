/**
 * Skill YAML parser + validator (server-only: reads from disk).
 *
 * The YAML file is read fresh on every call — never cached — so editing
 * skills/squat-standards.yaml (or sending a live-edited override string)
 * immediately changes assessment behavior without touching app code.
 */
import { readFile } from "node:fs/promises";
import path from "node:path";
import { parseSkillYaml, type SkillParseResult } from "./skillParse";
import type { Skill } from "./schema";

export { parseSkillYaml, MAX_SKILL_YAML_BYTES, type SkillParseResult } from "./skillParse";

export const DEFAULT_SKILL_PATH = path.join(process.cwd(), "skills", "squat-standards.yaml");

export class SkillLoadError extends Error {
  constructor(
    message: string,
    readonly errors: string[],
  ) {
    super(message);
    this.name = "SkillLoadError";
  }
}

/** Read the default skill file from disk and validate it. */
export async function loadDefaultSkill(): Promise<SkillParseResult> {
  let yamlText: string;
  try {
    yamlText = await readFile(DEFAULT_SKILL_PATH, "utf8");
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return { ok: false, errors: [`Could not read skill file: ${message}`], yaml: "" };
  }
  return parseSkillYaml(yamlText);
}

/**
 * Resolve the skill to use for an assessment: a live-edited override string
 * from the UI Skill Editor if provided, otherwise the default file on disk.
 * Throws SkillLoadError with validation details if the chosen skill is invalid.
 */
export async function resolveSkill(
  overrideYaml?: string | null,
): Promise<{ skill: Skill; yaml: string; source: "override" | "default" }> {
  const useOverride = typeof overrideYaml === "string" && overrideYaml.trim().length > 0;
  const result = useOverride ? parseSkillYaml(overrideYaml) : await loadDefaultSkill();
  if (!result.ok) {
    throw new SkillLoadError(
      useOverride ? "The edited skill YAML is invalid." : "The default skill file is invalid.",
      result.errors,
    );
  }
  return { skill: result.skill, yaml: result.yaml, source: useOverride ? "override" : "default" };
}
