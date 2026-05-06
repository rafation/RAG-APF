import fs from "fs";
import matter from "gray-matter";
import path from "path";
import { SKILLS_PATH } from "../constants/skills-path.js";
import type { Skill } from "../models/skill.interface.js";

export function loadSkill(skillName: string): Skill | null {
  try {
    const filePath = path.join(SKILLS_PATH, skillName, "SKILL.md");
    const raw = fs.readFileSync(filePath, "utf-8");
    const parsed = matter(raw);

    return {
      name: parsed.data.name,
      description: parsed.data.description,
      args: parsed.data.args,
      content: parsed.content,
    };
  } catch {
    return null;
  }
}

export function getAvailableSkills(): string[] {
  try {
    return fs
      .readdirSync(SKILLS_PATH, { withFileTypes: true })
      .filter((entry) => entry.isDirectory())
      .map((entry) => entry.name);
  } catch {
    return [];
  }
}
