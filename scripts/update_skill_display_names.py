#!/usr/bin/env python3
"""Rename Codex skill display names by verified open-source provenance.

This script only edits the YAML frontmatter ``name`` field in SKILL.md files.
It does not rename skill directories, ARIS symlinks, manifests, or resources.
Default mode is dry-run; pass --apply to write changes.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARIS_SKILLS_DIR = PROJECT_ROOT / ".agents" / "skills"
LOCAL_SKILLS_DIR = Path("/root/.codex/skills")
SYSTEM_SKILLS_DIR = LOCAL_SKILLS_DIR / ".system"
GITHUB_PLUGIN_CACHE = Path("/root/.codex/plugins/cache/openai-curated/github")
DOCS_DIR = PROJECT_ROOT / "docs"
MANIFEST = DOCS_DIR / "skill_display_name_manifest.md"
MANIFEST_BEFORE = DOCS_DIR / "skill_display_name_manifest_before.md"

VALID_NAME = re.compile(r"^[a-z0-9-]+$")
FRONTMATTER_RE = re.compile(r"\A---\r?\n(?P<body>.*?\r?\n)---\r?\n", re.DOTALL)
NAME_LINE_RE = re.compile(r"(?m)^(?P<indent>\s*)name:\s*(?P<value>.+?)\s*$")

BEST_SKILLS_REPO = "xstongxue/best-skills"
BEST_SKILLS_URL = "https://github.com/xstongxue/best-skills/tree/main/skills"
PATENT_DISCLOSURE_REPO = "handsomestWei/patent-disclosure-skill"
PATENT_DISCLOSURE_URL = "https://github.com/handsomestWei/patent-disclosure-skill"
ARIS_REPO = "wanshuiyin/Auto-claude-code-research-in-sleep"
ARIS_URL = "https://github.com/wanshuiyin/auto-claude-code-research-in-sleep"
GITHUB_PLUGIN_REPO = "openai-curated/github-plugin"
SYSTEM_REPO = "openai-codex-system-skills"

BEST_SKILLS_DIRS = {
    "codegen-diagram",
    "codegen-doc",
    "dev-workflow",
    "drawio-diagram",
    "excalidraw-diagram",
    "frontend-design",
    "md-report-summary",
    "paper-write",
    "patent-write",
    "pptgen-drawio",
    "skill-create",
    "skill-prompt-convert",
    "wechat-article-writer",
}

MANAGED_PREFIXES = ("local", "best-skills", "aris", "system", "github")


@dataclass(frozen=True)
class SkillEntry:
    source: str
    prefix: str
    physical_path: Path
    skill_md: Path
    source_repo: str = ""
    evidence_url: str = ""
    fixed_name: str | None = None
    symlink_path: Path | None = None


@dataclass(frozen=True)
class RenamePlan:
    entry: SkillEntry
    current_name: str
    base_name: str
    new_name: str
    status: str


def unquote_yaml_scalar(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def quote_yaml_scalar(value: str) -> str:
    return value


def strip_current_source_prefix(name: str, prefixes: tuple[str, ...]) -> str:
    """Remove prior display prefixes managed by this script."""
    result = name.strip()
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            marker = f"{prefix}-"
            if result.startswith(marker):
                result = result[len(marker) :]
                changed = True
    return result


def best_skills_base_name(skill_dir_name: str, current_name: str) -> str:
    """Recover the display base for skills from xstongxue/best-skills."""

    stripped = strip_current_source_prefix(current_name, MANAGED_PREFIXES)
    if stripped:
        return stripped
    return "create-skill" if skill_dir_name == "skill-create" else skill_dir_name


def read_frontmatter_name(skill_md: Path) -> str:
    text = skill_md.read_text(encoding="utf-8")
    match = FRONTMATTER_RE.match(text)
    if not match:
        raise ValueError(f"missing YAML frontmatter: {skill_md}")
    name_match = NAME_LINE_RE.search(match.group("body"))
    if not name_match:
        raise ValueError(f"missing frontmatter name: {skill_md}")
    return unquote_yaml_scalar(name_match.group("value"))


def replace_frontmatter_name(skill_md: Path, new_name: str) -> None:
    text = skill_md.read_text(encoding="utf-8")
    match = FRONTMATTER_RE.match(text)
    if not match:
        raise ValueError(f"missing YAML frontmatter: {skill_md}")
    body = match.group("body")

    def repl(name_match: re.Match[str]) -> str:
        return f"{name_match.group('indent')}name: {quote_yaml_scalar(new_name)}"

    new_body, count = NAME_LINE_RE.subn(repl, body, count=1)
    if count != 1:
        raise ValueError(f"could not replace frontmatter name: {skill_md}")
    updated = text[: match.start("body")] + new_body + text[match.end("body") :]
    skill_md.write_text(updated, encoding="utf-8")


def immediate_skill_dirs(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(
        [p for p in root.iterdir() if p.is_dir() and (p / "SKILL.md").exists()],
        key=lambda p: p.name,
    )


def discover_skills() -> list[SkillEntry]:
    entries: list[SkillEntry] = []

    if ARIS_SKILLS_DIR.exists():
        for link in sorted(ARIS_SKILLS_DIR.iterdir(), key=lambda p: p.name):
            if link.name == "shared-references":
                continue
            if not link.is_symlink():
                continue
            target = link.resolve()
            skill_md = target / "SKILL.md"
            if skill_md.exists():
                entries.append(
                    SkillEntry(
                        source="ARIS",
                        prefix="aris",
                        physical_path=target,
                        skill_md=skill_md,
                        source_repo=ARIS_REPO,
                        evidence_url=ARIS_URL,
                        symlink_path=link,
                    )
                )

    for skill_dir in immediate_skill_dirs(LOCAL_SKILLS_DIR):
        if skill_dir.name == ".system":
            continue
        if skill_dir.name == "patent-disclosure-skill":
            source = "PatentDisclosureSkill"
            prefix = ""
            source_repo = PATENT_DISCLOSURE_REPO
            evidence_url = PATENT_DISCLOSURE_URL
            fixed_name = "patent-disclosure-skill"
        elif skill_dir.name in BEST_SKILLS_DIRS:
            source = "BestSkills"
            prefix = "best-skills"
            source_repo = BEST_SKILLS_REPO
            evidence_url = BEST_SKILLS_URL
            fixed_name = None
        else:
            source = "Unverified"
            prefix = ""
            source_repo = "unverified"
            evidence_url = ""
            fixed_name = None
        entries.append(
            SkillEntry(
                source=source,
                prefix=prefix,
                physical_path=skill_dir,
                skill_md=skill_dir / "SKILL.md",
                source_repo=source_repo,
                evidence_url=evidence_url,
                fixed_name=fixed_name,
            )
        )

    for skill_dir in immediate_skill_dirs(SYSTEM_SKILLS_DIR):
        entries.append(
            SkillEntry(
                source="System",
                prefix="system",
                physical_path=skill_dir,
                skill_md=skill_dir / "SKILL.md",
                source_repo=SYSTEM_REPO,
            )
        )

    if GITHUB_PLUGIN_CACHE.exists():
        for skill_md in sorted(GITHUB_PLUGIN_CACHE.glob("*/skills/*/SKILL.md")):
            entries.append(
                SkillEntry(
                    source="GitHub",
                    prefix="github",
                    physical_path=skill_md.parent,
                    skill_md=skill_md,
                    source_repo=GITHUB_PLUGIN_REPO,
                )
            )

    dedup: dict[Path, SkillEntry] = {}
    for entry in entries:
        dedup[entry.skill_md.resolve()] = entry
    return sorted(dedup.values(), key=lambda e: (e.source, str(e.physical_path)))


def build_plan(entries: list[SkillEntry]) -> list[RenamePlan]:
    plans: list[RenamePlan] = []
    for entry in entries:
        current_name = read_frontmatter_name(entry.skill_md)
        if entry.source in {"System", "GitHub"}:
            base_name = current_name
        elif entry.source == "BestSkills":
            base_name = best_skills_base_name(entry.physical_path.name, current_name)
        elif entry.fixed_name:
            base_name = entry.fixed_name
        else:
            prefixes = (entry.prefix,) if entry.prefix else MANAGED_PREFIXES
            base_name = strip_current_source_prefix(current_name, prefixes)

        if entry.source in {"System", "GitHub"}:
            new_name = current_name
        elif entry.fixed_name:
            new_name = entry.fixed_name
        elif entry.prefix:
            new_name = f"{entry.prefix}-{base_name}"
        else:
            new_name = base_name
        status = "unchanged" if current_name == new_name else "rename"
        plans.append(
            RenamePlan(
                entry=entry,
                current_name=current_name,
                base_name=base_name,
                new_name=new_name,
                status=status,
            )
        )
    return plans


def validate_plan(plans: list[RenamePlan]) -> None:
    errors: list[str] = []
    seen: dict[str, RenamePlan] = {}
    for plan in plans:
        if not plan.base_name:
            errors.append(f"empty base name: {plan.entry.skill_md}")
        if not VALID_NAME.fullmatch(plan.new_name):
            errors.append(f"invalid new name {plan.new_name!r}: {plan.entry.skill_md}")
        if plan.new_name in seen:
            errors.append(
                "duplicate new name "
                f"{plan.new_name!r}: {seen[plan.new_name].entry.skill_md} and {plan.entry.skill_md}"
            )
        seen[plan.new_name] = plan
    if errors:
        raise SystemExit("Validation failed:\n" + "\n".join(f"- {e}" for e in errors))


def relative_or_absolute(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def manifest_rows(plans: list[RenamePlan], before_only: bool = False) -> str:
    header = "| Source | Source repo | Evidence | Physical path | Symlink path | Original name | New name | Status |\n"
    sep = "|---|---|---|---|---|---|---|---|\n"
    rows = []
    for plan in plans:
        symlink = relative_or_absolute(plan.entry.symlink_path) if plan.entry.symlink_path else ""
        new_name = "" if before_only else plan.new_name
        status = "backup" if before_only else plan.status
        rows.append(
            "| {source} | {repo} | {evidence} | `{path}` | {symlink} | `{old}` | {new} | {status} |".format(
                source=plan.entry.source,
                repo=plan.entry.source_repo,
                evidence=plan.entry.evidence_url,
                path=relative_or_absolute(plan.entry.physical_path),
                symlink=f"`{symlink}`" if symlink else "",
                old=plan.current_name,
                new=f"`{new_name}`" if new_name else "",
                status=status,
            )
        )
    return header + sep + "\n".join(rows) + "\n"


def write_manifests(plans: list[RenamePlan]) -> None:
    DOCS_DIR.mkdir(exist_ok=True)
    before = (
        "# Skill Display Name Manifest Before\n\n"
        "Backup of SKILL.md frontmatter names before open-source provenance renaming.\n\n"
        + manifest_rows(plans, before_only=True)
    )
    after = (
        "# Skill Display Name Manifest\n\n"
        "Slash-menu display names are grouped by verified open-source provenance using hyphen-safe names. "
        "Only SKILL.md frontmatter `name:` fields are changed; physical directories, "
        "ARIS symlinks, and ARIS manifests are not renamed.\n\n"
        + manifest_rows(plans)
    )
    MANIFEST_BEFORE.write_text(before, encoding="utf-8")
    MANIFEST.write_text(after, encoding="utf-8")


def print_plan(plans: list[RenamePlan]) -> None:
    for plan in plans:
        marker = "==" if plan.current_name == plan.new_name else "->"
        print(
            f"[{plan.entry.source}] {plan.current_name} {marker} {plan.new_name} "
            f"({relative_or_absolute(plan.entry.skill_md)})"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print the rename plan without writing")
    parser.add_argument("--apply", action="store_true", help="Apply frontmatter name changes")
    args = parser.parse_args()

    if args.dry_run and args.apply:
        parser.error("--dry-run and --apply are mutually exclusive")

    apply = args.apply
    entries = discover_skills()
    plans = build_plan(entries)
    validate_plan(plans)

    print_plan(plans)
    print(f"\nDiscovered: {len(plans)} skills")
    print(f"To rename: {sum(1 for p in plans if p.status == 'rename')}")

    if not apply:
        print("\nDry-run only. Use --apply to write SKILL.md names and manifests.")
        return 0

    for plan in plans:
        if plan.status == "rename":
            replace_frontmatter_name(plan.entry.skill_md, plan.new_name)
    write_manifests(plans)
    print(f"\nWrote {MANIFEST}")
    print(f"Wrote {MANIFEST_BEFORE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
