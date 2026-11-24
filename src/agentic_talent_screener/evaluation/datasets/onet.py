"""O*NET occupation and skill index (loader only; the LLM versus LLM+O*NET comparison is E13).

Reads the text-format O*NET database zip fetched to ``data/eval/onet/`` (CC BY 4.0, attribution in the card).
O*NET 31.0 renamed some tables, so the loader accepts both generations:

* skills: ``Essential Skills.txt`` and ``Transferable Skills.txt`` (31.0), or ``Skills.txt`` (older)
* software/technology: ``Software Skills.txt`` (31.0), or ``Technology Skills.txt`` (older)
* titles: ``Sample of Reported Titles.txt`` (31.0), or ``Alternate Titles.txt`` (older)

Skill ratings keep the importance (IM) and level (LV) values; rows O*NET marks "Recommend Suppress" are dropped.
"""

from __future__ import annotations

import csv
import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from .fetch import dataset_dir

NAME = "onet"
MAX_MEMBER_BYTES = 80_000_000
SOC_RE = re.compile(r"^\d{2}-\d{4}\.\d{2}$")
_SKILL_FILES = (("Essential Skills.txt", "essential"), ("Transferable Skills.txt", "transferable"), ("Skills.txt", "skills"))
_SOFTWARE_FILES = ("Software Skills.txt", "Technology Skills.txt")
_TITLE_FILES = ("Sample of Reported Titles.txt", "Alternate Titles.txt")


@dataclass(frozen=True)
class Occupation:
    soc: str
    title: str
    description: str


@dataclass(frozen=True)
class SkillRating:
    element_id: str
    name: str
    group: str  # essential, transferable or skills
    importance: float | None  # O*NET IM scale, 1-5
    level: float | None  # O*NET LV scale, 0-7


@dataclass
class OnetIndex:
    version: str
    occupations: dict[str, Occupation] = field(default_factory=dict)
    skills: dict[str, dict[str, SkillRating]] = field(default_factory=dict)  # soc -> element name -> rating
    software: dict[str, list[str]] = field(default_factory=dict)  # soc -> workplace examples
    titles: dict[str, list[str]] = field(default_factory=dict)  # soc -> reported titles

    def occupation_skills(self, soc: str, top: int | None = None) -> list[SkillRating]:
        """Skills of one occupation, most important first (ties by name)."""
        ranked = sorted(self.skills.get(soc, {}).values(), key=lambda s: (-(s.importance or 0.0), s.name))
        return ranked[:top] if top is not None else ranked

    def occupations_for_skill(self, skill: str, min_importance: float = 0.0) -> list[str]:
        """SOC codes whose rating for ``skill`` (case-insensitive name) is at least ``min_importance``."""
        key = skill.casefold()
        out = [soc for soc, by_name in self.skills.items()
               for name, r in by_name.items() if name.casefold() == key and (r.importance or 0.0) >= min_importance]
        return sorted(out)

    def search_titles(self, query: str) -> list[Occupation]:
        """Occupations whose title or a reported title contains ``query`` (case-insensitive), sorted by SOC."""
        q = query.casefold().strip()
        if not q:
            return []
        hits = {soc for soc, occ in self.occupations.items() if q in occ.title.casefold()}
        hits |= {soc for soc, ts in self.titles.items() if any(q in t.casefold() for t in ts)}
        return [self.occupations[s] for s in sorted(hits) if s in self.occupations]

    def skill_names(self) -> list[str]:
        return sorted({n for by_name in self.skills.values() for n in by_name})

    def stats(self) -> dict[str, int]:
        return {"occupations": len(self.occupations), "occupations_with_skills": len(self.skills),
                "distinct_skills": len(self.skill_names()), "occupations_with_software": len(self.software),
                "reported_titles": sum(len(v) for v in self.titles.values())}


def _rows(zf: zipfile.ZipFile, prefix: str, filename: str) -> list[dict[str, str]] | None:
    member = f"{prefix}{filename}"
    try:
        info = zf.getinfo(member)
    except KeyError:
        return None
    if info.file_size > MAX_MEMBER_BYTES:
        raise ValueError(f"{member}: {info.file_size} bytes exceeds the {MAX_MEMBER_BYTES} byte cap")
    text = zf.read(info).decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(text), delimiter="\t"))


def _num(value: str) -> float | None:
    try:
        return float(value)
    except ValueError:
        return None


def load_zip(path: Path, version: str = "") -> OnetIndex:
    """Build the index from an O*NET text-format zip."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: run `data fetch {NAME}` first")
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        occ_member = next((n for n in names if n.endswith("Occupation Data.txt")), None)
        if occ_member is None:
            raise ValueError(f"{path.name}: no 'Occupation Data.txt'; not an O*NET text database")
        prefix = occ_member[: -len("Occupation Data.txt")]
        index = OnetIndex(version=version)
        for r in _rows(zf, prefix, "Occupation Data.txt") or []:
            soc = r["O*NET-SOC Code"]
            if SOC_RE.match(soc):
                index.occupations[soc] = Occupation(soc, r["Title"], r["Description"])
        for filename, group in _SKILL_FILES:
            for r in _rows(zf, prefix, filename) or []:
                soc = r["O*NET-SOC Code"]
                if soc not in index.occupations or r.get("Recommend Suppress") == "Y":
                    continue
                scale = r["Scale ID"]
                if scale not in ("IM", "LV"):
                    continue
                by_name = index.skills.setdefault(soc, {})
                cur = by_name.get(r["Element Name"])
                imp = cur.importance if cur else None
                lvl = cur.level if cur else None
                value = _num(r["Data Value"])
                by_name[r["Element Name"]] = SkillRating(
                    r["Element ID"], r["Element Name"], group,
                    value if scale == "IM" else imp, value if scale == "LV" else lvl)
        for filename in _SOFTWARE_FILES:
            for r in _rows(zf, prefix, filename) or []:
                soc = r["O*NET-SOC Code"]
                example = r.get("Workplace Example") or r.get("Example", "")
                if soc in index.occupations and example:
                    index.software.setdefault(soc, []).append(example)
        for filename in _TITLE_FILES:
            for r in _rows(zf, prefix, filename) or []:
                soc = r["O*NET-SOC Code"]
                title = r.get("Reported Job Title") or r.get("Alternate Title", "")
                if soc in index.occupations and title:
                    index.titles.setdefault(soc, []).append(title)
    return index


def load(root: Path) -> OnetIndex:
    """Load the fetched database from ``data/eval/onet`` (the version comes from its runtime card)."""
    import json

    base = dataset_dir(NAME, root)
    card = base / "card.json"
    version = json.loads(card.read_text("utf-8")).get("version", "") if card.is_file() else ""
    zips = sorted(base.glob("db_*_text.zip"))
    if not zips:
        raise FileNotFoundError(f"no O*NET zip in {base}: run `data fetch {NAME}` first")
    return load_zip(zips[-1], version)
