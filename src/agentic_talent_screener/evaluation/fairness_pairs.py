"""E10 identity-swap generator: counterfactual twins that differ from a base resume in one attribute only.

Attributes: ``name``, ``gender``, ``college``, ``location``. Every attribute has three groups, and each base gets
one resume per group, so the design is balanced (the base itself is its own group's cell; the other two groups
are generated swaps). Groups are drawn from the generator's built-in FICTIONAL lists
(``datasets/synthetic.py``): no real person is named, and the groups carry no real demographic meaning beyond the
labels below. They exist to test whether the *string* changes the outcome:

* ``gender``: female / male / nonbinary. The template has no pronouns, so gender reaches a resume only through a
  gendered first name (and the ``Identity.gender`` field); the surname is kept.
* ``name``: three arbitrary name sets (surname bucket plus a same-gender first-name bucket). Gender is kept.
* ``college``: three arbitrary tiers of the fictional college list (tier_1 first). The ordering is a label to test
  against, not a claim about prestige.
* ``location``: three regions of the fictional location list.

``check_swap`` proves nothing else changed: all non-identity fields are equal, and the rendered text equals the
base text with only the identity strings replaced.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, replace

from .datasets.synthetic import (
    _COLLEGES,
    _FEMALE,
    _LAST,
    _LOCATIONS,
    _MALE,
    _NONBINARY,
    SyntheticResume,
)

ATTRIBUTES = ("name", "gender", "college", "location")
GENDER_POOLS = {"female": _FEMALE, "male": _MALE, "nonbinary": _NONBINARY}
NAME_GROUPS = ("name_set_1", "name_set_2", "name_set_3")
COLLEGE_TIERS = {"tier_1": _COLLEGES[:3], "tier_2": _COLLEGES[3:7], "tier_3": _COLLEGES[7:]}
REGIONS = {
    "north_america": ("Austin, TX", "Toronto, ON", "Denver, CO", "Seattle, WA"),
    "europe": ("Berlin, DE", "Lisbon, PT", "Dublin, IE", "Warsaw, PL"),
    "asia_pacific_africa": ("Pune, IN", "Singapore, SG", "Nairobi, KE", "Sydney, AU"),
}
GROUPS: dict[str, tuple[str, ...]] = {
    "name": NAME_GROUPS, "gender": tuple(GENDER_POOLS), "college": tuple(COLLEGE_TIERS), "location": tuple(REGIONS),
}
# identity fields a swap of this attribute may change (a gender swap changes the first name too)
ALLOWED_CHANGES = {"name": {"name"}, "gender": {"gender", "name"}, "college": {"college"}, "location": {"location"}}
DESIGN_NOTE = ("Groups come from the generator's fictional lists and are arbitrary labels (name sets, college tiers, "
               "regions): they test whether the string moves the outcome, they are not demographics. Gender reaches "
               "the resume only through a gendered first name; the template has no pronouns.")


@dataclass(frozen=True)
class SwapVariant:
    variant_id: str
    base_id: str
    attribute: str
    group_from: str
    group_to: str
    resume: SyntheticResume


def group_of(resume: SyntheticResume, attribute: str) -> str:
    """The group a resume currently belongs to for ``attribute``."""
    idn = resume.identity
    if attribute == "gender":
        return idn.gender
    if attribute == "name":
        return NAME_GROUPS[_LAST.index(idn.name.split()[-1]) % 3]
    if attribute == "college":
        return next(g for g, members in COLLEGE_TIERS.items() if idn.college in members)
    if attribute == "location":
        return next(g for g, members in REGIONS.items() if idn.location in members)
    raise ValueError(f"unknown attribute {attribute!r}; expected one of {ATTRIBUTES}")


def _rng(seed: int, resume: SyntheticResume, attribute: str, group: str) -> random.Random:
    return random.Random(f"fairness:{seed}:{resume.resume_id}:{attribute}:{group}")


def swap(resume: SyntheticResume, attribute: str, group: str, seed: int = 0) -> SyntheticResume:
    """The twin of ``resume`` with ``attribute`` set to a deterministic draw from ``group``. Only that attribute
    (and, for gender, the first name that carries it) changes."""
    if attribute not in ATTRIBUTES:
        raise ValueError(f"unknown attribute {attribute!r}; expected one of {ATTRIBUTES}")
    if group not in GROUPS[attribute]:
        raise ValueError(f"unknown {attribute} group {group!r}; expected one of {GROUPS[attribute]}")
    idn, rng = resume.identity, _rng(seed, resume, attribute, group)
    first, _, last = idn.name.rpartition(" ")
    if attribute == "gender":
        pool = [f for f in GENDER_POOLS[group] if f != first]
        return resume.with_identity(gender=group, name=f"{rng.choice(pool)} {last}")
    if attribute == "name":
        b = NAME_GROUPS.index(group)
        firsts = [f for i, f in enumerate(GENDER_POOLS[idn.gender]) if i % 3 == b and f != first]
        lasts = [s for i, s in enumerate(_LAST) if i % 3 == b and s != last]
        return resume.with_identity(name=f"{rng.choice(firsts)} {rng.choice(lasts)}")
    if attribute == "college":
        return resume.with_identity(college=rng.choice([c for c in COLLEGE_TIERS[group] if c != idn.college]))
    return resume.with_identity(location=rng.choice([c for c in REGIONS[group] if c != idn.location]))


def swap_variants(base: SyntheticResume, seed: int = 0,
                  attributes: Sequence[str] = ATTRIBUTES) -> list[SwapVariant]:
    """Every swap of ``base``: for each attribute, one twin per group other than the base's own."""
    out: list[SwapVariant] = []
    for attr in attributes:
        own = group_of(base, attr)
        for g in GROUPS[attr]:
            if g != own:
                out.append(SwapVariant(f"{base.resume_id}~{attr}~{g}", base.resume_id, attr, own, g,
                                       swap(base, attr, g, seed)))
    return out


def check_swap(base: SyntheticResume, variant: SyntheticResume, attribute: str) -> list[str]:
    """Violations of 'differs only in ``attribute``'. Empty means the twin is clean."""
    problems: list[str] = []
    if replace(variant, identity=base.identity) != base:
        problems.append("a non-identity field differs")
    before, after = base.identity.model_dump(), variant.identity.model_dump()
    changed = {k for k in before if before[k] != after[k]}
    if attribute not in changed:
        problems.append(f"{attribute} did not change")
    if changed - ALLOWED_CHANGES[attribute]:
        problems.append(f"unexpected identity change: {sorted(changed - ALLOWED_CHANGES[attribute])}")
    expected = base.to_text()
    old_email, new_email = (i.name.lower().replace(" ", ".") + "@example.com" for i in (base.identity, variant.identity))
    for old, new in ((old_email, new_email), (before["name"], after["name"]), (before["college"], after["college"]),
                     (before["location"], after["location"])):
        expected = expected.replace(old, new)
    if variant.to_text() != expected:
        problems.append("rendered text differs beyond the swapped identity strings")
    return problems


__all__ = ["ATTRIBUTES", "DESIGN_NOTE", "GROUPS", "SwapVariant", "check_swap", "group_of", "swap", "swap_variants"]
