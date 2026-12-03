"""Read explicit durations and total cited employment periods deterministically."""

import re
from decimal import Decimal

from .schemas import DurationEvidence, ExperiencePeriod, Fact


_NUMBER_WORDS = {
    word: number for number, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
}
_NUMBER = rf"(?:[0-9]{{1,3}}(?:\.[0-9]{{1,3}})?|{'|'.join(_NUMBER_WORDS)})"
_AMOUNT = (
    rf"(?P<reported>(?P<qualifier>at least |over |more than |about |approximately |~\s*)?"
    rf"(?P<lower>{_NUMBER})(?:\s*(?P<plus>\+)|\s*(?:[-–—]|\bto\b)\s*(?P<upper>{_NUMBER}))?"
    r"\s+(?P<unit>years?|yrs?\.?|months?|mos?\.?))"
)
_FORMS = (
    re.compile(rf"{_AMOUNT}\s+(?:of\s+)?experience\s+(?:in|with|using|as)\s+(?P<scope>.+)", re.I),
    re.compile(rf"{_AMOUNT}\s+(?:of\s+)?(?P<scope>.+?)\s+experience", re.I),
    re.compile(rf"(?P<scope>[^:]+):\s*{_AMOUNT}(?:\s+of\s+experience)?", re.I),
)
_AMBIGUOUS_SCOPE = re.compile(
    r"\b(?:including|such as|familiarity with|exposure to|required|preferred|desired|seeking)\b"
    r"|\b(?:years?|yrs?|months?|mos?)\b",
    re.I,
)


def _number(text: str) -> Decimal:
    if text.casefold() in _NUMBER_WORDS:
        return Decimal(_NUMBER_WORDS[text.casefold()])
    return Decimal(text)


def explicit_duration(
    fact: Fact, min_years: float, excluded_locations: frozenset[str]
) -> DurationEvidence | None:
    """Use a narrow literal grammar; all parts of the assertion must still be usable."""
    if fact.kind not in ("experience", "skill") or not fact.spans:
        return None
    if any(
        not span.visible or not span.quote.strip() or span.location in excluded_locations
        for span in fact.spans
    ):
        return None

    statement = " ".join(fact.statement.split()).removesuffix(".")
    cited_original = " ".join(" ".join(span.quote.split()) for span in fact.spans)
    cited = cited_original.casefold()
    # Preserve the original strict path first. It protects against a shortened
    # fact such as ``12 years`` being cited by ``about 12 years``.
    complete_statement = re.fullmatch(
        rf"(?:[•▪◦]\s*|[-*] )?(?:i have )?{re.escape(statement.casefold())}"
        r"(?:\.(?: .*)?|, (?:with (?:my )?current role|currently)\b.*)?",
        cited,
    ) is not None
    if not complete_statement and statement.casefold() not in cited:
        return None
    if statement.casefold().startswith("i have "):
        statement = statement[len("i have "):]

    match = (
        next((item.fullmatch(statement) for item in _FORMS if item.fullmatch(statement)), None)
        if complete_statement else None
    )
    if match is None:
        # A fact may be a complete natural-language summary beginning before
        # the duration ("Engineer with 8+ years …").  Parse its complete cited
        # source, but only when the exact reported amount also occurs in the
        # fact; this retains qualifiers and range endpoints.
        match = next((item.search(cited_original) for item in _FORMS if item.search(cited_original)), None)
        if match is not None and match["reported"].casefold() not in statement.casefold():
            return None
    if match is None:
        return None
    scope = match["scope"].strip().rstrip(".")
    if not scope or _AMBIGUOUS_SCOPE.search(scope):
        return None

    qualifier, upper = match["qualifier"], match["upper"]
    qualifier = (qualifier or "").strip().casefold()
    if qualifier and (match["plus"] or upper):
        return None
    factor = 12 if match["unit"].lower().startswith("y") else 1
    lower_months = _number(match["lower"]) * factor
    upper_months = _number(upper) * factor if upper else lower_months
    if lower_months <= 0 or upper_months < lower_months:
        return None
    if match["plus"] or qualifier in {"at least", "over", "more than"}:
        upper_months = None
    if qualifier in {"about", "approximately", "~"}:
        lower_months = upper_months = None

    return DurationEvidence(
        reported=match["reported"],
        scope=scope,
        lower_bound_months=float(lower_months) if lower_months is not None else None,
        upper_bound_months=float(upper_months) if upper_months is not None else None,
        meets_minimum=lower_months is not None and lower_months >= Decimal(str(min_years)) * 12,
        evidence_fact=fact.fact_id,
        spans=fact.spans,
    )


def employment_history_duration(
    periods: tuple[ExperiencePeriod, ...], min_years: float, excluded_locations: frozenset[str]
) -> DurationEvidence | None:
    """Return the union of usable, visible employment months.

    A period is omitted as a whole when any supporting span is excluded. This
    is deliberately conservative: a flagged date must not survive through a
    second representation of the same candidate evidence.
    """
    usable = [
        period for period in periods
        if all(span.visible and span.quote.strip() and span.location not in excluded_locations
               for span in period.spans)
    ]
    if not usable:
        return None

    intervals = sorted(
        ((period.start_year * 12 + period.start_month - 1,
          period.end_year * 12 + period.end_month - 1) for period in usable),
    )
    merged: list[list[int]] = []
    for start, end in intervals:
        if not merged or start > merged[-1][1] + 1:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    months = sum(end - start + 1 for start, end in merged)
    if months <= 0:
        return None
    years, remainder = divmod(months, 12)
    reported = f"{years} years" + (f" {remainder} months" if remainder else "")
    return DurationEvidence(
        reported=reported,
        scope="total professional experience from verified employment history",
        lower_bound_months=float(months),
        upper_bound_months=float(months),
        meets_minimum=months >= Decimal(str(min_years)) * 12,
        spans=tuple(span for period in usable for span in period.spans),
    )
