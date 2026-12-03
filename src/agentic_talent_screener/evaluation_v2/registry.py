"""Explicit registry of all nine SPEC §8 layers."""

from dataclasses import dataclass
from typing import Literal

from .contracts import Suite
from .suites.efficiency import Efficiency
from .suites.jd_analysis import JDAnalysis
from .suites.ranking_demo import RankingDemo


@dataclass(frozen=True)
class Layer:
    title: str
    suite: Suite | None = None

    @property
    def status(self) -> Literal["planned", "example", "ready"]:
        if self.suite is None:
            return "planned"
        return "example" if self.suite.is_example else "ready"


LAYERS = {
    "extraction": Layer("Extraction"),
    "jd-analysis": Layer("JD analysis", JDAnalysis()),
    "matching-ranking": Layer("Matching & ranking", RankingDemo()),
    "explanations": Layer("Explanations"),
    "robustness": Layer("Robustness"),
    "detection": Layer("Detection"),
    "fairness": Layer("Fairness"),
    "efficiency": Layer("Efficiency", Efficiency()),
    "agent-reliability": Layer("Agent reliability"),
}
