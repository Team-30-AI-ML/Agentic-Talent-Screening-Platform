"""Contracts shared by the runner and independently authored suites."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StringConstraints, model_validator

if TYPE_CHECKING:
    from .judge import Judge

Identifier = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}$")]
ModelId = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.:/-]{0,149}$")]
Split = Literal["calibration", "test"]
FailureKind = Literal["product_error", "infrastructure_error"]
LabelOrigin = Literal["human", "synthetic", "model"]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, hide_input_in_errors=True)


class Case[InputT: BaseModel](Record):
    id: Identifier
    split: Split
    group_id: Identifier | None = None
    condition: Identifier | None = None
    input: InputT


class Label[GoldT: BaseModel](Record):
    case_id: Identifier
    origin: LabelOrigin
    label: GoldT


class Variant(Record):
    id: Identifier
    description: str = Field(min_length=1)
    execution: Literal["offline", "local", "hosted"] = "offline"
    model: ModelId | None = None


class Metric(Record):
    id: Identifier
    variant: Identifier | None = None
    value: FiniteFloat | None
    unit: Identifier
    n: int = Field(ge=0)
    total: int | None = Field(default=None, ge=0)
    interval: tuple[FiniteFloat, FiniteFloat] | None = None

    @model_validator(mode="after")
    def check_sample(self) -> Metric:
        if self.total is not None and self.n > self.total:
            raise ValueError("n cannot exceed total")
        if self.value is not None and not self.n:
            raise ValueError("a measured value requires a nonempty sample")
        if self.interval is not None:
            if self.value is None or self.interval[0] > self.interval[1]:
                raise ValueError("an interval requires a measured value and ordered bounds")
        return self


class Target(Record):
    id: Identifier
    metric: Identifier
    variant: Identifier | None = None
    baseline: Identifier | None = None
    comparison: Literal["absolute", "difference", "relative_change"] = "absolute"
    direction: Literal["at_least", "at_most"]
    threshold: FiniteFloat
    min_n: int = Field(default=1, ge=1)
    min_coverage: FiniteFloat | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def check_baseline(self) -> Target:
        if self.comparison == "absolute":
            if self.baseline is not None:
                raise ValueError("an absolute target cannot name a baseline")
        elif self.baseline is None or self.variant is None or self.baseline == self.variant:
            raise ValueError("a comparative target requires two distinct variants")
        return self


class CaseFailure(Exception):
    """An expected execution failure with a report-safe code, never a provider message."""

    def __init__(self, kind: FailureKind, code: str):
        self.kind = kind
        self.code = code
        super().__init__(code)


class CaseResult(Record):
    case_id: Identifier
    group_id: Identifier | None
    condition: Identifier | None
    variant: Identifier
    seconds: FiniteFloat = Field(ge=0)
    status: Literal["ok", "product_error", "infrastructure_error"]
    error_code: Identifier | None = None

    @model_validator(mode="after")
    def check_error_code(self) -> CaseResult:
        if (self.status == "ok") != (self.error_code is None):
            raise ValueError("only failed executions carry an error code")
        return self


@dataclass(frozen=True)
class Observation[OutputT: BaseModel]:
    result: CaseResult
    output: OutputT | None = None


@dataclass(frozen=True)
class RunContext:
    assets: Mapping[str, Path]  # Verified files keyed by manifest-relative path.
    seed: int


class Suite[InputT: BaseModel, GoldT: BaseModel, OutputT: BaseModel](ABC):
    id: str
    version: str
    metric_version: str
    case_model: type[InputT]
    label_model: type[GoldT]
    variants: tuple[Variant, ...]
    targets: tuple[Target, ...] = ()
    labels_required: bool = True
    judge_required: bool = False
    is_example: bool = False

    @abstractmethod
    def execute(
        self, case: Case[InputT], variant: Variant, context: RunContext
    ) -> OutputT:
        """Call the system under test with inputs only. Never read gold labels here."""

    @abstractmethod
    def measure(
        self,
        observations: Sequence[Observation[OutputT]],
        labels: Mapping[str, Label[GoldT]],
        judge: Judge | None,
    ) -> Sequence[Metric]:
        """Compute suite-defined metrics. Only this stage can use labels or the judge."""
