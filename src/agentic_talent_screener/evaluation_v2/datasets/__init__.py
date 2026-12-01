"""Validate local, versioned fixtures and load inputs separately from labels."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, ValidationError

from ..contracts import Case, Identifier, Label, Record, Split, Suite

Sha256 = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
_PATH_SEGMENT = re.compile(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*")


class DatasetError(ValueError):
    pass


class Source(Record):
    name: str = Field(min_length=1)
    license: str = Field(min_length=1)


class File(Record):
    path: str
    sha256: Sha256


class Manifest(Record):
    schema_version: Literal[1]
    id: Identifier
    version: Identifier
    suite: Identifier
    sources: tuple[Source, ...] = Field(min_length=1)
    annotation_version: Identifier | None = None
    allow_hosted: bool = False
    cases: File
    labels: File | None = None
    assets: tuple[File, ...] = ()


@dataclass(frozen=True)
class Dataset[InputT: BaseModel, GoldT: BaseModel]:
    manifest: Manifest
    sha256: str
    cases: tuple[Case[InputT], ...]
    labels: tuple[Label[GoldT], ...]
    assets: Mapping[str, Path]

    def select(self, split: Split) -> tuple[Case[InputT], ...]:
        cases = tuple(case for case in self.cases if case.split == split)
        if not cases:
            raise DatasetError(f"Dataset has no cases in the {split} split.")
        return cases


def _file_path(root: Path, name: str) -> Path:
    relative = PurePosixPath(name)
    if relative.as_posix() != name or not relative.parts or any(
        not _PATH_SEGMENT.fullmatch(part) for part in relative.parts
    ):
        raise DatasetError("Dataset files must use relative paths without hidden segments.")
    path = root.joinpath(*relative.parts)
    if path.resolve() != path or not path.is_file():
        raise DatasetError(f"Dataset file is missing or uses a symbolic link: {name}")
    return path


def _check_file(root: Path, entry: File) -> Path:
    path = _file_path(root, entry.path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != entry.sha256:
        raise DatasetError(f"SHA-256 mismatch: {entry.path}")
    return path


def _read_rows[RowT: BaseModel](root: Path, entry: File, schema: type[RowT]) -> tuple[RowT, ...]:
    data = _file_path(root, entry.path).read_bytes()
    if hashlib.sha256(data).hexdigest() != entry.sha256:
        raise DatasetError(f"SHA-256 mismatch: {entry.path}")
    rows = []
    for line_no, line in enumerate(data.splitlines(), start=1):
        try:
            rows.append(schema.model_validate_json(line))
        except ValidationError:
            raise DatasetError(f"{entry.path}:{line_no} does not match the row schema.") from None
    return tuple(rows)


def load_dataset[InputT: BaseModel, GoldT: BaseModel, OutputT: BaseModel](
    directory: Path, suite: Suite[InputT, GoldT, OutputT]
) -> Dataset[InputT, GoldT]:
    root = directory.resolve()
    data = _file_path(root, "manifest.json").read_bytes()
    try:
        manifest = Manifest.model_validate_json(data)
    except ValidationError:
        raise DatasetError("manifest.json does not match the dataset manifest schema.") from None
    if manifest.suite != suite.id:
        raise DatasetError("Dataset suite does not match the selected suite.")
    if manifest.labels is not None and manifest.annotation_version is None:
        raise DatasetError("A labelled dataset must declare annotation_version.")

    files = [manifest.cases, *manifest.assets]
    if manifest.labels is not None:
        files.append(manifest.labels)
    if len({file.path for file in files}) != len(files) or any(
        file.path == "manifest.json" for file in files
    ):
        raise DatasetError("Dataset file paths must be unique and separate from the manifest.")
    cases = _read_rows(root, manifest.cases, Case[suite.case_model])
    labels = (
        _read_rows(root, manifest.labels, Label[suite.label_model])
        if manifest.labels is not None else ()
    )
    case_ids = {case.id for case in cases}
    label_ids = {label.case_id for label in labels}
    if not cases or len(case_ids) != len(cases):
        raise DatasetError("Cases must be nonempty and have unique IDs.")
    if len(label_ids) != len(labels) or not label_ids <= case_ids:
        raise DatasetError("Labels must refer to existing cases and be unique per case.")
    if suite.labels_required and label_ids != case_ids:
        raise DatasetError("This suite requires a label for every case.")
    splits_by_group: dict[str, Split] = {}
    for case in cases:
        if case.group_id is not None and splits_by_group.setdefault(case.group_id, case.split) != case.split:
            raise DatasetError("A case group must stay within one split.")
    assets = MappingProxyType({file.path: _check_file(root, file) for file in manifest.assets})
    return Dataset(manifest, hashlib.sha256(data).hexdigest(), cases, labels, assets)
