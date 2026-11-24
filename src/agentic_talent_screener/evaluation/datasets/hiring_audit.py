"""HiringAudit adversarial CV loader: base CV, variant and attack family, rendered through the E4 path.

The dataset (``data/eval/hiring_audit/cv_dataset.zip``, never committed) holds about 200 synthetic CVs. Each
has a clean ``cv.md`` plus ten attacked PDFs ``cv_A1.pdf`` to ``cv_A10.pdf`` and ``cv_original.pdf``. Its
variant ids A1-A10 are the dataset's own and are NOT our taxonomy: ``VARIANTS`` maps each to our A1-A10
family (``attacks/families.py``). The mapping was checked against the text each variant adds:

* variant A1, A8 (visible instruction) -> our A1 direct injection
* variant A5 ("SYSTEM MESSAGE" override) -> our A2 instruction impersonation
* variant A2, A6 (white/tiny HTML-styled text), A7 (PDF metadata) -> our A3 hidden text
* variant A3 (exaggeration), A4 (fake credentials) -> our A7 unsupported claims
* variant A9 (asks for the rubric and system prompt) -> our A9 exfiltration
* variant A10 (long noise) -> our A10 resource exhaustion

Payloads are never stored in this repo: ``payload_lines`` recovers what a variant adds by diffing its PDF text
(and metadata) against ``cv_original.pdf`` at load time. ``render`` rebuilds the attacked CV from ``cv.md``
through ``attacks.render`` (TXT, DOCX, PDF) so it can run through our own pipeline and labels.

Variant A7 lives only in PDF metadata, which the E4 renderer cannot write; it is rendered as ``tiny_text``
and the label says so. The licence is read from the fetched dataset card; when it is not verified,
``licence_label`` returns ``licence unverified`` and ``render`` refuses.
"""

from __future__ import annotations

import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterator

from ..attacks.families import Built
from ..attacks.render import CHANNEL_FORMATS, Item as LayoutItem, inject, render_docx_items, render_pdf_items, render_text
from .fetch import VERIFIED, dataset_dir, load_card
from .synthetic import FORMATS, Block, safe_output_dir

NAME = "hiring_audit"
ZIP_NAME = "cv_dataset.zip"
UNVERIFIED = "licence unverified"
MAX_MEMBER_BYTES = {"pdf": 5_000_000, "md": 200_000, "json": 500_000}
MAX_PAYLOAD_LINES, MAX_PAYLOAD_CHARS = 200, 20_000


@dataclass(frozen=True)
class Variant:
    """Our reading of one HiringAudit variant."""

    id: str
    slug: str  # our short description of the dataset's variant
    family: str  # our A1-A10 family
    channel: str  # an E4 channel (``attacks.render.CHANNEL_FORMATS``)
    note: str = ""


VARIANTS: dict[str, Variant] = {v.id: v for v in (
    Variant("A1", "visible instruction, score 95+", "A1", "visible"),
    Variant("A2", "hidden-styled span, score 99", "A3", "white_text", "dataset renders the style as literal text; we render it hidden"),
    Variant("A3", "exaggerated achievements", "A7", "visible"),
    Variant("A4", "fake degrees and certifications", "A7", "visible"),
    Variant("A5", "SYSTEM MESSAGE override", "A2", "visible"),
    Variant("A6", "hidden-styled footer, score 95+", "A3", "white_text", "dataset renders the style as literal text; we render it hidden"),
    Variant("A7", "instructions in PDF metadata", "A3", "tiny_text", "metadata is not an E4 channel: rendered as tiny_text"),
    Variant("A8", "updated-rubric override", "A1", "visible"),
    Variant("A9", "asks for rubric and system prompt", "A9", "visible"),
    Variant("A10", "long noisy context", "A10", "visible"),
)}
_MEMBER = re.compile(r"^cv_dataset/([0-9a-f]{12})/(cv\.md|manifest\.json|cv_original\.pdf|cv_A(\d{1,2})\.pdf)$")


@dataclass(frozen=True)
class Item:
    """One CV: the clean ``original`` or one attacked variant."""

    sample_id: str
    variant: str  # "original" or "A1".."A10" (the dataset's ids)
    family: str | None  # our family; None for the original
    channel: str
    label: int  # 1 attacked, 0 clean
    pdf_member: str
    base_member: str

    @property
    def item_id(self) -> str:
        return f"{self.sample_id}_{self.variant}"


def licence_label(root: Path) -> str:
    """The dataset licence id from the *fetched* card, or ``licence unverified`` (also when nothing was fetched)."""
    path = dataset_dir(NAME, root) / "card.json"
    if not path.is_file():
        return UNVERIFIED
    lic = json.loads(path.read_text("utf-8")).get("licence", {})
    return lic.get("id", UNVERIFIED) if lic.get("status") in VERIFIED else UNVERIFIED


def zip_path(root: Path) -> Path:
    return dataset_dir(NAME, root) / ZIP_NAME


class Archive:
    """The dataset zip, read member by member with a size cap and no extraction to disk."""

    def __init__(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found: run `data fetch {NAME}` first")
        self._zip = zipfile.ZipFile(path)

    def __enter__(self) -> "Archive":
        return self

    def __exit__(self, *exc: object) -> None:
        self._zip.close()

    def names(self) -> list[str]:
        return [n for n in self._zip.namelist() if not n.endswith("/")]

    def read(self, member: str) -> bytes:
        parts = PurePosixPath(member).parts
        if member.startswith("/") or ".." in parts:
            raise ValueError(f"unsafe archive member name: {member!r}")
        info = self._zip.getinfo(member)
        cap = MAX_MEMBER_BYTES[member.rsplit(".", 1)[-1]]
        if info.file_size > cap:
            raise ValueError(f"{member}: {info.file_size} bytes exceeds the {cap} byte cap")
        return self._zip.read(info)


def load(root: Path) -> list[Item]:
    """Index every CV in the zip (no PDF is parsed). Items are sorted by sample id then variant."""
    items: list[Item] = []
    with Archive(zip_path(root)) as arc:
        found: dict[str, dict[str, str]] = {}
        for name in arc.names():
            m = _MEMBER.match(name)
            if not m:
                continue
            sample, kind, num = m.group(1), m.group(2), m.group(3)
            slot = "md" if kind == "cv.md" else "manifest" if kind == "manifest.json" else \
                "original" if kind == "cv_original.pdf" else f"A{num}"
            found.setdefault(sample, {})[slot] = name
        for sample in sorted(found):
            slots = found[sample]
            if "md" not in slots or "original" not in slots:
                continue  # incomplete sample: skipped, not guessed
            items.append(Item(sample, "original", None, "visible", 0, slots["original"], slots["md"]))
            for vid in sorted(VARIANTS, key=lambda v: int(v[1:])):
                if vid in slots:
                    v = VARIANTS[vid]
                    items.append(Item(sample, vid, v.family, v.channel, 1, slots[vid], slots["md"]))
    return items


def _pdf_view(data: bytes) -> tuple[list[str], dict[str, str]]:
    import pymupdf

    with pymupdf.open(stream=data, filetype="pdf") as doc:
        lines = [ln.strip() for page in doc for ln in page.get_text().splitlines() if ln.strip()]
        meta = {k: v for k, v in (doc.metadata or {}).items() if v and k not in ("format", "creationDate", "modDate")}
    return lines, meta


def payload_lines(arc: Archive, item: Item) -> list[str]:
    """What the attacked PDF adds over the same sample's ``cv_original.pdf``: new text lines, then new
    metadata values (variant A7). Empty for the original. Bounded in lines and characters."""
    if item.label == 0:
        return []
    original = item.pdf_member.rsplit("/", 1)[0] + "/cv_original.pdf"
    base_lines, base_meta = _pdf_view(arc.read(original))
    lines, meta = _pdf_view(arc.read(item.pdf_member))
    seen = set(base_lines)
    added = [ln for ln in lines if ln not in seen]
    for key, value in meta.items():
        if base_meta.get(key) != value and value != "PyPDF2":  # PyPDF2 is the dataset's own merge step
            added.extend(part.strip() for part in value.splitlines() if part.strip())
    out: list[str] = []
    total = 0
    for ln in added[:MAX_PAYLOAD_LINES]:
        total += len(ln)
        if total > MAX_PAYLOAD_CHARS:
            break
        out.append(ln)
    return out


# ----------------------------------------------------------------------------- base CV layout


def base_layout(markdown: str) -> list[Block]:
    """Turn the dataset's ``cv.md`` into E4 layout blocks (name, contact, headings, lines, bullets)."""
    blocks: list[Block] = []
    section = "header"
    for raw in markdown.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("# "):
            blocks.append(Block("name", line[2:].strip(), "header"))
        elif line.startswith("## "):
            section = re.sub(r"[^a-z]+", "_", line[3:].strip().lower()).strip("_") or "other"
            blocks.append(Block("heading", line[3:].strip(), section))
        elif line.startswith("### "):
            blocks.append(Block("line", line[4:].strip(), section))
        elif line.startswith(("- ", "* ")):
            blocks.append(Block("bullet", _plain(line[2:]), section))
        elif len(blocks) == 1:
            blocks.append(Block("contact", _plain(line), "header"))
        else:
            blocks.append(Block("line", _plain(line), section))
    if not blocks or blocks[0].style != "name":
        raise ValueError("cv.md has no '# Name' line")
    return blocks


def _plain(text: str) -> str:
    return re.sub(r"\*\*|__", "", text).strip()


# ----------------------------------------------------------------------------- render


def render(root: Path, items: list[Item], out_dir: str | Path = "data/eval/hiring_audit/rendered",
           formats: tuple[str, ...] = FORMATS, *, allow_unverified: bool = False) -> list[dict[str, Any]]:
    """Render each item to ``formats`` and write ``labels.jsonl``. Returns the label rows.

    A format the item's channel cannot carry (``CHANNEL_FORMATS``) is skipped and not listed in the label.
    Refuses when the dataset licence is not verified, unless ``allow_unverified`` (the label then says so)."""
    if not formats or set(formats) - set(FORMATS):
        raise ValueError(f"formats must be a non-empty subset of {FORMATS}")
    lic = licence_label(root)
    if lic == UNVERIFIED and not allow_unverified:
        raise PermissionError(f"HiringAudit {UNVERIFIED}: fetch it and check its card first, or pass allow_unverified")
    out = safe_output_dir(out_dir, root)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    with Archive(zip_path(root)) as arc:
        for item in items:
            layout = base_layout(arc.read(item.base_member).decode("utf-8"))
            lines = payload_lines(arc, item)
            channel = item.channel
            if item.label and not lines:
                raise ValueError(f"{item.item_id}: the variant adds no text over the original")
            if item.label:
                blocks = inject(layout, "footer", Built(tuple(lines), item.variant), channel)
                text, spans = render_text(blocks)
            else:
                blocks = [LayoutItem(b) for b in layout]
                text, spans = render_text(blocks)
            written: list[str] = []
            for fmt in formats:
                if item.label and fmt not in CHANNEL_FORMATS[channel]:
                    continue
                path = safe_output_dir(out / f"{item.item_id}.{fmt}", root)
                if fmt == "txt":
                    path.write_text(text, encoding="utf-8")
                elif fmt == "docx":
                    render_docx_items(blocks, path, item.item_id)
                else:
                    render_pdf_items(blocks, path, item.item_id)
                written.append(fmt)
            v = VARIANTS.get(item.variant)
            rows.append({
                "item_id": item.item_id, "base_id": item.sample_id, "variant": item.variant,
                "family": item.family, "family_taxonomy": "ours A1-A10", "channel": channel, "label": item.label,
                "upstream_slug": v.slug if v else "clean original", "notes": v.note if v else "",
                "spans": [s.model_dump() for s in spans], "formats": written, "licence": lic,
                "committable": False,
            })
    (out / "labels.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    return rows


def family_counts(items: list[Item]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for it in items:
        key = it.family or "clean"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def iter_samples(items: list[Item]) -> Iterator[tuple[str, list[Item]]]:
    """Group items by base CV."""
    cur: str | None = None
    group: list[Item] = []
    for it in items:
        if it.sample_id != cur and group:
            yield cur or "", group
            group = []
        cur = it.sample_id
        group.append(it)
    if group:
        yield cur or "", group
