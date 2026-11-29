"""Public dataset download and dataset cards (E8).

``fetch(name, root)`` downloads the files listed in the committed card ``cards/<name>.json`` into
``data/eval/<name>/`` (git-ignored) and writes ``data/eval/<name>/card.json`` with what was actually
fetched: source URL, version, sha256, size and licence. The committed card holds only static metadata
(licence evidence, pinned revision); never any third-party data.

Rules baked in:
* HTTPS only, from an allow-list of hosts, with no credentials: no ``Authorization`` header is ever
  sent, no token is read from the environment, and no cookies are kept.
* Polite retries: a descriptive User-Agent, exponential backoff, ``Retry-After`` honoured, a small
  delay between paged requests, and a hard size cap per file.
* A licence that is not ``verified`` is refused unless the caller passes ``allow_unverified``; even
  then the card is stamped ``licence unverified`` so nothing downstream commits the data.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import resources
from pathlib import Path
from typing import Any, Callable

from .synthetic import safe_output_dir

USER_AGENT = "agentic-talent-screener-eval/0.1 (public dataset fetch; research use)"
ALLOWED_HOSTS = (
    "huggingface.co", "datasets-server.huggingface.co", "hf.co", "cdn-lfs.huggingface.co", "cas-bridge.xethub.hf.co",
    "www.onetcenter.org", "raw.githubusercontent.com",
)
ALLOWED_HOST_SUFFIXES = (".huggingface.co", ".hf.co")
VERIFIED = ("verified", "verified-with-note")
MAX_ATTEMPTS = 4
PAGE = 100  # datasets-server serves at most 100 rows per request
PAGE_DELAY_S = 0.3
MAX_ROWS = 100_000  # row cap for an hf_rows file whose card gives no expected_rows
RETRY_STATUS = (408, 425, 429, 500, 502, 503, 504)
CHUNK = 1 << 20


class FetchError(RuntimeError):
    """A download failed, or was refused by a safety rule."""


@dataclass(frozen=True)
class Card:
    """A committed card (static metadata) loaded from ``cards/<name>.json``."""

    data: dict[str, Any]

    @property
    def name(self) -> str:
        return self.data["name"]

    @property
    def licence(self) -> dict[str, Any]:
        return self.data["licence"]

    @property
    def verified(self) -> bool:
        return self.licence.get("status") in VERIFIED


def card_names() -> list[str]:
    root = resources.files(__package__).joinpath("cards")
    return sorted(p.name[:-5] for p in root.iterdir() if p.name.endswith(".json"))


def load_card(name: str) -> Card:
    """Load a committed card by canonical name or alias; raise ``KeyError`` for an unknown dataset."""
    for candidate in card_names():
        data = json.loads(resources.files(__package__).joinpath("cards", f"{candidate}.json").read_text("utf-8"))
        if name == data["name"] or name in data.get("aliases", ()):
            return Card(data)
    raise KeyError(f"unknown dataset {name!r}; known: {', '.join(card_names())}")


def _check_url(url: str) -> None:
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    if parts.scheme != "https":
        raise FetchError(f"refusing non-HTTPS URL: {url}")
    if parts.username or parts.password:
        raise FetchError("refusing a URL that carries credentials")
    if host not in ALLOWED_HOSTS and not host.endswith(ALLOWED_HOST_SUFFIXES):
        raise FetchError(f"refusing host {host!r}: not on the dataset allow-list")


class _NoAuthRedirect(urllib.request.HTTPRedirectHandler):
    """Follow redirects only to allowed HTTPS hosts."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        _check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _opener() -> urllib.request.OpenerDirector:
    # No cookie processor, no proxy auth handler, and no auth header: anonymous, public reads only.
    return urllib.request.build_opener(_NoAuthRedirect)


def _open(url: str, timeout: float, sleep: Callable[[float], None]):
    """Open ``url`` with polite retries; return the response."""
    _check_url(url)
    last: Exception | None = None
    for attempt in range(MAX_ATTEMPTS):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
        try:
            return _opener().open(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise FetchError(f"{url} needs an account or login (HTTP {exc.code}); stopping, no auth is used") from exc
            if exc.code not in RETRY_STATUS:
                raise FetchError(f"{url}: HTTP {exc.code}") from exc
            last = exc
            wait = _retry_after(exc) or 2.0 ** attempt
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last, wait = exc, 2.0 ** attempt
        if attempt + 1 < MAX_ATTEMPTS:
            sleep(min(wait, 30.0))
    raise FetchError(f"{url}: gave up after {MAX_ATTEMPTS} attempts ({last})")


def _retry_after(exc: urllib.error.HTTPError) -> float | None:
    value = exc.headers.get("Retry-After") if exc.headers else None
    try:
        return max(0.0, float(value)) if value else None
    except ValueError:
        return None


def download(url: str, dest: Path, *, max_bytes: int, timeout: float = 60.0,
             sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """Stream ``url`` to ``dest`` (via a ``.part`` file); return ``{sha256, bytes, url}``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    sha, size = hashlib.sha256(), 0
    resp = _open(url, timeout, sleep)
    try:
        declared = resp.headers.get("Content-Length")
        if declared and declared.isdigit() and int(declared) > max_bytes:
            raise FetchError(f"{url}: {declared} bytes exceeds the {max_bytes} byte cap")
        with part.open("wb") as fh:
            while chunk := resp.read(CHUNK):
                size += len(chunk)
                if size > max_bytes:
                    raise FetchError(f"{url}: exceeded the {max_bytes} byte cap")
                sha.update(chunk)
                fh.write(chunk)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    finally:
        resp.close()
    part.replace(dest)
    return {"sha256": sha.hexdigest(), "bytes": size, "url": url}


def fetch_rows(file_spec: dict[str, Any], dest: Path, *, timeout: float = 60.0,
               sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """Page the Hugging Face datasets-server rows API into a ``{"text", "label"}`` JSONL file.

    Bounded in total, not only per page: ``max_bytes`` caps the bytes read across all pages (and the file written),
    and the row count is capped by the card's ``expected_rows`` (``MAX_ROWS`` when the card gives none). A server
    that reports, or sends, more than the card permits is refused at once, before anything is written."""
    name, max_bytes = file_spec["name"], int(file_spec["max_bytes"])
    expected = file_spec.get("expected_rows")
    row_cap = int(expected) if expected is not None else MAX_ROWS
    rows: list[dict[str, Any]] = []
    total = None
    offset = 0
    read_bytes = 0
    while total is None or offset < total:
        url = f"{file_spec['url']}&offset={offset}&length={PAGE}"
        resp = _open(url, timeout, sleep)
        try:
            raw = resp.read(max_bytes - read_bytes + 1)
        finally:
            resp.close()
        read_bytes += len(raw)
        if read_bytes > max_bytes:
            raise FetchError(f"{name}: exceeded the {max_bytes} byte cap after {len(rows)} rows")
        payload = json.loads(raw.decode("utf-8"))
        total = int(payload["num_rows_total"])
        if expected is not None and total != expected:
            raise FetchError(f"{name}: the server reports {total} rows, the card expects {expected}")
        if total > row_cap:
            raise FetchError(f"{name}: the server reports {total} rows, above the {row_cap} row cap")
        batch = payload.get("rows") or []
        if not batch:
            raise FetchError(f"{url}: empty page before {total} rows")
        if len(rows) + len(batch) > row_cap:
            raise FetchError(f"{name}: more than {row_cap} rows sent, above the card's cap")
        for item in batch:
            row = item["row"]
            rows.append({"text": row["text"], "label": int(row["label"])})
        offset += len(batch)
        sleep(PAGE_DELAY_S)
    if expected is not None and len(rows) != expected:
        raise FetchError(f"{name}: got {len(rows)} rows, the card expects {expected}")
    body = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")
    if len(body) > max_bytes:
        raise FetchError(f"{name}: the {len(body)} byte file exceeds the {max_bytes} byte cap")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(body)
    return {"sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body), "url": file_spec["url"], "rows": len(rows)}


def dataset_dir(name: str, root: Path) -> Path:
    return safe_output_dir(Path("data/eval") / name, root)


def read_card(name: str, root: Path) -> dict[str, Any] | None:
    """The runtime card written by ``fetch`` (``None`` when not fetched yet)."""
    path = dataset_dir(load_card(name).name, root) / "card.json"
    return json.loads(path.read_text("utf-8")) if path.is_file() else None


def fetch(name: str, root: Path, *, allow_unverified: bool = False, timeout: float = 60.0,
          sleep: Callable[[float], None] = time.sleep, now: Callable[[], datetime] | None = None) -> dict[str, Any]:
    """Download dataset ``name`` under ``root/data/eval/<name>/`` and write its runtime card."""
    card = load_card(name)
    if not card.data["files"]:
        raise FetchError(f"{card.name}: nothing to fetch. {card.data['description']}")
    if not card.verified and not allow_unverified:
        raise FetchError(f"{card.name}: licence unverified ({card.licence['status']}); refusing to download")
    out = dataset_dir(card.name, root)
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for spec in card.data["files"]:
        dest = safe_output_dir(Path("data/eval") / card.name / spec["name"], root)
        if spec.get("kind") == "hf_rows":
            info = fetch_rows(spec, dest, timeout=timeout, sleep=sleep)
        else:
            info = download(spec["url"], dest, max_bytes=spec["max_bytes"], timeout=timeout, sleep=sleep)
        files.append({"name": spec["name"], **info})
    stamp = (now or (lambda: datetime.now(timezone.utc)))().strftime("%Y-%m-%dT%H:%M:%SZ")
    runtime = {
        "name": card.name, "title": card.data["title"], "source": card.data["homepage"],
        "version": card.data["version"], "version_kind": card.data["version_kind"],
        "files": files, "total_bytes": sum(f["bytes"] for f in files), "fetched_at": stamp,
        "licence": {**card.licence, "label": "" if card.verified else "licence unverified"},
        "committable": False,  # downloaded third-party data is never committed
    }
    (out / "card.json").write_text(json.dumps(runtime, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return runtime


def docs_table() -> str:
    """The dataset table for ``evaluation/DATASETS.md`` (static card fields only)."""
    lines = ["| Dataset | Source | Version | Licence | Licence status | Use |", "|---|---|---|---|---|---|"]
    for n in card_names():
        c = load_card(n).data
        lic = c["licence"]
        src = f"<{c['homepage']}>" if c["homepage"] else "none"
        lines.append(f"| {c['title']} | {src} | {c['version'] or 'n/a'} | {lic['id']} | {lic['status']} | {c['use']} |")
    return "\n".join(lines)
