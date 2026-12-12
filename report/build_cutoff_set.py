# /// script
# requires-python = ">=3.11"
# dependencies = ["tokenizers>=0.20", "huggingface_hub>=0.25"]
# ///
"""Build a set of arXiv abstracts and new Wikipedia articles from a date window.

The defaults build the post-cutoff set: text written after the OLMo 3 data cutoff
(3 June 2025). Other windows and output folders give matching control sets.

Usage (from the repo root):
    uv run report/build_cutoff_set.py wikipedia --out runs/post_cutoff  # parts/wikipedia.jsonl
    uv run report/build_cutoff_set.py arxiv --out runs/post_cutoff      # parts/arxiv.jsonl
    uv run report/build_cutoff_set.py finalize --out runs/post_cutoff   # post_cutoff.jsonl

    # A pre-cutoff control set in another folder:
    uv run report/build_cutoff_set.py arxiv --start 2023-01-01 --end 2024-10-31 \
        --out runs/pre_cutoff

Each part file is append-only, so a crashed run continues where it stopped.
The final file is named after the output folder (<out>/<folder name>.jsonl).
"""

import argparse
import datetime as dt
import hashlib
import json
import random
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple
from urllib.error import HTTPError

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

USER_AGENT = "base-reversion-research/0.1"
DEFAULT_START = dt.date(2025, 6, 4)  # first day after the training-data cutoff
DEFAULT_END = dt.date(2026, 11, 30)  # last full month before the build date
DEFAULT_TARGET_TOKENS = 1_000_000
MIN_TOKENS = 100
MIN_WIKI_WORDS = 300
WIKI_API = "https://en.wikipedia.org/w/api.php"
ARXIV_API = "https://export.arxiv.org/api/query"
ARXIV_DELAY_S = 4.0
# Wikimedia allows 10 requests/min for clients whose User-Agent has no contact details.
WIKI_DELAY_S = 6.5
ARXIV_PER_SLOT = 10
ARXIV_CATEGORIES = [
    "cs.CL", "cs.LG", "cs.CV", "cs.CR", "cs.RO", "cs.DS",
    "math.AG", "math.PR", "math.CO", "math.AP", "math.NT",
    "physics.optics", "physics.soc-ph", "cond-mat.mtrl-sci", "hep-ph",
    "astro-ph.GA", "gr-qc", "quant-ph",
    "q-bio.NC", "q-bio.PE", "econ.GN", "econ.EM", "q-fin.ST",
    "stat.ME", "stat.ML", "eess.SP",
]  # fmt: skip
WIKI_SLOT_DAYS = [1, 8, 15, 22]
WIKI_MAX_LOG_PAGES_PER_SLOT = 8
WIKI_MIN_BYTES = 8000


@dataclass(frozen=True)
class _Config:
    out_dir: Path
    start: dt.date  # first day of the window (inclusive)
    end: dt.date  # last day of the window (inclusive)
    target_tokens: int

    @property
    def parts_dir(self) -> Path:
        return self.out_dir / "parts"

    @property
    def start_ts(self) -> str:
        return f"{self.start.isoformat()}T00:00:00Z"

    @property
    def end_ts(self) -> str:
        """First instant after the window."""
        return f"{(self.end + dt.timedelta(days=1)).isoformat()}T00:00:00Z"

    def in_window(self, timestamp: str) -> bool:
        return self.start_ts <= timestamp < self.end_ts


def _load_tokenizer() -> Tokenizer:
    path = hf_hub_download("allenai/Olmo-3-1025-7B", "tokenizer.json")
    return Tokenizer.from_file(path)


def _count_tokens(tok: Tokenizer, text: str) -> int:
    return len(tok.encode(text, add_special_tokens=False).ids)


_last_request: dict[str, float] = {}


def _get(
    url: str, params: dict[str, Any], min_interval: float, tries: int = 8
) -> bytes:
    """GET with a minimum gap between requests to the same URL, honoring Retry-After."""
    full = url + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(full, headers={"User-Agent": USER_AGENT})
    for attempt in range(tries):
        time.sleep(
            max(0.0, _last_request.get(url, 0.0) + min_interval - time.monotonic())
        )
        _last_request[url] = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data: bytes = resp.read()
                return data
        except OSError as err:
            if attempt == tries - 1:
                raise
            retry_after = (
                err.headers.get("Retry-After") if isinstance(err, HTTPError) else None
            )
            wait = int(retry_after) + 1 if retry_after else min(300, 15 * 2**attempt)
            print(f"  retry in {wait}s after {err!r}", file=sys.stderr)
            time.sleep(wait)
    raise AssertionError("unreachable")


def _wiki(params: dict[str, Any]) -> dict[str, Any]:
    base = {"action": "query", "format": "json", "formatversion": 2, "maxlag": 5}
    result: dict[str, Any] = json.loads(_get(WIKI_API, base | params, WIKI_DELAY_S))
    if "error" in result:
        raise RuntimeError(f"MediaWiki error for {params}: {result['error']}")
    return result


class _PartWriter:
    """Append-only JSONL writer that knows which ids and tokens it already holds."""

    def __init__(self, cfg: _Config, source: str) -> None:
        cfg.parts_dir.mkdir(parents=True, exist_ok=True)
        self.path = cfg.parts_dir / f"{source}.jsonl"
        self.ids: set[str] = set()
        self.slot_tokens: dict[str, int] = {}
        self.total = 0
        if self.path.exists():
            with self.path.open() as f:
                for line in f:
                    rec = json.loads(line)
                    self._account(rec)

    def _account(self, rec: dict[str, Any]) -> None:
        self.ids.add(rec["id"])
        self.slot_tokens[rec["slot"]] = (
            self.slot_tokens.get(rec["slot"], 0) + rec["n_tokens"]
        )
        self.total += rec["n_tokens"]

    def write(self, rec: dict[str, Any]) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._account(rec)


def _months(cfg: _Config) -> list[tuple[int, int]]:
    out, (y, m) = [], (cfg.start.year, cfg.start.month)
    while (y, m) <= (cfg.end.year, cfg.end.month):
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


# ---------------------------------------------------------------- Wikipedia


def _wiki_slots(cfg: _Config) -> list[str]:
    slots = []
    for y, m in _months(cfg):
        # Shift the days of a first month that starts late (June 2025 starts on the 4th).
        shift = cfg.start.day - 1 if (y, m) == (cfg.start.year, cfg.start.month) else 0
        for d in WIKI_SLOT_DAYS:
            day = dt.date(y, m, d + shift)
            if day <= cfg.end:
                slots.append(f"{day.isoformat()}T00:00:00Z")
    random.Random(0).shuffle(slots)
    return slots


def _created_pageids(start: str) -> Iterator[list[int]]:
    """Yield batches of page ids from the main-namespace page-creation log."""
    params: dict[str, Any] = {
        "list": "logevents", "letype": "create", "lenamespace": 0,
        "lestart": start, "ledir": "newer", "lelimit": 500,
    }  # fmt: skip
    for _ in range(WIKI_MAX_LOG_PAGES_PER_SLOT):
        res = _wiki(params)
        # Skip pages created as redirects (the edit summary says so) to save requests.
        yield [
            e["pageid"]
            for e in res["query"]["logevents"]
            if e.get("pageid") and "redirect" not in e.get("comment", "").lower()
        ]
        if "continue" not in res:
            return
        params |= res["continue"]


def _is_candidate(page: dict[str, Any]) -> bool:
    title: str = page.get("title", "")
    return (
        page.get("ns") == 0
        and not page.get("missing")
        and not page.get("redirect")
        and "disambiguation" not in page.get("pageprops", {})
        and not title.startswith(("List of", "Lists of"))
        and "(disambiguation)" not in title
        # Bytes of wikitext. A high bar skips stubs before the costly full-text request,
        # which matters at 10 requests/min.
        and page.get("length", 0) >= WIKI_MIN_BYTES
    )


def _fetch_article(pageid: int) -> dict[str, Any] | None:
    res = _wiki({
        "pageids": pageid, "prop": "extracts|revisions", "explaintext": 1,
        "rvdir": "newer", "rvlimit": 1, "rvprop": "timestamp|ids",
    })  # fmt: skip
    page = res["query"]["pages"][0]
    revs = page.get("revisions") or []
    if not revs or revs[0]["parentid"] != 0:
        return None
    return {
        "title": page["title"],
        "text": page.get("extract", ""),
        "created": revs[0]["timestamp"],
    }


def build_wikipedia(cfg: _Config, tok: Tokenizer) -> None:
    out = _PartWriter(cfg, "wikipedia")
    slots = _wiki_slots(cfg)
    quota = cfg.target_tokens // len(slots) + 1
    for i, slot in enumerate(slots):
        if out.total >= cfg.target_tokens:
            break
        done = out.slot_tokens.get(slot, 0)
        print(
            f"[wiki {i + 1}/{len(slots)}] {slot} have={done} total={out.total}",
            flush=True,
        )
        for batch in _created_pageids(slot):
            if out.slot_tokens.get(slot, 0) >= quota:
                break
            for j in range(0, len(batch), 50):
                chunk = [p for p in batch[j : j + 50] if f"enwiki:{p}" not in out.ids]
                if not chunk:
                    continue
                info = _wiki(
                    {"pageids": "|".join(map(str, chunk)), "prop": "info|pageprops"}
                )
                for page in info["query"]["pages"]:
                    if out.slot_tokens.get(slot, 0) >= quota:
                        break
                    if not _is_candidate(page):
                        continue
                    art = _fetch_article(page["pageid"])
                    if art is None or not cfg.in_window(art["created"]):
                        continue
                    text = art["text"].strip()
                    if len(text.split()) < MIN_WIKI_WORDS:
                        continue
                    out.write({
                        "text": text, "source": "wikipedia", "id": f"enwiki:{page['pageid']}",
                        "date": art["created"], "title": art["title"], "slot": slot,
                        "n_tokens": _count_tokens(tok, text),
                    })  # fmt: skip


# -------------------------------------------------------------------- arXiv

_ATOM = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def _arxiv_slots(cfg: _Config) -> list[str]:
    """One slot per (category, month), each with a random 3-day window."""
    rng = random.Random(0)
    slots = []
    for y, m in _months(cfg):
        first = cfg.start.day if (y, m) == (cfg.start.year, cfg.start.month) else 1
        last = (
            min(26, cfg.end.day - 2) if (y, m) == (cfg.end.year, cfg.end.month) else 26
        )
        for cat in ARXIV_CATEGORIES:
            start = dt.date(y, m, rng.randint(first, last))
            slots.append(f"{cat}|{start.isoformat()}")
    rng.shuffle(slots)
    return slots


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def build_arxiv(cfg: _Config, tok: Tokenizer) -> None:
    out = _PartWriter(cfg, "arxiv")
    slots = _arxiv_slots(cfg)
    for i, slot in enumerate(slots):
        if out.total >= cfg.target_tokens:
            break
        if slot in out.slot_tokens:
            continue
        cat, start_s = slot.split("|")
        start = dt.date.fromisoformat(start_s)
        end = start + dt.timedelta(days=2)
        query = f"cat:{cat} AND submittedDate:[{start:%Y%m%d}0000 TO {end:%Y%m%d}2359]"
        print(f"[arxiv {i + 1}/{len(slots)}] {slot} total={out.total}", flush=True)
        params = {"search_query": query, "start": 0, "max_results": ARXIV_PER_SLOT}
        root = ET.fromstring(_get(ARXIV_API, params, ARXIV_DELAY_S))
        for entry in root.findall("a:entry", _ATOM):
            abs_url = entry.findtext("a:id", "", _ATOM)
            published = entry.findtext("a:published", "", _ATOM)  # date of version 1
            arxiv_id = "arxiv:" + re.sub(r"v\d+$", "", abs_url.rsplit("/abs/", 1)[-1])
            if not cfg.in_window(published) or arxiv_id in out.ids:
                continue
            title = _clean(entry.findtext("a:title", "", _ATOM))
            abstract = _clean(entry.findtext("a:summary", "", _ATOM))
            text = f"{title}\n\n{abstract}"
            out.write({
                "text": text, "source": "arxiv", "id": arxiv_id, "date": published,
                "category": cat, "slot": slot, "n_tokens": _count_tokens(tok, text),
            })  # fmt: skip
        if slot not in out.slot_tokens:  # mark empty slots as done
            out.slot_tokens[slot] = 0


# ----------------------------------------------------------------- finalize


def _norm_hash(text: str) -> str:
    return hashlib.sha1(re.sub(r"\W+", " ", text.lower()).strip().encode()).hexdigest()


def finalize(cfg: _Config) -> None:
    """Write <out>/<folder name>.jsonl and stats.json from the part files that exist."""
    seen_ids: set[str] = set()
    seen_text: set[str] = set()
    stats: dict[str, dict[str, Any]] = {}
    dropped = {"duplicate": 0, "short": 0}
    sources = [
        s for s in ("wikipedia", "arxiv") if (cfg.parts_dir / f"{s}.jsonl").exists()
    ]
    if not sources:
        raise FileNotFoundError(f"no part files in {cfg.parts_dir}")
    with (cfg.out_dir / f"{cfg.out_dir.name}.jsonl").open("w") as f:
        for source in sources:
            st = stats.setdefault(
                source, {"docs": 0, "tokens": 0, "min_date": "9", "max_date": "0"}
            )
            with (cfg.parts_dir / f"{source}.jsonl").open() as part:
                for line in part:
                    rec = json.loads(line)
                    h = _norm_hash(rec["text"])
                    if rec["id"] in seen_ids or h in seen_text:
                        dropped["duplicate"] += 1
                        continue
                    if rec["n_tokens"] < MIN_TOKENS:
                        dropped["short"] += 1
                        continue
                    seen_ids.add(rec["id"])
                    seen_text.add(h)
                    keep = {k: rec[k] for k in ("text", "source", "id", "date")}
                    f.write(json.dumps(keep, ensure_ascii=False) + "\n")
                    st["docs"] += 1
                    st["tokens"] += rec["n_tokens"]
                    st["min_date"] = min(st["min_date"], rec["date"])
                    st["max_date"] = max(st["max_date"], rec["date"])
    summary = {
        "window": {"start": cfg.start.isoformat(), "end": cfg.end.isoformat()},
        "sources": stats,
        "dropped": dropped,
        "tokenizer": "allenai/Olmo-3-1025-7B",
    }
    (cfg.out_dir / "stats.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


class _Args(NamedTuple):
    command: str
    cfg: _Config


def _parse_args() -> _Args:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=["wikipedia", "arxiv", "finalize"])
    p.add_argument("--start", type=dt.date.fromisoformat, default=DEFAULT_START)
    p.add_argument("--end", type=dt.date.fromisoformat, default=DEFAULT_END)
    p.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parent,
        help="output folder (default: this script's folder)",
    )  # fmt: skip
    p.add_argument(
        "--target-tokens", type=int, default=DEFAULT_TARGET_TOKENS,
        help="stop collecting this source after this many tokens",
    )  # fmt: skip
    a = p.parse_args()
    if a.end < a.start:
        p.error(f"--end {a.end} is before --start {a.start}")
    return _Args(a.command, _Config(a.out.resolve(), a.start, a.end, a.target_tokens))


def main() -> None:
    cmd, cfg = _parse_args()
    if cmd == "wikipedia":
        build_wikipedia(cfg, _load_tokenizer())
    elif cmd == "arxiv":
        build_arxiv(cfg, _load_tokenizer())
    else:
        finalize(cfg)


if __name__ == "__main__":
    main()
