"""Base-model reversion on OLMo 3 7B.

Fine-tune OLMo 3 7B Instruct on pretraining-style text, with LoRA (phase 1) or by training all
weights (phase 1b, `--preset full`), then measure how much of the base model's loss it
recovers. One entrypoint runs every stage. Each stage skips work that it finished before, so
a crashed run continues when you start it again.

Stages:
    plan    Pick shard files from the pinned datasets (weighted by file size). Writes
            plan/shards.json, which is committed to the repo. Run it once, on any machine.
    data    Stream the first documents of each planned shard, tokenize them, pack them into
            8192-token chunks and write them, with the exact document ids, to
            <out>/shared/data/.
    weights Analysis A: the post-training weight change dW = W_instruct - W_base, per matrix
            (norms, singular values, effective rank). Writes <out>/shared/weights/.
    train   Train a LoRA adapter for one data arm (dolma3, dolmino, mix or fineweb). With
            --loss kl_base (the oracle), minimise KL(base || model) to the true base model
            instead of the next-token cross-entropy. Saves the adapter about every 2M tokens to
            <out>/<arm>/ckpt/tok_<n>/. With --preset full, train all weights instead and save
            the full model in bf16 about every 4M tokens.
    eval    Check that sdpa and eager attention agree, then compute, for both reference
            models (final base, stage-1 base), Instruct and every adapter of the arm, the mean
            loss per token and the mean per-token KL(reference || model) on each eval set,
            and KL(base || model at temperature T) for each T in TEMPS.
            Reference and Instruct results are shared by all arms.
    lora    Analysis B: compare each training update U with dW (fraction undone, cosine,
            subspace overlap). U is the LoRA update, or W_checkpoint - W_instruct with
            --preset full. Writes <out>/<arm>/lora_weights.json or full_weights.json.
    samples Sample completions without a chat template from the references, Instruct and the
            last adapter, on chat-style prompts and held-out document prefixes.
    report  Writes results.csv, results.json, the plots, samples.html and report.html in
            <out>/<arm>/.

Usage:
    python reversion.py all --out runs/main                   # the real run (GPU)
    python reversion.py all --out runs/main --preset morris   # Jack Morris's recipe
    python reversion.py all --out runs/main --preset full     # full fine-tuning (phase 1b)
    python reversion.py all --out runs/main --arm fineweb     # train on FineWeb
    python reversion.py all --out runs/main --loss kl_base    # the oracle arm
    python reversion.py all --out runs/tiny --tiny            # CPU test with a tiny model
"""

from __future__ import annotations

import argparse
import base64
import csv
import dataclasses
import gzip
import html
import io
import json
import logging
import math
import os
import random
import re
import shutil
import statistics
import time
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any, NamedTuple, cast

import numpy as np
import torch
import torch.nn.functional as F
import zstandard
from huggingface_hub import HfApi, HfFileSystem
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

_log = logging.getLogger("reversion")
_REPO_DIR = Path(__file__).resolve().parent
_PLAN_PATH = _REPO_DIR / "plan" / "shards.json"

# Pinned revisions (checked on the Hugging Face API, 7 Dec 2026). All four repos are public.
BASE_MODEL = ("allenai/Olmo-3-1025-7B", "a81bae42db3975be1671e27b9c9a56da1a9f980f")  # main
# Branch stage1-step1413814: the last stage-1 (pretraining) checkpoint, before midtraining.
BASE_S1_MODEL = ("allenai/Olmo-3-1025-7B", "373bad25002f1624757a73235c5ca844c6375c25")
INSTRUCT_MODEL = ("allenai/Olmo-3-7B-Instruct", "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc")
DOLMA3 = ("allenai/dolma3_mix-6T-1025-7B", "2ca900fbe14e86c5c83d064d9f0882f1c0b8c05b")
DOLMINO = ("allenai/dolma3_dolmino_mix-100B-1025", "f23942ae8a8114af6e992efe8188ce8c531acd16")
# FineWeb's 100B-token random sample (150 parquet files). A row group holds docs from only a few
# Common Crawl dumps, so the 150 files of sample/100BT cover more dumps than the 15 of 10BT.
FINEWEB = ("HuggingFaceFW/fineweb", "9bb295ddab0e05d785b879661af7260fed5140fc")
SOURCES = {"dolma3": DOLMA3, "dolmino": DOLMINO, "fineweb": FINEWEB}
_SOURCE_DIRS = {"fineweb": "sample/100BT"}  # folder of the data files in the repo; default "data"
ARMS = ("dolma3", "dolmino", "mix", "fineweb")
LOSSES = ("lm", "kl_base")
REFS = ("base", "base_s1")  # reference models; KL and gap closed are reported against each
# Temperatures T of the eval check KL(base || softmax(logits / T)): does a model differ from
# the base mainly by its entropy?
TEMPS = (0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0)

# OLMo-core's v3-small-ppl-validation mix (Paloma-style), pre-tokenized with the OLMo 3
# tokenizer as raw uint32 arrays. Docs end with <|endoftext|>. Public, no token needed.
# OLMo 3 was not decontaminated against these, so they may have been seen in training.
_PALOMA_URL = (
    "http://olmo-data.org/eval-data/perplexity/v3_small_dolma2-tokenizer/{}/val/part-0-00000.npy"
)
PALOMA_SOURCES = (
    "c4_en", "dolma_books", "dolma_common-crawl", "dolma_pes2o", "dolma_reddit", "dolma_stack",
    "dolma_wiki", "ice", "m2d2_s2orc", "pile", "wikitext_103",
)  # fmt: skip

EOS_ID = 100_257  # <|endoftext|>; OLMo 3 pretraining puts it after every doc and uses no BOS
IM_END_ID = 100_265  # <|im_end|>, the end of a chat turn in Instruct's template
PAD_ID = 100_277
_ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
_MLP = ("gate_proj", "up_proj", "down_proj")


@dataclasses.dataclass(frozen=True)
class Config:
    """Settings for one run. The defaults are the LoRA run on one H100 80GB."""

    out: Path
    arm: str = "dolma3"
    arm_name: str = "dolma3"
    tiny: bool = False
    post_cutoff: Path | None = None
    seq_len: int = 8192
    train_tokens: int = 20_000_000
    max_steps: int | None = None
    mix_dolma3_fraction: float = 0.5
    eval_tokens: int = 2_000_000
    eval_docs_per_shard: int = 32
    skip_first: int = 64
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_targets: tuple[str, ...] = _ATTN + _MLP
    lora_layers: tuple[int, ...] | None = None  # None means every layer
    method: str = "lora"  # "lora", or "full": train every weight of Instruct
    loss: str = "lm"  # "lm": next-token cross-entropy; "kl_base": KL(base || model), the oracle
    kl_ref: str = "base"  # the oracle's target model: "base" (midtrain) or "base_s1" (pretrain)
    lr: float = 1e-4
    weight_decay: float = 0.0
    skip_step_sigma: float | None = None  # OLMo-core's SkipStepAdamW rule; None: never skip
    z_loss: float = 1e-5
    warmup_steps: int = 20
    lr_schedule: str = "cosine"  # "cosine": decay to 0 after warmup; "constant": no decay
    micro_batch: int = 1
    batch_size: int = 4  # sequences per optimizer step
    save_every_tokens: int = 2_000_000
    eval_batch: int = 2
    kl_chunk_tokens: int = 4_096
    attn: str = "sdpa"
    gen_doc_prompts: int = 100
    gen_prefix_tokens: int = 64
    gen_samples: int = 3
    gen_max_new_tokens: int = 512
    gen_batch: int = 96
    seed: int = 0

    @property
    def shared(self) -> Path:
        return self.out / "shared"

    @property
    def arm_dir(self) -> Path:
        return self.out / self.arm_name

    @property
    def device(self) -> str:
        return "cuda" if torch.cuda.is_available() else "cpu"

    @property
    def dtype(self) -> torch.dtype:
        return torch.bfloat16 if self.device == "cuda" else torch.float32

    @property
    def eval_sets(self) -> list[str]:
        return (["post_cutoff"] if self.post_cutoff else []) + ["dolma3", "paloma"]


# Jack Morris's gpt-oss-20b-base recipe (24 layers: MLP LoRA at layers 7, 15, 23), mapped to
# OLMo 3 7B's 32 layers. We keep our EOS-only format and Dolma 3 data.
_PRESETS: dict[str, dict[str, Any]] = {
    "default": {},
    "morris": {
        "lora_targets": _MLP,
        "lora_layers": (9, 20, 31),
        "lr": 2e-6,
        "batch_size": 16,
        "max_steps": 1500,
        "train_tokens": 1500 * 16 * 8192,
        "save_every_tokens": 20_000_000,
    },
    # Phase 1b. Precision and optimizer follow OLMo-core's OLMo 3 7B scripts: fp32 parameters,
    # gradients and AdamW state, bf16 compute. OLMo 3's SFT used 5e-5; the write-up's runs use 1e-5.
    "full": {
        "method": "full",
        "lr": 5e-5,
        "save_every_tokens": 4_000_000,
        "skip_step_sigma": 6.0,
    },
}
# Hourly price of the GPU that each method runs on (GPU rental prices, Dec 2026), for the report.
_GPU_PRICE = {"lora": ("H100", 2.16), "full": ("H200", 3.88)}
# Full checkpoints that the eval stage loads at the same time as the two references (bf16,
# 14.6 GB each), so that 5 models use about 73 GB of the GPU.
_FULL_EVAL_GROUP = 3

_TINY = {
    "tiny": True,
    "seq_len": 128,
    "train_tokens": 1_024,
    "eval_tokens": 256,
    "eval_docs_per_shard": 3,
    "skip_first": 16,
    "micro_batch": 2,
    "batch_size": 4,
    "warmup_steps": 1,
    "lr": 1e-2,
    "save_every_tokens": 256,
    "kl_chunk_tokens": 100,
    "gen_doc_prompts": 2,
    "gen_prefix_tokens": 8,
    "gen_samples": 2,
    "gen_max_new_tokens": 8,
    "gen_batch": 4,
}


# ---------------------------------------------------------------------------- entrypoint


def main() -> None:
    """Parse the command line and run the requested stages."""
    parser = argparse.ArgumentParser(description="Base-model reversion, phase 1")
    stage_names = ["plan", "data", "weights", "train", "eval", "lora", "samples", "report", "all"]
    parser.add_argument("stage", choices=stage_names)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, default="dolma3", help="training data source")
    parser.add_argument("--preset", choices=list(_PRESETS), default="default")
    parser.add_argument(
        "--loss", choices=LOSSES, default="lm",
        help="lm: next-token cross-entropy; kl_base: KL(base || model) to the true base (oracle)",
    )  # fmt: skip
    parser.add_argument(
        "--kl-ref", choices=REFS, default="base",
        help="the oracle's target: base (midtrain base) or base_s1 (pretrain base)",
    )  # fmt: skip
    parser.add_argument("--name", help="output folder name for the arm (default: arm-preset)")
    parser.add_argument("--post-cutoff", type=Path, help='jsonl, one {"text": ...} per line')
    parser.add_argument("--lr", type=float)
    parser.add_argument("--lr-schedule", choices=("cosine", "constant"))
    parser.add_argument("--weight-decay", type=float, help="AdamW weight decay (default 0)")
    parser.add_argument("--batch-size", type=int, help="sequences per optimizer step")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--train-tokens", type=int)
    parser.add_argument("--save-every-tokens", type=int)
    parser.add_argument(
        "--kl-chunk-tokens", type=int, help="tokens per chunk of the full-vocabulary KL (memory)"
    )
    parser.add_argument(
        "--lora-targets", help="comma-separated module names, e.g. gate_proj,up_proj"
    )
    parser.add_argument("--lora-layers", help="comma-separated layer indices; default all")
    parser.add_argument("--tiny", action="store_true", help="CPU test with a tiny random model")
    args = parser.parse_args()
    # Less fragmentation of GPU memory; full fine-tuning uses most of an H200.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    kw: dict[str, Any] = dict(_PRESETS[args.preset])
    if args.tiny:  # tiny sizes first, so that explicit options below still apply
        kw |= _TINY | {"max_steps": None}
    keys = (
        "lr",
        "lr_schedule",
        "weight_decay",
        "batch_size",
        "max_steps",
        "train_tokens",
        "save_every_tokens",
        "kl_chunk_tokens",
    )
    for key in keys:
        if getattr(args, key) is not None:
            kw[key] = getattr(args, key)
    if args.lora_targets:
        kw["lora_targets"] = tuple(args.lora_targets.split(","))
    if args.lora_layers:
        kw["lora_layers"] = tuple(int(x) for x in args.lora_layers.split(","))
    name = args.name or (args.arm if args.preset == "default" else f"{args.arm}-{args.preset}")
    if args.kl_ref != "base" and args.loss != "kl_base":
        raise ValueError("--kl-ref needs --loss kl_base")
    if args.loss == "kl_base" and not args.name:
        name += "-klbase" if args.kl_ref == "base" else f"-kl{args.kl_ref}"
    cfg = Config(
        out=args.out, arm=args.arm, post_cutoff=args.post_cutoff, arm_name=name, loss=args.loss,
        kl_ref=args.kl_ref,
        **kw,
    )  # fmt: skip
    _setup_logging(cfg.arm_dir / "logs" / "run.log")
    _log.info("config: %s", cfg)

    stages: dict[str, Callable[[Config], None]] = {
        "plan": lambda c: _make_plan(),
        "data": _prepare_data,
        "weights": _weight_delta,
        "train": _train,
        "eval": _evaluate,
        "lora": lambda c: (_full_weights if c.method == "full" else _lora_weights)(c),
        "samples": _samples,
        "report": _report,
    }
    names = stage_names[1:-1] if args.stage == "all" else [args.stage]
    for name in names:
        _timed(cfg, name, stages[name])


def _setup_logging(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s %(levelname)s %(message)s"
    handlers: list[logging.Handler] = [logging.StreamHandler(), logging.FileHandler(path)]
    logging.basicConfig(level=logging.INFO, format=fmt, handlers=handlers, force=True)


def _timed(cfg: Config, name: str, fn: Callable[[Config], None]) -> None:
    """Run one stage and add its wall-clock seconds to the arm's timings.json."""
    t0 = time.time()
    _log.info("stage %s: start", name)
    fn(cfg)
    secs = round(time.time() - t0, 1)
    _log.info("stage %s: done in %.0f s", name, secs)
    _update_json(
        cfg.arm_dir / "timings.json",
        lambda t: t.setdefault("stage_seconds", {}).setdefault(name, []).append(secs),
    )


# ---------------------------------------------------------------------------- plan


def _make_plan() -> None:
    """Sample shard files, weighted by size, and add sources missing from plan/shards.json.

    Sources already in the plan keep their shards. For each source, the training candidates
    and the eval shards are disjoint files, so no document can be in both training and
    evaluation. A source with at most 1200 files (FineWeb) uses all of them for training and
    gets no eval shards.
    """
    rng = random.Random(0)
    plan: dict[str, Any] = _read_json(_PLAN_PATH, {})
    for name, (repo, revision) in SOURCES.items():
        if f"train_{name}" in plan:
            continue
        sizes = _list_shards(repo, revision, _SOURCE_DIRS.get(name, "data"))
        train = _weighted_sample(sizes, 1200, rng)
        taken = set(train)
        rest = {p: s for p, s in sizes.items() if p not in taken}
        plan[f"train_{name}"] = {"repo": [repo, revision], "shards": train}
        if rest:
            plan[f"eval_{name}"] = {
                "repo": [repo, revision],
                "shards": _weighted_sample(rest, 200, rng),
            }
    _write_json(_PLAN_PATH, plan)
    _log.info("wrote %s", _PLAN_PATH)


def _list_shards(repo: str, revision: str, folder: str) -> dict[str, int]:
    """Map each data file in a folder of a dataset repo to its size in bytes."""
    files = HfApi().list_repo_tree(
        repo, repo_type="dataset", path_in_repo=folder, recursive=True, revision=revision
    )
    suffixes = (".jsonl.zst", ".json.zst", ".jsonl.gz", ".json.gz", ".parquet")
    return {f.path: f.size for f in files if hasattr(f, "size") and f.path.endswith(suffixes)}


def _weighted_sample(sizes: dict[str, int], k: int, rng: random.Random) -> list[str]:
    """Sample k keys without replacement, with probability proportional to size."""
    keyed = sorted(sizes.items(), key=lambda kv: rng.random() ** (1.0 / kv[1]), reverse=True)
    return [path for path, _ in keyed[:k]]


# ---------------------------------------------------------------------------- data


class Doc(NamedTuple):
    """One document from a shard."""

    id: str
    shard: str
    text: str


def _arm_sources(cfg: Config) -> dict[str, int]:
    """Training tokens to take from each source for this arm."""
    if cfg.arm == "mix":
        n3 = int(cfg.train_tokens * cfg.mix_dolma3_fraction)
        return {"dolma3": n3, "dolmino": cfg.train_tokens - n3}
    return {cfg.arm: cfg.train_tokens}


def _prepare_data(cfg: Config) -> None:
    data_dir = cfg.shared / "data"
    plan = _read_json(_PLAN_PATH, None)
    if plan is None:
        raise FileNotFoundError(f"{_PLAN_PATH} is missing; run the plan stage first")
    tok = _tokenizer()
    # Each training pool holds the arm's full budget, so that the mix arm can take a prefix of
    # each pool. Pools of different sizes read different numbers of docs per shard, so the
    # file name carries the budget.
    wanted = {_pool_name(cfg, s): (f"train_{s}", cfg.train_tokens) for s in _arm_sources(cfg)}
    wanted |= {f"eval_{s}": (f"eval_{s}", cfg.eval_tokens) for s in SOURCES if s in cfg.eval_sets}
    for name, (plan_key, budget) in wanted.items():
        path = data_dir / f"{name}.pt"
        if path.exists():
            continue
        (repo, revision), shards = plan[plan_key]["repo"], plan[plan_key]["shards"]
        shards = shards[:4] if cfg.tiny else shards
        per_shard = cfg.eval_docs_per_shard
        if plan_key.startswith("train"):
            per_shard = max(cfg.eval_docs_per_shard, -(-budget // (len(shards) * 500)))
        docs, seqs = _collect_docs(tok, repo, revision, shards, per_shard, budget)
        chunks = _pack(seqs, cfg.seq_len)
        _write_jsonl(
            data_dir / f"{name}_docs.jsonl", [{"id": d.id, "shard": d.shard} for d in docs]
        )
        torch.save({"chunks": chunks, "source": [plan_key.split("_", 1)[1]] * len(chunks)}, path)
        _log.info("data %s: %d docs -> %d chunks from %s", name, len(docs), len(chunks), repo)
        if name == "eval_dolma3":
            n = cfg.gen_prefix_tokens
            prefixes = [s[:n] for s in seqs if len(s) >= 2 * n][: cfg.gen_doc_prompts]
            torch.save(torch.tensor(prefixes, dtype=torch.int32), data_dir / "doc_prefixes.pt")
    if not (data_dir / "eval_paloma.pt").exists():
        torch.save(_paloma(cfg), data_dir / "eval_paloma.pt")
    if cfg.post_cutoff and not (data_dir / "eval_post_cutoff.pt").exists():
        lines = cfg.post_cutoff.read_text().splitlines()
        texts = [json.loads(line)["text"] for line in lines if line.strip()]
        chunks = _pack(_encode(tok, texts), cfg.seq_len)
        post = {"chunks": chunks, "source": ["post_cutoff"] * len(chunks)}
        torch.save(post, data_dir / "eval_post_cutoff.pt")
        _log.info("data post_cutoff: %d docs -> %d chunks", len(texts), len(chunks))
    for s in _arm_sources(cfg):
        if s in cfg.eval_sets:
            _check_disjoint(data_dir, _pool_name(cfg, s), s)


def _pool_name(cfg: Config, source: str) -> str:
    return f"train_{source}_{cfg.train_tokens}"


def _collect_docs(
    tok: PreTrainedTokenizerBase,
    repo: str,
    revision: str,
    shards: list[str],
    per_shard: int,
    budget: int,
) -> tuple[list[Doc], list[list[int]]]:
    """Read docs shard by shard, in plan order, until the token budget is reached."""
    docs: list[Doc] = []
    seqs: list[list[int]] = []
    total = 0
    with ThreadPoolExecutor(16) as pool:
        for start in range(0, len(shards), 64):
            wave = shards[start : start + 64]
            for shard_docs in pool.map(lambda s: _read_shard(repo, revision, s, per_shard), wave):
                ids = _encode(tok, [d.text for d in shard_docs])
                for doc, seq in zip(shard_docs, ids, strict=True):
                    docs.append(doc)
                    seqs.append(seq)
                    total += len(seq)
                    if total >= budget:
                        return docs, seqs
    raise RuntimeError(f"{repo}: {len(shards)} planned shards gave only {total}/{budget} tokens")


def _read_shard(repo: str, revision: str, shard: str, n: int) -> list[Doc]:
    """Stream the first n non-empty documents of one shard without downloading all of it.

    Shards are jsonl (zstd or gzip) or parquet. Parquet is read one row group at a time.
    """
    docs: list[Doc] = []
    with HfFileSystem().open(f"datasets/{repo}@{revision}/{shard}", "rb", block_size=2**20) as f:
        rows: Any
        if shard.endswith(".parquet"):
            import pyarrow.parquet as pq

            batches = pq.ParquetFile(f).iter_batches(batch_size=256, columns=["id", "text"])
            rows = (row for batch in batches for row in batch.to_pylist())
        else:
            if shard.endswith(".zst"):
                stream: Any = zstandard.ZstdDecompressor().stream_reader(f)
            else:
                stream = gzip.GzipFile(fileobj=f)
            rows = map(json.loads, io.TextIOWrapper(stream, encoding="utf-8"))
        for i, row in enumerate(rows):
            if row["text"].strip():
                # Some Dolma 3 shards have no "id" field; the line number is unique within a shard.
                doc_id = str(row["id"]) if "id" in row else f"{shard}#{i}"
                docs.append(Doc(id=doc_id, shard=shard, text=row["text"]))
            if len(docs) == n:
                break
    return docs


def _encode(tok: PreTrainedTokenizerBase, texts: list[str]) -> list[list[int]]:
    """Format each text as `text <|endoftext|>`, as in OLMo 3 pretraining (no BOS)."""
    return [ids + [EOS_ID] for ids in tok(texts, add_special_tokens=False)["input_ids"]]


def _pack(seqs: list[list[int]], seq_len: int) -> torch.Tensor:
    """Concatenate docs and cut the stream into [n, seq_len] chunks. Drops the remainder.

    As in OLMo 3 pretraining, chunks start mid-document and attention crosses doc boundaries.
    """
    return _chunk(np.fromiter((t for s in seqs for t in s), dtype=np.int64), seq_len)


def _chunk(stream: np.ndarray[Any, Any], seq_len: int) -> torch.Tensor:
    n = len(stream) // seq_len
    if n == 0:
        raise ValueError(f"only {len(stream)} tokens; need at least {seq_len} for one chunk")
    return torch.from_numpy(stream[: n * seq_len].astype(np.int32)).view(n, seq_len)


def _paloma(cfg: Config) -> dict[str, Any]:
    """The first eval_tokens / 11 tokens of each v3-small validation source, as chunks."""
    per_source = max(cfg.seq_len, cfg.eval_tokens // len(PALOMA_SOURCES))
    chunks, labels = [], []
    for src in PALOMA_SOURCES:
        # The server refuses Python's default User-Agent.
        byte_range = {"Range": f"bytes=0-{per_source * 4 - 1}", "User-Agent": "base-reversion"}
        req = urllib.request.Request(_PALOMA_URL.format(src), headers=byte_range)
        with urllib.request.urlopen(req, timeout=120) as resp:
            stream = np.frombuffer(resp.read(), dtype="<u4")
        c = _chunk(stream, cfg.seq_len)
        chunks.append(c)
        labels += [src] * len(c)
    return {"chunks": torch.cat(chunks), "source": labels}


def _check_disjoint(data_dir: Path, pool: str, source: str) -> None:
    def ids(name: str) -> set[str]:
        lines = (data_dir / f"{name}_docs.jsonl").read_text().splitlines()
        return {json.loads(line)["id"] for line in lines}

    overlap = ids(pool) & ids(f"eval_{source}")
    if overlap:
        raise RuntimeError(f"{len(overlap)} {source} eval docs are also training docs")


def _train_chunks(cfg: Config) -> torch.Tensor:
    """The arm's training chunks: a prefix of each source pool, shuffled together."""
    parts = []
    for source, tokens in _arm_sources(cfg).items():
        pool = torch.load(cfg.shared / "data" / f"{_pool_name(cfg, source)}.pt")["chunks"]
        parts.append(pool[: tokens // cfg.seq_len])
    rows = torch.cat(parts)
    return rows[torch.randperm(len(rows), generator=torch.Generator().manual_seed(cfg.seed))]


# ---------------------------------------------------------------------------- models


def _tokenizer() -> PreTrainedTokenizerBase:
    tok = AutoTokenizer.from_pretrained(BASE_MODEL[0], revision=BASE_MODEL[1])
    assert isinstance(tok, PreTrainedTokenizerBase)
    return tok


def _model_paths(cfg: Config) -> dict[str, tuple[str, str | None]]:
    """(path, revision) of each model: the two references and Instruct."""
    if not cfg.tiny:
        return {"base": BASE_MODEL, "base_s1": BASE_S1_MODEL, "instruct": INSTRUCT_MODEL}
    root = cfg.shared / "models"
    if not (root / "instruct").exists():
        _make_tiny_models(root)
    return {name: (str(root / name), None) for name in ("base", "base_s1", "instruct")}


def tiny_olmo3_config(sliding_window: int = 64, layer_types: list[str] | None = None) -> Any:
    """A 2-layer OLMo 3 config with the real vocab, YaRN and sliding-window settings."""
    from transformers import Olmo3Config

    kwargs: dict[str, Any] = dict(
        vocab_size=100_278,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=65_536,
        sliding_window=sliding_window,
        layer_types=layer_types or ["sliding_attention", "full_attention"],
        rope_theta=500_000,
        rope_scaling={
            "rope_type": "yarn",
            "factor": 8.0,
            "original_max_position_embeddings": 8192,
            "attention_factor": 1.2079441541679836,
            "beta_fast": 32,
            "beta_slow": 1,
        },
        pad_token_id=PAD_ID,
        eos_token_id=EOS_ID,
    )
    return Olmo3Config(**kwargs)


def _make_tiny_models(root: Path) -> None:
    """Save a random tiny OLMo 3 as 'base', and noisy copies of it as 'base_s1' and 'instruct'."""
    from transformers import Olmo3ForCausalLM

    torch.manual_seed(0)
    model = Olmo3ForCausalLM(tiny_olmo3_config())
    model.save_pretrained(root / "base")
    for name in ("base_s1", "instruct"):
        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 0.05)
        model.save_pretrained(root / name)


def _load(cfg: Config, name: str, dtype: torch.dtype | None = None) -> Any:
    """Load a model with its own config unchanged (sliding window, YaRN).

    name is a reference, "instruct", or a full checkpoint ("tok_<n>") of the arm.
    """
    if name.startswith("tok_"):
        path, revision = str(cfg.arm_dir / "ckpt" / name), None
    else:
        path, revision = _model_paths(cfg)[name]
    auto: Any = AutoModelForCausalLM
    model = auto.from_pretrained(
        path, revision=revision, dtype=dtype or cfg.dtype, attn_implementation=cfg.attn
    )
    return model.to(cfg.device)


def _checkpoints(cfg: Config) -> list[Path]:
    return sorted((cfg.arm_dir / "ckpt").glob("tok_*"))


# ---------------------------------------------------------------------------- train


def train_loss(logits: torch.Tensor, ids: torch.Tensor, z_loss: float) -> torch.Tensor:
    """Next-token cross-entropy plus OLMo's z-loss, z_loss * mean(logsumexp(logits)^2).

    Args:
        logits: [batch, seq, vocab] logits for every position.
        ids: [batch, seq] token ids.
        z_loss: weight of the z-loss term.

    Returns:
        A scalar loss.
    """
    lg = logits[:, :-1].float().flatten(0, 1)
    ce = F.cross_entropy(lg, ids[:, 1:].flatten())
    return ce + z_loss * torch.logsumexp(lg, dim=-1).pow(2).mean()


def kl_base_loss(
    h: torch.Tensor,
    head: torch.nn.Module,
    h_base: torch.Tensor,
    head_base: torch.nn.Module,
    z_loss: float,
    chunk: int,
) -> torch.Tensor:
    """Mean per-token KL(p_base || p_model) over the full vocabulary, plus OLMo's z-loss.

    The oracle loss: the model learns the base model's whole predicted distribution at every
    position, not only the next token. Logits exist for `chunk` positions at a time, and each
    chunk is recomputed in the backward pass (activation checkpointing), so the full fp32
    logits of a sequence are never held in memory.

    Args:
        h: [n, hidden] last hidden states of the trained model.
        head: the trained model's output head.
        h_base: [n, hidden] last hidden states of the frozen base model.
        head_base: the base model's output head.
        z_loss: weight of z_loss * mean(logsumexp(logits)^2) on the trained model's logits.
        chunk: positions per chunk.

    Returns:
        A scalar loss.
    """
    from torch.utils.checkpoint import checkpoint

    def chunk_sum(h_c: torch.Tensor, hb_c: torch.Tensor) -> torch.Tensor:
        logits = head(h_c).float()
        with torch.no_grad():
            logq = F.log_softmax(head_base(hb_c).float(), dim=-1)
        kl = (logq.exp() * (logq - F.log_softmax(logits, dim=-1))).sum()
        return kl + z_loss * torch.logsumexp(logits, dim=-1).pow(2).sum()

    total = sum(
        checkpoint(chunk_sum, h[i : i + chunk], h_base[i : i + chunk], use_reentrant=False)
        for i in range(0, len(h), chunk)
    )
    return cast(torch.Tensor, total) / len(h)


def _body_and_head(model: Any) -> tuple[Any, Any]:
    """The transformer body (input ids -> last hidden states) and the output head of a model."""
    from peft import PeftModel

    inner = model.get_base_model() if isinstance(model, PeftModel) else model
    return inner.model, inner.lm_head


def _kl_base_step_loss(cfg: Config, model: Any, base: Any, ids: torch.Tensor) -> torch.Tensor:
    body, head = _body_and_head(model)
    h = body(input_ids=ids).last_hidden_state[:, :-1].flatten(0, 1)
    with torch.no_grad():
        body_b, head_b = _body_and_head(base)
        hb = body_b(input_ids=ids).last_hidden_state[:, :-1].flatten(0, 1)
    return kl_base_loss(h, head, hb, head_b, cfg.z_loss, cfg.kl_chunk_tokens)


def _train(cfg: Config) -> None:
    ckpt_dir = cfg.arm_dir / "ckpt"
    state_path = ckpt_dir / "state.pt"
    rows = _train_chunks(cfg)
    if cfg.batch_size % cfg.micro_batch:
        raise ValueError(f"batch_size {cfg.batch_size} is not a multiple of {cfg.micro_batch}")
    grad_accum = cfg.batch_size // cfg.micro_batch
    total_steps = min(len(rows) // cfg.batch_size, cfg.max_steps or len(rows))
    tokens_per_step = cfg.batch_size * cfg.seq_len
    save_every = max(1, round(cfg.save_every_tokens / tokens_per_step))
    _log.info("train: %d steps of %d tokens", total_steps, tokens_per_step)

    state = None
    if state_path.exists():  # mmap: the full-FT state is about 88 GB
        state = torch.load(state_path, map_location="cpu", weights_only=False, mmap=True)
    if state is not None and state["step"] >= total_steps:
        _log.info("train: finished before (%d steps), skipping", state["step"])
        return
    if state is None and _checkpoints(cfg):
        _log.warning("train: checkpoints exist but no resume state; starting again at step 0")

    full = cfg.method == "full"
    model, params = (_full_model if full else _lora_model)(cfg, state)
    base = None
    if cfg.loss == "kl_base":  # the oracle: the frozen true base gives the target distributions
        base = _load(cfg, cfg.kl_ref).eval().requires_grad_(False)
    start = 0 if state is None else state["step"]
    # Fused AdamW updates in place; the foreach version would need fp32 temporaries the size
    # of all parameters, which do not fit next to a full 7B model on one H200.
    fused = True if full and cfg.device == "cuda" else None
    opt = torch.optim.AdamW(
        params, lr=cfg.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=cfg.weight_decay,
        fused=fused,
    )  # fmt: skip
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, _lr_lambda(cfg.warmup_steps, total_steps, cfg.lr_schedule)
    )
    skipper = StepSkipper(cfg.skip_step_sigma) if cfg.skip_step_sigma else None
    if state is not None:
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        if skipper is not None:
            skipper.load_state_dict(state["skipper"])
        _log.info("train: resuming at step %d of %d", start, total_steps)
    del state

    model.train()
    t0, tok_seen, skipped = time.time(), 0, 0
    for step in range(start, total_steps):
        loss_sum = 0.0
        for m in range(grad_accum):
            first = step * cfg.batch_size + m * cfg.micro_batch
            ids = rows[first : first + cfg.micro_batch].long().to(cfg.device)
            # Full FT: fp32 weights, bf16 compute (OLMo-core uses FSDP param_dtype bf16).
            # No weight-cast cache: it would hold a 15 GB bf16 copy of the model.
            amp = torch.autocast(
                cfg.device, torch.bfloat16, enabled=full and cfg.device == "cuda",
                cache_enabled=False,
            )  # fmt: skip
            with amp:
                if base is None:
                    logits = model(input_ids=ids).logits
                    loss: Any = train_loss(logits, ids, cfg.z_loss) / grad_accum
                    del logits
                else:
                    loss = _kl_base_step_loss(cfg, model, base, ids) / grad_accum
            loss.backward()
            loss_sum += loss.item()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        if skipper is None or skipper.should_step(loss_sum, grad_norm):
            opt.step()
        else:
            skipped += 1
            _log.warning("train step %d: loss %.4f or grad norm %.3g is a spike; update skipped",
                         step + 1, loss_sum, grad_norm)  # fmt: skip
        sched.step()
        opt.zero_grad(set_to_none=True)
        tok_seen += tokens_per_step
        done = step + 1
        if done % 10 == 0 or done == total_steps:
            rate = tok_seen / (time.time() - t0)
            left = (total_steps - done) * tokens_per_step / rate / 60
            lr = sched.get_last_lr()[0]
            _log.info(
                "train step %d/%d loss %.4f grad norm %.3f lr %.2e %.0f tok/s, %.0f min left%s",
                done, total_steps, loss_sum, grad_norm, lr, rate, left, _peak_memory(cfg),
            )  # fmt: skip
        if done % save_every == 0 or done == total_steps:
            name = f"tok_{done * tokens_per_step:010d}"
            if full:
                _save_full(model, opt, sched, skipper, ckpt_dir / name, done, done == total_steps)
            else:
                model.save_pretrained(ckpt_dir / name)
                new_state = {"step": done, "adapter": str(ckpt_dir / name)}
                new_state |= {"opt": opt.state_dict(), "sched": sched.state_dict()}
                torch.save(new_state, state_path)
    rate = round(tok_seen / max(time.time() - t0, 1e-9), 1)

    def record(t: dict[str, Any]) -> None:
        t["train_tokens_per_second"] = rate
        t["train_skipped_steps"] = t.get("train_skipped_steps", 0) + skipped
        if cfg.device == "cuda":
            t["train_peak_memory_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)

    _update_json(cfg.arm_dir / "timings.json", record)


def _peak_memory(cfg: Config) -> str:
    if cfg.device != "cuda":
        return ""
    return f", peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"


def _lora_model(cfg: Config, state: dict[str, Any] | None) -> tuple[Any, list[torch.Tensor]]:
    """Instruct in cfg.dtype with a new LoRA adapter, or with the adapter of the resume state."""
    from peft import LoraConfig, PeftModel, get_peft_model

    model = _load(cfg, "instruct")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if state is None:
        lora = LoraConfig(
            r=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            target_modules=list(cfg.lora_targets),
            layers_to_transform=list(cfg.lora_layers) if cfg.lora_layers else None,
            layers_pattern="layers" if cfg.lora_layers else None,
        )
        model = get_peft_model(model, lora)
    else:
        model = PeftModel.from_pretrained(model, state["adapter"], is_trainable=True)
    model.print_trainable_parameters()
    return model, [p for p in model.parameters() if p.requires_grad]


def _full_model(cfg: Config, state: dict[str, Any] | None) -> tuple[Any, list[torch.Tensor]]:
    """Instruct with every parameter in fp32 and trainable, or the fp32 weights of the state.

    OLMo 3 7B does not tie its embeddings and LM head (tie_word_embeddings is false), so both
    are separate trainable matrices.
    """
    model = _load(cfg, "instruct", dtype=torch.float32)
    if state is not None:
        model.load_state_dict(state["model"])
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = list(model.parameters())
    for p in params:
        p.requires_grad_(True)
    _log.info("train: full fine-tuning of %d parameters in fp32", sum(p.numel() for p in params))
    return model, params


def _save_full(
    model: Any, opt: Any, sched: Any, skipper: StepSkipper | None, ckpt: Path, step: int,
    final: bool,
) -> None:  # fmt: skip
    """Save the model in bf16 to ckpt, and replace the resume state.

    The resume state holds the fp32 weights and the AdamW state (about 88 GB for OLMo 3 7B), so
    a resumed run continues exactly. To save disk, only the latest one is kept, and the old one
    is deleted first. A crash while saving therefore loses the state, and the run starts again
    at step 0. After the last step, the state keeps only the step count.
    """
    state_path = ckpt.parent / "state.pt"
    state_path.unlink(missing_ok=True)
    sd = {k: v.detach().to("cpu", torch.bfloat16) for k, v in model.state_dict().items()}
    partial = ckpt.with_name(f"partial_{ckpt.name}")  # so a crash leaves no broken tok_*
    shutil.rmtree(partial, ignore_errors=True)
    model.save_pretrained(partial, state_dict=sd)
    del sd
    shutil.rmtree(ckpt, ignore_errors=True)
    partial.replace(ckpt)
    state: dict[str, Any] = {"step": step}
    if not final:
        state |= {"model": model.state_dict(), "opt": opt.state_dict()}
        state |= {"sched": sched.state_dict()}
        state |= {"skipper": skipper.state_dict() if skipper else None}
    tmp = state_path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(state_path)


class StepSkipper:
    """Skip an optimizer update when the loss or the gradient norm spikes.

    The rule of OLMo-core's SkipStepAdamW (olmo_core/optim/skip_step_optimizer.py): skip when
    the loss or the grad norm is more than sigma standard deviations above the mean of the
    previous 128 steps. The check starts once 64 steps are recorded. A skipped step leaves the
    weights and the AdamW state unchanged; the learning-rate schedule still advances.
    """

    def __init__(self, sigma: float, window: int = 128) -> None:
        self.sigma = sigma
        self.window = window
        self.losses: list[float] = []
        self.grad_norms: list[float] = []

    def should_step(self, loss: float, grad_norm: float) -> bool:
        """Record this step's loss and grad norm; return False if the update should be skipped."""
        self.losses = (self.losses + [loss])[-(self.window + 1) :]
        self.grad_norms = (self.grad_norms + [grad_norm])[-(self.window + 1) :]
        if len(self.losses) < max(2, self.window // 2):
            return True
        return all(
            xs[-1] - statistics.mean(xs[:-1]) <= self.sigma * statistics.stdev(xs[:-1])
            for xs in (self.losses, self.grad_norms)
        )

    def state_dict(self) -> dict[str, list[float]]:
        return {"losses": self.losses, "grad_norms": self.grad_norms}

    def load_state_dict(self, state: dict[str, list[float]]) -> None:
        self.losses, self.grad_norms = list(state["losses"]), list(state["grad_norms"])


def _lr_lambda(warmup: int, total: int, schedule: str = "cosine") -> Callable[[int], float]:
    """Linear warmup, then cosine decay to 0, or a constant rate."""
    if schedule not in ("cosine", "constant"):
        raise ValueError(f"unknown learning-rate schedule {schedule!r}")

    def fn(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        if schedule == "constant":
            return 1.0
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return fn


# ---------------------------------------------------------------------------- eval


class TokenLosses(NamedTuple):
    """Per-token values, in nats."""

    nll: torch.Tensor
    kl: torch.Tensor


def token_losses(
    logits_model: torch.Tensor, logits_ref: torch.Tensor, targets: torch.Tensor
) -> TokenLosses:
    """Per-token NLL of the model and KL(ref || model) over the full vocabulary.

    Args:
        logits_model: [n, vocab] logits of the evaluated model.
        logits_ref: [n, vocab] logits of the reference model at the same positions.
        targets: [n] next-token ids.

    Returns:
        Two [n] tensors: NLL and KL, in nats.
    """
    logp = F.log_softmax(logits_model.float(), dim=-1)
    logq = F.log_softmax(logits_ref.float(), dim=-1)
    return _losses_from_logprobs(logp, logq, targets)


def _losses_from_logprobs(
    logp: torch.Tensor, logq: torch.Tensor, targets: torch.Tensor
) -> TokenLosses:
    nll = -logp.gather(-1, targets[:, None])[:, 0]
    kl = (logq.exp() * (logq - logp)).sum(-1)
    return TokenLosses(nll, kl)


def kl_temperatures(
    logp: torch.Tensor, logq: torch.Tensor, temps: tuple[float, ...]
) -> torch.Tensor:
    """KL(q || softmax(logits / T)) for each T, where logp = log_softmax(logits).

    Uses KL_T = sum(q log q) - sum(q log p) / T + logsumexp(log p / T), since log_softmax of
    logits / T equals logp / T - logsumexp(logp / T). So each T costs one logsumexp.

    Args:
        logp: [n, vocab] log-probabilities of the evaluated model at temperature 1.
        logq: [n, vocab] log-probabilities of the reference.
        temps: the temperatures.

    Returns:
        [len(temps), n] KL values in nats.
    """
    q = logq.exp()
    neg_entropy, cross = (q * logq).sum(-1), (q * logp).sum(-1)
    return torch.stack([neg_entropy - cross / t + torch.logsumexp(logp / t, -1) for t in temps])


def _t_key(t: float) -> str:
    return f"kl_base_t{t:g}"


def gap_closed(loss_instruct: float, loss_model: float, loss_ref: float) -> float:
    """Fraction of the Instruct-to-reference loss gap that a model closes.

    0 means no better than Instruct; 1 means as good as the reference.
    """
    gap = loss_instruct - loss_ref
    if gap == 0:
        raise ZeroDivisionError("Instruct and the reference have the same loss")
    return (loss_instruct - loss_model) / gap


Sums = dict[str, dict[str, float]]  # source -> sums of nll, n, kl_<ref>, each also "_late"


def _sum_keys() -> list[str]:
    keys = ["nll", "n"] + [f"kl_{r}" for r in REFS] + [_t_key(t) for t in TEMPS]
    return keys + [f"{k}_late" for k in keys]


def _result_path(cfg: Config, set_name: str, model: str) -> Path:
    root = cfg.shared if model in (*REFS, "instruct") else cfg.arm_dir
    return root / "results" / set_name / f"{model}.json"


def _has_result(cfg: Config, set_name: str, model: str) -> bool:
    """True if the result file exists and has every sum. Results of older code versions (for
    example the phase 1 shared results, without the temperature grid) are computed again."""
    res = _read_json(_result_path(cfg, set_name, model), None)
    return res is not None and set(_sum_keys()) <= set(res["all"])


def _evaluate(cfg: Config) -> None:
    """Evaluate the references, Instruct and all checkpoints of the arm on each eval set.

    For each batch, each reference model runs once. Its last hidden states are kept, and its
    head is applied again in chunks of tokens for each other model, so that full-vocab logits
    never exist for the whole batch. LoRA adapters all sit on one Instruct model. Full
    checkpoints are separate models, so they are evaluated in groups that fit on the GPU,
    and the references run again for each group.
    """
    names = ["instruct"] + [c.name for c in _checkpoints(cfg)]
    group = len(names) if cfg.method == "lora" else _FULL_EVAL_GROUP
    refs: dict[str, Any] = {}
    for g in range(0, len(names), group):
        members = names[g : g + group]
        todo = {
            s: [n for n in [*REFS, *members] if not _has_result(cfg, s, n)] for s in cfg.eval_sets
        }
        needed = [n for n in members if any(n in t for t in todo.values())]
        models: dict[str, _Forward] | None = None
        for set_name, set_todo in todo.items():
            if not set_todo:
                _log.info("eval %s %s: done before, skipping", set_name, members)
                continue
            data = torch.load(cfg.shared / "data" / f"eval_{set_name}.pt")
            if not refs:
                refs = {r: _load(cfg, r).eval() for r in REFS}
                _check_attention(cfg, refs["base"], data["chunks"][0])
            if models is None:
                models = _eval_models(cfg, needed)
            t0 = time.time()
            ref_fwd = {r: _forward(m) for r, m in refs.items()}
            run = {n: models[n] for n in set_todo if n not in REFS}
            sums = _eval_set(cfg, ref_fwd, run, data["chunks"], data["source"])
            secs = time.time() - t0
            n_tok = data["chunks"].numel()
            _log.info("eval %s: %d models x %d tokens in %.0f s",
                      set_name, len(REFS) + len(run), n_tok, secs)  # fmt: skip
            for name in set_todo:
                _write_json(_result_path(cfg, set_name, name), sums[name])
            rate = round(n_tok * (len(REFS) + len(run)) / secs, 1)

            def add_rate(t: dict[str, Any], key: str = set_name, value: float = rate) -> None:
                t.setdefault("eval_forward_tokens_per_second", {})[key] = value

            _update_json(cfg.arm_dir / "timings.json", add_rate)
        del models
        if cfg.device == "cuda":
            torch.cuda.empty_cache()


# A model for evaluation: input ids -> (output head, last hidden states without the last one).
_Forward = Callable[[torch.Tensor], tuple[Any, torch.Tensor]]


def _forward(model: Any) -> _Forward:
    def fn(ids: torch.Tensor) -> tuple[Any, torch.Tensor]:
        return model.lm_head, model.model(input_ids=ids).last_hidden_state[:, :-1]

    return fn


def _eval_models(cfg: Config, names: list[str]) -> dict[str, _Forward]:
    """Load Instruct and checkpoints by name: full checkpoints as models, LoRA as adapters."""
    from peft import PeftModel

    if not names:
        return {}
    if cfg.method == "full":
        return {n: _forward(_load(cfg, n).eval()) for n in names}
    inst = _load(cfg, "instruct").eval()
    adapters = [cfg.arm_dir / "ckpt" / n for n in names if n != "instruct"]
    if adapters:
        inst = PeftModel.from_pretrained(inst, adapters[0], adapter_name=adapters[0].name)
        for a in adapters[1:]:
            inst.load_adapter(a, adapter_name=a.name)

    def lora_fwd(name: str) -> _Forward:
        return lambda ids: (inst.get_output_embeddings(), _hidden(inst, name, ids))

    return {n: lora_fwd(n) for n in names}


@torch.no_grad()
def _check_attention(cfg: Config, model: Any, chunk: torch.Tensor) -> None:
    """Check that cfg.attn and eager attention give the same loss on one chunk.

    The real chunks (8192 tokens) are longer than the sliding window (4096), so this fails if
    one backend ignores the window.
    """
    ids = chunk[None].long().to(cfg.device)
    losses = {}
    for impl in (cfg.attn, "eager"):
        model.set_attn_implementation(impl)
        logits = model(input_ids=ids).logits[0, :-1].float()
        losses[impl] = F.cross_entropy(logits, ids[0, 1:]).item()
    model.set_attn_implementation(cfg.attn)
    diff = abs(losses[cfg.attn] - losses["eager"])
    _log.info("attention check: %s", losses)
    if diff > 1e-2:
        raise RuntimeError(f"{cfg.attn} and eager attention disagree by {diff:.3g} nats")


@torch.no_grad()
def _eval_set(
    cfg: Config,
    refs: dict[str, _Forward],
    models: dict[str, _Forward],
    chunks: torch.Tensor,
    sources: list[str],
) -> dict[str, Sums]:
    """Return per-source sums, plus 'all', for each reference and each model in models."""
    totals: dict[str, Sums] = {n: {} for n in [*refs, *models]}
    late = torch.arange(chunks.shape[1] - 1) >= cfg.skip_first
    for i in range(0, len(chunks), cfg.eval_batch):
        ids = chunks[i : i + cfg.eval_batch].long().to(cfg.device)
        tgt = ids[:, 1:]
        heads = {n: fwd(ids) for n, fwd in (refs | models).items()}
        losses = _batch_losses(heads, list(refs), tgt, cfg.kl_chunk_tokens)
        for name, values in losses.items():
            for row, src in enumerate(sources[i : i + cfg.eval_batch]):
                s = totals[name].setdefault(src, dict.fromkeys(_sum_keys(), 0.0))
                for key, v in values.items():
                    s[key] += v[row].sum().item()
                    s[f"{key}_late"] += v[row][late.to(v.device)].sum().item()
                s["n"] += tgt.shape[1]
                s["n_late"] += int(late.sum())
    for sums in totals.values():
        sums["all"] = {k: sum(s[k] for s in sums.values()) for k in _sum_keys()}
    return totals


def _batch_losses(
    heads: dict[str, tuple[Any, torch.Tensor]], refs: list[str], tgt: torch.Tensor, n: int
) -> dict[str, dict[str, torch.Tensor]]:
    """Per-token NLL and KL against each reference, for every model in heads.

    Args:
        heads: model name -> (output head, [batch, seq, hidden] last hidden states).
        refs: names in heads that are references; must include "base".
        tgt: [batch, seq] next-token ids.
        n: tokens per chunk; full-vocab log-probs exist for one chunk at a time.

    Returns:
        model name -> {"nll", "kl_<ref>", and "kl_base_t<T>" for each T in TEMPS: KL(base ||
        softmax(logits / T))}, each [batch, seq].
    """
    flat_t = tgt.flatten()
    out: dict[str, dict[str, list[torch.Tensor]]] = {m: {} for m in heads}
    for start in range(0, len(flat_t), n):
        sl = slice(start, start + n)

        def logprobs(m: str, sl: slice = sl) -> torch.Tensor:
            head, h = heads[m]
            return F.log_softmax(head(h.flatten(0, 1)[sl]).float(), dim=-1)

        logq = {r: logprobs(r) for r in refs}
        for m in heads:
            logp = logq[m] if m in logq else logprobs(m)
            for r in refs:
                tl = _losses_from_logprobs(logp, logq[r], flat_t[sl])
                out[m].setdefault(f"kl_{r}", []).append(tl.kl)
            out[m].setdefault("nll", []).append(tl.nll)
            for t, kl_t in zip(TEMPS, kl_temperatures(logp, logq["base"], TEMPS), strict=True):
                out[m].setdefault(_t_key(t), []).append(kl_t)
    return {m: {k: torch.cat(v).view(tgt.shape) for k, v in d.items()} for m, d in out.items()}


def _hidden(inst: Any, name: str, ids: torch.Tensor) -> torch.Tensor:
    """Last hidden states of Instruct (name 'instruct') or of Instruct plus one adapter."""
    from peft import PeftModel

    if not isinstance(inst, PeftModel):
        h: torch.Tensor = inst.model(input_ids=ids).last_hidden_state[:, :-1]
        return h
    if name == "instruct":
        ctx: Any = inst.disable_adapter()
    else:
        inst.set_adapter(name)
        ctx = nullcontext()
    body: Any = inst.get_base_model().model
    with ctx:
        h = body(input_ids=ids).last_hidden_state[:, :-1]
    return h


# ---------------------------------------------------------------------------- weights

_MODULES = _ATTN + _MLP
_SVD_K = 16


def _weight_files(cfg: Config, name: str) -> dict[str, Path]:
    """Map each tensor name of a model (or a full checkpoint) to the safetensors file with it."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    if name.startswith("tok_"):
        root = cfg.arm_dir / "ckpt" / name
    else:
        path, revision = _model_paths(cfg)[name]
        root = (
            Path(path)
            if cfg.tiny
            else Path(
                snapshot_download(
                    path, revision=revision, allow_patterns=["*.safetensors", "*.json"]
                )
            )
        )
    files: dict[str, Path] = {}
    for f in sorted(root.glob("*.safetensors")):
        with safe_open(str(f), framework="pt") as st:
            files |= dict.fromkeys(st.keys(), f)
    return files


def _matrix_names(files: dict[str, Path]) -> list[str]:
    """Linear weights of every layer, in layer order, then the embeddings and the LM head."""
    layered = [k for k in files if k.endswith(".weight") and k.split(".")[-2] in _MODULES]
    layered.sort(key=lambda k: (int(k.split(".")[2]), _MODULES.index(k.split(".")[-2])))
    return layered + [k for k in ("model.embed_tokens.weight", "lm_head.weight") if k in files]


def _read_tensor(files: dict[str, Path], key: str, device: str) -> torch.Tensor:
    from safetensors import safe_open

    with safe_open(str(files[key]), framework="pt", device="cpu") as st:
        t: torch.Tensor = st.get_tensor(key)
    return t.to(device=device, dtype=torch.float32)


class TopSVD(NamedTuple):
    """All singular values, and the top-k singular vectors, of a matrix."""

    s: torch.Tensor  # [min(m, n)], descending
    u: torch.Tensor  # [m, k]
    v: torch.Tensor  # [n, k]


def top_svd(x: torch.Tensor, k: int, dtype: torch.dtype = torch.float64) -> TopSVD:
    """Singular values and top-k singular vectors from the smaller Gram matrix, in dtype.

    This is much faster on a GPU than a full SVD of a 100278 x 4096 or 11008 x 4096 matrix.
    The Gram matrix squares the condition number, so in float64 singular values below about
    1e-8 of the largest are not accurate (about 3e-4 in float32); they do not matter for the
    energy-based statistics or the top-k vectors.
    """
    g = x.to(dtype)
    flip = g.shape[0] < g.shape[1]
    if flip:
        g = g.T
    evals, evecs = torch.linalg.eigh(g.T @ g)  # ascending
    s = evals.clamp_min(0).sqrt().flip(0)
    v = evecs.flip(1)[:, :k]
    u = (g @ v) / s[:k].clamp_min(1e-30)
    if flip:
        u, v = v, u
    return TopSVD(s.float(), u.float(), v.float())


class SpectrumStats(NamedTuple):
    """Summary of dW = W_instruct - W_base for one matrix."""

    fro: float  # ||dW||_F
    rel: float  # ||dW||_F / ||W_base||_F
    eff_rank: float  # exp(entropy of s / sum(s)), Roy and Vetterli (2007)
    rank50: int  # fewest singular directions that hold 50% of ||dW||_F^2
    rank90: int
    rank99: int
    top16_energy: float  # fraction of ||dW||_F^2 in the best rank-16 approximation


def delta_stats(s: torch.Tensor, w_base_fro: float) -> SpectrumStats:
    """Summarise the singular values s (descending) of dW.

    Args:
        s: singular values of dW, in descending order.
        w_base_fro: Frobenius norm of the base weight.

    Returns:
        The norms, effective ranks and rank-16 energy of dW.
    """
    energy = s.double().pow(2)
    total = energy.sum()
    cum = energy.cumsum(0) / total
    p = s.double() / s.double().sum()
    entropy = -(p[p > 0] * p[p > 0].log()).sum()

    def rank_for(q: float) -> int:
        return int((cum < q - 1e-12).sum().item()) + 1

    fro = float(total.sqrt())
    return SpectrumStats(
        fro, fro / w_base_fro, float(entropy.exp()), rank_for(0.5), rank_for(0.9),
        rank_for(0.99), float(cum[min(_SVD_K, len(s)) - 1]),
    )  # fmt: skip


def _weight_delta(cfg: Config) -> None:
    """Analysis A: the post-training change dW = W_instruct - W_base, one matrix at a time."""
    out = cfg.shared / "weights"
    if (out / "delta.json").exists():
        _log.info("weights: done before, skipping")
        return
    dev = cfg.device
    base, inst = _weight_files(cfg, "base"), _weight_files(cfg, "instruct")
    stats, spectra, top = {}, {}, {}
    for key in _matrix_names(base):
        w_base = _read_tensor(base, key, dev)
        dw = _read_tensor(inst, key, dev) - w_base
        if key.endswith((".q_proj.weight", ".down_proj.weight")):
            _log.info("weights: %s", key)
        s, u, v = top_svd(dw, _SVD_K)
        if key.startswith("model.layers."):
            top[key] = {"u": u.cpu(), "s": s[:_SVD_K].cpu(), "v": v.cpu()}
        spectra[key] = s.cpu()
        stats[key] = delta_stats(s, float(w_base.norm()))._asdict()
        del w_base, dw
    out.mkdir(parents=True, exist_ok=True)
    torch.save(spectra, out / "spectra.pt")
    torch.save(top, out / "top16.pt")
    _write_json(out / "delta.json", stats)


class LoraStats(NamedTuple):
    """How a LoRA update U relates to the post-training change dW for one matrix."""

    dw_fro2: float  # ||dW||^2
    resid_fro2: float  # ||dW + U||^2: distance of the reverted weight from the base, squared
    undone: float  # 1 - ||dW + U|| / ||dW||
    cosine: float  # cos(U, -dW), flattened
    overlap_left: float  # mean squared cosine of principal angles, top-k left subspaces
    overlap_right: float  # same for the right subspaces
    energy_col: float  # fraction of ||dW||^2 inside U's column space
    energy_row: float  # fraction of ||dW||^2 inside U's row space


def lora_stats(
    dw: torch.Tensor, b: torch.Tensor, a: torch.Tensor, scale: float,
    dw_u: torch.Tensor, dw_v: torch.Tensor,
) -> LoraStats:  # fmt: skip
    """Compare the LoRA update U = scale * b @ a with dW.

    Args:
        dw: [out, in] post-training change W_instruct - W_base.
        b: [out, r] LoRA B matrix.
        a: [r, in] LoRA A matrix.
        scale: LoRA scaling (alpha / r).
        dw_u: [out, k] top-k left singular vectors of dW.
        dw_v: [in, k] top-k right singular vectors of dW.

    Returns:
        Distances, alignment and subspace overlaps; see LoraStats.
    """
    u = scale * b @ a
    dw_fro2 = float(dw.pow(2).sum())
    resid = float((dw + u).pow(2).sum())
    cos = float(-(u * dw).sum() / (u.norm() * dw.norm()).clamp_min(1e-30))
    qb, rb = torch.linalg.qr(b)
    qa, ra = torch.linalg.qr(a.T)
    uc, _, vch = torch.linalg.svd(rb @ ra.T)
    left, right = qb @ uc, qa @ vch.T  # singular vectors of U (up to rank r)
    k = min(dw_u.shape[1], left.shape[1])
    overlap_l = float((left[:, :k].T @ dw_u[:, :k]).pow(2).sum() / k)
    overlap_r = float((right[:, :k].T @ dw_v[:, :k]).pow(2).sum() / k)
    return LoraStats(
        dw_fro2, resid, 1 - math.sqrt(resid / dw_fro2), cos, overlap_l, overlap_r,
        float((qb.T @ dw).pow(2).sum()) / dw_fro2, float((dw @ qa).pow(2).sum()) / dw_fro2,
    )  # fmt: skip


def _lora_weights(cfg: Config) -> None:
    """Analysis B: compare each saved LoRA update with the post-training change."""
    from safetensors.torch import load_file

    path = cfg.arm_dir / "lora_weights.json"
    adapters = _checkpoints(cfg)
    done = _read_json(path, {})
    todo = [a for a in adapters if a.name not in done]
    if not todo:
        return
    dev = cfg.device
    base, inst = _weight_files(cfg, "base"), _weight_files(cfg, "instruct")
    top = torch.load(cfg.shared / "weights" / "top16.pt")
    loras = {a.name: load_file(str(a / "adapter_model.safetensors")) for a in todo}
    acfg = _read_json(todo[0] / "adapter_config.json", None)
    scale = acfg["lora_alpha"] / acfg["r"]
    per: dict[str, dict[str, Any]] = {a.name: {} for a in todo}
    for key in [k for k in _matrix_names(base) if k.startswith("model.layers.")]:
        dw = _read_tensor(inst, key, dev) - _read_tensor(base, key, dev)
        lora_key = "base_model.model." + key.removesuffix(".weight")
        for name, sd in loras.items():
            if f"{lora_key}.lora_A.weight" not in sd:
                continue
            a = sd[f"{lora_key}.lora_A.weight"].to(dev, torch.float32)
            b = sd[f"{lora_key}.lora_B.weight"].to(dev, torch.float32)
            st = lora_stats(dw, b, a, scale, top[key]["u"].to(dev), top[key]["v"].to(dev))
            per[name][key] = st._asdict()
        for name in per:
            per[name].setdefault(key, {"dw_fro2": float(dw.pow(2).sum()), "untouched": True})
    for name, mats in per.items():
        d2 = sum(m["dw_fro2"] for m in mats.values())
        r2 = sum(m.get("resid_fro2", m["dw_fro2"]) for m in mats.values())
        adapted = [m for m in mats.values() if "untouched" not in m]
        done[name] = {
            "undone_all": 1 - math.sqrt(r2 / d2),
            "mean_cosine": statistics.mean(m["cosine"] for m in adapted),
            "mean_overlap_left": statistics.mean(m["overlap_left"] for m in adapted),
            "mean_overlap_right": statistics.mean(m["overlap_right"] for m in adapted),
            "mean_energy_col": statistics.mean(m["energy_col"] for m in adapted),
            "mean_energy_row": statistics.mean(m["energy_row"] for m in adapted),
            "matrices": mats,
        }
    _write_json(path, done)


class FullStats(NamedTuple):
    """How a full fine-tuning update U = W_ckpt - W_instruct relates to dW, for one matrix."""

    dw_fro2: float  # ||dW||^2
    resid_fro2: float  # ||dW + U||^2 = ||W_ckpt - W_base||^2
    undone: float  # 1 - ||W_ckpt - W_base|| / ||dW||
    dist_base: float  # ||W_ckpt - W_base|| / ||W_instruct - W_base||, i.e. 1 - undone
    u_rel: float  # ||U|| / ||dW||
    cosine: float  # cos(U, -dW), flattened
    overlap_left: float  # mean squared cosine of principal angles, top-k left subspaces
    overlap_right: float  # same for the right subspaces
    energy_col: float  # fraction of ||dW||^2 in the span of U's top-k left singular vectors
    energy_row: float  # same for U's top-k right singular vectors


def full_stats(dw: torch.Tensor, u: torch.Tensor, k: int = _SVD_K) -> FullStats:
    """Compare a full update U with dW; top-k subspaces come from float32 Gram matrices.

    Args:
        dw: [out, in] post-training change W_instruct - W_base.
        u: [out, in] training update W_ckpt - W_instruct.
        k: size of the singular subspaces to compare.

    Returns:
        Distances, alignment and subspace overlaps; see FullStats.
    """
    k = min(k, *dw.shape)
    dw_fro2 = float(dw.pow(2).sum())
    resid = float((dw + u).pow(2).sum())
    cos = float(-(u * dw).sum() / (u.norm() * dw.norm()).clamp_min(1e-30))
    _, dw_u, dw_v = top_svd(dw, k, torch.float32)
    _, uu, uv = top_svd(u, k, torch.float32)
    dist = math.sqrt(resid / dw_fro2)
    return FullStats(
        dw_fro2, resid, 1 - dist, dist, float(u.norm()) / math.sqrt(dw_fro2), cos,
        float((uu.T @ dw_u).pow(2).sum() / k), float((uv.T @ dw_v).pow(2).sum() / k),
        float((uu.T @ dw).pow(2).sum()) / dw_fro2, float((dw @ uv).pow(2).sum()) / dw_fro2,
    )  # fmt: skip


def _full_weights(cfg: Config) -> None:
    """Analysis B for full checkpoints: compare each U = W_ckpt - W_instruct with dW.

    Works on the GPU in float32, one matrix at a time, for every checkpoint of the arm (one
    or more). Covers every linear weight, the embeddings and the LM head.
    """
    path = cfg.arm_dir / "full_weights.json"
    done = _read_json(path, {})
    todo = [c.name for c in _checkpoints(cfg) if c.name not in done]
    if not todo:
        return
    dev = cfg.device
    base, inst = _weight_files(cfg, "base"), _weight_files(cfg, "instruct")
    ckpts = {n: _weight_files(cfg, n) for n in todo}
    per: dict[str, dict[str, Any]] = {n: {} for n in todo}
    for key in _matrix_names(base):
        w_inst = _read_tensor(inst, key, dev)
        dw = w_inst - _read_tensor(base, key, dev)
        for name, files in ckpts.items():
            u = _read_tensor(files, key, dev) - w_inst
            per[name][key] = full_stats(dw, u)._asdict()
            del u
        del w_inst, dw
    for name, mats in per.items():
        layered = [m for k, m in mats.items() if k.startswith("model.layers.")]
        d2 = sum(m["dw_fro2"] for m in layered)
        r2 = sum(m["resid_fro2"] for m in layered)
        done[name] = {
            "undone_all": 1 - math.sqrt(r2 / d2),
            **{f"mean_{f}": statistics.mean(m[f] for m in layered)
               for f in ("cosine", "overlap_left", "overlap_right", "energy_col", "energy_row")},
            "undone_embed_tokens": mats.get("model.embed_tokens.weight", {}).get("undone"),
            "undone_lm_head": mats.get("lm_head.weight", {}).get("undone"),
            "matrices": mats,
        }  # fmt: skip
    _write_json(path, done)


# ---------------------------------------------------------------------------- samples


class Prompt(NamedTuple):
    """One generation prompt. ids start with <|endoftext|> as a document start."""

    kind: str  # "chat" or "doc"
    text: str
    ids: list[int]


def _gen_prompts(cfg: Config, tok: PreTrainedTokenizerBase) -> list[Prompt]:
    lines = (_REPO_DIR / "prompts" / "chat_prompts.txt").read_text().splitlines()
    chats = [line for line in lines if line.strip()][: 4 if cfg.tiny else None]
    prompts = [
        Prompt("chat", t, [EOS_ID, *tok(t, add_special_tokens=False)["input_ids"]]) for t in chats
    ]
    for ids in torch.load(cfg.shared / "data" / "doc_prefixes.pt").tolist():
        prompts.append(Prompt("doc", str(tok.decode(ids)), [EOS_ID, *ids]))
    return prompts


def _samples(cfg: Config) -> None:
    """Sample completions from the references, Instruct and the last checkpoint."""
    from peft import PeftModel

    tok = _tokenizer()
    prompts = _gen_prompts(cfg, tok)
    final = _checkpoints(cfg)[-1]
    for name in [*REFS, "instruct", final.name]:
        path = _samples_path(cfg, name)
        if path.exists():
            continue
        if name == final.name and cfg.method == "lora":
            model = PeftModel.from_pretrained(_load(cfg, "instruct"), final).merge_and_unload()
        else:
            model = _load(cfg, name)
        t0 = time.time()
        rows = _generate(cfg, model.eval(), tok, prompts, seed=cfg.seed)
        _write_jsonl(path, rows)
        n_new = sum(r["n_tokens"] for r in rows)
        _log.info("samples %s: %d completions, %d tokens in %.0f s",
                  name, len(rows), n_new, time.time() - t0)  # fmt: skip
        del model
        if cfg.device == "cuda":
            torch.cuda.empty_cache()


def _samples_path(cfg: Config, name: str) -> Path:
    root = cfg.shared if name in (*REFS, "instruct") else cfg.arm_dir
    return root / "samples" / f"{name}.jsonl"


@torch.no_grad()
def _generate(
    cfg: Config, model: Any, tok: PreTrainedTokenizerBase, prompts: list[Prompt], seed: int
) -> list[dict[str, Any]]:
    """Sample cfg.gen_samples completions per prompt at temperature 1, stopping at EOS."""
    from transformers import GenerationConfig

    gen_cls: Any = GenerationConfig
    gen = gen_cls(
        do_sample=True,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        max_new_tokens=cfg.gen_max_new_tokens,
        eos_token_id=EOS_ID,
        pad_token_id=PAD_ID,
    )
    torch.manual_seed(seed)
    jobs = [(i, s) for i in range(len(prompts)) for s in range(cfg.gen_samples)]
    jobs.sort(key=lambda j: len(prompts[j[0]].ids))  # similar lengths, less padding
    rows = []
    for start in range(0, len(jobs), cfg.gen_batch):
        batch = jobs[start : start + cfg.gen_batch]
        width = max(len(prompts[i].ids) for i, _ in batch)
        ids = torch.full((len(batch), width), PAD_ID, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for row, (i, _) in enumerate(batch):  # left padding
            p = prompts[i].ids
            ids[row, width - len(p) :] = torch.tensor(p)
            mask[row, width - len(p) :] = 1
        out = model.generate(
            input_ids=ids.to(cfg.device), attention_mask=mask.to(cfg.device), generation_config=gen
        )
        for row, (i, s) in enumerate(batch):
            new = out[row, width:].tolist()
            hit_eos = EOS_ID in new
            new = new[: new.index(EOS_ID)] if hit_eos else [t for t in new if t != PAD_ID]
            rows.append({
                "kind": prompts[i].kind, "prompt_index": i, "prompt": prompts[i].text,
                "sample": s, "completion": tok.decode(new), "n_tokens": len(new),
                "hit_eos": hit_eos, "has_im_end": IM_END_ID in new, "token_ids": new,
            })  # fmt: skip
    return sorted(rows, key=lambda r: (r["prompt_index"], r["sample"]))


_ASSISTANT_RE = re.compile(
    r"\b(as an ai|i'?m an ai|i am an ai|ai assistant|language model|olmo|ai2|allen institute"
    r"|how can i (help|assist)|i'?m (happy|glad) to help|i'?d be (happy|glad) to)\b",
    re.IGNORECASE,
)


def sample_metrics(rows: list[dict[str, Any]], max_new_tokens: int) -> dict[str, float]:
    """Summary statistics of a list of completions (rows as written by the samples stage).

    Args:
        rows: completions, each with token_ids, completion, n_tokens, hit_eos and has_im_end.
        max_new_tokens: the generation limit.

    Returns:
        Mean and median length in tokens; the fraction that ended with EOS before the limit;
        distinct-1, 2 and 3 (unique n-grams / all n-grams, pooled over rows); the mean
        repetition rate (fraction of 4-grams that already occurred earlier in the same
        completion); the fraction that match an assistant-style pattern; the fraction that
        contain <|im_end|>.
    """
    lengths = [r["n_tokens"] for r in rows]
    out = {
        "mean_len": statistics.mean(lengths),
        "median_len": statistics.median(lengths),
        "eos_before_limit": statistics.mean(
            r["hit_eos"] and r["n_tokens"] < max_new_tokens for r in rows
        ),
        "repetition": statistics.mean(_repetition(r["token_ids"]) for r in rows),
        "assistant_like": statistics.mean(
            bool(_ASSISTANT_RE.search(r["completion"])) or r["has_im_end"] for r in rows
        ),
        "im_end": statistics.mean(r["has_im_end"] for r in rows),
    }
    for n in (1, 2, 3):
        grams = [tuple(r["token_ids"][i : i + n]) for r in rows
                 for i in range(len(r["token_ids"]) - n + 1)]  # fmt: skip
        out[f"distinct_{n}"] = len(set(grams)) / len(grams) if grams else 0.0
    return out


def _repetition(ids: list[int], n: int = 4) -> float:
    grams = [tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)]
    if not grams:
        return 0.0
    seen: set[tuple[int, ...]] = set()
    repeats = 0
    for g in grams:
        repeats += g in seen
        seen.add(g)
    return repeats / len(grams)


# ---------------------------------------------------------------------------- report


class ResultRow(NamedTuple):
    """One (eval set, source, model) result. Gap closed and KL are against each reference.

    best_t is the T in TEMPS with the lowest KL(base || softmax(logits / T)), and
    kl_base_best_t is that KL.
    """

    eval_set: str
    source: str
    model: str
    tokens_trained: int | None
    loss: float
    loss_late: float
    kl_base: float
    kl_base_s1: float
    gap_closed_base: float
    gap_closed_base_s1: float
    gap_closed_base_late: float
    best_t: float
    kl_base_best_t: float


def _gap(loss_instruct: float, loss_model: float, loss_ref: float) -> float:
    """gap_closed, or NaN (shown as 'nan' in the report) when the gap is exactly 0."""
    if loss_instruct == loss_ref:
        return math.nan
    return gap_closed(loss_instruct, loss_model, loss_ref)


def _collect_results(cfg: Config) -> list[ResultRow]:
    names = [*REFS, "instruct"] + [a.name for a in _checkpoints(cfg)]
    rows = []
    for set_name in cfg.eval_sets:
        res = {n: _read_json(_result_path(cfg, set_name, n), None) for n in names}
        for src in res["base"]:
            mean = {n: _means(r[src]) for n, r in res.items()}
            i, b, s1 = mean["instruct"], mean["base"], mean["base_s1"]
            for name, m in mean.items():
                tokens = int(name.removeprefix("tok_")) if name.startswith("tok_") else None
                best_t = min(TEMPS, key=lambda t: m[_t_key(t)])
                rows.append(ResultRow(
                    set_name, src, name, 0 if name == "instruct" else tokens,
                    m["nll"], m["nll_late"], m["kl_base"], m["kl_base_s1"],
                    _gap(i["nll"], m["nll"], b["nll"]),
                    _gap(i["nll"], m["nll"], s1["nll"]),
                    _gap(i["nll_late"], m["nll_late"], b["nll_late"]),
                    best_t, m[_t_key(best_t)],
                ))  # fmt: skip
    return rows


def _means(s: dict[str, float]) -> dict[str, float]:
    """Per-token means from sums; '_late' sums are divided by the '_late' token count."""
    return {
        k: s[k] / s["n_late" if k.endswith("_late") else "n"]
        for k in _sum_keys()
        if k not in ("n", "n_late")
    }


def _report(cfg: Config) -> None:
    rows = _collect_results(cfg)
    with open(cfg.arm_dir / "results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(ResultRow._fields)
        writer.writerows(rows)
    gen_models = [*REFS, "instruct", _checkpoints(cfg)[-1].name]
    samples = {n: _read_jsonl(_samples_path(cfg, n)) for n in gen_models}
    gen_metrics = {
        n: {kind: sample_metrics([r for r in rs if r["kind"] == kind], cfg.gen_max_new_tokens)
            for kind in ("chat", "doc")}
        for n, rs in samples.items()
    }  # fmt: skip
    timings = _read_json(cfg.arm_dir / "timings.json", {})
    results = {
        "config": {k: str(v) for k, v in dataclasses.asdict(cfg).items()},
        "results": [r._asdict() for r in rows],
        "sample_metrics": gen_metrics,
        "timings": timings,
    }
    _write_json(cfg.arm_dir / "results.json", results)
    png = cfg.arm_dir / "gap_closed.png"
    _plot([r for r in rows if r.source == "all"], cfg.eval_sets, png)
    (cfg.arm_dir / "samples.html").write_text(_samples_html(samples))
    (cfg.arm_dir / "report.html").write_text(_html(cfg, rows, gen_metrics, timings, png))
    _log.info("report: wrote %s", cfg.arm_dir / "report.html")


def _plot(rows: list[ResultRow], eval_sets: list[str], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for k, set_name in enumerate(eval_sets):
        pts = sorted(
            (r.tokens_trained / 1e6, r) for r in rows
            if r.eval_set == set_name and r.tokens_trained is not None
        )  # fmt: skip
        xs, color = [p[0] for p in pts], f"C{k}"
        ax1.plot(xs, [p[1].gap_closed_base for p in pts], "o-", c=color, label=set_name)
        ax1.plot(xs, [p[1].gap_closed_base_s1 for p in pts], "s--", c=color, alpha=0.6)
        ax2.plot(xs, [p[1].kl_base for p in pts], "o-", c=color, label=set_name)
        ax2.plot(xs, [p[1].kl_base_s1 for p in pts], "s--", c=color, alpha=0.6)
    ax1.axhline(1.0, color="grey", lw=0.8, ls=":")
    ax1.set(xlabel="tokens trained (millions)", ylabel="gap closed")
    ax1.set_title("Loss gap closed (solid: final base; dashed: stage-1 base)", fontsize=10)
    ax2.set(xlabel="tokens trained (millions)", ylabel="nats per token", yscale="log")
    ax2.set_title("KL(reference || model) (solid: final base; dashed: stage-1)", fontsize=10)
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _samples_html(samples: dict[str, list[dict[str, Any]]]) -> str:
    """Side-by-side table: one row per prompt, one column per model, first sample only."""
    names = list(samples)
    first = {n: {r["prompt_index"]: r for r in rs if r["sample"] == 0} for n, rs in samples.items()}
    head = "".join(f"<th>{html.escape(n)}</th>" for n in names)
    body = []
    for idx, r0 in sorted(first[names[0]].items()):
        cells = []
        for n in names:
            r = first[n][idx]
            end = " [EOS]" if r["hit_eos"] else " [limit]"
            cells.append(f"<td><pre>{html.escape(r['completion'])}{end}</pre></td>")
        prompt = f"<td><b>{r0['kind']}</b><pre>{html.escape(r0['prompt'])}</pre></td>"
        body.append(f"<tr>{prompt}{''.join(cells)}</tr>")
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Samples</title>
<style>body{{font-family:sans-serif}}td{{vertical-align:top;border:1px solid #ccc;
max-width:28em}}pre{{white-space:pre-wrap;font-size:80%;max-height:24em;overflow:auto}}
table{{border-collapse:collapse}}</style></head><body>
<h1>Completions without a chat template</h1>
<p>Each prompt starts with &lt;|endoftext|&gt; as a document start. Temperature 1.0. One
sample per prompt and model is shown; the jsonl files have all samples. [EOS] means the model
ended the document; [limit] means it hit the token limit.</p>
<table><tr><th>prompt</th>{head}</tr>{"".join(body)}</table></body></html>
"""


def _png_b64(fig: Any) -> str:
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=110)
    return base64.b64encode(buf.getvalue()).decode()


def _weights_html(cfg: Config, rows: list[ResultRow]) -> str:
    """Report section for analysis A (dW) and analysis B (LoRA updates vs dW)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    delta = _read_json(cfg.shared / "weights" / "delta.json", {})
    layered = {k: v for k, v in delta.items() if k.startswith("model.layers.")}
    n_layers = 1 + max(int(k.split(".")[2]) for k in layered)
    fields = [("rel", "||dW|| / ||W_base||"), ("eff_rank", "effective rank"),
              ("top16_energy", "energy in best rank 16")]  # fmt: skip
    fig, axes = plt.subplots(1, 3, figsize=(13, 0.25 * n_layers + 2))
    for ax, (field, title) in zip(axes, fields, strict=True):
        grid = np.full((n_layers, len(_MODULES)), np.nan)
        for k, v in layered.items():
            grid[int(k.split(".")[2]), _MODULES.index(k.split(".")[-2])] = v[field]
        im = ax.imshow(grid, aspect="auto", cmap="viridis")
        ax.set(xticks=range(len(_MODULES)), yticks=range(0, n_layers, 2), ylabel="layer")
        ax.set_xticklabels([m.removesuffix("_proj") for m in _MODULES])
        ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax)
    heat = _png_b64(fig)
    plt.close(fig)

    total = sum(v["fro"] ** 2 for v in layered.values())
    top16 = sum(v["fro"] ** 2 * v["top16_energy"] for v in layered.values()) / total
    mod_rows = []
    for mod in _MODULES:
        vs = [v for k, v in layered.items() if k.split(".")[-2] == mod]
        mod_rows.append(
            f"<tr><td>{mod}</td><td>{sum(v['fro'] ** 2 for v in vs) / total:.1%}</td>"
            f"<td>{statistics.mean(v['rel'] for v in vs):.4f}</td>"
            f"<td>{statistics.median(v['eff_rank'] for v in vs):.0f}</td>"
            + "".join(f"<td>{statistics.median(v[f'rank{q}'] for v in vs):.0f}</td>"
                      for q in (50, 90, 99))
            + f"<td>{statistics.mean(v['top16_energy'] for v in vs):.1%}</td></tr>"
        )  # fmt: skip
    for key in ("model.embed_tokens.weight", "lm_head.weight"):
        if key in delta:
            v = delta[key]
            mod_rows.append(
                f"<tr><td>{key.split('.')[-2]}</td><td>(separate)</td><td>{v['rel']:.4f}</td>"
                f"<td>{v['eff_rank']:.0f}</td><td>{v['rank50']}</td><td>{v['rank90']}</td>"
                f"<td>{v['rank99']}</td><td>{v['top16_energy']:.1%}</td></tr>"
            )
    rank50 = statistics.median(v["rank50"] for v in layered.values())
    section_a = f"""<h2>Weight space A: the post-training change dW = W_Instruct &minus; W_base</h2>
<p>For each weight matrix, dW is the Instruct weight minus the final base weight. A rank-16
update on every layer matrix could capture at most <b>{top16:.1%}</b> of the total
||dW||<sub>F</sub><sup>2</sup> (the best rank-16 approximation of each matrix, pooled). The
median matrix needs rank {rank50:.0f} for 50% of its ||dW||<sub>F</sub><sup>2</sup>. So a
rank-16 LoRA {"can" if top16 >= 0.5 else "cannot"} reproduce most of dW in weight space. That
alone does not decide the rank: a LoRA may recover the base model's loss without undoing dW
(see part B). The "share" column shows where the change is concentrated, which suggests where
LoRA placement matters most.</p>
<img src="data:image/png;base64,{heat}" style="width:100%">
<table><tr><th>module</th><th>share of ||dW||&sup2;</th><th>mean relative norm</th>
<th>median effective rank</th><th>median rank 50%</th><th>median rank 90%</th>
<th>median rank 99%</th><th>mean energy in rank 16</th></tr>{"".join(mod_rows)}</table>
<p>Effective rank: exp of the entropy of the normalised singular values (Roy and Vetterli,
2007). Rank q%: the fewest singular directions that hold q% of ||dW||<sub>F</sub><sup>2</sup>.
Full spectra: shared/weights/spectra.pt.</p>"""

    full = cfg.method == "full"
    lora = _read_json(cfg.arm_dir / f"{cfg.method}_weights.json", {})
    if not lora:
        return section_a
    first = cfg.eval_sets[0]
    gap = {r.model: r.gap_closed_base for r in rows if r.source == "all" and r.eval_set == first}
    names = sorted(lora)
    xs = [int(n.removeprefix("tok_")) / 1e6 for n in names]
    keys = [("undone_all", "fraction of dW undone"), ("mean_cosine", "cos(U, -dW)"),
            ("mean_overlap_left", "top-16 overlap, left"),
            ("mean_overlap_right", "top-16 overlap, right"),
            ("mean_energy_col", "dW energy in U column space"),
            ("mean_energy_row", "dW energy in U row space")]  # fmt: skip
    if full:
        keys = keys[:4] + [("mean_energy_col", "dW energy in U's top-16 left subspace"),
                           ("mean_energy_row", "dW energy in U's top-16 right subspace"),
                           ("undone_embed_tokens", "fraction undone, embeddings"),
                           ("undone_lm_head", "fraction undone, LM head")]  # fmt: skip
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for key, label in keys:
        ax.plot(xs, [lora[n][key] for n in names], "o-", label=label)
    ax.plot(xs, [gap[n] for n in names], "k*--", label=f"loss gap closed ({first})")
    ax.set(xlabel="tokens trained (millions)", ylabel="fraction")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    curves = _png_b64(fig)
    plt.close(fig)
    table = "".join(
        f"<tr><td>{n}</td>" + "".join(f"<td>{lora[n][k]:.4f}</td>" for k, _ in keys)
        + f"<td>{gap[n]:.3f}</td></tr>"
        for n in names
    )  # fmt: skip
    head = "".join(f"<th>{label}</th>" for _, label in keys)
    if full:
        text = """<h2>Weight space B: does full fine-tuning move the weights back?</h2>
<p>U = W_checkpoint &minus; W_Instruct is the training update of a matrix. <i>Fraction of dW
undone</i> = 1 &minus; ||W_checkpoint &minus; W_base|| / ||dW||, pooled over all layer
matrices; the distance to the base relative to Instruct's is 1 minus this. The embeddings and
the LM head are shown separately. The other columns average over layer matrices: the cosine
between U and &minus;dW (1 means U points exactly back to the base); the mean squared cosine
of the principal angles between the top-16 left (or right) singular subspaces of U and dW;
and the fraction of ||dW||&sup2; that lies in the span of U's top-16 left (or right) singular
vectors. Checkpoints are stored in bf16, so U includes bf16 rounding noise of about 0.1% of
each weight. Per-matrix values, including ||U|| / ||dW||: full_weights.json. If the loss gap
closes while these stay near 0, the model reaches base-like loss by a different route.</p>"""
    else:
        text = """<h2>Weight space B: does the LoRA update U move the weights back?</h2>
<p>U = (alpha / r) &middot; B A is the LoRA update of a matrix. <i>Fraction of dW undone</i> =
1 &minus; ||W_Instruct + U &minus; W_base|| / ||dW||, over all layer matrices (U = 0 where
there is no adapter). The other columns average over adapted matrices: the cosine between U
and &minus;dW (1 means U points exactly back to the base); the mean squared cosine of the
principal angles between the top-16 left (or right) singular subspaces of U and dW; and the
fraction of ||dW||&sup2; that lies in U's column (or row) space. If the loss gap closes while
these stay near 0, the reverted model reaches base-like loss by a different route.</p>"""
    return (
        section_a
        + text
        + f"""
<img src="data:image/png;base64,{curves}" style="width:100%">
<table><tr><th>checkpoint</th>{head}<th>gap closed ({first})</th></tr>{table}</table>"""
    )


_SET_NOTES = {
    "post_cutoff": "text written after 3 June 2025, so after the OLMo 3 data cutoff. No model "
    "can have seen it.",
    "paloma": "OLMo-core v3-small-ppl-validation (Paloma-style: c4_en, dolma_books, "
    "dolma_common-crawl, dolma_pes2o, dolma_reddit, dolma_stack (code), dolma_wiki, ice, "
    "m2d2_s2orc, pile, wikitext_103). <b>Possibly seen</b>: OLMo 3 was not decontaminated "
    "against it.",
    "dolma3": f"documents from held-out shards of the Dolma 3 pretraining mix ({DOLMA3[0]}). "
    "The base model may have seen them in pretraining.",
    "dolmino": f"documents from held-out shards of the Dolmino midtraining mix ({DOLMINO[0]}). "
    "The base model may have seen them in midtraining.",
}


def _html(
    cfg: Config,
    rows: list[ResultRow],
    gen_metrics: dict[str, dict[str, dict[str, float]]],
    timings: dict[str, Any],
    png: Path,
) -> str:
    what = "fine-tuned model" if cfg.method == "full" else "adapter"
    overall = [r for r in rows if r.source == "all"]
    last = max(r.tokens_trained or 0 for r in overall)
    by = {(r.eval_set, r.model): r for r in overall}
    final = {r.eval_set: r for r in overall if r.tokens_trained == last}
    summary = "".join(
        f"<li><b>{s}</b>: after {last / 1e6:.1f}M tokens, the {what} closes "
        f"{final[s].gap_closed_base:.0%} of the loss gap to the final base "
        f"({final[s].gap_closed_base_s1:.0%} of the gap to the stage-1 base). Loss "
        f"{by[s, 'instruct'].loss:.3f} &rarr; {final[s].loss:.3f} nats; final base "
        f"{by[s, 'base'].loss:.3f}; stage-1 base {by[s, 'base_s1'].loss:.3f}. KL(final base || "
        f"model) falls from {by[s, 'instruct'].kl_base:.3f} to {final[s].kl_base:.3f}; "
        f"KL(stage-1 base || model) from {by[s, 'instruct'].kl_base_s1:.3f} to "
        f"{final[s].kl_base_s1:.3f} nats per token. With the best temperature, KL(final base "
        f"|| model at T) is {by[s, 'instruct'].kl_base_best_t:.3f} for Instruct (T = "
        f"{by[s, 'instruct'].best_t:g}) and {final[s].kl_base_best_t:.3f} after training "
        f"(T = {final[s].best_t:g}).</li>"
        for s in cfg.eval_sets
    )
    table = "".join(
        f"<tr><td>{r.eval_set}</td><td>{r.source}</td><td>{r.model}</td>"
        f"<td>{'' if r.tokens_trained is None else r.tokens_trained}</td><td>{r.loss:.4f}</td>"
        f"<td>{r.kl_base:.4f}</td><td>{r.kl_base_s1:.4f}</td><td>{r.gap_closed_base:.3f}</td>"
        f"<td>{r.gap_closed_base_s1:.3f}</td><td>{r.gap_closed_base_late:.3f}</td>"
        f"<td>{r.best_t:g}</td><td>{r.kl_base_best_t:.4f}</td></tr>"
        for r in rows
        if r.source == "all" or r.model in (*REFS, "instruct") or r.tokens_trained == last
    )
    metric_names = list(next(iter(next(iter(gen_metrics.values())).values())))
    gen_rows = "".join(
        f"<tr><td>{m}</td><td>{kind}</td>"
        + "".join(f"<td>{v[k]:.3g}</td>" for k in metric_names)
        + "</tr>"
        for m, kinds in gen_metrics.items()
        for kind, v in kinds.items()
    )
    stage_secs = {k: sum(v) for k, v in timings.get("stage_seconds", {}).items()}
    total_h = sum(stage_secs.values()) / 3600
    img = base64.b64encode(png.read_bytes()).decode()
    arm_text = {
        "mix": f"{cfg.mix_dolma3_fraction:.0%} Dolma 3, the rest Dolmino",
        "dolma3": "Dolma 3 pretraining mix only",
        "dolmino": "Dolmino midtraining mix only",
        "fineweb": f"FineWeb only ({FINEWEB[0]}, {_SOURCE_DIRS['fineweb']})",
    }[cfg.arm]
    if cfg.loss == "kl_base":
        loss_text = (
            f"The training loss is the oracle loss: the mean per-token KL({cfg.kl_ref} || model) "
            "over the full vocabulary, with the true base model's predictions as the target, "
            f"plus z-loss (weight {cfg.z_loss:g})."
        )
    else:
        loss_text = (
            f"The training loss is cross-entropy plus z-loss (weight {cfg.z_loss:g}), as in "
            "OLMo 3 pretraining."
        )
    layers = "all layers" if cfg.lora_layers is None else f"layers {list(cfg.lora_layers)}"
    gpu, price = _GPU_PRICE[cfg.method]
    if cfg.method == "full":
        how = "by training all of its weights"
        method_text = (
            "Instruct after full fine-tuning for N tokens: every weight, including the "
            "embeddings and the LM head, in fp32 with bf16 compute, AdamW (betas 0.9, 0.95, "
            f"weight decay {cfg.weight_decay:g}). Checkpoints are saved in bf16."
        )
    else:
        how = "with a LoRA adapter"
        method_text = (
            f"Instruct plus a LoRA adapter after N training tokens. LoRA rank {cfg.lora_rank}, "
            f"alpha {cfg.lora_alpha}, on {', '.join(cfg.lora_targets)} in {layers}."
        )
    sets = "".join(f"<li><i>{s}</i>: {_SET_NOTES[s]}</li>" for s in cfg.eval_sets)
    tiny = "<p><b>This is a CPU test with a tiny random model. The numbers mean nothing.</b></p>"
    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>Base-model reversion, phase 1 ({cfg.arm_name})</title>
<style>body{{font-family:sans-serif;max-width:1000px;margin:2em auto;line-height:1.45}}
table{{border-collapse:collapse;font-size:85%}}
td,th{{border:1px solid #ccc;padding:2px 6px;text-align:right}}</style>
</head><body>
<h1>Base-model reversion, phase 1: run "{cfg.arm_name}"</h1>
{tiny if cfg.tiny else ""}
<h2>Summary</h2>
<p>We fine-tuned OLMo 3 7B Instruct {how} on pretraining text ({arm_text}). We
then measured how close its predictions came to two base models on held-out text: the final
base model, and the stage-1 base model from before midtraining.</p>
<ul>{summary}</ul>
<img src="data:image/png;base64,{img}" style="width:100%">
<h2>Definitions</h2>
<ul>
<li><b>Final base</b> ("base"): <code>{BASE_MODEL[0]}</code> at main, the model after
pretraining (stage 1), midtraining (stage 2) and long-context training (stage 3). Instruct was
post-trained from it.</li>
<li><b>Stage-1 base</b> ("base_s1"): the same repo at branch <code>stage1-step1413814</code>,
the last pretraining checkpoint before midtraining.</li>
<li><b>Instruct</b>: <code>{INSTRUCT_MODEL[0]}</code>, the final base after post-training
(SFT, DPO and RL).</li>
<li><b>Reverted model</b> ("tok_N"): {method_text} Learning rate {cfg.lr:g} with {cfg.warmup_steps}
warmup steps and {"cosine decay" if cfg.lr_schedule == "cosine" else "then a constant rate"};
{cfg.batch_size} sequences of {cfg.seq_len} tokens per step. The training text has the
pretraining format: each document is followed by <code>&lt;|endoftext|&gt;</code>, the
documents are joined, and the stream is cut into {cfg.seq_len}-token chunks. There is no chat
template and no BOS token. {loss_text}</li>
<li><b>Loss</b> (L): mean cross-entropy of the next token, in nats per token, over all
positions of the eval chunks. The eval chunks have the same format as the training chunks.</li>
<li><b>Gap closed</b> against a reference R = (L<sub>Instruct</sub> &minus; L<sub>model</sub>)
/ (L<sub>Instruct</sub> &minus; L<sub>R</sub>). 0 means no better than Instruct. 1 means as
good as R. <b>Late</b> uses only positions {cfg.skip_first} and later in each chunk, because
chunks start in the middle of documents.</li>
<li><b>KL(R || model)</b>: mean over tokens of &Sigma;<sub>v</sub> p<sub>R</sub>(v)
log(p<sub>R</sub>(v) / p<sub>model</sub>(v)), over the full vocabulary, in nats per token.
It is 0 when the model predicts exactly like R.</li>
<li><b>Best T</b>: the temperature T in {list(TEMPS)} with the lowest KL(final base ||
softmax(logits / T)), and that KL. If a model differs from the base mainly in how sharp its
predictions are, a T other than 1 removes most of the KL.</li>
<li><b>Eval sets</b> (the Dolma 3 and Dolmino sets come from shards that training did not
use): <ul>{sets}</ul></li>
</ul>
<h2>Numbers</h2>
<p>Rows with source "all" pool all sources of an eval set. Per-source rows are shown for the
references, Instruct and the last checkpoint; results.csv has every row.</p>
<table><tr><th>eval set</th><th>source</th><th>model</th><th>tokens trained</th><th>loss</th>
<th>KL vs base</th><th>KL vs stage-1</th><th>gap closed vs base</th>
<th>gap closed vs stage-1</th><th>gap closed vs base (late)</th><th>best T</th>
<th>KL vs base at best T</th></tr>{table}</table>
{_weights_html(cfg, rows)}
<h2>Completions without a chat template</h2>
<p>{len(_read_jsonl(_samples_path(cfg, "base")))} completions per model ({cfg.gen_samples} per
prompt, temperature 1.0, at most {cfg.gen_max_new_tokens} new tokens). Prompts start with
<code>&lt;|endoftext|&gt;</code>. "chat" prompts are short user messages such as "What is the
capital of France?"; "doc" prompts are the first {cfg.gen_prefix_tokens} tokens of held-out
Dolma 3 documents. Lengths are in tokens. <i>eos_before_limit</i>: fraction that ended the
document before the limit. <i>distinct_n</i>: unique n-grams / all n-grams. <i>repetition</i>:
fraction of 4-grams already seen earlier in the same completion. <i>assistant_like</i>:
fraction that mention being an AI, a language model, OLMo or Ai2, offer help, or contain
<code>&lt;|im_end|&gt;</code>. <i>im_end</i>: fraction that contain <code>&lt;|im_end|&gt;</code>.
Examples side by side: samples.html.</p>
<table><tr><th>model</th><th>prompts</th>{"".join(f"<th>{k}</th>" for k in metric_names)}</tr>
{gen_rows}</table>
<h2>Run time and cost</h2>
<p>Wall-clock per stage of this run (seconds): {stage_secs}. Total {total_h:.2f} h, or about
${total_h * price:.2f} at ${price:.2f} per {gpu}-hour. Training throughput:
{timings.get("train_tokens_per_second", "n/a")} tokens per second. Peak GPU memory in
training: {timings.get("train_peak_memory_gib", "n/a")} GiB. Skipped updates (loss or grad
norm spikes): {timings.get("train_skipped_steps", 0)}.</p>
</body></html>
"""


# ---------------------------------------------------------------------------- io


def _read_json(path: Path, default: Any) -> Any:
    return json.loads(path.read_text()) if path.exists() else default


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def _update_json(path: Path, fn: Callable[[dict[str, Any]], Any]) -> None:
    obj = _read_json(path, {})
    fn(obj)
    _write_json(path, obj)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    main()
