"""Score models on pre- and post-cutoff text, split by source, with loss and KL to the base.

Run on the GPU machine from the repo folder:
    uv run python report/score_cutoff.py --pre pre_cutoff.jsonl --post post_cutoff.jsonl \
        --lora <adapter dir> --full <ckpt dir> [--full <ckpt dir> ...] --out cutoff_scores.json
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = ("allenai/Olmo-3-1025-7B", "a81bae42db3975be1671e27b9c9a56da1a9f980f")
BASE_S1 = ("allenai/Olmo-3-1025-7B", "373bad25002f1624757a73235c5ca844c6375c25")
INSTRUCT = ("allenai/Olmo-3-7B-Instruct", "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc")
EOS_ID = 100_257
SEQ = 8192


def _chunks(path: Path, tok: AutoTokenizer) -> dict[str, torch.Tensor]:
    """Pack the documents of each source into 8,192-token chunks, each document followed by EOS."""
    by_src: dict[str, list[int]] = {}
    for line in path.open():
        row = json.loads(line)
        ids = tok(row["text"], add_special_tokens=False)["input_ids"]
        by_src.setdefault(row["source"], []).extend([*ids, EOS_ID])
    return {s: torch.tensor(ids[: len(ids) // SEQ * SEQ]).view(-1, SEQ) for s, ids in by_src.items()}


def _load(repo: str, rev: str | None = None) -> torch.nn.Module:
    m = AutoModelForCausalLM.from_pretrained(repo, revision=rev, dtype=torch.bfloat16, attn_implementation="sdpa")
    return m.cuda().eval()


@torch.no_grad()
def _score(model: torch.nn.Module, base: torch.nn.Module, chunks: torch.Tensor) -> dict[str, float]:
    nll = kl = 0.0
    n = 0
    for x in chunks:
        ids = x.long().cuda()[None]
        lp = F.log_softmax(model(input_ids=ids).logits[0, :-1].float(), -1)
        lb = F.log_softmax(base(input_ids=ids).logits[0, :-1].float(), -1)
        nll += -lp.gather(-1, ids[0, 1:, None]).sum().item()
        kl += (lb.exp() * (lb - lp)).sum().item()
        n += ids.shape[1] - 1
    return {"loss": nll / n, "kl_base": kl / n, "tokens": n}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pre", type=Path, required=True)
    p.add_argument("--post", type=Path, required=True)
    p.add_argument("--lora", type=Path, required=True)
    p.add_argument("--full", type=Path, action="append", default=[])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    tok = AutoTokenizer.from_pretrained(BASE[0], revision=BASE[1])
    sets = {f"{name}/{src}": c for name, path in (("pre", a.pre), ("post", a.post)) for src, c in _chunks(path, tok).items()}
    print({k: tuple(v.shape) for k, v in sets.items()}, flush=True)
    base = _load(*BASE)
    out: dict[str, dict[str, dict[str, float]]] = {"base": {k: _score(base, base, c) for k, c in sets.items()}}
    print("base", out["base"], flush=True)

    def run(name: str, model: torch.nn.Module) -> None:
        out[name] = {k: _score(model, base, c) for k, c in sets.items()}
        print(name, out[name], flush=True)
        a.out.write_text(json.dumps(out, indent=1))

    run("base_s1", _load(*BASE_S1))
    torch.cuda.empty_cache()
    inst = _load(*INSTRUCT)
    run("instruct", inst)
    from peft import PeftModel

    run("lora_20M", PeftModel.from_pretrained(inst, str(a.lora)).merge_and_unload())
    del inst
    torch.cuda.empty_cache()
    for path in a.full:
        run(f"full_{int(path.name[4:]) / 1e6:.0f}M", _load(str(path)))
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
