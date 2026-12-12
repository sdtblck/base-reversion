"""KL(base || model) on chat-style prompts, scored on the base's own completions (GPU).

Each sequence is <|endoftext|> + chat prompt + one base completion (+ <|endoftext|> if the base
stopped). The KL is the mean over the completion positions, so it asks: given chat-like text,
does the model predict what the midtrain base predicts? Models: the pretrain base, Instruct,
Instruct plus each LoRA adapter in <adapters dir>/<name>/, and each full checkpoint. A full
checkpoint at runs/main/<arm>/ckpt/tok_<n> is reported as <arm>.

Usage (from the repo root, after the samples stage has written runs/main/shared/samples/):
    uv run python scripts/chat_kl.py runs/main/shared/samples/base.jsonl ADAPTERS_DIR out.json \
        [runs/main/<arm>/ckpt/tok_<n> ...]

ADAPTERS_DIR holds one folder (or symlink) per adapter, for example
ADAPTERS_DIR/dolma3-lm-20m -> runs/main/dolma3/ckpt/tok_0019988480. results/chat_kl.json is the
output for the runs in the write-up.
"""

import json
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

_BASE = ("allenai/Olmo-3-1025-7B", "a81bae42db3975be1671e27b9c9a56da1a9f980f")
_BASE_S1 = ("allenai/Olmo-3-1025-7B", "373bad25002f1624757a73235c5ca844c6375c25")
_INSTRUCT = ("allenai/Olmo-3-7B-Instruct", "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc")
_EOS_ID, _PAD_ID, _BATCH = 100_257, 100_277, 8


def _load(path: str, revision: str | None = None) -> Any:
    return (
        AutoModelForCausalLM.from_pretrained(
            path, revision=revision, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to("cuda")
        .eval()
    )


def _sequences(path: Path) -> list[tuple[int, list[int], int]]:
    """(prompt index, token ids, index of the first completion token) for each chat sample."""
    tok = AutoTokenizer.from_pretrained(_BASE[0], revision=_BASE[1])
    out = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r["kind"] != "chat":
            continue
        prompt = [_EOS_ID, *tok(r["prompt"], add_special_tokens=False)["input_ids"]]
        done = [_EOS_ID] if r["hit_eos"] else []
        out.append((r["prompt_index"], prompt + r["token_ids"] + done, len(prompt)))
    return out


def _batches(
    seqs: list[tuple[int, list[int], int]],
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Right-padded ids, attention mask, and a mask of the positions that predict the completion."""
    out = []
    for s in range(0, len(seqs), _BATCH):
        chunk = seqs[s : s + _BATCH]
        width = max(len(ids) for _, ids, _ in chunk)
        ids = torch.full((len(chunk), width), _PAD_ID)
        att, score = torch.zeros_like(ids), torch.zeros(len(chunk), width - 1, dtype=torch.bool)
        for row, (_, x, start) in enumerate(chunk):
            ids[row, : len(x)], att[row, : len(x)] = torch.tensor(x), 1
            score[row, start - 1 : len(x) - 1] = True  # logits at t predict token t + 1
        out.append((ids.cuda(), att.cuda(), score.cuda()))
    return out


@torch.no_grad()
def _kl(base: Any, model: Any, batches: list[Any], seqs: list[Any]) -> dict[str, Any]:
    """Token-weighted mean KL, and its standard error over prompts."""
    per_seq = []
    for ids, att, score in batches:
        logq = F.log_softmax(base(input_ids=ids, attention_mask=att).logits[:, :-1].float(), -1)
        logp = F.log_softmax(model(input_ids=ids, attention_mask=att).logits[:, :-1].float(), -1)
        kl = (logq.exp() * (logq - logp)).sum(-1)
        per_seq += [(kl[r][score[r]].sum().item(), score[r].sum().item()) for r in range(len(ids))]
        del logq, logp, kl
    by_prompt: dict[int, list[float]] = {}
    for (p, _, _), (s, n) in zip(seqs, per_seq, strict=True):
        by_prompt.setdefault(p, []).append(s / n)
    means = torch.tensor([sum(v) / len(v) for v in by_prompt.values()])
    total = sum(s for s, _ in per_seq) / sum(n for _, n in per_seq)
    return {
        "kl": total,
        "kl_prompt_mean": means.mean().item(),
        "se": (means.std() / len(means) ** 0.5).item(),
        "tokens": sum(n for _, n in per_seq),
    }


def main() -> None:
    samples, adapters, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    fulls = [Path(p) for p in sys.argv[4:]]
    seqs = _sequences(samples)
    batches = _batches(seqs)
    base = _load(*_BASE)
    res: dict[str, Any] = {}
    other = _load(*_BASE_S1)
    res["base_s1"] = _kl(base, other, batches, seqs)
    del other
    inst = _load(*_INSTRUCT)
    res["instruct"] = _kl(base, inst, batches, seqs)
    names = sorted(d.name for d in adapters.iterdir() if (d / "adapter_config.json").exists())
    if names:
        peft = PeftModel.from_pretrained(inst, adapters / names[0], adapter_name=names[0])
        for n in names[1:]:
            peft.load_adapter(adapters / n, adapter_name=n)
        for n in names:
            peft.set_adapter(n)
            res[n] = _kl(base, peft, batches, seqs)
            print(n, res[n], flush=True)
        del peft
    del inst
    torch.cuda.empty_cache()
    for f in fulls:
        m = _load(str(f))
        res[f.parent.parent.name] = _kl(base, m, batches, seqs)
        del m
        torch.cuda.empty_cache()
    k_inst = res["instruct"]["kl"]
    for v in res.values():
        v["gap_closed"] = (k_inst - v["kl"]) / k_inst
    out.write_text(json.dumps(res, indent=1))
    for n, v in res.items():
        print(f"{n:28s} KL {v['kl']:.4f} (se {v['se']:.4f})  gap closed {v['gap_closed']:6.1%}")


if __name__ == "__main__":
    main()
