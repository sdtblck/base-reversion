"""Compare a reversion update with the post-training change, against both bases (GPU).

U = W_reverted - W_instruct. For each base (mid: midtrain base, pre: pretrain base),
dW = W_instruct - W_base. For each matrix, the script writes:
    undone = 1 - |dW + U| / |dW|, cosine = cos(U, -dW), rel_u = |U| / |dW|.

Usage (from the repo root):
    uv run python scripts/weights_vs_refs.py lora runs/main/dolma3/ckpt/tok_0019988480 out.json
    uv run python scripts/weights_vs_refs.py full runs/main/<arm>/ckpt/tok_<n> out.json

The first argument is "lora" for a LoRA adapter folder, or "full" for a full checkpoint folder.
"""

import json
import sys
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file

_MODELS = {
    "mid": ("allenai/Olmo-3-1025-7B", "a81bae42db3975be1671e27b9c9a56da1a9f980f"),
    "pre": ("allenai/Olmo-3-1025-7B", "373bad25002f1624757a73235c5ca844c6375c25"),
    "inst": ("allenai/Olmo-3-7B-Instruct", "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc"),
}
_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _index(root: Path) -> dict[str, str]:
    """Map each tensor name to the safetensors file that holds it."""
    out: dict[str, str] = {}
    for f in sorted(root.glob("*.safetensors")):
        with safe_open(str(f), framework="pt") as st:
            out |= dict.fromkeys(st.keys(), str(f))
    return out


def _read(files: dict[str, str], key: str) -> torch.Tensor:
    with safe_open(files[key], framework="pt", device="cuda") as st:
        return st.get_tensor(key).to(torch.float32)


def main() -> None:
    kind, path, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    if kind not in ("lora", "full"):
        raise ValueError(f"first argument must be 'lora' or 'full', not {kind!r}")
    files = {
        name: _index(
            Path(snapshot_download(repo, revision=rev, allow_patterns=["*.safetensors", "*.json"]))
        )
        for name, (repo, rev) in _MODELS.items()
    }
    keys = [k for k in files["inst"] if k.endswith(".weight") and k.split(".")[-2] in _MODULES]
    if kind == "lora":
        adapter = load_file(str(path / "adapter_model.safetensors"))
        sd = {k: v.cuda().float() for k, v in adapter.items()}
        cfg = json.loads((path / "adapter_config.json").read_text())
        scale = cfg["lora_alpha"] / cfg["r"]
    else:
        ft = _index(path)
    res: dict[str, dict[str, Any]] = {}
    for key in keys:
        w_inst = _read(files["inst"], key)
        if kind == "lora":
            lk = "base_model.model." + key.removesuffix(".weight")
            if f"{lk}.lora_A.weight" not in sd:
                continue
            u = scale * sd[f"{lk}.lora_B.weight"] @ sd[f"{lk}.lora_A.weight"]
        else:
            u = _read(ft, key) - w_inst
        row = {}
        for ref in ("mid", "pre"):
            dw = w_inst - _read(files[ref], key)
            row[ref] = {
                "undone": float(1 - (dw + u).norm() / dw.norm()),
                "cosine": float(-(u * dw).sum() / (u.norm() * dw.norm()).clamp_min(1e-30)),
                "rel_u": float(u.norm() / dw.norm()),
            }
        res[key] = row
    out.write_text(json.dumps(res))
    for ref in ("mid", "pre"):
        und = torch.tensor([r[ref]["undone"] for r in res.values()])
        cos = torch.tensor([r[ref]["cosine"] for r in res.values()])
        print(
            f"{ref}: n={len(und)} undone median {und.median():.5f} min {und.min():.5f} "
            f"max {und.max():.5f}; cosine median {cos.median():.5f} max {cos.max():.5f}"
        )


if __name__ == "__main__":
    main()
