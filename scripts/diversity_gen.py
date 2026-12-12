"""Sample 16 completions per chat prompt from each model, for a per-prompt diversity measure (GPU).

Models: base, base_s1, instruct, and Instruct plus each LoRA adapter in ADAPTERS_DIR/<name>/.
Writes OUT_DIR/<name>.jsonl in the format of the samples stage, and skips models whose file
exists. The models download to OUT_DIR/shared/models/. Then run scripts/diversity_metrics.py.

Usage (from the repo root; "-m" puts the root on the import path, for reversion.py):
    uv run python -m scripts.diversity_gen ADAPTERS_DIR OUT_DIR
"""

import sys
import time
from pathlib import Path

import torch
from peft import PeftModel

import reversion as R


def main() -> None:
    adapters, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    cfg = R.Config(out=out, gen_samples=16, gen_batch=128)
    tok = R._tokenizer()
    lines = (R._REPO_DIR / "prompts" / "chat_prompts.txt").read_text().splitlines()
    prompts = [
        R.Prompt("chat", t, [R.EOS_ID, *tok(t, add_special_tokens=False)["input_ids"]])
        for t in lines
        if t.strip()
    ]
    names = ["base", "base_s1", "instruct", *sorted(p.name for p in adapters.iterdir())]
    for name in names:
        path = out / f"{name}.jsonl"
        if path.exists():
            continue
        if name in ("base", "base_s1", "instruct"):
            model = R._load(cfg, name)
        else:
            instruct = R._load(cfg, "instruct")
            model = PeftModel.from_pretrained(instruct, adapters / name).merge_and_unload()
        t0 = time.time()
        rows = R._generate(cfg, model.eval(), tok, prompts, seed=0)
        R._write_jsonl(path, rows)
        print(f"{name}: {len(rows)} completions in {time.time() - t0:.0f} s", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
