"""Per-prompt diversity of the 16 samples per chat prompt that scripts/diversity_gen.py writes.

For each prompt, the script uses each sample's first 128 tokens, so that length differences
matter less. It computes distinct-3 (unique 3-grams / all 3-grams over the prompt's samples) and
the mean pairwise Jaccard similarity of the samples' 3-gram sets. It prints the mean of each over
the prompts, for each model.

Usage (from the repo root):
    uv run python scripts/diversity_metrics.py OUT_DIR
"""

import itertools
import json
import statistics
import sys
from pathlib import Path

_N, _CUT = 3, 128


def _grams(ids: list[int]) -> list[tuple[int, ...]]:
    ids = ids[:_CUT]
    return [tuple(ids[i : i + _N]) for i in range(len(ids) - _N + 1)]


def main() -> None:
    for path in sorted(Path(sys.argv[1]).glob("*.jsonl")):
        by_prompt: dict[int, list[list[tuple[int, ...]]]] = {}
        for line in path.read_text().splitlines():
            r = json.loads(line)
            by_prompt.setdefault(r["prompt_index"], []).append(_grams(r["token_ids"]))
        dist, jac = [], []
        for gs in by_prompt.values():
            flat = [g for s in gs for g in s]
            if flat:
                dist.append(len(set(flat)) / len(flat))
            sets = [set(s) for s in gs if s]
            pairs = [len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2)]
            if pairs:
                jac.append(statistics.mean(pairs))
        print(
            f"{path.stem:16s} prompts {len(by_prompt):3d}  distinct-3 {statistics.mean(dist):.3f}"
            f"  pairwise 3-gram Jaccard {statistics.mean(jac):.4f}"
        )


if __name__ == "__main__":
    main()
