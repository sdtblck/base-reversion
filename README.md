# Base-model reversion on OLMo 3 7B

Can you recover a base model from its chat model? We fine-tune OLMo 3 7B Instruct on plain pretraining text. Then we compare the result with the real base models, which Ai2 publishes. The write-up is on LessWrong: [Base Model Reversion - Can you really recover a base model from its chat model?](https://www.lesswrong.com/posts/DFQyysDAnMuhKm4ck/base-model-reversion-can-you-really-recover-a-base-model)

Main findings:

- Every recipe closes about 60–70% of the loss gap between Instruct and the base within 2–4M tokens. After that, the gap stops closing.
- An "oracle" trains on the base model's own predictions instead of the text. A full-weight oracle, trained on 250M tokens at a constant learning rate (LR), closes 83% of the gap. It still improves at the end of training.
- The weights do not go back to the base. After 20M tokens, reversion undoes less than 0.1% of the weight change from post-training. The 250M-token oracle undoes 1.4%.
- After 20M tokens, 10–20% of the replies to chat-style prompts still read like an assistant. For the base, the number is 0.3%.

All of the training and evaluation code is in one file, `reversion.py`. The `results/` folder holds the numbers for every run in the write-up.

## Models and data

All repos are public. The code pins each one to a commit.

| Role | Hugging Face ID | Revision |
|---|---|---|
| Midtrain base (the main reference) | `allenai/Olmo-3-1025-7B` | `a81bae4` (`main`) |
| Pretrain base (end of stage 1) | `allenai/Olmo-3-1025-7B` | `373bad2` (`stage1-step1413814`) |
| Instruct (the model that we train) | `allenai/Olmo-3-7B-Instruct` | `6e5971d` |
| Dolma 3 pretraining mix | `allenai/dolma3_mix-6T-1025-7B` | `2ca900f` |
| Dolmino midtraining mix | `allenai/dolma3_dolmino_mix-100B-1025` | `f23942a` |
| FineWeb, folder `sample/100BT` | `HuggingFaceFW/fineweb` | `9bb295d` |

The eval sets are:

- **post_cutoff:** Wikipedia articles and arXiv abstracts written after the OLMo 3 data cutoff (3 June 2025). You build this set yourself (see [The post-cutoff test set](#the-post-cutoff-test-set)).
- **dolma3:** about 2M tokens from 200 Dolma 3 shards that training does not use.
- **paloma:** the `v3-small-ppl-validation` mix from OLMo-core (11 sources). The base may have seen this text.

## Setup

Install [uv](https://docs.astral.sh/uv/). Then, on a GPU machine:

```bash
git clone <this repo> base-reversion && cd base-reversion
uv sync --extra gpu
```

On a CPU-only machine, use `uv sync --extra cpu` instead.

The models and data are public. A Hugging Face login is optional, but it raises the download rate limits:

```bash
uv run hf auth login
```

GPU needs:

- **LoRA runs** (LoRA means low-rank adaptation) fit on one 80 GB H100.
- **Full fine-tuning** needs about 140 GB of GPU memory, for example one H200 or one B200.
- **The full-weight oracle** on an H200 needs `--kl-chunk-tokens 512`. This option computes the KL divergence on fewer positions at a time.

You need at least 100 GB of disk for a LoRA run. The three models take 44 GB. A full fine-tuning run saves a 14.6 GB checkpoint every 4M tokens, and keeps an 88 GB resume state. Use at least 250 GB of disk for a 20M-token full run. We estimate about 300 GB for the 250M-token run.

## Run a quick test on a CPU

The `--tiny` flag builds a random 2-layer OLMo 3 and uses about a thousand tokens of the real data. It runs every stage. The data still downloads from Hugging Face, so you need network access.

```bash
uv sync --extra cpu
uv run pytest -q
uv run python reversion.py all --out runs/tiny --tiny
```

## Reproduce the runs

One command runs every stage of a run. Each stage skips work that it finished before. So, after a crash, run the same command again.

| Stage | What it does |
|---|---|
| `plan` | Picks shard files from the pinned datasets. The result is in `plan/shards.json`, so you do not need to run it. |
| `data` | Streams and tokenizes the documents, and packs them into 8,192-token sequences. |
| `weights` | Measures the post-training weight change, ΔW = W_Instruct − W_base, for every matrix. |
| `train` | Trains a LoRA adapter, or all weights with `--preset full`. Saves checkpoints during training. |
| `eval` | Computes the loss and the KL divergence to each base, for the bases, Instruct and every checkpoint. |
| `lora` | Compares each training update with ΔW (the fraction undone, the cosine and the subspace overlap). |
| `samples` | Samples completions without a chat template, for chat-style prompts and document prefixes. |
| `report` | Writes `results.json`, `results.csv`, plots and an HTML report for the run. |

All runs write to the same `--out` folder. The second run reuses the data and the results of the bases and Instruct from `runs/main/shared/`. Build the post-cutoff set first (see the next section). Then set its path:

```bash
POST=runs/post_cutoff/post_cutoff.jsonl
```

The commands below give the exact settings of each run in `results/`. Each `results/<run>/results.json` also holds the full configuration under `"config"`.

```bash
# Reference LoRA run: Dolma 3, 20M tokens, LR 1e-4, cosine schedule (results/dolma3)
uv run python reversion.py all --out runs/main --post-cutoff $POST

# Full fine-tuning: Dolma 3, 20M tokens, LR 1e-5 (results/full-lr1e-5)
uv run python reversion.py all --out runs/main --post-cutoff $POST --preset full --lr 1e-5 --name full-lr1e-5

# LoRA on other data, 20M tokens (results/dolmino-20m, mix-20m, fineweb-20m)
uv run python reversion.py all --out runs/main --post-cutoff $POST --arm dolmino --save-every-tokens 4000000 --name dolmino-20m
uv run python reversion.py all --out runs/main --post-cutoff $POST --arm mix --save-every-tokens 4000000 --name mix-20m
uv run python reversion.py all --out runs/main --post-cutoff $POST --arm fineweb --save-every-tokens 4000000 --name fineweb-20m

# LoRA oracle: train on KL(midtrain base || model), 20M tokens (results/dolma3-klbase-20m, dolmino-klbase, fineweb-klbase)
uv run python reversion.py all --out runs/main --post-cutoff $POST --loss kl_base --save-every-tokens 4000000 --name dolma3-klbase-20m
uv run python reversion.py all --out runs/main --post-cutoff $POST --arm dolmino --loss kl_base --save-every-tokens 4000000
uv run python reversion.py all --out runs/main --post-cutoff $POST --arm fineweb --loss kl_base --save-every-tokens 4000000

# LoRA oracle against the pretrain base (results/dolma3-klbase_s1)
uv run python reversion.py all --out runs/main --post-cutoff $POST --loss kl_base --kl-ref base_s1 --save-every-tokens 4000000

# Full-weight oracle, 20M tokens (results/dolma3-full-klbase)
uv run python reversion.py all --out runs/main --post-cutoff $POST --preset full --loss kl_base --lr 1e-5

# Full-weight oracle, 250M tokens, constant LR (results/dolma3-full-klbase-const250m)
uv run python reversion.py all --out runs/main --post-cutoff $POST --preset full --loss kl_base --lr 1e-5 \
    --lr-schedule constant --train-tokens 250000000 --save-every-tokens 25000000 --kl-chunk-tokens 512 \
    --name dolma3-full-klbase-const250m
```

The shorter runs in `results/` used these settings:

- `results/phase1c/<run>`: 4M-token runs, with `--train-tokens 4000000 --save-every-tokens 2000000`.
- `results/sweep-lr<LR>`: the LR sweep for full fine-tuning, with `--preset full --lr <LR> --train-tokens 2000000 --name sweep-lr<LR>`.

Other options are `--preset morris` (the recipe from Jack Morris's gpt-oss-20b-base work), `--batch-size`, `--max-steps`, `--lora-targets` and `--lora-layers`. Run `uv run python reversion.py --help` for the full list.

The training settings for LoRA are: rank 16 and alpha 32 on all attention and MLP matrices of all 32 layers. All runs use 4 × 8,192 tokens per step, AdamW with betas (0.9, 0.95), gradient clipping at 1.0 and 20 warmup steps. The loss is the cross-entropy plus a z-loss of weight 1e-5. Full fine-tuning keeps the weights, gradients and AdamW state in fp32, and computes in bf16.

## The post-cutoff test set

The post-cutoff set holds text that OLMo 3 cannot have seen. It has about 1.7M tokens: new Wikipedia articles (490) and arXiv abstracts (3,803), all from June 2025 to November 2026. `report/build_cutoff_set.py` builds it from the Wikipedia and arXiv APIs. Both APIs limit the request rate, so the build takes several hours. `report/post_cutoff_README.md` describes how we built our copy, and its limits.

```bash
uv run report/build_cutoff_set.py wikipedia --out runs/post_cutoff
uv run report/build_cutoff_set.py arxiv --out runs/post_cutoff
uv run report/build_cutoff_set.py finalize --out runs/post_cutoff
```

The result is `runs/post_cutoff/post_cutoff.jsonl`. The articles that you get will not be the same as ours, because the APIs return pages that exist today. `report/score_cutoff.py` scores models on a post-cutoff set and a pre-cutoff control set, split by source. Its output for our runs is `results/cutoff_scores.json`.

## Results

Each run has a folder `results/<run>/`:

- `results.json`: the configuration, the loss and KL of every model on every eval set, and the sample metrics (for example, the share of assistant-like replies).
- `results.csv`: the same results as a table.
- `timings.json`: the time of each stage, the throughput and the peak GPU memory.
- `lora_weights.json` or `full_weights.json`: the comparison of the update with ΔW, against the midtrain base.
- `weights_vs_refs.json`: the same comparison against both bases, from `scripts/weights_vs_refs.py`. For the 250M-token run, `weights/tok_<n>.json` holds it for each checkpoint.
- `results/<eval set>/tok_<n>.json`: the raw eval sums for each checkpoint.

Other files in `results/`:

- `shared_results/`: the eval results of the two bases and Instruct.
- `delta.json` and `delta_vs_pretrain.json`: the size and rank of ΔW for each matrix, against each base.
- `chat_kl.json`: the KL from the midtrain base on its own replies to chat-style prompts, from `scripts/chat_kl.py`.
- `cutoff_scores.json`: the scores from `report/score_cutoff.py`.
- `ref_batch_loss.json`: the loss of the bases and Instruct on each training batch of the reference run.

## Figures and analysis scripts

Make the figures of the write-up from `results/`. This needs no GPU:

```bash
uv run --no-project --with matplotlib python scripts/figures.py runs/figures
```

The other scripts need a GPU and the checkpoints of a run in `runs/main/`. Each script's docstring gives its exact usage.

| Script | What it does |
|---|---|
| `scripts/weights_vs_refs.py` | Compares a LoRA adapter or a full checkpoint with ΔW, against both bases. |
| `scripts/chat_kl.py` | Computes the KL from the midtrain base on its own replies to chat-style prompts. |
| `scripts/diversity_gen.py` | Samples 16 replies to each chat-style prompt from each model. |
| `scripts/diversity_metrics.py` | Computes distinct-3 and the pairwise 3-gram Jaccard similarity of those replies. |

For example:

```bash
uv run python scripts/weights_vs_refs.py lora runs/main/dolma3/ckpt/tok_0019988480 weights_vs_refs.json
uv run python -m scripts.diversity_gen runs/adapters runs/diversity
uv run python scripts/diversity_metrics.py runs/diversity
```

Here, `runs/adapters/` holds one folder (or symbolic link) for each LoRA adapter that you want to compare.

`report/build_report.py` and `report/template.html` build an HTML report from a complete `runs/main/` folder.

## Repo layout

- `reversion.py`: all training, evaluation and analysis stages.
- `tests/test_reversion.py`: unit tests (CPU).
- `plan/shards.json`: the shard files that the runs use.
- `prompts/chat_prompts.txt`: the chat-style prompts for the samples.
- `report/`: the post-cutoff set builder, the cutoff scorer and the HTML report builder.
- `scripts/`: the figures and the analysis scripts.
- `results/`: the results of every run in the write-up.

## License

MIT. See [LICENSE](LICENSE).

## Citation

Please cite this work as:

Black, Sid. "Base Model Reversion - Can you really recover a base model from its chat model?". (Dec 2026).

```bibtex
@article{black2026basemodel,
  title={Base Model Reversion - Can you really recover a base model from its chat model?},
  author={Black, Sid},
  year={2026},
  month={December},
  url={https://www.lesswrong.com/posts/DFQyysDAnMuhKm4ck/base-model-reversion-can-you-really-recover-a-base-model}
}
```
