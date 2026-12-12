"""Make the PNG figures of the write-up from the files in results/.

Usage (from the repo root):
    uv run --no-project --with matplotlib python scripts/figures.py OUT_DIR
"""

import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

RES = Path(__file__).resolve().parent.parent / "results"

TEXT, TEXT2, GRID, SURF = "#191919", "#666666", "#e4e4e4", "#ffffff"
# One fixed colour per model, the same in every figure.
C = {
    "lora": "#257de0",
    "full": "#f47230",
    "dolmino": "#00b894",
    "mix": "#f2a600",
    "fineweb": "#ee7fac",
    "oracle": "#008a17",
    "full_oracle": "#0a4d1c",
    "full_oracle_long": "#4b2991",
    "instruct": "#6a4ce2",
    "base": "#191919",
    "base_s1": "#8c8c8c",
}
NAME = {
    "lora": "LoRA, Dolma 3",
    "full": "Full fine-tuning, Dolma 3",
    "dolmino": "LoRA, Dolmino",
    "mix": "LoRA, 50/50 mix",
    "fineweb": "LoRA, FineWeb",
    "oracle": "LoRA oracle, Dolma 3",
    "full_oracle": "Full-weight oracle, Dolma 3",
    "full_oracle_long": "Full-weight oracle, Dolma 3 (constant LR)",
    "oracle_dolmino": "LoRA oracle, Dolmino",
    "oracle_fineweb": "LoRA oracle, FineWeb",
    "oracle_pre": "LoRA oracle, Dolma 3 (pretrain base)",
    "instruct": "Instruct",
    "base": "Midtrain base",
    "base_s1": "Pretrain base",
}
MARK = {
    "lora": "o",
    "full": "s",
    "dolmino": "^",
    "mix": "D",
    "fineweb": "v",
    "oracle": "P",
    "full_oracle": "*",
}
RUNS = {
    "lora": RES / "dolma3",
    "full": RES / "full-lr1e-5",
    "dolmino": RES / "dolmino-20m",
    "mix": RES / "mix-20m",
    "fineweb": RES / "fineweb-20m",
    "oracle": RES / "dolma3-klbase-20m",
    "oracle_dolmino": RES / "dolmino-klbase",
    "oracle_fineweb": RES / "fineweb-klbase",
    "full_oracle": RES / "dolma3-full-klbase",
    "full_oracle_long": RES / "dolma3-full-klbase-const250m",
    "oracle_pre": RES / "dolma3-klbase_s1",
}
LINES = ("lora", "full", "dolmino", "mix", "fineweb", "oracle", "full_oracle")

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": TEXT,
        "axes.labelcolor": TEXT2,
        "axes.edgecolor": GRID,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 11,
        "axes.axisbelow": True,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "legend.frameon": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "figure.facecolor": SURF,
    }
)


def _rows(arm: str, eval_set: str) -> list[dict]:
    rows = json.loads((RUNS[arm] / "results.json").read_text())["results"]
    return [r for r in rows if r["eval_set"] == eval_set and r["source"] == "all"]


def _ref(eval_set: str, model: str) -> dict:
    return next(r for r in _rows("lora", eval_set) if r["model"] == model)


def _ckpts(arm: str, eval_set: str) -> list[dict]:
    rs = [r for r in _rows(arm, eval_set) if r["model"].startswith("tok_")]
    return sorted(rs, key=lambda r: r["tokens_trained"])


def _final(arm: str, eval_set: str) -> dict:
    return _ckpts(arm, eval_set)[-1]


def _tokens_label(arm: str) -> str:
    ref = "reference, " if arm == "lora" else ""
    return f"{ref}{round(_final(arm, 'post_cutoff')['tokens_trained'] / 1e6)}M tokens"


def _label(arm: str) -> str:
    """Model name plus its token count, in one pair of brackets."""
    if arm not in RUNS:
        return NAME[arm]
    name = NAME[arm]
    if name.endswith(")"):
        return f"{name[:-1]}, {_tokens_label(arm)})"
    return f"{name} ({_tokens_label(arm)})"


def fig_method(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 2.6))
    ax.set_xlim(-2, 102)
    ax.set_ylim(-1, 35)
    ax.axis("off")

    def box(x: float, y: float, title: str, sub: str, edge: str) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (x, y), 22, 8, boxstyle="round,pad=0.4,rounding_size=1.2", fc=SURF, ec=edge, lw=1.8
            )
        )
        ax.text(x + 11, y + 5.4, title, ha="center", va="center", weight="bold", fontsize=10)
        ax.text(x + 11, y + 2.4, sub, ha="center", va="center", color=TEXT2, fontsize=8.5)

    def arrow(a: tuple, b: tuple, **kw) -> None:
        ax.add_patch(
            FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=TEXT2, lw=1.3, **kw)
        )

    box(0, 22, "Pretrain base", "end of pretraining", C["base_s1"])
    box(33, 22, "Midtrain base", "OLMo-3-1025-7B", C["base"])
    box(66, 22, "Instruct", "OLMo-3-7B-Instruct", C["instruct"])
    box(66, 1.5, "Reverted model", "Instruct + update U", C["lora"])
    arrow((22.8, 26), (32.2, 26))
    ax.text(27.5, 32.2, "mid-training", ha="center", fontsize=8.5, color=TEXT2)
    arrow((55.8, 26), (65.2, 26))
    ax.text(60.5, 32.2, "SFT, DPO, RL", ha="center", fontsize=8.5, color=TEXT2)
    arrow((77, 21.4), (77, 10.1))
    ax.text(79, 15.2, "reversion: fine-tune on plain text", fontsize=8.5, color=TEXT2)
    arrow((65.2, 5.5), (44, 21.4), connectionstyle="arc3,rad=-0.25", linestyle="--")
    arrow((65.2, 4.5), (11, 21.4), connectionstyle="arc3,rad=-0.25", linestyle="--")
    ax.text(
        11, 4, "compare: loss, KL,\nweights, completions", ha="center", fontsize=8.5, color=TEXT2
    )
    fig.savefig(out / "fig1_method.png")
    plt.close(fig)


def fig_gap(out: Path) -> None:
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 7.4), gridspec_kw={"hspace": 0.42})
    for arm in LINES:
        rs = _ckpts(arm, "post_cutoff")
        xs = [0] + [r["tokens_trained"] / 1e6 for r in rs]
        ys = [0] + [100 * r["gap_closed_base"] for r in rs]
        a1.plot(
            xs,
            ys,
            color=C[arm],
            lw=2,
            marker=MARK[arm],
            ms=6,
            mec=SURF,
            mew=1,
            label=NAME[arm] + (" (reference)" if arm == "lora" else ""),
        )
    a1.axhline(100, color=C["base"], lw=1, ls="--")
    a1.text(
        20,
        97,
        "midtrain base (same for pretrain base)",
        ha="right",
        va="top",
        color=TEXT2,
        fontsize=9,
    )
    a1.text(0.6, 3, "Instruct", ha="left", va="bottom", color=TEXT2, fontsize=9)
    a1.set_ylim(-3, 105)
    a1.set_xlim(-0.5, 20.5)
    a1.set_xlabel("training tokens (millions)")
    a1.set_ylabel("loss gap closed (%)")
    a1.set_title("(a) Post-cutoff text, against the midtrain base")
    a1.legend(loc="lower right", bbox_to_anchor=(1.0, 0.06), fontsize=8.5, ncol=2)

    for arm in ("lora", "full", "oracle", "full_oracle"):
        rs = _ckpts(arm, "dolma3")
        xs = [0] + [r["tokens_trained"] / 1e6 for r in rs]
        for key, ls in (("gap_closed_base", "-"), ("gap_closed_base_s1", "--")):
            a2.plot(
                xs,
                [0] + [100 * r[key] for r in rs],
                color=C[arm],
                lw=2,
                ls=ls,
                marker=MARK[arm],
                ms=5,
                mec=SURF,
                mew=1,
            )
    a2.plot([], [], color=TEXT2, lw=2, ls="-", label="against midtrain base")
    a2.plot([], [], color=TEXT2, lw=2, ls="--", label="against pretrain base")
    a2.axhline(100, color=C["base"], lw=1, ls="--")
    a2.set_ylim(-3, 105)
    a2.set_xlabel("training tokens (millions)")
    a2.set_ylabel("loss gap closed (%)")
    a2.set_title("(b) Held-out Dolma 3, against each base")
    a2.legend(loc="lower right", fontsize=8.5)

    fig.savefig(out / "fig2_gap_closed.png")
    plt.close(fig)


def fig_kl(out: Path) -> None:
    rows = [("instruct", _ref("post_cutoff", "instruct"))]
    rows += [(arm, _final(arm, "post_cutoff")) for arm in RUNS]
    rows += [("base_s1", _ref("post_cutoff", "base_s1")), ("base", _ref("post_cutoff", "base"))]
    fig, ax = plt.subplots(figsize=(8, 6.2))
    h = 0.36
    for i, (arm, r) in enumerate(rows):
        y = len(rows) - 1 - i
        for j, (key, colour, lab) in enumerate(
            (
                ("kl_base", "#257de0", "KL to midtrain base"),
                ("kl_base_s1", "#f47230", "KL to pretrain base"),
            )
        ):
            v = r[key]
            ax.barh(
                y + (h / 2 + 0.02) * (1 if j == 0 else -1),
                v,
                height=h,
                color=colour,
                label=lab if i == 0 else None,
            )
            if v > 0.001:
                ax.text(
                    v + 0.008,
                    y + (h / 2 + 0.02) * (1 if j == 0 else -1),
                    f"{v:.2f}",
                    va="center",
                    fontsize=8,
                    color=TEXT2,
                )
        rows[i] = (_label(arm), r)
    ax.set_yticks(range(len(rows)), [n for n, _ in reversed(rows)])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("KL divergence on post-cutoff text (nats per token)")
    ax.legend(loc="lower right")
    ax.set_xlim(0, max(r["kl_base_s1"] for _, r in rows) * 1.12)
    fig.savefig(out / "fig3_kl.png")
    plt.close(fig)


def fig_delta(out: Path) -> None:
    d = json.loads((RES / "delta.json").read_text())
    pre = json.loads((RES / "delta_vs_pretrain.json").read_text())["delta_post"]
    mods = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    n_layers = 1 + max(int(m[1]) for k in d if (m := re.search(r"layers\.(\d+)\.", k)))

    def grid(key: str, scale: float) -> list[list[float]]:
        return [
            [
                scale
                * next(v[key] for k, v in d.items() if f"layers.{layer}." in k and f".{mod}." in k)
                for layer in range(n_layers)
            ]
            for mod in mods
        ]

    def grid_pre(key: str, scale: float) -> list[list[float]]:
        return [[scale * pre[key][layer][j] for layer in range(n_layers)] for j in range(len(mods))]

    rows = (
        (
            "Blues",
            0,
            110,
            "‖ΔW‖ / ‖W_base‖ (%)",
            "relative size of ΔW",
            grid("rel", 100),
            grid_pre("rel", 100),
        ),
        (
            "Oranges",
            0,
            4096,
            "rank for 90% of ‖ΔW‖²\n(maximum 4,096)",
            "rank for 90% of ΔW",
            grid("rank90", 1),
            grid_pre("rank90", 1),
        ),
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 4.8), sharex=True, sharey=True)
    letters = iter("abcd")
    for r, (cmap, vmin, vmax, lab, what, g_mid, g_pre) in enumerate(rows):
        for c, (g, base) in enumerate(((g_mid, "midtrain base"), (g_pre, "pretrain base"))):
            ax = axes[r, c]
            im = ax.imshow(
                g, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest"
            )
            ax.set_yticks(range(len(mods)), mods, fontsize=8.5)
            ax.grid(False)
            ax.set_title(
                f"({next(letters)}) {what[0].upper() + what[1:]}, against the {base}", fontsize=10
            )
        cb = fig.colorbar(im, ax=axes[r, :], pad=0.01, fraction=0.03)
        cb.set_label(lab, fontsize=8.5, color=TEXT2)
        cb.outline.set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("layer")
        ax.set_xticks(range(0, n_layers, 4))
    fig.savefig(out / "fig4_delta_w.png")
    plt.close(fig)


def fig_assistant(out: Path) -> None:
    sm = {
        arm: json.loads((RUNS[arm] / "results.json").read_text())["sample_metrics"] for arm in RUNS
    }
    ref = sm["lora"]
    rows = [(arm, ref[arm]["chat"]) for arm in ("base", "base_s1", "instruct")]
    for arm in RUNS:
        last = sorted(k for k in sm[arm] if k.startswith("tok_"))[-1]
        rows.append((arm, sm[arm][last]["chat"]))
    fig, ax = plt.subplots(figsize=(8, 5.6))
    names = []
    for i, (arm, m) in enumerate(rows):
        y = len(rows) - 1 - i
        im_end, total = 100 * m["im_end"], 100 * m["assistant_like"]
        ax.barh(
            y,
            im_end,
            color=C["instruct"],
            height=0.6,
            label="ends with <|im_end|>" if i == 0 else None,
        )
        ax.barh(
            y,
            total - im_end,
            left=im_end,
            color="#b9b0ef",
            height=0.6,
            label="assistant phrase only" if i == 0 else None,
        )
        ax.text(total + 0.8, y, f"{total:.1f}%", va="center", fontsize=8.5, color=TEXT2)
        names.append(_label(arm))
    ax.set_yticks(range(len(rows)), list(reversed(names)))
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 80)
    ax.set_xlabel("assistant-like replies to chat-style prompts (%)")
    ax.legend(loc="lower right")
    fig.savefig(out / "fig5_assistant_like.png")
    plt.close(fig)


# chat_kl.json name -> label. A subset of the runs: the full fine-tuning weights were not saved.
CHAT = {
    "instruct": "Instruct",
    "fineweb-4m": "LoRA, FineWeb (4M tokens)",
    "oracle-4m": "LoRA oracle, Dolma 3 (4M tokens)",
    "mix-4m": "LoRA, 50/50 mix (4M tokens)",
    "dolmino-4m": "LoRA, Dolmino (4M tokens)",
    "fineweb-lm-20m": "LoRA, FineWeb",
    "dolma3-lm-20m": "LoRA, Dolma 3 (reference, 20M tokens)",
    "oracle-20m": "LoRA oracle, Dolma 3",
    "oracle-fineweb-20m": "LoRA oracle, FineWeb",
    "mix-lm-20m": "LoRA, 50/50 mix",
    "dolmino-lm-20m": "LoRA, Dolmino",
    "oracle-dolmino-20m": "LoRA oracle, Dolmino",
    "oracle-pre-20m": "LoRA oracle, Dolma 3 (pretrain base)",
    "dolma3-full-klbase": "Full-weight oracle, Dolma 3",
    "base_s1": "Pretrain base",
}


def fig_chat_kl(out: Path) -> None:
    d = json.loads((RES / "chat_kl.json").read_text())
    rows = sorted(((CHAT[k], v) for k, v in d.items() if k in CHAT), key=lambda x: -x[1]["kl"])
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for i, (name, v) in enumerate(rows):
        y = len(rows) - 1 - i
        col = (
            C["instruct"]
            if name == "Instruct"
            else C["base_s1"]
            if name == "Pretrain base"
            else "#257de0"
        )
        ax.barh(
            y,
            v["kl"],
            height=0.62,
            color=col,
            xerr=v["se"],
            ecolor=TEXT2,
            capsize=2,
            error_kw={"lw": 0.8},
        )
        ax.text(v["kl"] + v["se"] + 0.01, y, f"{v['kl']:.2f}", va="center", fontsize=8, color=TEXT2)
    ax.set_yticks(
        range(len(rows)),
        [
            n + ("" if "tokens" in n or n in ("Instruct", "Pretrain base") else " (20M tokens)")
            for n, _ in reversed(rows)
        ],
    )
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(v["kl"] + v["se"] for _, v in rows) * 1.12)
    ax.set_xlabel(
        "KL from the midtrain base on its own replies to chat-style prompts (nats per token)"
    )
    fig.savefig(out / "fig7_chat_kl.png")
    plt.close(fig)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for f in (fig_method, fig_gap, fig_kl, fig_delta, fig_assistant, fig_chat_kl):
        f(out)
    print("wrote", sorted(p.name for p in out.glob("*.png")))
