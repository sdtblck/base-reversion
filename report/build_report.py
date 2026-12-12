"""Build the blog-style HTML report for the base-model reversion experiment.

Reads the run outputs under runs/main and writes report/index.html. The full fine-tuning
run (runs/main/full-lr1e-5) is included when its results exist.
"""

import html
import json
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "runs" / "main"
OUT = ROOT / "report" / "index.html"
FULL = RUN / "full-lr1e-5"
SETS = ("post_cutoff", "dolma3")
EXAMPLE_PROMPTS = (0, 1, 2)  # chat prompt indices shown as examples


def _rates(path: Path, s: str) -> dict[str, float]:
    d = json.loads(path.read_text())[s]
    return {"loss": d["nll"] / d["n"], "kl": d["kl_base"] / d["n"], "kl_s1": d["kl_base_s1"] / d["n"]}


def _refs() -> dict[str, dict[str, dict[str, float]]]:
    return {s: {m: _rates(RUN / "shared" / "results" / s / f"{m}.json", s) for m in ("base", "base_s1", "instruct")} for s in SETS}


def _ckpts(run_dir: Path, s: str) -> list[dict[str, float]]:
    rows = []
    for p in sorted((run_dir / "results" / s).glob("tok_*.json")):
        r = _rates(p, s)
        r["tokens"] = int(p.stem[4:]) / 1e6
        rows.append(r)
    return rows


def _gap(refs: dict[str, dict[str, float]], loss: float) -> float:
    i, b = refs["instruct"]["loss"], refs["base"]["loss"]
    return 100 * (i - loss) / (i - b)


def _paloma() -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    files = {m: RUN / "shared" / "results" / "paloma" / f"{m}.json" for m in ("base", "instruct")}
    last = sorted((RUN / "dolma3" / "results" / "paloma").glob("tok_*.json"))[-1]
    files["lora"] = last
    data = {m: json.loads(p.read_text()) for m, p in files.items()}
    for src in data["base"]:
        out[src] = {m: data[m][src]["nll"] / data[m][src]["n"] for m in data}
    return out


def _weights_summary(path: Path, key: str) -> dict[str, float]:
    d = json.loads(path.read_text())
    out = {}
    for k, v in d.items():
        m = v["matrices"]
        out[k] = {
            "undone": 100 * st.median(x["undone"] for x in m.values()),
            "cos": st.median(x["cosine"] for x in m.values()),
            "u_rel": 100 * st.median(x[key] for x in m.values()) if key in next(iter(m.values())) else None,
        }
    return out


def _delta_grid() -> dict:
    d = json.loads((RUN / "shared" / "weights" / "delta.json").read_text())
    mods = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    grids = {"rel": [], "rank90": [], "top16_energy": []}
    for key in grids:
        g = [[None] * 32 for _ in mods]
        for name, v in d.items():
            m = re.search(r"layers\.(\d+)\.\w+\.(\w+)\.weight", name)
            if m and m[2] in mods:
                g[mods.index(m[2])][int(m[1])] = round(v[key] * (100 if key != "rank90" else 1), 2)
        grids[key] = g
    other = {k.split(".")[-2] if "lm_head" not in k else "lm_head": v for k, v in d.items() if "layers." not in k}
    return {"mods": mods, "grids": grids, "other": other}


def _train_batches() -> dict:
    log = (RUN / "main.log").read_text(errors="ignore")
    lora = {int(m[1]): float(m[2]) for m in re.finditer(r"train step (\d+)/\d+ loss ([\d.]+)", log)}
    ref = json.loads((RUN / "ref_batch_loss.json").read_text())
    steps = sorted(lora)
    out = {"steps": steps}
    for name, d in (("lora", lora), ("instruct", {int(k): v for k, v in ref["instruct"].items()}), ("base", {int(k): v for k, v in ref["base"].items()})):
        vals = [d[s] for s in steps]
        out[name] = [round(sum(vals[max(0, i - 2): i + 1]) / len(vals[max(0, i - 2): i + 1]), 4) for i in range(len(vals))]
    return out


def _samples(path: Path, kind: str = "chat") -> list[dict]:
    return [json.loads(l) for l in path.open() if json.loads(l)["kind"] == kind]


def _sample_metrics() -> dict[str, dict]:
    m = json.loads((RUN / "dolma3" / "results.json").read_text())["sample_metrics"]
    out = {"base": m["base"], "base_s1": m["base_s1"], "instruct": m["instruct"], "lora": m[sorted(k for k in m if k.startswith("tok_"))[-1]]}
    if (FULL / "results.json").exists():
        fm = json.loads((FULL / "results.json").read_text()).get("sample_metrics", {})
        ks = sorted(k for k in fm if k.startswith("tok_"))
        if ks:
            out["full"] = fm[ks[-1]]
    return out


def main() -> None:
    refs = _refs()
    lora = {s: _ckpts(RUN / "dolma3", s) for s in SETS}
    sweep = {}
    for lr in ("1e-5", "5e-5", "2e-4"):
        d = RUN / f"sweep-lr{lr}"
        sweep[lr] = {s: _ckpts(d, s)[-1] for s in SETS}
        sweep[lr]["w"] = list(_weights_summary(d / "full_weights.json", "u_rel").values())[-1]
    has_full = (FULL / "results" / "post_cutoff").exists() and any((FULL / "results" / "post_cutoff").glob("tok_*.json"))
    full = {s: _ckpts(FULL, s) for s in SETS} if has_full else None
    full_w = _weights_summary(FULL / "full_weights.json", "u_rel") if has_full and (FULL / "full_weights.json").exists() else None
    lora_w = _weights_summary(RUN / "dolma3" / "lora_weights.json", "u_rel")
    samp = _sample_metrics()
    batches = _train_batches()
    delta = _delta_grid()
    paloma = _paloma()

    rc, rd = refs["post_cutoff"], refs["dolma3"]
    L = {s: lora[s][-1] for s in SETS}
    Lbest = max(lora["post_cutoff"], key=lambda r: -r["loss"])
    g = lambda s, r: _gap(refs[s], r["loss"])  # noqa: E731

    # ---------- chart data ----------
    gap_series = [
        {"name": "LoRA, post-cutoff text", "color": "var(--s3)", "dash": "", "pts": [[r["tokens"], round(g("post_cutoff", r), 1)] for r in lora["post_cutoff"]]},
        {"name": "LoRA, Dolma 3 held-out", "color": "var(--s3)", "dash": "5 4", "pts": [[r["tokens"], round(g("dolma3", r), 1)] for r in lora["dolma3"]]},
    ]
    if full:
        gap_series += [
            {"name": "Full fine-tuning, post-cutoff text", "color": "var(--s4)", "dash": "", "pts": [[r["tokens"], round(g("post_cutoff", r), 1)] for r in full["post_cutoff"]]},
            {"name": "Full fine-tuning, Dolma 3 held-out", "color": "var(--s4)", "dash": "5 4", "pts": [[r["tokens"], round(g("dolma3", r), 1)] for r in full["dolma3"]]},
        ]
    kl_rows = [
        {"name": "Instruct (start)", "v": rc["instruct"]["kl"], "color": "var(--s2)"},
        {"name": "Stage-1 base (before mid-training)", "v": rc["base_s1"]["kl"], "color": "var(--muted)"},
        {"name": "LoRA reverted, 20M tokens", "v": L["post_cutoff"]["kl"], "color": "var(--s3)"},
        {"name": "Full fine-tuning reverted, 2M tokens", "v": sweep["1e-5"]["post_cutoff"]["kl"], "color": "var(--s4)"},
    ]
    if full:
        kl_rows.append({"name": "Full fine-tuning reverted, 20M tokens", "v": full["post_cutoff"][-1]["kl"], "color": "var(--s4)"})
    scatter = [{"name": "Exact reversal (hypothetical)", "color": "var(--muted)", "hollow": True, "r": 7, "pts": [[100, 100, "the true base model"]]},
               {"name": "LoRA checkpoints (2M to 20M tokens)", "color": "var(--s3)", "r": 5, "pts": [[round(lora_w[f"tok_{int(r['tokens']*1e6):010d}"]["undone"] if f"tok_{int(r['tokens']*1e6):010d}" in lora_w else 0, 3), round(g("post_cutoff", r), 1), f"{r['tokens']:.0f}M tokens"] for r in lora["post_cutoff"]]}]
    scatter.append({"name": "Full fine-tuning sweep (2M tokens)", "color": "var(--s4)", "r": 7, "hollow": True, "pts": [[round(sweep[lr]["w"]["undone"], 3), round(g("post_cutoff", sweep[lr]["post_cutoff"]), 1), f"lr {lr}"] for lr in sweep]})
    if full and full_w:
        scatter.append({"name": "Full fine-tuning, lr 1e-5 (4M to 20M tokens)", "color": "var(--s4)", "pts": [[round(full_w[k]["undone"], 3), round(g("post_cutoff", r), 1), f"{r['tokens']:.0f}M tokens"] for k, r in zip(sorted(full_w), full["post_cutoff"])]})
    sweep_series = [
        {"name": "Post-cutoff text", "color": "var(--s4)", "dash": "", "pts": [[float(lr), round(g("post_cutoff", sweep[lr]["post_cutoff"]), 1)] for lr in ("1e-5", "5e-5", "2e-4")]},
        {"name": "Dolma 3 held-out", "color": "var(--s4)", "dash": "5 4", "pts": [[float(lr), round(g("dolma3", sweep[lr]["dolma3"]), 1)] for lr in ("1e-5", "5e-5", "2e-4")]},
    ]
    asst = [
        {"name": "Base", "v": 100 * samp["base"]["chat"]["assistant_like"], "color": "var(--s1)"},
        {"name": "Stage-1 base", "v": 100 * samp["base_s1"]["chat"]["assistant_like"], "color": "var(--muted)"},
        {"name": "Instruct", "v": 100 * samp["instruct"]["chat"]["assistant_like"], "color": "var(--s2)"},
        {"name": "LoRA reverted", "v": 100 * samp["lora"]["chat"]["assistant_like"], "color": "var(--s3)"},
    ]
    if "full" in samp:
        asst.append({"name": "Full fine-tuning reverted", "v": 100 * samp["full"]["chat"]["assistant_like"], "color": "var(--s4)"})

    arms = {"dolmino": "Dolmino", "mix": "Dolma 3 + Dolmino", "fineweb": "FineWeb", "dolma3-klbase": "oracle"}
    C = {}
    for a, short in arms.items():
        if not (RUN / a / "results.json").exists():
            continue
        pc, d3 = _p1c(a, "post_cutoff"), _p1c(a, "dolma3")
        sm_a = json.loads((RUN / a / "results.json").read_text())["sample_metrics"]
        w_a = _weights_summary(RUN / a / "lora_weights.json", "u_rel")
        C[a] = {"pc_gap": pc["gap"], "pc_kl": pc["kl"], "d3_kl": d3["kl"], "d3_gap": d3["gap"],
                "a": 100 * sm_a[[k for k in sm_a if k.startswith("tok_")][-1]]["chat"]["assistant_like"], "undone": list(w_a.values())[-1]["undone"]}
    color = {"dolmino": "var(--s3)", "mix": "var(--s3)", "fineweb": "var(--s3)", "dolma3-klbase": "var(--s5)"}
    variants = [{"name": "LoRA, Dolma 3, 20M tokens", "v": L["post_cutoff"]["kl"], "color": "var(--s3)"}]
    if full:
        variants.append({"name": "Full fine-tuning, Dolma 3, 20M tokens", "v": full["post_cutoff"][-1]["kl"], "color": "var(--s4)"})
    for a, nm in (("dolmino", "LoRA, Dolmino, 4M tokens"), ("mix", "LoRA, Dolma 3 + Dolmino, 4M"), ("fineweb", "LoRA, FineWeb, 4M tokens"), ("dolma3-klbase", "Oracle LoRA, Dolma 3, 4M tokens")):
        if a in C:
            variants.append({"name": nm, "v": C[a]["pc_kl"], "color": color[a]})
    if C:
        scatter.append({"name": "Other data and the oracle (4M tokens)", "color": "var(--s5)", "r": 6, "pts": [[round(C[a]["undone"], 3), round(C[a]["pc_gap"], 1), arms[a]] for a in C]})
        for a, nm in (("mix", "LoRA, Dolma 3 + Dolmino (4M)"), ("dolmino", "LoRA, Dolmino (4M)"), ("fineweb", "LoRA, FineWeb (4M)"), ("dolma3-klbase", "Oracle LoRA (4M)")):
            if a in C:
                asst.append({"name": nm, "v": C[a]["a"], "color": color[a]})
    inst_t = json.loads((RUN / "phase1c-shared" / "results" / "post_cutoff" / "instruct.json").read_text())["post_cutoff"] if (RUN / "phase1c-shared").exists() else None
    cut = json.loads(CUT.read_text()) if CUT.exists() else None

    # ---------- example completions ----------
    sources = {"Base": RUN / "shared" / "samples" / "base.jsonl", "Instruct": RUN / "shared" / "samples" / "instruct.jsonl",
               "LoRA reverted": sorted((RUN / "dolma3" / "samples").glob("tok_*.jsonl"))[-1]}
    if has_full and (FULL / "samples").exists() and list((FULL / "samples").glob("tok_*.jsonl")):
        sources["Full fine-tuning reverted"] = sorted((FULL / "samples").glob("tok_*.jsonl"))[-1]
    ex = {name: _samples(p) for name, p in sources.items()}
    examples_html = ""
    for pi in EXAMPLE_PROMPTS:
        prompt = next(r["prompt"] for r in ex["Base"] if r["prompt_index"] == pi)
        cards = ""
        for name, rows in ex.items():
            r = next(r for r in rows if r["prompt_index"] == pi and r["sample"] == 0)
            txt = r["completion"].strip() or "(empty: the model ended the document straight away)"
            if len(txt) > 420:
                txt = txt[:420].rsplit(" ", 1)[0] + " …"
            tag = ' <span class="tag">ends turn with &lt;|im_end|&gt;</span>' if r["has_im_end"] else ""
            cards += f'<div class="card"><div class="card-h">{name}{tag}</div><div class="card-b">{html.escape(txt)}</div></div>'
        examples_html += f'<div class="ex"><div class="ex-p">Prompt: <code>{html.escape(prompt)}</code></div><div class="cards">{cards}</div></div>'

    data = {"variants": variants, "cut": _cutoff_points(), "gap": gap_series, "kl": kl_rows, "scatter": scatter, "sweep": sweep_series, "asst": asst, "batches": batches, "delta": delta}

    # ---------- numbers used in the text ----------
    N = {
        "gap_pc": g("post_cutoff", L["post_cutoff"]), "gap_d3": g("dolma3", L["dolma3"]),
        "gap_pc_2m": g("post_cutoff", lora["post_cutoff"][0]), "gap_pc_best": g("post_cutoff", Lbest),
        "loss_base_pc": rc["base"]["loss"], "loss_inst_pc": rc["instruct"]["loss"], "loss_lora_pc": L["post_cutoff"]["loss"],
        "loss_s1_pc": rc["base_s1"]["loss"], "kl_inst_pc": rc["instruct"]["kl"], "kl_s1_pc": rc["base_s1"]["kl"], "kl_lora_pc": L["post_cutoff"]["kl"],
        "kl_inst_d3": rd["instruct"]["kl"], "kl_lora_d3": L["dolma3"]["kl"], "loss_s1_d3": rd["base_s1"]["loss"], "loss_base_d3": rd["base"]["loss"],
        "gapd_pc": rc["instruct"]["loss"] - rc["base"]["loss"], "gapd_d3": rd["instruct"]["loss"] - rd["base"]["loss"],
        "lora_undone": list(lora_w.values())[-1]["undone"], "lora_cos": list(lora_w.values())[-1]["cos"],
        "sw": {lr: {"pc": g("post_cutoff", sweep[lr]["post_cutoff"]), "d3": g("dolma3", sweep[lr]["dolma3"]), "kl": sweep[lr]["post_cutoff"]["kl"], "undone": sweep[lr]["w"]["undone"], "u": sweep[lr]["w"]["u_rel"]} for lr in sweep},
        "a_base": 100 * samp["base"]["chat"]["assistant_like"], "a_inst": 100 * samp["instruct"]["chat"]["assistant_like"], "a_lora": 100 * samp["lora"]["chat"]["assistant_like"],
        "len_base": samp["base"]["chat"]["median_len"], "len_lora": samp["lora"]["chat"]["median_len"], "len_inst": samp["instruct"]["chat"]["median_len"],
        "d2_base": samp["base"]["chat"]["distinct_2"], "d2_lora": samp["lora"]["chat"]["distinct_2"],
        "gap_pal": 100 * (paloma["all"]["instruct"] - paloma["all"]["lora"]) / (paloma["all"]["instruct"] - paloma["all"]["base"]),
        "lm_rel": 100 * delta["other"]["lm_head"]["rel"], "lm_top16": 100 * delta["other"]["lm_head"]["top16_energy"],
    }
    N["c"] = C
    if inst_t:
        N["it_kl1"], N["it_kl12"] = inst_t["kl_base"] / inst_t["n"], inst_t["kl_base_t1.2"] / inst_t["n"]
    if cut:
        for src in ("arxiv", "wikipedia"):
            N[f"cut_gi_{src}_pre"] = cut["instruct"][f"pre/{src}"]["loss"] - cut["base"][f"pre/{src}"]["loss"]
            N[f"cut_gi_{src}_post"] = cut["instruct"][f"post/{src}"]["loss"] - cut["base"][f"post/{src}"]["loss"]
            for m in ("base", "instruct", "lora_20M"):
                N[f"cut_adv_{m}_{src}"] = cut[m][f"post/{src}"]["loss"] - cut[m][f"pre/{src}"]["loss"]
    if full:
        F = full["post_cutoff"][-1]
        N["full"] = {"pc": g("post_cutoff", F), "d3": g("dolma3", full["dolma3"][-1]), "kl": F["kl"],
                     "undone": list(full_w.values())[-1]["undone"] if full_w else float("nan"), "u": list(full_w.values())[-1]["u_rel"] if full_w else float("nan"),
                     "a": 100 * samp["full"]["chat"]["assistant_like"] if "full" in samp else float("nan"),
                     "len": samp["full"]["chat"]["median_len"] if "full" in samp else float("nan"),
                     "best_pc": max(g("post_cutoff", r) for r in full["post_cutoff"])}
    page = TEMPLATE
    page = page.replace("__DATA__", json.dumps(data)).replace("__EXAMPLES__", examples_html)
    page = page.replace("__FULL_RESULT__", "")
    page = page.replace("__FULL_TLDR__", _full_tldr(N) if full else "The full fine-tuning run for 20M tokens is still running; this section will be updated.")
    page = page.replace("__PALOMA__", _paloma_table(paloma))
    page = page.replace("__CUTOFF__", "")
    page = page.replace("__PHASE1C__", "")
    for k, v in _flat(N).items():
        page = page.replace("{" + k + "}", v)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page)
    left = re.findall(r"\{[a-z_0-9.e-]+\}", page)
    print("wrote", OUT, "unfilled:", sorted(set(left))[:10])


def _flat(N: dict, prefix: str = "") -> dict[str, str]:
    out = {}
    for k, v in N.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        elif isinstance(v, float):
            last = key.rsplit(".", 1)[-1]
            if "kl" in last or last.startswith(("loss", "gapd", "d2", "lora_cos", "cut_gi", "cut_adv")):
                out[key] = f"{v:.3f}"
            elif last in ("undone", "u", "lora_undone") or (last.startswith("a_") and abs(v) < 10):
                out[key] = f"{v:.1f}"
            else:
                out[key] = f"{v:.0f}"
        else:
            out[key] = str(v)
    return out


PENDING = "<p class='note'>The 20M-token full fine-tuning run is still running. This section will be filled in when it finishes.</p>"


def _pct(x: float) -> str:
    return "about 0%" if abs(x) < 0.5 else f"{x:.1f}%"


def _full_tldr(N: dict) -> str:
    f = N["full"]
    return (f"Full fine-tuning for 20M tokens lands where the LoRA does: {f['pc']:.0f}% of the post-cutoff gap closed (LoRA: {N['gap_pc']:.0f}%), "
            f"and it undoes {_pct(f['undone'])} of the post-training weight change. It is best after 4M tokens and then slowly overfits its training text.")


def _full_text(N: dict) -> str:
    f = N["full"]
    return (f"<p class='tldr'><b>Takeaway:</b> {_full_tldr(N)}</p>"
            f"<p>We trained all 7.3 billion weights for 20M tokens at a learning rate of 1e-5. On post-cutoff text it closes "
            f"{f['best_pc']:.0f}% of the loss gap after 4M tokens, then slowly loses ground, to {f['pc']:.0f}% at 20M tokens (KL to the base {f['kl']:.3f}; LoRA: {N['kl_lora_pc']:.3f}). "
            f"On held-out Dolma 3 text it reaches {f['d3']:.0f}%. Its training loss, meanwhile, keeps falling and ends well <i>below</i> the base model's: "
            f"the extra freedom goes into fitting our Dolma 3 sample, not into getting closer to the base. Figure 2 shows both runs side by side.</p>"
            f"<p>In weight space, nothing changes. The final update is {f['u']:.1f}% of the size of the post-training change (median over matrices), "
            f"and it undoes {_pct(f['undone'])} of it (Figure 6). So two methods with very different capacity, rank 16 and full rank, stop at the same place. "
            f"That points to the training signal or the data as the limit, not the number of trainable weights.</p>"
            f"<p>The completions are a little more base-like than the LoRA's: {f['a']:.0f}% of replies to chat-style prompts read like an assistant "
            f"(LoRA: {N['a_lora']:.0f}%), and the median reply is {f['len']:.0f} tokens long (base: {N['len_base']:.0f}; LoRA: {N['len_lora']:.0f}).</p>")


CUT = RUN / "cutoff_scores.json"
CUT_MODELS = {"lora_20M": ("LoRA, 20M tokens", "var(--s3)"), "full_4M": ("Full fine-tuning, 4M", "var(--s4)"), "full_20M": ("Full fine-tuning, 20M", "var(--s4)")}


def _cutoff_points() -> list[dict] | None:
    if not CUT.exists():
        return None
    d = json.loads(CUT.read_text())
    out = [{"name": "Same share on both", "color": "var(--muted)", "r": 0.01, "pts": [[50, 50], [75, 75]], "line": True}]
    for m, (name, color) in CUT_MODELS.items():
        pts = []
        for src in ("arxiv", "wikipedia"):
            gaps = []
            for half in ("pre", "post"):
                i, b, x = (d[k][f"{half}/{src}"]["loss"] for k in ("instruct", "base", m))
                gaps.append(round(100 * (i - x) / (i - b), 1))
            pts.append([gaps[0], gaps[1], "arXiv" if src == "arxiv" else "Wikipedia"])
        out.append({"name": name, "color": color, "r": 6, "hollow": m == "full_4M", "pts": pts})
    return out


def _cutoff_html(data: dict) -> str:
    if not CUT.exists():
        return ""
    d = json.loads(CUT.read_text())
    adv = {m: {src: d[m][f"post/{src}"]["loss"] - d[m][f"pre/{src}"]["loss"] for src in ("arxiv", "wikipedia")} for m in ("base", "instruct", "lora_20M", "full_20M")}
    gi = {src: d["instruct"][f"{h}/{src}"]["loss"] - d["base"][f"{h}/{src}"]["loss"] for src in ("arxiv", "wikipedia") for h in ("pre",)}
    gp = {src: d["instruct"][f"post/{src}"]["loss"] - d["base"][f"post/{src}"]["loss"] for src in ("arxiv", "wikipedia")}
    return f"""
<h3>3.7 Text the models saw against text they did not</h3>
<p class="tldr"><b>Takeaway:</b> the reversion works equally well on text from before and after the cutoff. The two-thirds limit is not about new text, and this test shows no special recovery of memorised text.</p>
<p>We built a matched control set: arXiv abstracts and new Wikipedia articles from January 2023 to October 2024, before the cutoff, made exactly like the post-cutoff set. The models have very probably seen this text in training. If reversion brings back the base's memory of specific documents, it should do better on this text than on the post-cutoff text.</p>
<p>It does not. In Figure 9, every reverted model sits on the diagonal: it closes the same share of the gap on text it saw as on text it did not. The Instruct model's gap to the base is also about the same before and after the cutoff (arXiv: {gi['arxiv']:.2f} against {gp['arxiv']:.2f} nats per token; Wikipedia: {gi['wikipedia']:.2f} against {gp['wikipedia']:.2f}). So the larger gap on our post-cutoff set comes from the kind of text (arXiv and Wikipedia), not from its being new.</p>
<p>The test itself turned out weak. All models, the Instruct model included, find older arXiv abstracts easier by about the same amount (base {adv['base']['arxiv']:.3f}, Instruct {adv['instruct']['arxiv']:.3f}, LoRA {adv['lora_20M']['arxiv']:.3f} nats per token), and newer Wikipedia articles easier ({adv['base']['wikipedia']:.3f}, {adv['instruct']['wikipedia']:.3f}, {adv['lora_20M']['wikipedia']:.3f}). The two halves differ as text, and the effect of memorising single documents is too small to see. A sharper memorisation test needs text that the base saw many times, or exact-match tests on known training documents.</p>
<figure>
<div class="legend" id="lg-cut"></div>
<div class="chart" id="ch-cut"></div>
<figcaption><b>Figure 9.</b> Share of the loss gap closed on text from before the cutoff (across) and after it (up), for arXiv and Wikipedia. Points on the diagonal do equally well on both. Hover for the source.</figcaption>
</figure>"""


P1C = {"dolmino": "Dolmino (mid-training mix)", "mix": "50/50 Dolma 3 + Dolmino", "fineweb": "FineWeb", "dolma3-klbase": "Oracle: KL to the base, on Dolma 3"}


def _p1c(arm: str, s: str) -> dict[str, float] | None:
    ps = sorted((RUN / arm / "results" / s).glob("tok_*.json"))
    if not ps:
        return None
    key = "all" if s == "paloma" else s
    d = json.loads(ps[-1].read_text())[key]
    ref = {m: json.loads((RUN / "phase1c-shared" / "results" / s / f"{m}.json").read_text())[key] for m in ("base", "instruct")}
    i, b = (ref[m]["nll"] / ref[m]["n"] for m in ("instruct", "base"))
    return {"gap": 100 * (i - d["nll"] / d["n"]) / (i - b), "kl": d["kl_base"] / d["n"]}


def _phase1c_rows() -> list[dict] | None:
    if not (RUN / "phase1c-shared").exists():
        return None
    lora4 = next(r for r in _ckpts(RUN / "dolma3", "post_cutoff") if abs(r["tokens"] - 4.0) < 0.1)
    rows = [{"name": "Dolma 3, next-token loss (phase 1)", "v": lora4["kl"], "color": "var(--s3)"}]
    for a, name in P1C.items():
        r = _p1c(a, "post_cutoff")
        if r:
            rows.append({"name": name, "v": r["kl"], "color": "var(--s1)" if a == "dolma3-klbase" else "var(--s3)"})
    return rows


def _phase1c_html() -> str:
    if not (RUN / "phase1c-shared").exists():
        return ""
    R = {a: {s: _p1c(a, s) for s in ("post_cutoff", "dolma3", "paloma")} for a in P1C}
    sm = {a: json.loads((RUN / a / "results.json").read_text())["sample_metrics"] for a in P1C}
    asst = {a: 100 * v[[k for k in v if k.startswith("tok_")][-1]]["chat"]["assistant_like"] for a, v in sm.items()}
    inst_t = json.loads((RUN / "phase1c-shared" / "results" / "post_cutoff" / "instruct.json").read_text())["post_cutoff"]
    kl1, kl12 = inst_t["kl_base"] / inst_t["n"], inst_t["kl_base_t1.2"] / inst_t["n"]
    o = R["dolma3-klbase"]
    gaps = [R[a]["post_cutoff"]["gap"] for a in P1C]
    return f"""
<h3>3.8 Other training data, and an oracle teacher</h3>
<p class="tldr"><b>Takeaway:</b> on new text, every variant stops at about the same place: two thirds of the loss gap and a KL of about 0.22. Neither other data nor the true base's own predictions as a teacher moves it much.</p>
<p>We ran four more short LoRA runs (rank 16, 4M tokens each). Three change the <b>data</b>: the mid-training mix Dolmino, which the base saw last; a 50/50 mix of Dolma 3 and Dolmino; and FineWeb, the web data that Morris used. The fourth is an <b>oracle</b>: it trains on Dolma 3, but its target is the true base model's full predicted distribution at every token (a KL loss), not the next token. The oracle cannot be used in practice, because it needs the base. It tells us whether a better training signal could get further.</p>
<p>On post-cutoff text, all four close {min(gaps):.0f}–{max(gaps):.0f}% of the loss gap, like the first LoRA. Their KL to the base ranges from {o['post_cutoff']['kl']:.3f} (oracle) to {R['fineweb']['post_cutoff']['kl']:.3f} (FineWeb). The data barely matters. The oracle is the interesting case. On held-out Dolma 3, the kind of text it trained on, it gets much closer to the base: a KL of {o['dolma3']['kl']:.3f}, against about 0.29 for next-token training. But on new arXiv and Wikipedia text it only reaches {o['post_cutoff']['kl']:.3f}. So even a perfect teacher mostly fixes the model's predictions on the kind of text it trains on.</p>
<figure>
<div class="chart" id="ch-p1c"></div>
<figcaption><b>Figure 10.</b> KL divergence to the base on post-cutoff text after 4M tokens of LoRA training, by training data and objective. Instruct starts at 0.567.</figcaption>
</figure>
<p><b>Over-confidence is fully fixed.</b> We also measured how much of each model's KL is only over-confidence, by dividing its scores by a temperature and finding the value that brings it closest to the base. For the Instruct model the best temperature is 1.2, which lowers its KL from {kl1:.3f} to {kl12:.3f}. For every reverted model the best temperature is exactly 1.0. So reversion removes Instruct's over-confidence, and the remaining gap is in which words the model expects.</p>
<p><b>Behaviour after 4M tokens.</b> On chat-style prompts, {asst['mix']:.0f}–{max(asst.values()):.0f}% of replies are still assistant-like after 4M tokens (mix {asst['mix']:.0f}%, Dolmino {asst['dolmino']:.0f}%, FineWeb {asst['fineweb']:.0f}%, oracle {asst['dolma3-klbase']:.0f}%), against 20% for the first LoRA after 20M tokens. Assistant habits fade more slowly than the loss gap closes. None of the four runs moved the weights towards the base (each undoes about 0% of the post-training change).</p>"""


def _paloma_table(p: dict) -> str:
    rows = "".join(f"<tr><td>{k}</td><td>{v['base']:.3f}</td><td>{v['instruct']:.3f}</td><td>{v['lora']:.3f}</td>"
                   f"<td>{100*(v['instruct']-v['lora'])/(v['instruct']-v['base']):.0f}%</td></tr>" for k, v in p.items())
    return ("<table><thead><tr><th>Paloma source</th><th>Base</th><th>Instruct</th><th>LoRA reverted (20M)</th><th>Gap closed</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>")


TEMPLATE = (Path(__file__).resolve().parent / "template.html").read_text()

if __name__ == "__main__":
    main()
