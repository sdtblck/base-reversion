import dataclasses
import math
import random
from typing import Any, cast

import pytest
import torch
import torch.nn.functional as F

import reversion as rv


class _FakeTok:
    def __call__(self, texts: list[str], add_special_tokens: bool) -> dict[str, list[list[int]]]:
        assert not add_special_tokens
        return {"input_ids": [[ord(c) - 96 for c in t] for t in texts]}


def test_encode_appends_eos_and_adds_no_bos() -> None:
    out = rv._encode(cast(Any, _FakeTok()), ["abc", "de"])
    assert out == [[1, 2, 3, rv.EOS_ID], [4, 5, rv.EOS_ID]]


def test_pack_concatenates_and_drops_remainder() -> None:
    e = rv.EOS_ID
    rows = rv._pack([[1, 2, e], [3, e], [4, 5, 6, 7, e]], seq_len=3)
    assert rows.tolist() == [[1, 2, e], [3, e, 4], [5, 6, 7]]


def test_pack_raises_when_too_few_tokens() -> None:
    with pytest.raises(ValueError):
        rv._pack([[1, rv.EOS_ID]], seq_len=8)


def test_token_losses_match_direct_formulas() -> None:
    torch.manual_seed(0)
    lm, lr = torch.randn(5, 11), torch.randn(5, 11)
    tgt = torch.randint(0, 11, (5,))
    out = rv.token_losses(lm, lr, tgt)
    assert torch.allclose(out.nll, F.cross_entropy(lm, tgt, reduction="none"), atol=1e-6)
    kl = F.kl_div(F.log_softmax(lm, -1), F.log_softmax(lr, -1), log_target=True, reduction="none")
    assert torch.allclose(out.kl, kl.sum(-1), atol=1e-6)
    assert (out.kl >= 0).all()


def test_token_losses_kl_is_zero_for_identical_logits() -> None:
    lg = torch.randn(3, 7)
    assert rv.token_losses(lg, lg, torch.tensor([0, 1, 2])).kl.abs().max() < 1e-6


def test_batch_losses_chunking_matches_unchunked() -> None:
    torch.manual_seed(0)
    head, ref_head = torch.nn.Linear(4, 9), torch.nn.Linear(4, 9)
    h, h_ref = torch.randn(2, 5, 4), torch.randn(2, 5, 4)
    tgt = torch.randint(0, 9, (2, 5))
    heads = {"base": (ref_head, h_ref), "m": (head, h)}
    out = rv._batch_losses(heads, ["base"], tgt, n=3)
    direct = rv.token_losses(head(h.flatten(0, 1)), ref_head(h_ref.flatten(0, 1)), tgt.flatten())
    assert torch.allclose(out["m"]["nll"].flatten(), direct.nll, atol=1e-6)
    assert torch.allclose(out["m"]["kl_base"].flatten(), direct.kl, atol=1e-6)
    assert out["base"]["kl_base"].abs().max() < 1e-6


def test_gap_closed() -> None:
    assert rv.gap_closed(3.0, 3.0, 2.0) == 0.0
    assert rv.gap_closed(3.0, 2.0, 2.0) == 1.0
    assert rv.gap_closed(3.0, 2.5, 2.0) == 0.5
    with pytest.raises(ZeroDivisionError):
        rv.gap_closed(2.0, 2.0, 2.0)


def test_means_divide_late_sums_by_late_count() -> None:
    sums = dict.fromkeys(rv._sum_keys(), 0.0) | {"nll": 6.0, "n": 3, "nll_late": 2.0, "n_late": 1}
    m = rv._means(sums)
    assert m["nll"] == 2.0 and m["nll_late"] == 2.0 and "n" not in m


def test_train_loss_is_cross_entropy_plus_z_loss() -> None:
    torch.manual_seed(0)
    logits, ids = torch.randn(2, 6, 10), torch.randint(0, 10, (2, 6))
    ce = F.cross_entropy(logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten())
    z = torch.logsumexp(logits[:, :-1], -1).pow(2).mean()
    assert math.isclose(rv.train_loss(logits, ids, 0.0).item(), ce.item(), rel_tol=1e-6)
    assert math.isclose(rv.train_loss(logits, ids, 0.1).item(), (ce + 0.1 * z).item(), rel_tol=1e-6)


def test_weighted_sample_is_deterministic_and_distinct() -> None:
    sizes = {f"f{i}": i + 1 for i in range(50)}
    a = rv._weighted_sample(sizes, 10, random.Random(0))
    assert a == rv._weighted_sample(sizes, 10, random.Random(0))
    assert len(set(a)) == 10


def test_sample_metrics() -> None:
    rows: list[dict[str, Any]] = [
        {"token_ids": [1, 2, 3, 4, 1, 2, 3, 4], "completion": "As an AI, I", "n_tokens": 8,
         "hit_eos": False, "has_im_end": False},
        {"token_ids": [5, 6], "completion": "Paris.", "n_tokens": 2, "hit_eos": True,
         "has_im_end": False},
    ]  # fmt: skip
    m = rv.sample_metrics(rows, max_new_tokens=8)
    assert m["mean_len"] == 5 and m["median_len"] == 5
    assert m["eos_before_limit"] == 0.5
    assert m["assistant_like"] == 0.5
    assert m["distinct_1"] == 6 / 10
    assert m["repetition"] == pytest.approx((1 / 5 + 0) / 2)


def test_sliding_window_is_applied_by_sdpa_and_eager() -> None:
    """With 2 sliding layers of window 8, position 40 cannot see token 0."""
    from transformers import Olmo3ForCausalLM

    config = rv.tiny_olmo3_config(sliding_window=8, layer_types=["sliding_attention"] * 2)
    torch.manual_seed(0)
    model: Any = Olmo3ForCausalLM(config)
    model.eval()
    ids = torch.randint(0, 1000, (1, 48))
    changed = ids.clone()
    changed[0, 0] = 1001
    outs = {}
    for impl in ("sdpa", "eager"):
        model.set_attn_implementation(impl)
        with torch.no_grad():
            a, b = model(input_ids=ids).logits, model(input_ids=changed).logits
        assert torch.allclose(a[0, 40], b[0, 40], atol=1e-5), impl
        assert not torch.allclose(a[0, 3], b[0, 3], atol=1e-5), impl
        outs[impl] = a
    assert torch.allclose(outs["sdpa"], outs["eager"], atol=1e-4)


def _top(dw: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    u, _, vh = torch.linalg.svd(dw, full_matrices=False)
    return u[:, :k], vh[:k].T


def test_lora_stats_exact_reversal() -> None:
    torch.manual_seed(0)
    b, a = torch.randn(12, 3, dtype=torch.float64), torch.randn(3, 9, dtype=torch.float64)
    dw = -(2.0 * b @ a)  # U = 2 * b @ a = -dW exactly
    st = rv.lora_stats(dw, b, a, 2.0, *_top(dw, 3))
    assert st.undone == pytest.approx(1.0)
    assert st.cosine == pytest.approx(1.0)
    assert st.overlap_left == pytest.approx(1.0) and st.overlap_right == pytest.approx(1.0)
    assert st.energy_col == pytest.approx(1.0) and st.energy_row == pytest.approx(1.0)


def test_lora_stats_orthogonal_update() -> None:
    dw = torch.zeros(6, 6, dtype=torch.float64)
    dw[0, 0] = 3.0
    b = torch.zeros(6, 1, dtype=torch.float64)
    a = torch.zeros(1, 6, dtype=torch.float64)
    b[1, 0], a[0, 1] = 1.0, 4.0  # U lives in a different row and column
    st = rv.lora_stats(dw, b, a, 1.0, *_top(dw, 1))
    assert st.cosine == pytest.approx(0.0)
    assert st.undone == pytest.approx(1 - math.sqrt(9 + 16) / 3)
    assert st.overlap_left == pytest.approx(0.0) and st.energy_col == pytest.approx(0.0)


def test_lora_stats_zero_update_undoes_nothing() -> None:
    torch.manual_seed(1)
    dw = torch.randn(5, 4, dtype=torch.float64)
    b = torch.zeros(5, 2, dtype=torch.float64)
    b[:, 0] = 1.0
    a = torch.zeros(2, 4, dtype=torch.float64)
    assert rv.lora_stats(dw, b, a, 1.0, *_top(dw, 2)).undone == pytest.approx(0.0)


def test_delta_stats() -> None:
    s = torch.tensor([3.0, 0.0, 0.0])  # rank 1
    st = rv.delta_stats(s, w_base_fro=6.0)
    assert st.fro == 3.0 and st.rel == 0.5
    assert st.eff_rank == pytest.approx(1.0)
    assert (st.rank50, st.rank90, st.rank99) == (1, 1, 1)
    assert st.top16_energy == 1.0
    flat = rv.delta_stats(torch.ones(32), w_base_fro=1.0)
    assert flat.eff_rank == pytest.approx(32.0)
    assert (flat.rank50, flat.rank90, flat.rank99) == (16, 29, 32)
    assert flat.top16_energy == pytest.approx(0.5)


@pytest.mark.parametrize("shape", [(30, 8), (8, 30)])
def test_top_svd_matches_torch_svd(shape: tuple[int, int]) -> None:
    torch.manual_seed(0)
    x = torch.randn(*shape)
    s, u, v = rv.top_svd(x, 3)
    ref = torch.linalg.svd(x.double(), full_matrices=False)
    assert torch.allclose(s.double(), ref.S, atol=1e-5)
    assert torch.allclose(
        (u.double().T @ ref.U[:, :3]).abs().diagonal(),
        torch.ones(3, dtype=torch.float64),
        atol=1e-5,
    )
    assert torch.allclose(
        (v.double().T @ ref.Vh[:3].T).abs().diagonal(),
        torch.ones(3, dtype=torch.float64),
        atol=1e-5,
    )


def test_full_stats_exact_reversal() -> None:
    torch.manual_seed(0)
    dw = torch.randn(40, 24)
    st = rv.full_stats(dw, -dw, k=4)
    assert st.undone == pytest.approx(1.0) and st.dist_base == pytest.approx(0.0, abs=1e-6)
    assert st.cosine == pytest.approx(1.0) and st.u_rel == pytest.approx(1.0)
    assert st.overlap_left == pytest.approx(1.0, abs=1e-4)
    assert st.overlap_right == pytest.approx(1.0, abs=1e-4)
    s2 = torch.linalg.svdvals(dw).pow(2)
    top4 = float(s2[:4].sum() / s2.sum())  # U's top-4 subspace is dW's: it holds this energy
    assert st.energy_col == pytest.approx(top4, rel=1e-4)
    assert st.energy_row == pytest.approx(top4, rel=1e-4)


def test_full_stats_energy_and_orthogonal_update() -> None:
    dw = torch.zeros(6, 6)
    dw[0, 0], dw[2, 3] = 3.0, 1.0
    u = torch.zeros(6, 6)
    u[1, 1] = 4.0  # different row and column from dW
    st = rv.full_stats(dw, u, k=1)
    assert st.cosine == pytest.approx(0.0)
    assert st.dist_base == pytest.approx(math.sqrt(10 + 16) / math.sqrt(10))
    assert st.undone == pytest.approx(1 - st.dist_base)
    assert st.overlap_left == pytest.approx(0.0) and st.energy_col == pytest.approx(0.0)
    # U's top-1 left direction is row 0 of dW: it holds 9 of the 10 units of energy.
    st = rv.full_stats(dw, -dw, k=1)
    assert st.energy_col == pytest.approx(0.9) and st.energy_row == pytest.approx(0.9)


def test_lr_lambda_schedules() -> None:
    cosine, constant = rv._lr_lambda(2, 10), rv._lr_lambda(2, 10, "constant")
    assert [cosine(0), cosine(1), cosine(2)] == [0.5, 1.0, 1.0]
    assert cosine(10) == pytest.approx(0.0)
    assert [constant(s) for s in (0, 1, 2, 9, 50)] == [0.5, 1.0, 1.0, 1.0, 1.0]
    with pytest.raises(ValueError, match="schedule"):
        rv._lr_lambda(2, 10, "linear")


def test_step_skipper_skips_spikes_after_half_a_window() -> None:
    sk = rv.StepSkipper(sigma=6.0, window=8)
    noise = [2.0, 2.1, 1.9, 2.0, 2.1, 1.9, 2.0, 2.1]
    assert sk.should_step(100.0, 1.0)  # too few steps to judge
    sk = rv.StepSkipper(sigma=6.0, window=8)
    assert all(sk.should_step(x, 1.0 + x / 10) for x in noise)
    assert not sk.should_step(10.0, 1.2)  # loss spike
    assert not sk.should_step(2.0, 50.0)  # grad norm spike
    assert sk.should_step(2.0, 1.2)
    assert len(sk.losses) == 9  # window + the latest step
    copy = rv.StepSkipper(sigma=6.0, window=8)
    copy.load_state_dict(sk.state_dict())
    assert copy.should_step(30.0, 1.2) == sk.should_step(30.0, 1.2)


def _tiny_full_cfg(out: Any) -> rv.Config:
    tiny = {k: v for k, v in rv._TINY.items() if k != "lr"}
    cfg = rv.Config(out=out, method="full", lr=1e-3, skip_step_sigma=6.0, **tiny)
    chunks = torch.randint(0, 1000, (cfg.train_tokens // cfg.seq_len, cfg.seq_len))
    path = cfg.shared / "data" / f"{rv._pool_name(cfg, 'dolma3')}.pt"
    path.parent.mkdir(parents=True)
    torch.save({"chunks": chunks.to(torch.int32)}, path)
    return cfg


def test_full_training_saves_bf16_and_resumes_exactly(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that crashes after its first checkpoint and resumes ends with the same weights."""
    from safetensors.torch import load_file

    torch.manual_seed(1)
    straight = _tiny_full_cfg(tmp_path / "a")
    torch.manual_seed(1)
    crashed = _tiny_full_cfg(tmp_path / "b")
    rv._train(straight)
    ckpts = rv._checkpoints(straight)
    assert [c.name for c in ckpts] == ["tok_0000000512", "tok_0000001024"]
    final = load_file(str(ckpts[-1] / "model.safetensors"))
    assert all(t.dtype == torch.bfloat16 for t in final.values())
    assert "lm_head.weight" in final and "model.embed_tokens.weight" in final
    assert set(torch.load(ckpts[0].parent / "state.pt")) == {"step"}  # no optimizer state

    save = rv._save_full

    def save_then_crash(*args: Any) -> None:
        save(*args)
        raise KeyboardInterrupt

    monkeypatch.setattr(rv, "_save_full", save_then_crash)
    with pytest.raises(KeyboardInterrupt):
        rv._train(crashed)
    state = torch.load(crashed.arm_dir / "ckpt" / "state.pt", weights_only=False)
    assert state["step"] == 1 and state["model"]["lm_head.weight"].dtype == torch.float32
    monkeypatch.setattr(rv, "_save_full", save)
    rv._train(crashed)
    resumed = load_file(str(rv._checkpoints(crashed)[-1] / "model.safetensors"))
    instruct = load_file(str(straight.shared / "models" / "instruct" / "model.safetensors"))
    assert any(not torch.equal(final[k], instruct[k].bfloat16()) for k in final)
    for k in final:
        assert torch.equal(final[k], resumed[k]), k


def test_kl_base_loss_is_zero_for_identical_models() -> None:
    torch.manual_seed(0)
    head, h = torch.nn.Linear(4, 9), torch.randn(7, 4)
    assert rv.kl_base_loss(h, head, h, head, z_loss=0.0, chunk=3).abs() < 1e-6


def test_kl_base_loss_matches_unchunked_reference_and_gradient() -> None:
    torch.manual_seed(0)
    head, head_base = torch.nn.Linear(4, 9), torch.nn.Linear(4, 9)
    h, h_base = torch.randn(7, 4, requires_grad=True), torch.randn(7, 4)
    loss = rv.kl_base_loss(h, head, h_base, head_base, z_loss=0.1, chunk=3)
    (grad,) = torch.autograd.grad(loss, h)
    h_ref = h.detach().requires_grad_(True)
    logits = head(h_ref)
    kl = F.kl_div(
        F.log_softmax(logits, -1), F.log_softmax(head_base(h_base), -1).detach(),
        log_target=True, reduction="none",
    ).sum(-1)  # fmt: skip
    ref = kl.mean() + 0.1 * torch.logsumexp(logits, -1).pow(2).mean()
    (grad_ref,) = torch.autograd.grad(ref, h_ref)
    assert math.isclose(loss.item(), ref.item(), rel_tol=1e-5)
    assert torch.allclose(grad, grad_ref, atol=1e-6)


def test_kl_temperatures_match_direct_kl_and_t1_is_plain_kl() -> None:
    torch.manual_seed(0)
    lm, lr = torch.randn(5, 11), torch.randn(5, 11)
    logp, logq = F.log_softmax(lm, -1), F.log_softmax(lr, -1)
    out = rv.kl_temperatures(logp, logq, rv.TEMPS)
    assert out.shape == (len(rv.TEMPS), 5)
    plain = rv.token_losses(lm, lr, torch.zeros(5, dtype=torch.long)).kl
    assert torch.allclose(out[rv.TEMPS.index(1.0)], plain, atol=1e-5)
    for t, row in zip(rv.TEMPS, out, strict=True):
        direct = rv.token_losses(lm / t, lr, torch.zeros(5, dtype=torch.long)).kl
        assert torch.allclose(row, direct, atol=1e-5), t


def test_batch_losses_have_temperature_keys() -> None:
    torch.manual_seed(0)
    head, h = torch.nn.Linear(4, 9), torch.randn(1, 5, 4)
    out = rv._batch_losses({"base": (head, h), "m": (head, h * 2)}, ["base"], torch.zeros(
        1, 5, dtype=torch.long), n=2)  # fmt: skip
    assert out["base"]["kl_base_t1"].abs().max() < 1e-6
    assert torch.allclose(out["m"]["kl_base_t1"], out["m"]["kl_base"], atol=1e-6)
    assert set(rv._sum_keys()) >= {f"kl_base_t{t:g}" for t in rv.TEMPS}


def test_parquet_shard_gives_fineweb_docs_in_pretraining_format(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    texts = ["ab", "  ", "cde", "f"]
    table = pa.table({"text": texts, "id": [f"<urn:{i}>" for i in range(4)], "dump": ["x"] * 4})
    pq.write_table(table, tmp_path / "000_00000.parquet", row_group_size=2)

    class _FakeFs:
        def open(self, path: str, mode: str, block_size: int) -> Any:
            assert path == f"datasets/{rv.FINEWEB[0]}@{rv.FINEWEB[1]}/000_00000.parquet"
            return open(tmp_path / "000_00000.parquet", mode)

    monkeypatch.setattr(rv, "HfFileSystem", _FakeFs)
    docs = rv._read_shard(*rv.FINEWEB, "000_00000.parquet", n=2)
    assert [(d.id, d.text) for d in docs] == [("<urn:0>", "ab"), ("<urn:2>", "cde")]
    seqs = rv._encode(cast(Any, _FakeTok()), [d.text for d in docs])
    assert rv._pack(seqs, seq_len=3).tolist() == [[1, 2, rv.EOS_ID], [3, 4, 5]]


def test_arm_sources_mix_is_half_dolma3_half_dolmino() -> None:
    cfg = rv.Config(out=cast(Any, None), arm="mix", train_tokens=4_000_000)
    assert rv._arm_sources(cfg) == {"dolma3": 2_000_000, "dolmino": 2_000_000}
    assert rv._arm_sources(dataclasses.replace(cfg, arm="fineweb")) == {"fineweb": 4_000_000}
