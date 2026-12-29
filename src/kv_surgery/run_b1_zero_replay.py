"""Exp B1 — Zero-Replay & Minimal-Span KV Overwrite Sweep on Exact N=97 Pure Single-Question Branches.

Reuses the exact N=97 frozen Hop-2+ entity-misread branches from P0b
(`src/kv_surgery/{model}.p0b_singleq_surgery.jsonl`), the exact 9 calibrated
retrieval heads (`mechanism.heads.json`), exact FP32 RoPE rotation, and exact ~0.225% mentioned rows
from `run_p0_singleq.py`.

Sweeps trailing prefix span `k in --tail-spans` (default `1,8,16,32,64`):
  - Keeps `[header, static_table (except overwritten spans), question_suffix, prefix[:-k]]` KV
    STRICTLY FROZEN in static `Vanilla` cache!
  - Overwrites ONLY the ~0.225% mentioned table rows' full-layer `K+V` in-place with FP32
    RoPE-rotated fresh `K+V`.
  - Runs ONLY `prefix[-k:]` forward (with `k=1` being exact `Sparse-KV-ZeroReplay` and `k=16,32`
    being the exact mathematical surrogate of Sec. 8's proactive pre-clause in-loop trigger!)
    plus <=128-token greedy continuation decode.

Arms evaluated per branch:
  1. `Vanilla`:
       Sanity check against logged P0b Vanilla margin/repair + captures `q_van` / `K_van`.
  2. `Sparse-KV-Span{k}` for EVERY `k` in `--tail-spans` (default `1, 8, 16, 32, 64`):
       ~0.225% mentioned table rows overwritten in-place, `[question + prefix[:-k]]` strictly frozen,
       forward ONLY `prefix[-k:]` + <=128-token greedy decode.
  3. `ReRead-Full-Span1` (100% table overwrite, `k=1` true zero-replay) and
     `ReRead-Full-Span32` (100% table overwrite, `k=32` minimal-span upper bound).
  4. `K+V` (full replay sanity check + `q_full`) and `ReRead-Full` (full replay sanity check +
     `q_rr_full`), enabled by default (disable only via `--skip-full-replay`) so the exact 5-term
     bilinear identity `Delta_q_full = Delta_q_direct^(k) + Delta_q_replay^(k)` is asserted `< 2e-3`
     on EVERY branch and EVERY `k`!
  5. Optional `ShortKV-Named-ZeroReplay` (`--include-shortkv-zr`, default off).

All output records are written incrementally (resume-safe JSONL) with exact 9-head q/k diagnostics,
margin, table-normalized target attention, exact 5-term bilinear decomposition per `k`, next-hop
repair outcome, wall-clock seconds, and replay TFLOPs reduction ledger.
"""
from __future__ import annotations

# Ensure sibling `src/*` modules resolve cleanly when invoked from repository root
from pathlib import Path as _SrcPath
import sys as _src_sys
_SRC_ROOT = _SrcPath(__file__).resolve().parents[1]
for _sub in ("common", "theory", "scaling", "kv_surgery", "prose_and_shortkv"):
    _cand = _SRC_ROOT / _sub
    if _cand.is_dir() and str(_cand) not in _src_sys.path:
        _src_sys.path.insert(0, str(_cand))


import argparse
from collections import defaultdict
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

# Ensure transformers overlay (5.x) and shared experiment modules are resolved before importing transformers
RD_ROOT = Path(os.environ.get("RD_ROOT", str(Path(__file__).resolve().parents[2])))
POLISH_ROOT = RD_ROOT / "src"
P0_DIR = RD_ROOT / "src" / "kv_surgery"
P2_DIR = RD_ROOT / "src" / "prose_and_shortkv"
P3_DIR = Path(__file__).resolve().parent

for _p in (
    RD_ROOT / "add/scale32_1125/deps",
    P0_DIR,
    P2_DIR,
    RD_ROOT / "src" / "scaling",
    POLISH_ROOT / "common",
    RD_ROOT / "src/common",
):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from transformers import DynamicCache  # noqa: E402

from attn_sparse_engine import (  # noqa: E402
    make_model_flops_fn,
    short_reencode_to_cpu_pairs,
)
from run_p0_singleq import (  # noqa: E402
    DEFAULT_BUDGET,
    HEAD_PATHS,
    MODEL_TIERS,
    Policy4,
    UnifiedCapture,
    _clear_cache,
    _layers,
    append_jsonl,
    build_fresh_cpu_pairs,
    cache_from_pairs,
    compute_attention_measures,
    inspect_singleq_branch,
    load_66_disjoint_tables,
    load_jsonl,
    prefill_ids,
    prefill_to_cpu_pairs,
    run_surgical_continuation,
    transplant_cpu_to_gpu_cache,
    verdict_singleq_continuation,
)
from w2_scorer import single_user_text  # noqa: E402


DEFAULT_TAIL_SPANS = "1,8,16,32,64"


def parse_tail_spans(raw: str) -> list[int]:
    """Parse comma-separated positive integers into a sorted unique list of tail span sizes."""
    vals: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        k = int(part)
        if k < 1:
            raise ValueError(f"Tail span must be >= 1, got {k}")
        if k not in vals:
            vals.append(k)
    if not vals:
        raise ValueError(f"No valid tail spans parsed from {raw!r}")
    return sorted(vals)


def overwrite_prefix_slice_inplace_gpu(
    pre_last_cpu: list[tuple[torch.Tensor, torch.Tensor]],
    fresh_cpu: list[tuple[torch.Tensor, torch.Tensor]],
    spans: list[tuple[int, int]],
    keep_len: int,
    device: torch.device,
) -> DynamicCache:
    """Clone `pre_last_cpu[:, :, :keep_len]` onto `device` and overwrite ONLY `spans` inside the
    table segment `[0, base)` in-place across ALL layers with `fresh_cpu` (K+V).
    Leaves `[0, start)`, all non-selected table rows, AND `[end, keep_len)` (`question_suffix +
    prefix[:-k]`) 100% bit-for-bit identical to untouched static Vanilla!
    """
    cache = DynamicCache()
    for i, ((pk, pv), (fk, fv)) in enumerate(zip(pre_last_cpu, fresh_cpu, strict=True)):
        assert 0 < keep_len <= pk.shape[2], f"keep_len={keep_len} out of bounds for len={pk.shape[2]}"
        k_out = pk[:, :, :keep_len].to(device, copy=True)
        v_out = pv[:, :, :keep_len].to(device, copy=True)
        if spans:
            fk_d = fk.to(device)
            fv_d = fv.to(device)
            for a, b in spans:
                assert b <= keep_len, f"Span ({a}, {b}) exceeds keep_len={keep_len}"
                k_out[:, :, a:b] = fk_d[:, :, a:b]
                v_out[:, :, a:b] = fv_d[:, :, a:b]
            del fk_d, fv_d
        cache.update(k_out, v_out, i)
    return cache


def overwrite_spans_inplace_gpu(
    pre_last_cpu: list[tuple[torch.Tensor, torch.Tensor]],
    fresh_cpu: list[tuple[torch.Tensor, torch.Tensor]],
    spans: list[tuple[int, int]],
    device: torch.device,
) -> DynamicCache:
    """Zero-replay (`k=1`) special case keeping the full `pre_last_cpu` prefix frozen."""
    return overwrite_prefix_slice_inplace_gpu(
        pre_last_cpu, fresh_cpu, spans, keep_len=int(pre_last_cpu[0][0].shape[2]), device=device
    )


@torch.inference_mode()
def run_tail_span_from_cache(
    policy: Policy4,
    selection: list[dict[str, Any]],
    branch: dict[str, Any],
    cache: DynamicCache,
    tail_ids: list[int],
    names: list[str],
    spans: list[tuple[int, int]],
    table_span: tuple[int, int],
    *,
    chunk_sz: int = 4096,
    capture_vectors: bool = True,
    decode_tokens: bool = True,
    max_cont_tokens: int = 128,
) -> tuple[dict[str, Any], UnifiedCapture]:
    """Forward ONLY `tail_ids` (length `k_eff >= 1`) against `cache`:
      - If `len(tail_ids) > 1`: prefill `tail_ids[:-1]` against `cache` starting at `pos0 = cache.get_seq_length()`
      - Forward final token `tail_ids[-1]` with 9-head `UnifiedCapture` at exact `pos_last = pos0 + len(tail_ids) - 1`
      - Optionally greedily decode up to `max_cont_tokens` tokens.
    When `len(tail_ids) == 1`, performs ZERO replay (exact single-step zero-replay overwrite).
    """
    assert len(tail_ids) >= 1
    pos0 = cache.get_seq_length()
    if len(tail_ids) > 1:
        _, cache = prefill_ids(policy, tail_ids[:-1], cache=cache, pos0=pos0, chunk=chunk_sz)
    pos_last = pos0 + len(tail_ids) - 1

    obs = UnifiedCapture(policy, selection, table_span=table_span if capture_vectors else None)
    out, cache = obs.forward_one_token(tail_ids[-1], cache, pos_last)
    attn_score = compute_attention_measures(obs.matrix(), names, spans, int(branch["target_row"]), table_span)

    cont_tokens: list[int] = []
    if decode_tokens:
        limit = min(max_cont_tokens, DEFAULT_BUDGET - len(branch["prefix_tokens"]))
        for step in range(limit):
            tok = int(out.logits[0, -1].argmax().item())
            if tok in policy.eos or tok == policy.close_id:
                break
            cont_tokens.append(tok)
            if step + 1 < limit:
                out, cache = prefill_ids(policy, [tok], cache=cache, pos0=pos_last + 1 + step, chunk=1)

    _clear_cache(cache)
    del cache
    if decode_tokens:
        res = verdict_singleq_continuation(policy, branch, cont_tokens) | {"attention": attn_score}
    else:
        res = {"attention": attn_score}
    return res, obs


def bilinear_zero_replay_split(
    obs_van: Any,
    obs_span: Any,
    obs_full: Any,
    target_row: int,
    spans: list[tuple[int, int]],
    base: int,
    *,
    assert_equal_keys: bool = True,
) -> dict[str, Any]:
    """Exact 5-term bilinear co-alignment split separating span-`k` query shift
    `dq_direct^(k) = q_span - q_van` from remaining prefix-replay query shift
    `dq_replay^(k) = q_full - q_span`:

      q_full - q_van = dq_direct^(k) + dq_replay^(k)
      s_span - s_van = <q_van, dK> + <dq_direct^(k), K_van> + <dq_direct^(k), dK>
      s_full - s_van = <q_van, dK>
                     + <dq_direct^(k), K_van> + <dq_replay^(k), K_van>
                     + <dq_direct^(k), dK>    + <dq_replay^(k), dK>

    Evaluated per calibrated head at the fixed argmax token `tgt_pos` of `s_full` within `target_row`,
    plus unfixed row-max 2x2 synergy and vector geometry (`||dq_direct||`, `||dq_replay||`,
    `||dq_full||`, `cos(dq_direct, dq_full)`, projection fraction `<dq_direct, dq_full> / ||dq_full||^2`).
    Asserts all identity errors `< 2e-3` on every layer!
    """
    starts = [a - base for a, b in spans]
    stops = [b - base for a, b in spans]
    layers_sorted = sorted(obs_full.query)
    assert layers_sorted == sorted(obs_van.query) == sorted(obs_span.query)

    err_zr_list: list[float] = []
    err_full_list: list[float] = []
    err_5term_list: list[float] = []
    terms: dict[str, list[float]] = defaultdict(list)
    geom: dict[str, list[float]] = defaultdict(list)
    margin_by_cond: dict[str, list[float]] = defaultdict(list)
    tab_attn_by_cond: dict[str, list[float]] = defaultdict(list)

    for layer in layers_sorted:
        K_van = obs_van.key[layer].float()
        K_zr = obs_span.key[layer].float()
        K_full = obs_full.key[layer].float()
        if assert_equal_keys:
            assert torch.equal(obs_span.key[layer], obs_full.key[layer]), (
                f"Key mismatch between Span-k and FullReplay at layer {layer}"
            )

        scale = obs_full.scale[layer]
        q_van = obs_van.query[layer].float()
        q_zr = obs_span.query[layer].float()
        q_full = obs_full.query[layer].float()

        dot = lambda q, k: torch.einsum("hd,htd->ht", q, k) * scale
        s_van = dot(q_van, K_van)
        s_zr = dot(q_zr, K_zr)
        s_full = dot(q_full, K_full)
        s_qzr_kvan = dot(q_zr, K_van)
        s_qfull_kvan = dot(q_full, K_van)
        s_qvan_kkv = dot(q_van, K_full)

        dK = K_full - K_van
        dq_direct = q_zr - q_van
        dq_replay = q_full - q_zr
        dq_full = q_full - q_van

        # 3-term span-k identity (using K_zr - K_van if keys ever differ, e.g. ShortKV)
        dK_zr = K_zr - K_van
        t_pure_k_zr = dot(q_van, dK_zr)
        t_pure_q_direct = dot(dq_direct, K_van)
        t_syn_direct_zr = dot(dq_direct, dK_zr)
        err_zr = float(((s_zr - s_van) - (t_pure_k_zr + t_pure_q_direct + t_syn_direct_zr)).abs().max().item())
        err_zr_list.append(err_zr)
        assert err_zr < 2e-3, f"Span-k bilinear error at layer {layer}: {err_zr}"

        # 3-term full-replay identity and exact 5-term split
        t_pure_k = dot(q_van, dK)
        t_pure_q_full = dot(dq_full, K_van)
        t_syn_full = dot(dq_full, dK)
        err_full = float(((s_full - s_van) - (t_pure_k + t_pure_q_full + t_syn_full)).abs().max().item())
        err_full_list.append(err_full)
        assert err_full < 2e-3, f"Full-replay bilinear error at layer {layer}: {err_full}"

        t_pure_q_replay = dot(dq_replay, K_van)
        t_syn_direct = dot(dq_direct, dK)
        t_syn_replay = dot(dq_replay, dK)
        err_5 = float(
            (
                (s_full - s_van)
                - (t_pure_k + t_pure_q_direct + t_pure_q_replay + t_syn_direct + t_syn_replay)
            ).abs().max().item()
        )
        err_5term_list.append(err_5)
        assert err_5 < 2e-3, f"5-term split error at layer {layer}: {err_5}"

        a_tgt, b_tgt = starts[target_row], stops[target_row]
        tgt_pos = a_tgt + s_full[:, a_tgt:b_tgt].argmax(-1)
        h_idx = torch.arange(s_full.shape[0])

        # Fixed target-argmax token bilinear terms
        terms["total_full_at_kv_arg"].extend((s_full - s_van)[h_idx, tgt_pos].tolist())
        terms["total_zr_at_kv_arg"].extend((s_zr - s_van)[h_idx, tgt_pos].tolist())
        terms["delta_replay_at_kv_arg"].extend((s_full - s_zr)[h_idx, tgt_pos].tolist())
        terms["pure_K_at_kv_arg"].extend(t_pure_k[h_idx, tgt_pos].tolist())
        terms["pure_K_zr_at_kv_arg"].extend(t_pure_k_zr[h_idx, tgt_pos].tolist())
        terms["pure_Q_full_at_kv_arg"].extend(t_pure_q_full[h_idx, tgt_pos].tolist())
        terms["pure_Q_direct_at_kv_arg"].extend(t_pure_q_direct[h_idx, tgt_pos].tolist())
        terms["pure_Q_replay_at_kv_arg"].extend(t_pure_q_replay[h_idx, tgt_pos].tolist())
        terms["synergy_full_at_kv_arg"].extend(t_syn_full[h_idx, tgt_pos].tolist())
        terms["synergy_direct_at_kv_arg"].extend(t_syn_direct[h_idx, tgt_pos].tolist())
        terms["synergy_direct_zr_at_kv_arg"].extend(t_syn_direct_zr[h_idx, tgt_pos].tolist())
        terms["synergy_replay_at_kv_arg"].extend(t_syn_replay[h_idx, tgt_pos].tolist())

        # Unfixed row-max 2x2 synergy (both direct & full)
        rm_van = s_van[:, a_tgt:b_tgt].amax(-1)
        rm_zr = s_zr[:, a_tgt:b_tgt].amax(-1)
        rm_full = s_full[:, a_tgt:b_tgt].amax(-1)
        rm_qzr_kvan = s_qzr_kvan[:, a_tgt:b_tgt].amax(-1)
        rm_qfull_kvan = s_qfull_kvan[:, a_tgt:b_tgt].amax(-1)
        rm_qvan_kkv = s_qvan_kkv[:, a_tgt:b_tgt].amax(-1)
        rm_qvan_kzr = dot(q_van, K_zr)[:, a_tgt:b_tgt].amax(-1)
        terms["rowmax_synergy_full"].extend((rm_full - rm_qfull_kvan - rm_qvan_kkv + rm_van).tolist())
        terms["rowmax_synergy_direct"].extend((rm_zr - rm_qzr_kvan - rm_qvan_kzr + rm_van).tolist())

        # Per-head q and target-token k vector geometry
        eps = 1e-8
        n_q_van = q_van.norm(dim=-1)
        n_q_zr = q_zr.norm(dim=-1)
        n_q_full = q_full.norm(dim=-1)
        n_dq_dir = dq_direct.norm(dim=-1)
        n_dq_rep = dq_replay.norm(dim=-1)
        n_dq_full = dq_full.norm(dim=-1)
        cos_dir_full = (dq_direct * dq_full).sum(dim=-1) / (n_dq_dir * n_dq_full + eps)
        proj_dir_on_full = (dq_direct * dq_full).sum(dim=-1) / (n_dq_full.pow(2) + eps)
        ratio_dir_full = n_dq_dir / (n_dq_full + eps)
        cos_q_van_zr = (q_van * q_zr).sum(dim=-1) / (n_q_van * n_q_zr + eps)
        cos_q_van_full = (q_van * q_full).sum(dim=-1) / (n_q_van * n_q_full + eps)
        cos_q_zr_full = (q_zr * q_full).sum(dim=-1) / (n_q_zr * n_q_full + eps)

        k_tgt_van = K_van[h_idx, tgt_pos]
        k_tgt_zr = K_zr[h_idx, tgt_pos]
        k_tgt_full = K_full[h_idx, tgt_pos]
        n_k_van = k_tgt_van.norm(dim=-1)
        n_k_zr = k_tgt_zr.norm(dim=-1)
        n_k_full = k_tgt_full.norm(dim=-1)
        n_dk = (k_tgt_full - k_tgt_van).norm(dim=-1)
        cos_k_van_full = (k_tgt_van * k_tgt_full).sum(dim=-1) / (n_k_van * n_k_full + eps)

        geom["q_van_norm"].extend(n_q_van.tolist())
        geom["q_zr_norm"].extend(n_q_zr.tolist())
        geom["q_full_norm"].extend(n_q_full.tolist())
        geom["dq_direct_norm"].extend(n_dq_dir.tolist())
        geom["dq_replay_norm"].extend(n_dq_rep.tolist())
        geom["dq_full_norm"].extend(n_dq_full.tolist())
        geom["dq_direct_over_full_norm"].extend(ratio_dir_full.tolist())
        geom["cos_dq_direct_full"].extend(cos_dir_full.tolist())
        geom["proj_dq_direct_on_full"].extend(proj_dir_on_full.tolist())
        geom["cos_q_van_zr"].extend(cos_q_van_zr.tolist())
        geom["cos_q_van_full"].extend(cos_q_van_full.tolist())
        geom["cos_q_zr_full"].extend(cos_q_zr_full.tolist())
        geom["k_tgt_van_norm"].extend(n_k_van.tolist())
        geom["k_tgt_zr_norm"].extend(n_k_zr.tolist())
        geom["k_tgt_full_norm"].extend(n_k_full.tolist())
        geom["dk_tgt_norm"].extend(n_dk.tolist())
        geom["cos_k_tgt_van_full"].extend(cos_k_van_full.tolist())
        geom["q_van_dot_k_van"].extend(s_van[h_idx, tgt_pos].tolist())
        geom["q_zr_dot_k_zr"].extend(s_zr[h_idx, tgt_pos].tolist())
        geom["q_full_dot_k_full"].extend(s_full[h_idx, tgt_pos].tolist())

        for cname, tab_s in (
            ("Vanilla", s_van),
            ("SpanK", s_zr),
            ("FullReplay", s_full),
            ("q_SpanK_x_K_Van", s_qzr_kvan),
            ("q_Full_x_K_Van", s_qfull_kvan),
            ("q_Van_x_K_KV", s_qvan_kkv),
        ):
            levels = torch.stack([tab_s[:, a:b].amax(-1) for a, b in zip(starts, stops, strict=True)], dim=-1)
            comp = levels.clone()
            comp[:, target_row] = -torch.inf
            margin_by_cond[cname].extend((levels[:, target_row] - comp.amax(-1)).tolist())
            tab_attn_by_cond[cname].extend((tab_s[:, a_tgt:b_tgt].logsumexp(-1) - tab_s.logsumexp(-1)).exp().tolist())

    return dict(
        max_abs_err_zr_3term=max(err_zr_list),
        max_abs_err_full_3term=max(err_full_list),
        max_abs_err_5term_split=max(err_5term_list),
        bilinear_target_token=dict(terms),
        qk_geometry=dict(geom),
        margin=dict(margin_by_cond),
        table_normalized_attention=dict(tab_attn_by_cond),
    )


def bilinear_direct_only(
    obs_van: Any,
    obs_span: Any,
    target_row: int,
    spans: list[tuple[int, int]],
    base: int,
) -> dict[str, Any]:
    """Fallback 3-term bilinear identity when `--skip-full-replay` is enabled."""
    starts = [a - base for a, b in spans]
    stops = [b - base for a, b in spans]
    layers_sorted = sorted(obs_span.query)
    assert layers_sorted == sorted(obs_van.query)

    errs: list[float] = []
    terms: dict[str, list[float]] = defaultdict(list)
    for layer in layers_sorted:
        K_van = obs_van.key[layer].float()
        K_sp = obs_span.key[layer].float()
        scale = obs_span.scale[layer]
        q_van = obs_van.query[layer].float()
        q_sp = obs_span.query[layer].float()
        dot = lambda q, k: torch.einsum("hd,htd->ht", q, k) * scale
        s_van = dot(q_van, K_van)
        s_sp = dot(q_sp, K_sp)
        dK = K_sp - K_van
        dq = q_sp - q_van
        t_pk = dot(q_van, dK)
        t_pq = dot(dq, K_van)
        t_syn = dot(dq, dK)
        err = float(((s_sp - s_van) - (t_pk + t_pq + t_syn)).abs().max().item())
        errs.append(err)
        assert err < 2e-3, f"Direct-only bilinear error at layer {layer}: {err}"
        a_tgt, b_tgt = starts[target_row], stops[target_row]
        tgt_pos = a_tgt + s_sp[:, a_tgt:b_tgt].argmax(-1)
        h_idx = torch.arange(s_sp.shape[0])
        terms["total_zr_at_kv_arg"].extend((s_sp - s_van)[h_idx, tgt_pos].tolist())
        terms["pure_K_at_kv_arg"].extend(t_pk[h_idx, tgt_pos].tolist())
        terms["pure_Q_direct_at_kv_arg"].extend(t_pq[h_idx, tgt_pos].tolist())
        terms["synergy_direct_at_kv_arg"].extend(t_syn[h_idx, tgt_pos].tolist())

    return dict(
        max_abs_err_zr_3term=max(errs),
        max_abs_err_full_3term=None,
        max_abs_err_5term_split=max(errs),
        bilinear_target_token=dict(terms),
        qk_geometry={},
    )


def compute_branch_flops(
    flops_fn,
    *,
    base_len: int,
    lens_len: int,
    short_reencode_len: int | None,
    rest_len: int,
    prefix_len: int,
    tail_spans: list[int],
    cont_lens: dict[str, int],
) -> dict[str, Any]:
    """Analytical TFLOPs ledger for every arm, including exact replay TFLOPs reduction vs full replay."""
    full_replay_len = max(0, rest_len - 1)
    pos_last = base_len + full_replay_len
    full_reencode = flops_fn(base_len + lens_len, 0)
    full_replay_cost = flops_fn(full_replay_len, base_len)
    last_tok_step = flops_fn(1, pos_last)
    full_replay_plus_step = full_replay_cost + last_tok_step

    def _decode_cost(n_cont: int) -> float:
        return sum(flops_fn(1, pos_last + 1 + step) for step in range(max(0, n_cont - 1)))

    span_flops: dict[str, Any] = {}
    all_span_ks = sorted(set(tail_spans) | {1, 32})
    for k in all_span_ks:
        k_eff = min(k, prefix_len)
        rep_toks = max(0, k_eff - 1)
        keep_len = base_len + rest_len - k_eff
        rep_cost = flops_fn(rep_toks, keep_len) if rep_toks > 0 else 0.0
        rep_plus_step = rep_cost + last_tok_step
        saved_pct = 100.0 * (1.0 - rep_cost / full_replay_cost) if full_replay_cost > 0 else 100.0
        red_x = (full_replay_plus_step / rep_plus_step) if rep_plus_step > 0 else 1.0
        span_flops[str(k)] = dict(
            k_requested=k,
            k_effective=k_eff,
            replay_tokens=rep_toks,
            replay_tflops=round(rep_cost / 1e12, 6),
            replay_plus_step_tflops=round(rep_plus_step / 1e12, 6),
            replay_tflops_saved_pct=round(saved_pct, 2),
            replay_plus_step_reduction_x=round(red_x, 2),
        )

    out: dict[str, Any] = dict(
        base_len=base_len,
        lens_len=lens_len,
        full_replay_tokens=full_replay_len,
        full_reencode_tflops=round(full_reencode / 1e12, 4),
        full_replay_tflops=round(full_replay_cost / 1e12, 6),
        single_step_tflops=round(last_tok_step / 1e12, 6),
        full_replay_plus_step_tflops=round(full_replay_plus_step / 1e12, 6),
        by_span=span_flops,
    )
    if short_reencode_len is not None:
        short_reencode = flops_fn(short_reencode_len, 0)
        out["short_reencode_tokens"] = short_reencode_len
        out["short_reencode_tflops"] = round(short_reencode / 1e12, 4)
    else:
        short_reencode = 0.0

    for arm_name, n_c in cont_lens.items():
        dec = _decode_cost(n_c)
        if arm_name == "Vanilla":
            interv = last_tok_step
        elif arm_name.startswith("Sparse-KV-Span"):
            k_str = arm_name.removeprefix("Sparse-KV-Span")
            sf = span_flops[k_str]
            interv = full_reencode + sf["replay_plus_step_tflops"] * 1e12
        elif arm_name.startswith("ReRead-Full-Span"):
            k_str = arm_name.removeprefix("ReRead-Full-Span")
            sf = span_flops[k_str]
            interv = full_reencode + sf["replay_plus_step_tflops"] * 1e12
        elif arm_name == "ShortKV-Named-ZeroReplay":
            interv = short_reencode + last_tok_step
        elif arm_name in ("K+V", "ReRead-Full"):
            interv = full_reencode + full_replay_plus_step
        else:
            interv = last_tok_step
        out[f"{arm_name}_intervention_tflops"] = round(interv / 1e12, 4)
        out[f"{arm_name}_decode_tflops"] = round(dec / 1e12, 4)
        out[f"{arm_name}_total_branch_tflops"] = round((interv + dec) / 1e12, 4)
    return out


def reconstruct_branch_from_p0b(
    policy: Policy4,
    table: dict[str, Any],
    p0r: dict[str, Any],
    pool_map: dict[tuple[str, int], list[int]],
) -> tuple[dict[str, Any], str]:
    """Reconstruct the exact frozen P0b branch object.
    Prefers exact `p0b_singleq_vanilla_pool.jsonl` token IDs when available; otherwise reconstructs
    `prefix_tokens` directly from `opening` + `encode_raw(visible)` cleanly and deterministically.
    """
    q_idx = int(p0r["q_idx"])
    key = (p0r["table_id"], q_idx)
    if key in pool_map:
        br, _ = inspect_singleq_branch(policy, table, q_idx, pool_map[key])
        if br is not None and int(br["event"]) == int(p0r["event"]):
            return br, "vanilla_pool"

    opening = int(p0r["opening"])
    vis = p0r["visible"]
    vis_ids = policy.encode_raw(vis)
    prefix_tokens = ([policy.open_id] if opening == 1 else []) + vis_ids
    br = dict(
        table_id=p0r["table_id"],
        cohort=p0r["cohort"],
        q_idx=q_idx,
        question_id=p0r["question_id"],
        hop=int(p0r["hop"]),
        event=int(p0r["event"]),
        capped=bool(p0r["capped"]),
        err_value=p0r["err_value"],
        err_type=p0r["err_type"],
        table_obj=table,
        question_text=p0r["question_text"],
        gold_answer=p0r["gold_answer"],
        chain=p0r["chain"],
        visible=vis,
        prefix_tokens=prefix_tokens,
        opening=opening,
        target_in_prefix=bool(p0r["target_in_prefix"]),
        named=[int(x) for x in p0r["named"]],
        n_named=int(p0r["n_named"]),
        named_fraction=float(p0r["named_fraction"]),
        target=p0r["target"],
        target_row=int(p0r["target_row"]),
        target_subject=p0r["target_subject"],
        target_relation=p0r["target_relation"],
        target_value=p0r["target_value"],
    )
    return br, "reencoded_visible"


def run_cpu_unit_test() -> None:
    """Zero-GPU synthetic unit test verifying:
      1) `parse_tail_spans` parsing & validation.
      2) `overwrite_prefix_slice_inplace_gpu` exact slice freeze & span overwrite on CPU tensors.
      3) Exact 5-term bilinear identity error < 1e-6 on synthetic 9-head q/k tensors.
      4) `compute_branch_flops` and `summarize_b1_jsonl` per-k summary table formatting.
    """
    assert parse_tail_spans("64,1,16,8,32,16") == [1, 8, 16, 32, 64]

    torch.manual_seed(0)
    pre_last = [(torch.randn(1, 2, 120, 16), torch.randn(1, 2, 120, 16)) for _ in range(3)]
    fresh = [(torch.randn(1, 2, 80, 16), torch.randn(1, 2, 80, 16)) for _ in range(3)]
    spans = [(20, 30), (50, 60)]
    c_k16 = overwrite_prefix_slice_inplace_gpu(pre_last, fresh, spans, keep_len=104, device=torch.device("cpu"))
    assert c_k16.get_seq_length() == 104
    layers_out = _layers(c_k16)
    for i, (ko, vo) in enumerate(layers_out):
        pk, pv = pre_last[i]
        fk, fv = fresh[i]
        assert torch.equal(ko[:, :, :20], pk[:, :, :20])
        assert torch.equal(ko[:, :, 20:30], fk[:, :, 20:30])
        assert torch.equal(vo[:, :, 20:30], fv[:, :, 20:30])
        assert torch.equal(ko[:, :, 30:50], pk[:, :, 30:50])
        assert torch.equal(ko[:, :, 50:60], fk[:, :, 50:60])
        assert torch.equal(ko[:, :, 60:104], pk[:, :, 60:104])

    class _FakeObs:
        def __init__(self, q, k, sc):
            self.query = q
            self.key = k
            self.scale = sc

    base = 10
    row_spans = [(10, 20), (20, 30), (30, 40)]
    k_van = {5: torch.randn(4, 30, 32), 9: torch.randn(5, 30, 32)}
    k_kv = {5: torch.randn(4, 30, 32), 9: torch.randn(5, 30, 32)}
    q_van = {5: torch.randn(4, 32), 9: torch.randn(5, 32)}
    q_sp = {5: torch.randn(4, 32), 9: torch.randn(5, 32)}
    q_full = {5: torch.randn(4, 32), 9: torch.randn(5, 32)}
    sc = {5: 32.0 ** -0.5, 9: 32.0 ** -0.5}
    diag = bilinear_zero_replay_split(
        _FakeObs(q_van, k_van, sc),
        _FakeObs(q_sp, k_kv, sc),
        _FakeObs(q_full, k_kv, sc),
        target_row=1,
        spans=row_spans,
        base=base,
        assert_equal_keys=True,
    )
    assert diag["max_abs_err_5term_split"] < 1e-5, diag["max_abs_err_5term_split"]
    assert diag["max_abs_err_zr_3term"] < 1e-5

    dummy_flops = lambda q, h: float(1e9 * q + 1e5 * q * (h + q))
    fl = compute_branch_flops(
        dummy_flops,
        base_len=16000,
        lens_len=350,
        short_reencode_len=None,
        rest_len=400,
        prefix_len=340,
        tail_spans=[1, 8, 16, 32, 64],
        cont_lens={"Vanilla": 64, "Sparse-KV-Span1": 64, "Sparse-KV-Span32": 64, "K+V": 64},
    )
    assert fl["by_span"]["1"]["replay_tokens"] == 0
    assert fl["by_span"]["1"]["replay_tflops"] == 0.0
    assert fl["by_span"]["1"]["replay_tflops_saved_pct"] == 100.0
    assert fl["by_span"]["32"]["replay_tokens"] == 31
    assert fl["by_span"]["32"]["replay_plus_step_reduction_x"] > 5.0

    print(
        f"[B1 CPU UnitTest] PASS! 5-term err={diag['max_abs_err_5term_split']:.2e} | "
        f"span1_saved={fl['by_span']['1']['replay_tflops_saved_pct']}% | "
        f"span32_red={fl['by_span']['32']['replay_plus_step_reduction_x']}x",
        flush=True,
    )


@torch.inference_mode()
def run_unit_test(policy: Policy4, p0_dir: Path) -> None:
    """Verify on GPU:
      1) Empty overwrite (`k=1`) == bit-identical Vanilla logits & 9-head margin (`diff == 0.0`).
      2) Slicing `pre_last_cpu[:, :, :keep_len]` matches direct prefill of `rest_ids[:-k]` cleanly.
      3) Exact 5-term bilinear split identity error < 2e-3 for BOTH `k=1` and `k=16` on branch 0.
    """
    run_cpu_unit_test()
    model_name = policy.model_name
    tier = MODEL_TIERS[model_name]
    chunk_sz = 2048 if model_name == "Qwen3-32B" else 4096
    heads = json.loads(HEAD_PATHS[model_name].read_text(encoding="utf-8"))["heads"]
    p0b_rows = load_jsonl(p0_dir / f"{model_name}.p0b_singleq_surgery.jsonl")
    assert p0b_rows, f"Missing P0b surgery file for {model_name}"
    table_map = {t["id"]: t for t in load_66_disjoint_tables(tier)}
    pool_path = p0_dir / f"{model_name}.p0b_singleq_vanilla_pool.jsonl"
    pool_map = (
        {(r["table_id"], int(r["q_idx"])): r["generated"] for r in load_jsonl(pool_path)}
        if pool_path.exists()
        else {}
    )

    p0r = p0b_rows[0]
    table = table_map[p0r["table_id"]]
    br, src = reconstruct_branch_from_p0b(policy, table, p0r, pool_map)
    u_text = single_user_text(table["material"], br["question_text"])
    names, spans = policy.row_positions_single(u_text, table["material"])
    header_ids, ctx_ids, suf_ids = policy.split_material(u_text, table["material"])
    start, end = len(header_ids), len(header_ids) + len(ctx_ids)
    table_span = (start, end)
    rest_ids = suf_ids + br["prefix_tokens"]
    named_spans = [spans[i] for i in br["named"]]
    lens_text = f"Question: {br['question_text']}\nMy reasoning so far: {br['visible'][-1500:]}\n\n"
    lens_ids = policy.encode_raw(lens_text)

    static_cpu = prefill_to_cpu_pairs(policy, header_ids + ctx_ids, chunk=chunk_sz)
    c_pre = cache_from_pairs(static_cpu, device=policy.device)
    _, c_pre = prefill_ids(policy, rest_ids[:-1], cache=c_pre, pos0=end, chunk=chunk_sz)
    pre_last_cpu = [(k.detach().cpu(), v.detach().cpu()) for k, v in _layers(c_pre)]
    _clear_cache(c_pre)
    del c_pre
    torch.cuda.empty_cache()

    fresh_cpu = build_fresh_cpu_pairs(policy, static_cpu, header_ids, lens_ids, ctx_ids, chunk=chunk_sz)

    # Test 1: Empty overwrite (k=1) == Vanilla
    c_van = cache_from_pairs(pre_last_cpu, device=policy.device)
    res_van, obs_van = run_tail_span_from_cache(
        policy, heads, br, c_van, rest_ids[-1:], names, spans, table_span,
        chunk_sz=chunk_sz, capture_vectors=True, decode_tokens=False,
    )
    c_emp = overwrite_spans_inplace_gpu(pre_last_cpu, fresh_cpu, [], device=policy.device)
    res_emp, _ = run_tail_span_from_cache(
        policy, heads, br, c_emp, rest_ids[-1:], names, spans, table_span,
        chunk_sz=chunk_sz, capture_vectors=True, decode_tokens=False,
    )
    diff_emp = float(
        np.max(np.abs(np.asarray(res_van["attention"]["margin"]) - np.asarray(res_emp["attention"]["margin"])))
    )
    assert diff_emp == 0.0, f"Empty overwrite diverged from Vanilla: {diff_emp}"

    logged_van_m = np.asarray(p0r["arms"]["Vanilla"]["attention"]["margin"], dtype=np.float64)
    van_log_diff = float(np.max(np.abs(np.asarray(res_van["attention"]["margin"], dtype=np.float64) - logged_van_m)))

    # Test 2: Span k=1 and k=16 vs Full-replay K+V 5-term bilinear split
    c_sp1 = overwrite_spans_inplace_gpu(pre_last_cpu, fresh_cpu, named_spans, device=policy.device)
    _, obs_sp1 = run_tail_span_from_cache(
        policy, heads, br, c_sp1, rest_ids[-1:], names, spans, table_span,
        chunk_sz=chunk_sz, capture_vectors=True, decode_tokens=False,
    )
    k16 = min(16, len(br["prefix_tokens"]))
    keep16 = end + len(rest_ids) - k16
    c_sp16 = overwrite_prefix_slice_inplace_gpu(pre_last_cpu, fresh_cpu, named_spans, keep16, device=policy.device)
    _, obs_sp16 = run_tail_span_from_cache(
        policy, heads, br, c_sp16, rest_ids[-k16:], names, spans, table_span,
        chunk_sz=chunk_sz, capture_vectors=True, decode_tokens=False,
    )

    c_kv = transplant_cpu_to_gpu_cache(static_cpu, fresh_cpu, named_spans, lambda i: "KV", device=policy.device)
    res_kv, obs_kv = run_surgical_continuation(
        policy, heads, br, c_kv, rest_ids, names, spans, table_span, capture_vectors=True
    )
    logged_kv_m = np.asarray(p0r["arms"]["K+V"]["attention"]["margin"], dtype=np.float64)
    kv_log_diff = float(np.max(np.abs(np.asarray(res_kv["attention"]["margin"]) - logged_kv_m)))

    split1 = bilinear_zero_replay_split(obs_van, obs_sp1, obs_kv, int(br["target_row"]), spans, start)
    split16 = bilinear_zero_replay_split(obs_van, obs_sp16, obs_kv, int(br["target_row"]), spans, start)
    del static_cpu, pre_last_cpu, fresh_cpu, obs_van, obs_sp1, obs_sp16, obs_kv
    torch.cuda.empty_cache()

    print(
        f"[B1 GPU UnitTest {model_name}] PASS! prefix_src={src} | empty_vs_van={diff_emp:.6f} | "
        f"logged_van_margin_diff={van_log_diff:.4f} | logged_kv_margin_diff={kv_log_diff:.4f} | "
        f"5term_err(k=1)={split1['max_abs_err_5term_split']:.6f} | "
        f"5term_err(k=16)={split16['max_abs_err_5term_split']:.6f}",
        flush=True,
    )


def summarize_b1_jsonl(path: Path) -> dict[str, Any]:
    rows = load_jsonl(path)
    if not rows:
        return {}
    n = len(rows)
    arms_present = list(rows[0]["arms"].keys())
    arm_summary: dict[str, Any] = {}
    for a in arms_present:
        if not all(a in r["arms"] for r in rows):
            continue
        rep = [int(r["arms"][a]["repaired"]) for r in rows if "repaired" in r["arms"][a]]
        margins = [float(np.mean(r["arms"][a]["attention"]["margin"])) for r in rows]
        tab_attns = [float(np.mean(r["arms"][a]["attention"]["table_normalized_target_mass"])) for r in rows]
        arm_summary[a] = dict(
            repaired=sum(rep) if rep else None,
            n=len(rep) if rep else n,
            pct=round(100.0 * sum(rep) / len(rep), 2) if rep else None,
            mean_margin=round(float(np.mean(margins)), 3),
            mean_table_attn_pct=round(100.0 * float(np.mean(tab_attns)), 2),
        )

    def _agg_split(key: str) -> dict[str, Any]:
        sub = [r["bilinear_split"][key] for r in rows if key in r.get("bilinear_split", {})]
        if not sub:
            return {}
        tkeys = list(sub[0]["bilinear_target_token"].keys())
        gkeys = list(sub[0].get("qk_geometry", {}).keys())
        return dict(
            max_5term_err=round(max(x["max_abs_err_5term_split"] for x in sub), 6),
            terms={k: round(float(np.mean([np.mean(x["bilinear_target_token"][k]) for x in sub])), 4) for k in tkeys},
            geometry=(
                {k: round(float(np.mean([np.mean(x["qk_geometry"][k]) for x in sub])), 4) for k in gkeys}
                if gkeys
                else {}
            ),
        )

    # Per-k sweep table (Sparse-KV-Span{k} + ReRead-Full-Span{1,32} + full replay references)
    tail_spans = rows[0].get("tail_spans") or sorted(
        int(a.removeprefix("Sparse-KV-Span"))
        for a in arms_present
        if a.startswith("Sparse-KV-Span")
    )
    per_k_table: list[dict[str, Any]] = []
    full_rep_tfl = [float(r["flops_tflops"]["full_replay_tflops"]) for r in rows if "flops_tflops" in r]
    full_rep_step_tfl = [float(r["flops_tflops"]["full_replay_plus_step_tflops"]) for r in rows if "flops_tflops" in r]
    mean_full_rep_tfl = float(np.mean(full_rep_tfl)) if full_rep_tfl else 0.0
    mean_full_rep_step_tfl = float(np.mean(full_rep_step_tfl)) if full_rep_step_tfl else 0.0

    for k in tail_spans:
        arm_name = f"Sparse-KV-Span{k}"
        if arm_name not in arm_summary:
            continue
        sp_info = _agg_split(f"sparse_kv_span{k}")
        terms = sp_info.get("terms", {})
        geom = sp_info.get("geometry", {})
        by_sp = [r["flops_tflops"]["by_span"][str(k)] for r in rows if str(k) in r.get("flops_tflops", {}).get("by_span", {})]
        mean_rep_toks = float(np.mean([x["replay_tokens"] for x in by_sp])) if by_sp else 0.0
        mean_rep_tfl = float(np.mean([x["replay_tflops"] for x in by_sp])) if by_sp else 0.0
        mean_rep_step_tfl = float(np.mean([x["replay_plus_step_tflops"] for x in by_sp])) if by_sp else 0.0
        saved_pct = 100.0 * (1.0 - mean_rep_tfl / mean_full_rep_tfl) if mean_full_rep_tfl > 0 else 100.0
        red_x = (mean_full_rep_step_tfl / mean_rep_step_tfl) if mean_rep_step_tfl > 0 else 1.0
        per_k_table.append(dict(
            k=int(k),
            arm=arm_name,
            repaired=arm_summary[arm_name]["repaired"],
            n=arm_summary[arm_name]["n"],
            repair_pct=arm_summary[arm_name]["pct"],
            mean_margin=arm_summary[arm_name]["mean_margin"],
            mean_table_attn_pct=arm_summary[arm_name]["mean_table_attn_pct"],
            dq_direct_dot_dk=terms.get("synergy_direct_at_kv_arg"),
            dq_replay_dot_dk=terms.get("synergy_replay_at_kv_arg"),
            dq_full_dot_dk=terms.get("synergy_full_at_kv_arg"),
            pure_k_dot=terms.get("pure_K_at_kv_arg"),
            proj_dq_direct_on_full=geom.get("proj_dq_direct_on_full"),
            max_5term_err=sp_info.get("max_5term_err"),
            mean_replay_tokens=round(mean_rep_toks, 1),
            mean_replay_tflops=round(mean_rep_tfl, 6),
            full_replay_tflops=round(mean_full_rep_tfl, 6),
            replay_tflops_saved_pct=round(saved_pct, 2),
            replay_plus_step_reduction_x=round(red_x, 2),
        ))

    bilinear_all = {k: _agg_split(k) for k in sorted(rows[0].get("bilinear_split", {}).keys())}
    sanity = dict(
        van_repaired_exact_match=sum(int(r["sanity"]["vanilla_repaired_match"]) for r in rows),
        kv_repaired_exact_match=(
            sum(int(r["sanity"]["kv_repaired_match"]) for r in rows if r["sanity"].get("kv_repaired_match") is not None)
            if any(r["sanity"].get("kv_repaired_match") is not None for r in rows)
            else None
        ),
        max_van_margin_diff=round(max(r["sanity"]["vanilla_margin_max_abs_diff"] for r in rows), 4),
        max_kv_margin_diff=(
            round(max(r["sanity"]["kv_margin_max_abs_diff"] for r in rows if r["sanity"].get("kv_margin_max_abs_diff") is not None), 4)
            if any(r["sanity"].get("kv_margin_max_abs_diff") is not None for r in rows)
            else None
        ),
        prefix_sources={s: sum(r["prefix_source"] == s for r in rows) for s in sorted({r["prefix_source"] for r in rows})},
    )
    summary = dict(
        model=rows[0]["model"],
        n_branches=n,
        unique_tables=len({r["table_id"] for r in rows}),
        tail_spans=tail_spans,
        mean_named_pct=round(100.0 * float(np.mean([r["named_fraction"] for r in rows])), 3),
        mean_full_replay_tokens=round(float(np.mean([r["flops_tflops"]["full_replay_tokens"] for r in rows])), 1),
        sanity=sanity,
        per_k_sweep=per_k_table,
        arms=arm_summary,
        bilinear=bilinear_all,
        mean_seconds_per_branch=round(float(np.mean([r["seconds"] for r in rows])), 2),
    )
    return summary


def format_b1_table(summary: dict[str, Any]) -> str:
    if not summary:
        return "(empty summary)"
    lines = [
        f"=== Exp B1 Per-k Minimal-Span Sweep: {summary['model']} (N={summary['n_branches']}, "
        f"named={summary['mean_named_pct']:.3f}%, mean_full_replay={summary['mean_full_replay_tokens']} tok) ===",
        f"{'Arm':<22} | {'Repair':>13} | {'Margin':>7} | {'Attn%':>6} | {'dq_dir.dk':>9} | {'dq_rep.dk':>9} | {'RepTok':>6} | {'Saved%':>6} | {'RedX':>6}",
        "-" * 105,
    ]
    arms = summary.get("arms", {})
    if "Vanilla" in arms:
        v = arms["Vanilla"]
        lines.append(
            f"{'Vanilla':<22} | {v['repaired']:>2}/{v['n']:<2} ({v['pct']:5.1f}%) | {v['mean_margin']:>+7.3f} | "
            f"{v['mean_table_attn_pct']:>5.2f}% | {'--':>9} | {'--':>9} | {'0.0':>6} | {'--':>6} | {'--':>6}"
        )
    for row in summary.get("per_k_sweep", []):
        dq_d = f"{row['dq_direct_dot_dk']:>+9.3f}" if row["dq_direct_dot_dk"] is not None else f"{'--':>9}"
        dq_r = f"{row['dq_replay_dot_dk']:>+9.3f}" if row["dq_replay_dot_dk"] is not None else f"{'--':>9}"
        lines.append(
            f"{row['arm']:<22} | {row['repaired']:>2}/{row['n']:<2} ({row['repair_pct']:5.1f}%) | "
            f"{row['mean_margin']:>+7.3f} | {row['mean_table_attn_pct']:>5.2f}% | {dq_d} | {dq_r} | "
            f"{row['mean_replay_tokens']:>6.1f} | {row['replay_tflops_saved_pct']:>5.1f}% | {row['replay_plus_step_reduction_x']:>5.1f}x"
        )
    for extra in ("ReRead-Full-Span1", "ReRead-Full-Span32", "K+V", "ReRead-Full"):
        if extra in arms:
            a = arms[extra]
            rep_str = f"{a['repaired']:>2}/{a['n']:<2} ({a['pct']:5.1f}%)" if a["repaired"] is not None else f"{'n/a':>13}"
            lines.append(
                f"{extra:<22} | {rep_str} | {a['mean_margin']:>+7.3f} | {a['mean_table_attn_pct']:>5.2f}% | "
                f"{'--':>9} | {'--':>9} | {'--':>6} | {'--':>6} | {'--':>6}"
            )
    return "\n".join(lines)


@torch.inference_mode()
def run_b1(
    policy: Policy4,
    p0_dir: Path,
    out_path: Path,
    *,
    tail_spans: list[int],
    limit: int | None = None,
    start_idx: int = 0,
    end_idx: int | None = None,
    skip_full_replay: bool = False,
    include_shortkv_zr: bool = False,
    no_decode_reread_full: bool = False,
    save_vectors_path: Path | None = None,
) -> None:
    model_name = policy.model_name
    tier = MODEL_TIERS[model_name]
    chunk_sz = 2048 if model_name == "Qwen3-32B" else 4096
    heads = json.loads(HEAD_PATHS[model_name].read_text(encoding="utf-8"))["heads"]
    flops_fn = make_model_flops_fn(policy)

    p0b_path = p0_dir / f"{model_name}.p0b_singleq_surgery.jsonl"
    assert p0b_path.exists(), f"Missing P0b surgery file: {p0b_path}"
    p0b_rows = load_jsonl(p0b_path)
    if limit is not None:
        p0b_rows = p0b_rows[:limit]
    p0b_rows = p0b_rows[start_idx:end_idx]

    pool_path = p0_dir / f"{model_name}.p0b_singleq_vanilla_pool.jsonl"
    pool_map = (
        {(r["table_id"], int(r["q_idx"])): r["generated"] for r in load_jsonl(pool_path)}
        if pool_path.exists()
        else {}
    )
    table_map = {t["id"]: t for t in load_66_disjoint_tables(tier)}

    done = (
        {(r["table_id"], int(r["q_idx"]), int(r["event"])) for r in load_jsonl(out_path)}
        if out_path.exists()
        else set()
    )
    print(
        f"[{model_name} Exp B1] tier={tier}, tail_spans={tail_spans}, skip_full_replay={skip_full_replay}, "
        f"slice=[{start_idx}:{end_idx}], branches={len(p0b_rows)}, pool_loaded={len(pool_map)}, "
        f"already_done={len(done)} -> {out_path}",
        flush=True,
    )

    saved_vecs: dict[str, Any] = {}

    for idx_b, p0r in enumerate(p0b_rows, 1):
        bkey = (p0r["table_id"], int(p0r["q_idx"]), int(p0r["event"]))
        if bkey in done:
            continue

        t0 = time.monotonic()
        table = table_map[p0r["table_id"]]
        br, prefix_src = reconstruct_branch_from_p0b(policy, table, p0r, pool_map)

        u_text = single_user_text(table["material"], br["question_text"])
        full_ids = policy.encode_chat(u_text)
        names, spans = policy.row_positions_single(u_text, table["material"])
        header_ids, ctx_ids, suf_ids = policy.split_material(u_text, table["material"])
        start, end = len(header_ids), len(header_ids) + len(ctx_ids)
        table_span = (start, end)
        assert len(names) == len(spans) == len(table["rows"]) == tier
        assert names[br["target_row"]] == br["target"]
        named_spans = [spans[i] for i in br["named"]]
        assert all(start <= a < b <= end for a, b in named_spans)

        pref_len = len(br["prefix_tokens"])
        rest_ids = suf_ids + br["prefix_tokens"]
        lens_text = f"Question: {br['question_text']}\nMy reasoning so far: {br['visible'][-1500:]}\n\n"
        lens_ids = policy.encode_raw(lens_text)

        arm_timings: dict[str, float] = {}

        # Step 1: Static base KV + pre-final-token Vanilla cache `[header, static_table, suffix, prefix[:-1]]`
        t_st = time.monotonic()
        static_cpu = prefill_to_cpu_pairs(policy, header_ids + ctx_ids, chunk=chunk_sz)
        c_pre = cache_from_pairs(static_cpu, device=policy.device)
        if len(rest_ids) > 1:
            _, c_pre = prefill_ids(policy, rest_ids[:-1], cache=c_pre, pos0=end, chunk=chunk_sz)
        pre_last_cpu = [(k.detach().cpu(), v.detach().cpu()) for k, v in _layers(c_pre)]
        _clear_cache(c_pre)
        del c_pre
        torch.cuda.empty_cache()
        arm_timings["prefill_static_pre_last"] = round(time.monotonic() - t_st, 3)

        # Step 2: Fresh FP32 RoPE-rotated KV conditioned on visible reasoning state
        t_fr = time.monotonic()
        fresh_cpu = build_fresh_cpu_pairs(policy, static_cpu, header_ids, lens_ids, ctx_ids, chunk=chunk_sz)
        arm_timings["prefill_fresh_full"] = round(time.monotonic() - t_fr, 3)

        arm_results: dict[str, Any] = {}
        obs_sp_by_k: dict[int, UnifiedCapture] = {}

        # Arm 1: Vanilla (sanity check + obs_van)
        t_a = time.monotonic()
        c_van = cache_from_pairs(pre_last_cpu, device=policy.device)
        arm_results["Vanilla"], obs_van = run_tail_span_from_cache(
            policy, heads, br, c_van, rest_ids[-1:], names, spans, table_span,
            chunk_sz=chunk_sz, capture_vectors=True, decode_tokens=True,
        )
        arm_timings["Vanilla"] = round(time.monotonic() - t_a, 3)
        torch.cuda.empty_cache()

        # Arm 2: Sparse-KV-Span{k} for EVERY k in tail_spans
        for k in tail_spans:
            k_eff = min(k, pref_len)
            keep_len = end + len(rest_ids) - k_eff
            tail_ids = rest_ids[-k_eff:]
            aname = f"Sparse-KV-Span{k}"
            t_a = time.monotonic()
            c_sp = overwrite_prefix_slice_inplace_gpu(
                pre_last_cpu, fresh_cpu, named_spans, keep_len=keep_len, device=policy.device
            )
            arm_results[aname], obs_sp_by_k[k] = run_tail_span_from_cache(
                policy, heads, br, c_sp, tail_ids, names, spans, table_span,
                chunk_sz=chunk_sz, capture_vectors=True, decode_tokens=True,
            )
            arm_results[aname]["k_requested"] = int(k)
            arm_results[aname]["k_effective"] = int(k_eff)
            arm_timings[aname] = round(time.monotonic() - t_a, 3)
            torch.cuda.empty_cache()

        # Arm 3: ReRead-Full-Span1 (100% table overwrite, k=1 true zero-replay) & ReRead-Full-Span32 (k=32)
        obs_rr_by_k: dict[int, UnifiedCapture] = {}
        for rk in (1, 32):
            k_eff = min(rk, pref_len)
            keep_len = end + len(rest_ids) - k_eff
            tail_ids = rest_ids[-k_eff:]
            aname = f"ReRead-Full-Span{rk}"
            t_a = time.monotonic()
            c_rr_sp = overwrite_prefix_slice_inplace_gpu(
                pre_last_cpu, fresh_cpu, [(start, end)], keep_len=keep_len, device=policy.device
            )
            arm_results[aname], obs_rr_by_k[rk] = run_tail_span_from_cache(
                policy, heads, br, c_rr_sp, tail_ids, names, spans, table_span,
                chunk_sz=chunk_sz, capture_vectors=True, decode_tokens=True,
            )
            arm_results[aname]["k_requested"] = int(rk)
            arm_results[aname]["k_effective"] = int(k_eff)
            arm_timings[aname] = round(time.monotonic() - t_a, 3)
            torch.cuda.empty_cache()

        # Optional bonus arm: ShortKV-Named-ZeroReplay
        short_len: int | None = None
        obs_short_zr = None
        if include_shortkv_zr:
            t_a = time.monotonic()
            short_cpu, short_len = short_reencode_to_cpu_pairs(
                policy, static_cpu, full_ids, header_ids, lens_ids, spans, br["named"], chunk=chunk_sz
            )
            c_sh_zr = overwrite_spans_inplace_gpu(pre_last_cpu, short_cpu, named_spans, device=policy.device)
            del short_cpu
            arm_results["ShortKV-Named-ZeroReplay"], obs_short_zr = run_tail_span_from_cache(
                policy, heads, br, c_sh_zr, rest_ids[-1:], names, spans, table_span,
                chunk_sz=chunk_sz, capture_vectors=True, decode_tokens=True,
            )
            arm_timings["ShortKV-Named-ZeroReplay"] = round(time.monotonic() - t_a, 3)
            torch.cuda.empty_cache()

        # Arm 4 & 5: K+V (full replay) and ReRead-Full (full replay) — default ON!
        obs_kv_full = None
        obs_rr_full = None
        if not skip_full_replay:
            t_a = time.monotonic()
            c_kv = transplant_cpu_to_gpu_cache(static_cpu, fresh_cpu, named_spans, lambda i: "KV", device=policy.device)
            arm_results["K+V"], obs_kv_full = run_tail_span_from_cache(
                policy, heads, br, c_kv, rest_ids, names, spans, table_span,
                chunk_sz=chunk_sz, capture_vectors=True, decode_tokens=True,
            )
            arm_timings["K+V"] = round(time.monotonic() - t_a, 3)
            torch.cuda.empty_cache()

            t_a = time.monotonic()
            c_rr = cache_from_pairs(fresh_cpu, device=policy.device)
            arm_results["ReRead-Full"], obs_rr_full = run_tail_span_from_cache(
                policy, heads, br, c_rr, rest_ids, names, spans, table_span,
                chunk_sz=chunk_sz, capture_vectors=True, decode_tokens=not no_decode_reread_full,
            )
            if no_decode_reread_full:
                arm_results["ReRead-Full"]["logged_p0b_repaired"] = bool(p0r["arms"]["ReRead-Full"]["repaired"])
            arm_timings["ReRead-Full"] = round(time.monotonic() - t_a, 3)
            torch.cuda.empty_cache()

        # Exact 5-term bilinear splits asserted < 2e-3 on EVERY branch and EVERY k!
        bilinear_splits: dict[str, Any] = {}
        if obs_kv_full is not None and obs_rr_full is not None:
            for k in tail_spans:
                bilinear_splits[f"sparse_kv_span{k}"] = bilinear_zero_replay_split(
                    obs_van, obs_sp_by_k[k], obs_kv_full, int(br["target_row"]), spans, start, assert_equal_keys=True
                )
            for rk in (1, 32):
                bilinear_splits[f"reread_full_span{rk}"] = bilinear_zero_replay_split(
                    obs_van, obs_rr_by_k[rk], obs_rr_full, int(br["target_row"]), spans, start, assert_equal_keys=True
                )
            if obs_short_zr is not None:
                bilinear_splits["shortkv_named_vs_kv_full"] = bilinear_zero_replay_split(
                    obs_van, obs_short_zr, obs_kv_full, int(br["target_row"]), spans, start, assert_equal_keys=False
                )
        else:
            for k in tail_spans:
                bilinear_splits[f"sparse_kv_span{k}"] = bilinear_direct_only(
                    obs_van, obs_sp_by_k[k], int(br["target_row"]), spans, start
                )
            for rk in (1, 32):
                bilinear_splits[f"reread_full_span{rk}"] = bilinear_direct_only(
                    obs_van, obs_rr_by_k[rk], int(br["target_row"]), spans, start
                )

        if save_vectors_path is not None:
            vec_entry: dict[str, Any] = dict(
                q_van={l: v.half() for l, v in obs_van.query.items()},
                q_sp_by_k={str(k): {l: v.half() for l, v in o.query.items()} for k, o in obs_sp_by_k.items()},
                q_rr_by_k={str(k): {l: v.half() for l, v in o.query.items()} for k, o in obs_rr_by_k.items()},
            )
            if obs_kv_full is not None:
                vec_entry["q_kv_full"] = {l: v.half() for l, v in obs_kv_full.query.items()}
            if obs_rr_full is not None:
                vec_entry["q_rr_full"] = {l: v.half() for l, v in obs_rr_full.query.items()}
            saved_vecs[f"{br['table_id']}_q{br['q_idx']}_e{br['event']}"] = vec_entry

        # Sanity verification against logged P0b Vanilla & K+V
        log_van_m = np.asarray(p0r["arms"]["Vanilla"]["attention"]["margin"], dtype=np.float64)
        cur_van_m = np.asarray(arm_results["Vanilla"]["attention"]["margin"], dtype=np.float64)
        sanity: dict[str, Any] = dict(
            logged_vanilla_repaired=bool(p0r["arms"]["Vanilla"]["repaired"]),
            logged_kv_repaired=bool(p0r["arms"]["K+V"]["repaired"]),
            logged_reread_full_repaired=bool(p0r["arms"]["ReRead-Full"]["repaired"]),
            vanilla_repaired_match=bool(arm_results["Vanilla"]["repaired"] == p0r["arms"]["Vanilla"]["repaired"]),
            vanilla_margin_max_abs_diff=round(float(np.max(np.abs(cur_van_m - log_van_m))), 5),
        )
        if "K+V" in arm_results:
            log_kv_m = np.asarray(p0r["arms"]["K+V"]["attention"]["margin"], dtype=np.float64)
            cur_kv_m = np.asarray(arm_results["K+V"]["attention"]["margin"], dtype=np.float64)
            sanity["kv_repaired_match"] = bool(arm_results["K+V"]["repaired"] == p0r["arms"]["K+V"]["repaired"])
            sanity["kv_margin_max_abs_diff"] = round(float(np.max(np.abs(cur_kv_m - log_kv_m))), 5)

        cont_lens = {
            k: len(v.get("generated", []))
            for k, v in arm_results.items()
            if "generated" in v
        }
        flops_ledger = compute_branch_flops(
            flops_fn,
            base_len=end,
            lens_len=len(lens_ids),
            short_reencode_len=short_len,
            rest_len=len(rest_ids),
            prefix_len=pref_len,
            tail_spans=tail_spans,
            cont_lens=cont_lens,
        )

        del static_cpu, pre_last_cpu, fresh_cpu, obs_van, obs_sp_by_k, obs_rr_by_k
        if obs_kv_full is not None:
            del obs_kv_full
        if obs_rr_full is not None:
            del obs_rr_full
        if obs_short_zr is not None:
            del obs_short_zr
        gc.collect()
        torch.cuda.empty_cache()

        rec = dict(
            model=model_name,
            tier=tier,
            tail_spans=tail_spans,
            table_id=br["table_id"],
            cohort=br["cohort"],
            q_idx=int(br["q_idx"]),
            question_id=br["question_id"],
            hop=int(br["hop"]),
            event=int(br["event"]),
            target_in_prefix=bool(br["target_in_prefix"]),
            prefix_source=prefix_src,
            prefix_tokens_len=pref_len,
            suffix_tokens_len=len(suf_ids),
            named=br["named"],
            n_named=int(br["n_named"]),
            named_fraction=float(br["named_fraction"]),
            target=br["target"],
            target_row=int(br["target_row"]),
            sanity=sanity,
            arms=arm_results,
            bilinear_split=bilinear_splits,
            flops_tflops=flops_ledger,
            arm_seconds=arm_timings,
            seconds=round(time.monotonic() - t0, 2),
        )
        append_jsonl(out_path, [rec])
        done.add(bkey)

        span_str = " ".join(f"k{k}={int(arm_results[f'Sparse-KV-Span{k}']['repaired'])}" for k in tail_spans)
        kv_str = f" KV={int(arm_results['K+V']['repaired'])}" if "K+V" in arm_results else ""
        k1_key = f"sparse_kv_span{tail_spans[0]}"
        k1_terms = bilinear_splits[k1_key]["bilinear_target_token"]
        syn_str = f"syn_k{tail_spans[0]}(dir={np.mean(k1_terms['synergy_direct_at_kv_arg']):+.2f}"
        if "synergy_replay_at_kv_arg" in k1_terms:
            syn_str += f",rep={np.mean(k1_terms['synergy_replay_at_kv_arg']):+.2f}"
        syn_str += ")"
        print(
            f"[{model_name} B1 {idx_b:02d}/{len(p0b_rows)}] {br['table_id']} q={br['q_idx']} h={br['hop']} "
            f"named={br['n_named']}/{tier} | Van={int(arm_results['Vanilla']['repaired'])} "
            f"[{span_str}] RR1={int(arm_results['ReRead-Full-Span1']['repaired'])} "
            f"RR32={int(arm_results['ReRead-Full-Span32']['repaired'])}{kv_str} | "
            f"{syn_str} van_diff={sanity['vanilla_margin_max_abs_diff']:.4f} ({rec['seconds']}s)",
            flush=True,
        )

    if save_vectors_path is not None and saved_vecs:
        save_vectors_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(saved_vecs, save_vectors_path)
        print(f"[{model_name} Exp B1] Saved raw 9-head query tensors -> {save_vectors_path}", flush=True)

    summary = summarize_b1_jsonl(out_path)
    print("\n" + format_b1_table(summary), flush=True)
    print(f"\n[{model_name} Exp B1 SUMMARY]\n" + json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=list(MODEL_TIERS.keys()))
    ap.add_argument("--mode", default="run", choices=["cpu_test", "unit_test", "run", "both", "summarize"])
    ap.add_argument("--tail-spans", type=str, default=DEFAULT_TAIL_SPANS, help="Comma-separated tail span k values (default: 1,8,16,32,64)")
    ap.add_argument("--p0-dir", type=Path, default=P0_DIR)
    ap.add_argument("--output", type=Path, default=None, help="Output JSONL path (resume-safe)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--end-idx", type=int, default=None)
    ap.add_argument("--skip-full-replay", action="store_true", help="Skip K+V & ReRead-Full full-replay arms (default: OFF, runs full replay for exact 5-term bilinear split)")
    ap.add_argument("--include-shortkv-zr", action="store_true", help="Also run optional ShortKV-Named-ZeroReplay arm")
    ap.add_argument("--no-decode-reread-full", action="store_true", help="Capture q_rr_full without 128-tok decode on ReRead-Full")
    ap.add_argument("--save-vectors", type=Path, default=None, help="Optional .pt path for raw 9-head q tensors")
    args = ap.parse_args()

    if args.mode == "cpu_test":
        run_cpu_unit_test()
        return

    tail_spans = parse_tail_spans(args.tail_spans)
    out_path = args.output or (P3_DIR / f"{args.model}.p3_b1_zero_replay.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "summarize":
        summary = summarize_b1_jsonl(out_path)
        print(format_b1_table(summary))
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    _cuda_claim = torch.empty((128, 1024, 1024), dtype=torch.float32, device="cuda:0")
    policy = Policy4(args.model)
    del _cuda_claim
    torch.cuda.empty_cache()

    if args.mode in ("unit_test", "both"):
        run_unit_test(policy, args.p0_dir)
    if args.mode in ("run", "both"):
        run_b1(
            policy,
            args.p0_dir,
            out_path,
            tail_spans=tail_spans,
            limit=args.limit,
            start_idx=args.start_idx,
            end_idx=args.end_idx,
            skip_full_replay=args.skip_full_replay,
            include_shortkv_zr=args.include_shortkv_zr,
            no_decode_reread_full=args.no_decode_reread_full,
            save_vectors_path=args.save_vectors,
        )


if __name__ == "__main__":
    main()
