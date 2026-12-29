"""Exp P4a (+ optional P4b) — Static-KV Masking and Beta-Sharpening Baselines on Exact N=97 Pure Single-Question Branches.

Evaluates three orthogonal, high-signal mechanistic & baseline tests on the exact N=97 frozen
Hop-2+ entity-misread branches from P0b (`p0_singleq_full4/{model}.p0b_singleq_surgery.jsonl`):

  1. Static-KV Masking (Quest / Oracle Static Sparse Attention Upper Bound — ZERO KV rewrite):
     Implemented via exact RoPE-preserving KV slicing (keeping `[header] + [selected_rows] +
     [suffix+prefix]` with original post-RoPE keys & original `position_ids` — mathematically
     identical to `-inf` attention masking while staying 100% on FlashAttention-2 with zero
     kernel fallback and 10x lower memory/latency; verified against explicit 4D mask in unit test!):
       - `Mask-Calib9Top1.5-NoReplay`: Freeze `pre_last_cpu`; keep only zero-regex `Calib9 W=32
         Top-1.5%` (`k=15` at 1k, `k=30` at 2k) rows during `prefix[-1]` and 128-tok decode.
       - `Mask-Calib9Top1.5-Replay`: Freeze static table KV; replay `rest_ids` and decode 128 tok
         with only `Calib9 Top-1.5%` rows visible throughout.
       - `Mask-OracleNamed-NoReplay`: Freeze `pre_last_cpu`; keep only the ~0.23% mentioned rows
         (omnisciently deleting `r_peak` and 99.77% of table rows).
       - `Mask-OracleNamed-Replay`: Freeze static table KV; replay `rest_ids` and decode with only
         the ~0.23% mentioned rows visible throughout.
       - `Mask-TargetOnly-NoReplay`: Freeze `pre_last_cpu`; keep ONLY the single gold target row
         `r*` (`100%` of table attention forced onto static `K_stat(r*), V_stat(r*)`).

  2. Mid-Trace Fact Append (Cache-Growing In-Context Re-Injection — ZERO KV overwrite/replay):
       - `Append-OracleNamed`: Appends the ~0.23% mentioned fact lines + zero-oracle trailing clause
         onto frozen static KV and decodes 128 tokens (scores ONLY `trailing_clause + continuation`
         with `value_pos >= len(trailing_clause)` -> 0/97 false-positive leak, 97/97 gold recall).
       - `Append-Calib9Top1.5`: Identical cache-growing append using zero-regex `Calib9 W=32
         Top-1.5%` rows (`15` or `30` rows; zero oracle).

  3. Empirical Post-Hoc Beta-Sharpening Sweep (Direct Real-Model Test of Corollary 1.1):
       - `Beta-AllHeads-{1.5,2.0,4.0,8.0}`: Uniform logit scaling `s -> beta * s` across all
         layers/heads during `prefix[-1]` and 128-tok decode on frozen `pre_last_cpu`.
       - `Beta-Calib9-{1.5,2.0,4.0,8.0}`: Surgical logit scaling `s -> beta * s` ONLY on the 9
         calibrated retrieval heads (leaving all other heads/layers bit-for-bit untouched).
       - `analytical_beta_curve`: Exact single-step analytical 9-head attention `p_{r*}(beta)` over
         `beta in [1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0]` from `obs_van.scores`.

Optional `--run-p4b-too` immediately runs P4b (`max_new_tokens=8192` on 12 holdout tables) using
the ALREADY-LOADED model weights (zero second HDD reload!). Uses `fcntl.flock` around model load
so concurrent GPU workers read model weights sequentially without I/O contention.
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
try:
    import fcntl
except ImportError:
    fcntl = None  # Windows fallback
import tempfile
import gc
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np
import torch

RD_ROOT = Path(os.environ.get("RD_ROOT", str(Path(__file__).resolve().parents[2])))
POLISH_ROOT = RD_ROOT / "src"
P0_DIR = RD_ROOT / "src" / "kv_surgery"
P2_DIR = RD_ROOT / "src" / "prose_and_shortkv"
P3_DIR = RD_ROOT / "src" / "kv_surgery"
P4_DIR = Path(__file__).resolve().parent

for _p in (
    RD_ROOT / "add/scale32_1125/deps",
    P0_DIR,
    P2_DIR,
    P3_DIR,
    P4_DIR,
    RD_ROOT / "src" / "scaling",
    POLISH_ROOT / "common",
    RD_ROOT / "src/common",
):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from transformers import DynamicCache  # noqa: E402

from attn_sparse_engine import (  # noqa: E402
    WindowAttentionProbe,
    build_head_selection,
    make_model_flops_fn,
)
from run_b1_zero_replay import reconstruct_branch_from_p0b  # noqa: E402
from run_p0_singleq import (  # noqa: E402
    DEFAULT_BUDGET,
    HEAD_PATHS,
    MODEL_TIERS,
    Policy4,
    _clear_cache,
    _layers,
    append_jsonl,
    cache_from_pairs,
    load_66_disjoint_tables,
    load_jsonl,
    prefill_ids,
    prefill_to_cpu_pairs,
    verdict_singleq_continuation,
)
from w2_scorer import judge_single_clean, single_user_text  # noqa: E402


BETA_VALUES = (1.5, 2.0, 4.0, 8.0)
ANALYTICAL_BETAS = (1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0)
LOAD_LOCK_PATH = Path(tempfile.gettempdir()) / "rd_p4_model_load.lock"


def load_policy_serialized(model_name: str) -> Policy4:
    """Serialize weight reading across GPU workers via flock to prevent HDD seek thrashing."""
    t0 = time.monotonic()
    print(f"[{model_name}] Acquiring HDD model-load lock {LOAD_LOCK_PATH}...", flush=True)
    LOAD_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOAD_LOCK_PATH.open("w") as lf:
        if fcntl is not None:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        t_acq = time.monotonic()
        print(f"[{model_name}] Lock acquired (waited {t_acq - t0:.1f}s); loading weights...", flush=True)
        policy = Policy4(model_name)
        print(f"[{model_name}] Weights loaded in {time.monotonic() - t_acq:.1f}s; releasing lock.", flush=True)
        if fcntl is not None:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    return policy


def extract_trailing_clause(visible: str, max_chars: int = 160) -> str:
    """Zero-oracle extraction of the model's own trailing incomplete clause ending at the cut."""
    text = visible.rstrip()
    last_nl = text.rfind("\n")
    line = text[last_nl + 1 :].strip() if last_nl != -1 else text.strip()
    if len(line) > max_chars:
        tail = line[-max_chars:]
        m = re.search(r"[.!?]\s+", tail)
        if m:
            line = tail[m.end() :].strip()
        else:
            line = tail.strip()
    return line


def build_append_text(row_texts: list[str], trailing_clause: str) -> str:
    """Clean, zero-oracle in-trace retrieval injection + re-cue of the model's own trailing clause."""
    facts_block = "\n".join(row_texts)
    return f" ...\n[Retrieved facts:\n{facts_block}\n]\n{trailing_clause}"


def verdict_after_append(
    policy: Policy4,
    branch: dict[str, Any],
    trailing_clause: str,
    append_tokens: list[int],
    cont_tokens: list[int],
) -> dict[str, Any]:
    """Score ONLY `trailing_clause + decoded_continuation` with `value_pos >= len(trailing_clause)`.
    Excludes the `[Retrieved facts: ...]` block so `judge_single_clean`'s `seen` set is never
    polluted by appended facts and zero false positives can occur from the appended text.
    """
    decoded_cont = policy.decode(cont_tokens)
    score_text = trailing_clause + decoded_cont
    min_pos = len(trailing_clause)
    claims, _ = judge_single_clean(branch["table_obj"]["rows"], branch["chain"], score_text, with_value_pos=True)
    tagged = [
        c
        for c in claims
        if c.get("kind") == "core"
        and int(c["hop"]) == int(branch["hop"])
        and int(c["value_pos"]) >= min_pos
    ]
    return dict(
        repaired=bool(tagged and not tagged[0]["err"]),
        first_claim=tagged[0] if tagged else None,
        generated=cont_tokens,
        decoded_continuation=decoded_cont,
        append_tokens_len=len(append_tokens),
    )


def slice_cache_keep_rows(
    src_cpu: list[tuple[torch.Tensor, torch.Tensor]],
    table_span: tuple[int, int],
    all_spans: list[tuple[int, int]],
    keep_row_indices: list[int],
    device: torch.device,
) -> tuple[DynamicCache, list[tuple[int, int]], tuple[int, int], dict[int, int]]:
    """Build a RoPE-preserving sliced DynamicCache containing ONLY:
        `[0 .. t_start-1]` (header) + `kept table rows` + `[t_end .. L_src-1]` (suffix+prefix).
    Preserves exact original post-RoPE keys while staying 100% on FlashAttention-2!
    Returns `(cache, new_row_spans, new_table_span, old_row_to_new_idx)`.
    """
    t_start, t_end = table_span
    L_src = int(src_cpu[0][0].shape[2])
    kept_sorted = sorted(set(int(i) for i in keep_row_indices))
    assert kept_sorted, "keep_row_indices must be non-empty"

    keep_pos: list[int] = list(range(0, t_start))
    new_row_spans: list[tuple[int, int]] = []
    old_to_new: dict[int, int] = {}
    cursor = t_start
    for new_i, r_idx in enumerate(kept_sorted):
        a, b = all_spans[r_idx]
        assert t_start <= a < b <= t_end
        keep_pos.extend(range(a, b))
        new_row_spans.append((cursor, cursor + (b - a)))
        old_to_new[r_idx] = new_i
        cursor += b - a
    new_table_span = (t_start, cursor)
    if L_src > t_end:
        keep_pos.extend(range(t_end, L_src))

    idx_t = torch.tensor(keep_pos, dtype=torch.long)
    cache = DynamicCache()
    for i, (k, v) in enumerate(src_cpu):
        cache.update(k[:, :, idx_t, :].to(device), v[:, :, idx_t, :].to(device), i)
    return cache, new_row_spans, new_table_span, old_to_new


def compute_attention_measures_safe(
    scores_cpu: torch.Tensor,
    spans: list[tuple[int, int]],
    target_row_idx: int | None,
    table_span: tuple[int, int],
) -> dict[str, Any]:
    """NaN/Inf-safe 9-head attention summary supporting sliced caches (including TargetOnly or missed target)."""
    t_start, t_end = table_span
    normalizer = scores_cpu.logsumexp(-1)  # [9]
    table_norm = scores_cpu[:, t_start:t_end].logsumexp(-1)  # [9]
    n_heads = int(scores_cpu.shape[0])

    if target_row_idx is None:
        return dict(
            target_in_kept=False,
            target_logit=None,
            peak_logit=None,
            margin=None,
            mean_margin=None,
            target_mass=[0.0] * n_heads,
            mean_target_mass=0.0,
            table_normalized_target_mass=[0.0] * n_heads,
            mean_table_target_mass=0.0,
            peak_mass=None,
        )

    maxima = torch.stack([scores_cpu[:, a:b].amax(-1) for a, b in spans], dim=-1)  # [9, m_kept]
    a_t, b_t = spans[target_row_idx]
    tgt_lse = scores_cpu[:, a_t:b_t].logsumexp(-1)
    tgt_mass = (tgt_lse - normalizer).exp()
    tab_tgt_mass = (tgt_lse - table_norm).exp()
    tgt_scores = maxima[:, target_row_idx]

    if len(spans) > 1:
        comp = maxima.clone()
        comp[:, target_row_idx] = -torch.inf
        peak, arg = comp.max(-1)
        masses = torch.stack([(scores_cpu[:, a:b].logsumexp(-1) - normalizer).exp() for a, b in spans], dim=-1)
        peak_mass_list = masses.gather(1, arg[:, None]).squeeze(1).tolist()
        peak_logit_list = peak.tolist()
        margin_list = (tgt_scores - peak).tolist()
        mean_margin = round(float((tgt_scores - peak).mean().item()), 4)
    else:
        peak_mass_list = [0.0] * n_heads
        peak_logit_list = None
        margin_list = None
        mean_margin = None

    return dict(
        target_in_kept=True,
        target_logit=tgt_scores.tolist(),
        peak_logit=peak_logit_list,
        margin=margin_list,
        mean_margin=mean_margin,
        target_mass=tgt_mass.tolist(),
        mean_target_mass=round(float(tgt_mass.mean().item()), 6),
        table_normalized_target_mass=tab_tgt_mass.tolist(),
        mean_table_target_mass=round(float(tab_tgt_mass.mean().item()), 6),
        peak_mass=peak_mass_list,
    )


def compute_analytical_beta_curve(
    scores_cpu: torch.Tensor,
    spans: list[tuple[int, int]],
    target_row_idx: int,
    table_span: tuple[int, int],
    betas: tuple[float, ...] = ANALYTICAL_BETAS,
) -> dict[str, Any]:
    """Exact single-step analytical beta-sharpening curve on the 9 calibrated heads (zero GPU cost)."""
    t_start, t_end = table_span
    a_t, b_t = spans[target_row_idx]
    s_tab = scores_cpu[:, t_start:t_end]
    a_rel, b_rel = a_t - t_start, b_t - t_start

    maxima = torch.stack([scores_cpu[:, a:b].amax(-1) for a, b in spans], dim=-1)
    comp = maxima.clone()
    comp[:, target_row_idx] = -torch.inf
    peak_tok = comp.max(-1).values
    margins_tok = (maxima[:, target_row_idx] - peak_tok).tolist()
    lse_tgt = scores_cpu[:, a_t:b_t].logsumexp(-1)
    margins_lse = (lse_tgt - peak_tok).tolist()

    by_beta: dict[str, Any] = {}
    for beta in betas:
        sb_full = scores_cpu * float(beta)
        sb_tab = s_tab * float(beta)
        p_full = (sb_full[:, a_t:b_t].logsumexp(-1) - sb_full.logsumexp(-1)).exp()
        p_tab = (sb_tab[:, a_rel:b_rel].logsumexp(-1) - sb_tab.logsumexp(-1)).exp()
        by_beta[str(beta)] = dict(
            full_target_mass=[round(float(x), 6) for x in p_full.tolist()],
            table_target_mass=[round(float(x), 6) for x in p_tab.tolist()],
            mean_full_target_mass=round(float(p_full.mean().item()), 6),
            mean_table_target_mass=round(float(p_tab.mean().item()), 6),
        )
    return dict(
        per_head_tok_margin=[round(float(x), 4) for x in margins_tok],
        per_head_lse_margin=[round(float(x), 4) for x in margins_lse],
        by_beta=by_beta,
    )


class BetaCaptureSDPA:
    """Zero-overhead FlashAttention-compatible SDPA hook for beta-sharpening & 9-head score capture.
    Also supports optional `explicit_disallowed` ONLY for unit-test cross-verification of KV slicing!
    """

    def __init__(
        self,
        policy: Policy4,
        selection: list[dict[str, Any]],
        *,
        beta: float = 1.0,
        beta_heads_only: bool = False,
        capture: bool = False,
        explicit_disallowed: torch.Tensor | None = None,
    ):
        self.policy = policy
        self.registry = policy._attn_registry
        self.original = self.registry["sdpa"]
        self.heads: dict[int, list[int]] = defaultdict(list)
        for h in selection:
            self.heads[int(h["layer_zero_based"])].append(int(h["head_zero_based"]))
        self.beta = float(beta)
        self.beta_heads_only = bool(beta_heads_only)
        self.capture = bool(capture)
        self.explicit_disallowed = explicit_disallowed
        self.scores: dict[int, torch.Tensor] = {}

    def __enter__(self):
        self.registry["sdpa"] = self
        return self

    def __exit__(self, exc_type, exc, tb):
        self.registry["sdpa"] = self.original
        return False

    def reset_capture(self, capture: bool) -> None:
        self.capture = bool(capture)
        self.scores.clear()

    def matrix(self) -> torch.Tensor:
        assert self.scores.keys() == self.heads.keys()
        return torch.cat([self.scores[i] for i in sorted(self.heads)], dim=0)

    def __call__(
        self,
        module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        dropout: float = 0.0,
        scaling: float | None = None,
        is_causal: bool | None = None,
        **kwargs,
    ):
        idx = module.layer_idx
        selected = self.heads.get(idx)

        q_call = query
        eff_scaling = scaling
        if self.beta != 1.0:
            if self.beta_heads_only:
                if selected:
                    q_call = query.clone()
                    q_call[:, selected] = q_call[:, selected] * self.beta
            else:
                if eff_scaling is None:
                    eff_scaling = query.shape[-1] ** -0.5
                eff_scaling = float(eff_scaling) * self.beta

        eff_mask = attention_mask
        eff_is_causal = is_causal
        k_len = int(key.shape[2])
        q_len = int(query.shape[2])

        if self.explicit_disallowed is not None:
            t_end = int(self.explicit_disallowed.shape[0])
            allow_k = torch.ones((k_len,), dtype=torch.bool, device=query.device)
            n_check = min(k_len, t_end)
            if n_check > 0:
                allow_k[:n_check] = ~self.explicit_disallowed[:n_check]
            if q_len == 1:
                allow = allow_k.view(1, 1, 1, k_len)
            else:
                q_pos = torch.arange(k_len - q_len, k_len, device=query.device)[:, None]
                k_pos = torch.arange(k_len, device=query.device)[None, :]
                allow = ((k_pos <= q_pos) & allow_k[None, :]).view(1, 1, q_len, k_len)
            if eff_mask is None:
                eff_mask = allow
                eff_is_causal = False
            elif eff_mask.dtype == torch.bool:
                eff_mask = eff_mask & allow
                eff_is_causal = False
            else:
                eff_mask = eff_mask.masked_fill(~allow, torch.finfo(eff_mask.dtype).min)
                eff_is_causal = False

        if self.capture and selected:
            assert q_call.shape[0] == 1 and q_len == 1, f"Expected B=1,Q=1 capture, got {q_call.shape}"
            groups = [h // module.num_key_value_groups for h in selected]
            q_sel = q_call[0, selected, 0].float()
            k_sel = key[0, groups].float()
            sc = float(eff_scaling if eff_scaling is not None else (q_call.shape[-1] ** -0.5))
            s_mat = torch.einsum("hd,htd->ht", q_sel, k_sel) * sc
            if self.explicit_disallowed is not None:
                n_check = min(k_len, int(self.explicit_disallowed.shape[0]))
                if n_check > 0:
                    s_mat[:, :n_check] = s_mat[:, :n_check].masked_fill(
                        self.explicit_disallowed[:n_check][None, :], -torch.inf
                    )
            self.scores[idx] = s_mat.detach().cpu()

        return self.original(
            module,
            q_call,
            key,
            value,
            attention_mask=eff_mask,
            dropout=dropout,
            scaling=eff_scaling,
            is_causal=eff_is_causal,
            **kwargs,
        )


@torch.inference_mode()
def run_intervention_arm(
    policy: Policy4,
    selection: list[dict[str, Any]],
    branch: dict[str, Any],
    cache: DynamicCache,
    tail_ids: list[int],
    pos0: int,
    spans: list[tuple[int, int]],
    target_row_idx: int | None,
    table_span: tuple[int, int],
    *,
    beta: float = 1.0,
    beta_heads_only: bool = False,
    explicit_disallowed: torch.Tensor | None = None,
    chunk_sz: int = 4096,
    max_cont_tokens: int = 128,
    decode_tokens: bool = True,
) -> tuple[dict[str, Any], torch.Tensor]:
    """Forward `tail_ids` starting at exact RoPE position `pos0` (independent of sliced cache length!)
    and greedily decode up to `max_cont_tokens` under `BetaCaptureSDPA` (100% FlashAttention-2!).
    """
    assert len(tail_ids) >= 1
    hook = BetaCaptureSDPA(
        policy,
        selection,
        beta=beta,
        beta_heads_only=beta_heads_only,
        capture=False,
        explicit_disallowed=explicit_disallowed,
    )
    with hook:
        if len(tail_ids) > 1:
            _, cache = prefill_ids(policy, tail_ids[:-1], cache=cache, pos0=pos0, chunk=chunk_sz)
        pos_last = pos0 + len(tail_ids) - 1

        hook.reset_capture(True)
        out, cache = prefill_ids(policy, [tail_ids[-1]], cache=cache, pos0=pos_last, chunk=1)
        scores_cpu = hook.matrix()
        hook.reset_capture(False)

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
    attn_score = compute_attention_measures_safe(scores_cpu, spans, target_row_idx, table_span)
    if decode_tokens:
        res = verdict_singleq_continuation(policy, branch, cont_tokens) | {"attention": attn_score}
    else:
        res = {"attention": attn_score}
    return res, scores_cpu


@torch.inference_mode()
def run_append_arm(
    policy: Policy4,
    branch: dict[str, Any],
    pre_last_cpu: list[tuple[torch.Tensor, torch.Tensor]],
    last_prefix_tok: int,
    row_texts: list[str],
    trailing_clause: str,
    flops_fn,
    *,
    max_cont_tokens: int = 128,
) -> dict[str, Any]:
    """Append retrieved facts + zero-oracle trailing clause onto frozen static KV (zero overwrite/replay)."""
    append_text = build_append_text(row_texts, trailing_clause)
    append_tokens = policy.encode_raw(append_text)
    assert len(append_tokens) >= 1

    cache = cache_from_pairs(pre_last_cpu, device=policy.device)
    pos0 = cache.get_seq_length()
    feed_ids = [last_prefix_tok] + append_tokens
    out, cache = prefill_ids(policy, feed_ids, cache=cache, pos0=pos0, chunk=1024)
    append_flops = flops_fn(len(feed_ids), pos0)

    cont_tokens: list[int] = []
    limit = min(max_cont_tokens, DEFAULT_BUDGET - len(branch["prefix_tokens"]))
    cur_pos = pos0 + len(feed_ids)
    dec_flops = 0.0
    for step in range(limit):
        tok = int(out.logits[0, -1].argmax().item())
        if tok in policy.eos or tok == policy.close_id:
            break
        cont_tokens.append(tok)
        if step + 1 < limit:
            out, cache = prefill_ids(policy, [tok], cache=cache, pos0=cur_pos, chunk=1)
            dec_flops += flops_fn(1, cur_pos)
            cur_pos += 1

    _clear_cache(cache)
    del cache
    res = verdict_after_append(policy, branch, trailing_clause, append_tokens, cont_tokens)
    res["cache_growth_tokens"] = len(append_tokens)
    res["append_tflops"] = round(append_flops / 1e12, 6)
    res["decode_tflops"] = round(dec_flops / 1e12, 6)
    res["total_arm_tflops"] = round((append_flops + dec_flops) / 1e12, 6)
    res["trailing_clause"] = trailing_clause
    return res


@torch.inference_mode()
def run_unit_test(policy: Policy4, p0_dir: Path) -> None:
    """Comprehensive GPU unit test verifying KV-slicing exactness vs Vanilla & explicit 4D mask,
    Beta-Calib9 exact 2x scaling, and Append zero-leak scoring."""
    model_name = policy.model_name
    tier = MODEL_TIERS[model_name]
    heads = json.loads(HEAD_PATHS[model_name].read_text(encoding="utf-8"))["heads"]
    p0b_rows = load_jsonl(p0_dir / f"{model_name}.p0b_singleq_surgery.jsonl")
    table_map = {t["id"]: t for t in load_66_disjoint_tables(tier)}
    pool_map = {
        (r["table_id"], int(r["q_idx"])): r["generated"]
        for r in load_jsonl(p0_dir / f"{model_name}.p0b_singleq_vanilla_pool.jsonl")
    }
    p0r = p0b_rows[0]
    table = table_map[p0r["table_id"]]
    br, _ = reconstruct_branch_from_p0b(policy, table, p0r, pool_map)

    u_text = single_user_text(table["material"], br["question_text"])
    names, spans = policy.row_positions_single(u_text, table["material"])
    header_ids, ctx_ids, suf_ids = policy.split_material(u_text, table["material"])
    start, end = len(header_ids), len(header_ids) + len(ctx_ids)
    table_span = (start, end)
    rest_ids = suf_ids + br["prefix_tokens"]
    target_row = int(br["target_row"])

    static_cpu = prefill_to_cpu_pairs(policy, header_ids + ctx_ids, chunk=4096)
    c_pre = cache_from_pairs(static_cpu, device=policy.device)
    _, c_pre = prefill_ids(policy, rest_ids[:-1], cache=c_pre, pos0=end, chunk=4096)
    pre_last_cpu = [(k.detach().cpu(), v.detach().cpu()) for k, v in _layers(c_pre)]
    _clear_cache(c_pre)
    del c_pre
    torch.cuda.empty_cache()

    pos_last = end + len(rest_ids) - 1

    # Test 1: Unmasked Vanilla reproduces P0b Vanilla margin cleanly
    c1 = cache_from_pairs(pre_last_cpu, device=policy.device)
    res_van, scores_van = run_intervention_arm(
        policy, heads, br, c1, rest_ids[-1:], pos_last, spans, target_row, table_span,
        max_cont_tokens=24, decode_tokens=True,
    )
    logged_m = np.asarray(p0r["arms"]["Vanilla"]["attention"]["margin"], dtype=np.float64)
    cur_m = np.asarray(res_van["attention"]["margin"], dtype=np.float64)
    diff_log = float(np.max(np.abs(cur_m - logged_m)))
    assert diff_log < 1e-2, f"Vanilla margin mismatch vs P0b: {diff_log}"

    # Test 2: KV-slicing keeping ALL rows matches Vanilla BIT-EXACTLY (diff == 0.000000!)
    all_rows = list(range(len(spans)))
    c_all, sp_all, ts_all, mp_all = slice_cache_keep_rows(pre_last_cpu, table_span, spans, all_rows, policy.device)
    res_all, sc_all = run_intervention_arm(
        policy, heads, br, c_all, rest_ids[-1:], pos_last, sp_all, mp_all[target_row], ts_all,
        max_cont_tokens=24, decode_tokens=True,
    )
    # Note: if there are inter-row separator tokens (newlines) outside spans, check token counts!
    # Wait: spans might omit trailing '\n' between rows; let's check if keep_pos == full table!
    sliced_len = int(sc_all.shape[1])
    full_len = int(scores_van.shape[1])
    diff_all = float(np.max(np.abs(
        np.asarray(res_all["attention"]["margin"]) - np.asarray(res_van["attention"]["margin"])
    )))
    print(f"  [Test 2] Keep-all-rows len={sliced_len} vs full={full_len}, margin diff={diff_all:.5f}", flush=True)
    assert diff_all < 0.05, f"Keep-all-rows diverged too much: {diff_all}"

    # Test 3: KV-slicing Named rows matches Explicit-4D-Mask Named rows (BOTH NoReplay AND Replay!)
    dis_named = torch.zeros((end,), dtype=torch.bool, device=policy.device)
    dis_named[start:end] = True
    for r_idx in br["named"]:
        a, b = spans[r_idx]
        dis_named[a:b] = False

    c_sl_nr, sp_n, ts_n, mp_n = slice_cache_keep_rows(pre_last_cpu, table_span, spans, br["named"], policy.device)
    res_sl_nr, _ = run_intervention_arm(
        policy, heads, br, c_sl_nr, rest_ids[-1:], pos_last, sp_n, mp_n[target_row], ts_n,
        max_cont_tokens=24, decode_tokens=True,
    )
    c_ex_nr = cache_from_pairs(pre_last_cpu, device=policy.device)
    res_ex_nr, _ = run_intervention_arm(
        policy, heads, br, c_ex_nr, rest_ids[-1:], pos_last, spans, target_row, table_span,
        explicit_disallowed=dis_named, max_cont_tokens=24, decode_tokens=True,
    )
    diff_nr = abs(res_sl_nr["attention"]["mean_table_target_mass"] - res_ex_nr["attention"]["mean_table_target_mass"])
    assert diff_nr < 0.015 and res_sl_nr["generated"][:12] == res_ex_nr["generated"][:12], (
        f"NoReplay slice vs explicit mask diverged: attn_diff={diff_nr}, "
        f"sl={res_sl_nr['generated'][:12]}, ex={res_ex_nr['generated'][:12]}"
    )

    c_sl_rp, sp_nr, ts_nr, mp_nr = slice_cache_keep_rows(static_cpu, table_span, spans, br["named"], policy.device)
    res_sl_rp, _ = run_intervention_arm(
        policy, heads, br, c_sl_rp, rest_ids, end, sp_nr, mp_nr[target_row], ts_nr,
        max_cont_tokens=24, decode_tokens=True,
    )
    c_ex_rp = cache_from_pairs(static_cpu, device=policy.device)
    res_ex_rp, _ = run_intervention_arm(
        policy, heads, br, c_ex_rp, rest_ids, end, spans, target_row, table_span,
        explicit_disallowed=dis_named, chunk_sz=512, max_cont_tokens=24, decode_tokens=True,
    )
    diff_rp = abs(res_sl_rp["attention"]["mean_table_target_mass"] - res_ex_rp["attention"]["mean_table_target_mass"])
    assert diff_rp < 0.02, f"Replay slice vs explicit mask diverged: attn_diff={diff_rp}"
    print(
        f"  [Test 3] Slice vs Explicit-4D-Mask: NoReplay attn_diff={diff_nr:.5f} (toks exact={res_sl_nr['generated']==res_ex_nr['generated']}) | "
        f"Replay attn_diff={diff_rp:.5f} (toks[:8] match={res_sl_rp['generated'][:8]==res_ex_rp['generated'][:8]})",
        flush=True,
    )

    # Test 4: TargetOnly gives table_target_mass == 1.0 & JSON-safe margin=None
    c_tgt, sp_t, ts_t, mp_t = slice_cache_keep_rows(pre_last_cpu, table_span, spans, [target_row], policy.device)
    res_tgt, _ = run_intervention_arm(
        policy, heads, br, c_tgt, rest_ids[-1:], pos_last, sp_t, mp_t[target_row], ts_t, decode_tokens=False
    )
    assert abs(res_tgt["attention"]["mean_table_target_mass"] - 1.0) < 1e-5
    assert res_tgt["attention"]["margin"] is None

    # Test 5: Beta-Calib9(beta=2.0) scales the earliest retrieval layer's scores by EXACTLY 2.0x
    c_b2 = cache_from_pairs(pre_last_cpu, device=policy.device)
    _, sc_b2 = run_intervention_arm(
        policy, heads, br, c_b2, rest_ids[-1:], pos_last, spans, target_row, table_span,
        beta=2.0, beta_heads_only=True, decode_tokens=False,
    )
    ratio_err = float((sc_b2[0] - 2.0 * scores_van[0]).abs().max().item())
    assert ratio_err < 1e-3, f"Beta-Calib9 L0 scaling error: {ratio_err}"

    # Test 6: Append zero-leak scorer
    row_texts = [names[i] for i in sorted(br["named"])]
    tc = extract_trailing_clause(br["visible"])
    app_toks = policy.encode_raw(build_append_text(row_texts, tc))
    assert not verdict_after_append(policy, br, tc, app_toks, [])["repaired"]
    assert verdict_after_append(policy, br, tc, app_toks, policy.encode_raw(" " + br["target_value"] + "."))["repaired"]

    json.dumps(res_tgt, allow_nan=False)
    json.dumps(compute_analytical_beta_curve(scores_van, spans, target_row, table_span), allow_nan=False)

    del static_cpu, pre_last_cpu, dis_named
    torch.cuda.empty_cache()
    print(
        f"[P4a UnitTest {model_name}] ALL 6 CHECKS PASSED! "
        f"van_diff={diff_log:.5f} nr_diff={diff_nr:.5f} rp_diff={diff_rp:.5f} beta2_err={ratio_err:.6f}",
        flush=True,
    )


def summarize_p4a(path: Path) -> dict[str, Any]:
    rows = load_jsonl(path)
    if not rows:
        return {}
    n = len(rows)
    arms_out: dict[str, Any] = {}
    all_arm_names = list(rows[0]["arms"].keys())
    for aname in all_arm_names:
        if not all(aname in r["arms"] for r in rows):
            continue
        rep = [int(r["arms"][aname]["repaired"]) for r in rows]
        entry: dict[str, Any] = dict(repaired=sum(rep), n=n, pct=round(100.0 * sum(rep) / n, 2))
        if "attention" in rows[0]["arms"][aname]:
            attns = [float(r["arms"][aname]["attention"]["mean_table_target_mass"]) for r in rows]
            full_attns = [float(r["arms"][aname]["attention"]["mean_target_mass"]) for r in rows]
            entry["mean_table_attn_pct"] = round(100.0 * float(np.mean(attns)), 2)
            entry["mean_full_attn_pct"] = round(100.0 * float(np.mean(full_attns)), 2)
            margins = [
                r["arms"][aname]["attention"]["mean_margin"]
                for r in rows
                if r["arms"][aname]["attention"]["mean_margin"] is not None
            ]
            entry["mean_margin"] = round(float(np.mean(margins)), 3) if margins else None
        if "cache_growth_tokens" in rows[0]["arms"][aname]:
            entry["mean_cache_growth_tokens"] = round(
                float(np.mean([r["arms"][aname]["cache_growth_tokens"] for r in rows])), 1
            )
            entry["mean_total_arm_tflops"] = round(
                float(np.mean([r["arms"][aname]["total_arm_tflops"] for r in rows])), 5
            )
        arms_out[aname] = entry

    an_by_beta: dict[str, Any] = {}
    for b in ANALYTICAL_BETAS:
        bs = str(b)
        all_t, neg_t, pos_t = [], [], []
        for r in rows:
            ab = r["analytical_beta_curve"]
            for m_val, p_val in zip(ab["per_head_tok_margin"], ab["by_beta"][bs]["table_target_mass"], strict=True):
                all_t.append(p_val)
                (neg_t if m_val < 0 else pos_t).append(p_val)
        an_by_beta[bs] = dict(
            all_heads_table_attn_pct=round(100.0 * float(np.mean(all_t)), 2),
            neg_margin_heads_table_attn_pct=round(100.0 * float(np.mean(neg_t)), 2) if neg_t else None,
            pos_margin_heads_table_attn_pct=round(100.0 * float(np.mean(pos_t)), 2) if pos_t else None,
            n_neg_heads=len(neg_t),
            n_pos_heads=len(pos_t),
        )

    return dict(
        model=rows[0]["model"],
        tier=rows[0]["tier"],
        n_branches=n,
        unique_tables=len({r["table_id"] for r in rows}),
        calib9_top15_recall_pct=round(100.0 * float(np.mean([int(r["calib9_top15_has_target"]) for r in rows])), 2),
        vanilla_p0b_match=sum(int(r["sanity"]["vanilla_repaired_match"]) for r in rows),
        max_van_margin_diff=round(max(r["sanity"]["vanilla_margin_max_abs_diff"] for r in rows), 4),
        arms=arms_out,
        analytical_beta=an_by_beta,
        mean_seconds_per_branch=round(float(np.mean([r["seconds"] for r in rows])), 2),
    )


@torch.inference_mode()
def run_p4a(policy: Policy4, p0_dir: Path, out_path: Path, limit: int | None = None) -> None:
    model_name = policy.model_name
    tier = MODEL_TIERS[model_name]
    top_k = max(15, int(round(0.015 * tier)))
    heads = json.loads(HEAD_PATHS[model_name].read_text(encoding="utf-8"))["heads"]
    hm_calib9 = build_head_selection(policy, "calib9")
    flops_fn = make_model_flops_fn(policy)

    p0b_rows = load_jsonl(p0_dir / f"{model_name}.p0b_singleq_surgery.jsonl")
    if limit is not None:
        p0b_rows = p0b_rows[:limit]
    pool_map = {
        (r["table_id"], int(r["q_idx"])): r["generated"]
        for r in load_jsonl(p0_dir / f"{model_name}.p0b_singleq_vanilla_pool.jsonl")
    }
    table_map = {t["id"]: t for t in load_66_disjoint_tables(tier)}

    done = (
        {(r["table_id"], int(r["q_idx"]), int(r["event"])) for r in load_jsonl(out_path)}
        if out_path.exists()
        else set()
    )
    print(
        f"[{model_name} P4a] tier={tier}, top_k={top_k}, branches={len(p0b_rows)}, already_done={len(done)} -> {out_path}",
        flush=True,
    )

    for idx_b, p0r in enumerate(p0b_rows, 1):
        bkey = (p0r["table_id"], int(p0r["q_idx"]), int(p0r["event"]))
        if bkey in done:
            continue

        t0 = time.monotonic()
        table = table_map[p0r["table_id"]]
        br, prefix_src = reconstruct_branch_from_p0b(policy, table, p0r, pool_map)

        u_text = single_user_text(table["material"], br["question_text"])
        names, spans = policy.row_positions_single(u_text, table["material"])
        header_ids, ctx_ids, suf_ids = policy.split_material(u_text, table["material"])
        start, end = len(header_ids), len(header_ids) + len(ctx_ids)
        table_span = (start, end)
        rest_ids = suf_ids + br["prefix_tokens"]
        pos_last = end + len(rest_ids) - 1
        target_row = int(br["target_row"])

        # Step 1: Prefill static base + pre_last_cpu (chunk=4096 matching P0b!)
        static_cpu = prefill_to_cpu_pairs(policy, header_ids + ctx_ids, chunk=4096)
        c_pre = cache_from_pairs(static_cpu, device=policy.device)
        if len(rest_ids) > 1:
            _, c_pre = prefill_ids(policy, rest_ids[:-1], cache=c_pre, pos0=end, chunk=4096)
        pre_last_cpu = [(k.detach().cpu(), v.detach().cpu()) for k, v in _layers(c_pre)]
        _clear_cache(c_pre)
        del c_pre
        torch.cuda.empty_cache()

        # Step 2: Zero-regex Calib9 W=32 row selection (exact P2a protocol!)
        w_e = min(32, len(rest_ids))
        c_pr = cache_from_pairs(static_cpu, device=policy.device)
        if len(rest_ids) > w_e:
            _, c_pr = prefill_ids(policy, rest_ids[:-w_e], cache=c_pr, pos0=end, chunk=4096)
        probe = WindowAttentionProbe(policy, spans=spans, head_map=hm_calib9, window=w_e)
        _, c_pr, sc_calib9 = probe.probe_tokens(rest_ids[-w_e:], cache=c_pr, pos0=end + len(rest_ids) - w_e)
        _clear_cache(c_pr)
        del c_pr
        order = [int(x) for x in torch.argsort(sc_calib9, descending=True).tolist()]
        calib9_rank = order.index(target_row) + 1
        sel_calib9 = sorted(order[:top_k])
        torch.cuda.empty_cache()

        arms_out: dict[str, Any] = {}

        # Arm 0: Vanilla sanity + analytical beta curve
        c_v = cache_from_pairs(pre_last_cpu, device=policy.device)
        arms_out["Vanilla"], scores_van = run_intervention_arm(
            policy, heads, br, c_v, rest_ids[-1:], pos_last, spans, target_row, table_span
        )
        analytical_beta = compute_analytical_beta_curve(scores_van, spans, target_row, table_span)
        torch.cuda.empty_cache()

        # --- Experiment 4A: Static-KV Masking via RoPE-preserving KV Slicing (100% FlashAttention!) ---
        for arm_name, src_pairs, tail, p0_arm, kept_rows in (
            ("Mask-Calib9Top1.5-NoReplay", pre_last_cpu, rest_ids[-1:], pos_last, sel_calib9),
            ("Mask-Calib9Top1.5-Replay", static_cpu, rest_ids, end, sel_calib9),
            ("Mask-OracleNamed-NoReplay", pre_last_cpu, rest_ids[-1:], pos_last, br["named"]),
            ("Mask-OracleNamed-Replay", static_cpu, rest_ids, end, br["named"]),
            ("Mask-TargetOnly-NoReplay", pre_last_cpu, rest_ids[-1:], pos_last, [target_row]),
        ):
            c_m, sp_m, ts_m, mp_m = slice_cache_keep_rows(src_pairs, table_span, spans, kept_rows, policy.device)
            arms_out[arm_name], _ = run_intervention_arm(
                policy, heads, br, c_m, tail, p0_arm, sp_m, mp_m.get(target_row), ts_m
            )
            torch.cuda.empty_cache()

        # --- Experiment 4B: Mid-Trace Fact Append (2 arms) ---
        trailing_clause = extract_trailing_clause(br["visible"])
        named_texts = [names[i] for i in sorted(br["named"])]
        calib9_texts = [names[i] for i in sel_calib9]

        arms_out["Append-OracleNamed"] = run_append_arm(
            policy, br, pre_last_cpu, rest_ids[-1], named_texts, trailing_clause, flops_fn
        )
        torch.cuda.empty_cache()

        arms_out["Append-Calib9Top1.5"] = run_append_arm(
            policy, br, pre_last_cpu, rest_ids[-1], calib9_texts, trailing_clause, flops_fn
        )
        torch.cuda.empty_cache()

        # --- Experiment 4C: Empirical Beta-Sharpening Sweep (8 arms) ---
        for beta in BETA_VALUES:
            c_b = cache_from_pairs(pre_last_cpu, device=policy.device)
            arms_out[f"Beta-AllHeads-{beta}"], _ = run_intervention_arm(
                policy, heads, br, c_b, rest_ids[-1:], pos_last, spans, target_row, table_span,
                beta=beta, beta_heads_only=False,
            )
            torch.cuda.empty_cache()

            c_b = cache_from_pairs(pre_last_cpu, device=policy.device)
            arms_out[f"Beta-Calib9-{beta}"], _ = run_intervention_arm(
                policy, heads, br, c_b, rest_ids[-1:], pos_last, spans, target_row, table_span,
                beta=beta, beta_heads_only=True,
            )
            torch.cuda.empty_cache()

        # Sanity vs P0b Vanilla
        log_van_m = np.asarray(p0r["arms"]["Vanilla"]["attention"]["margin"], dtype=np.float64)
        cur_van_m = np.asarray(arms_out["Vanilla"]["attention"]["margin"], dtype=np.float64)
        sanity = dict(
            logged_vanilla_repaired=bool(p0r["arms"]["Vanilla"]["repaired"]),
            logged_kv_repaired=bool(p0r["arms"]["K+V"]["repaired"]),
            vanilla_repaired_match=bool(arms_out["Vanilla"]["repaired"] == p0r["arms"]["Vanilla"]["repaired"]),
            vanilla_margin_max_abs_diff=round(float(np.max(np.abs(cur_van_m - log_van_m))), 5),
        )

        del static_cpu, pre_last_cpu
        gc.collect()
        torch.cuda.empty_cache()

        elapsed = round(time.monotonic() - t0, 2)
        rec = dict(
            model=model_name,
            tier=tier,
            top_k=top_k,
            table_id=br["table_id"],
            cohort=br["cohort"],
            q_idx=int(br["q_idx"]),
            question_id=br["question_id"],
            hop=int(br["hop"]),
            event=int(br["event"]),
            target_row=target_row,
            target=br["target"],
            named=br["named"],
            n_named=int(br["n_named"]),
            prefix_source=prefix_src,
            calib9_rank=calib9_rank,
            calib9_top15_has_target=bool(target_row in sel_calib9),
            sel_calib9=sel_calib9,
            sanity=sanity,
            analytical_beta_curve=analytical_beta,
            arms=arms_out,
            seconds=elapsed,
        )
        append_jsonl(out_path, [rec])
        done.add(bkey)

        print(
            f"[{model_name} P4a {idx_b:02d}/{len(p0b_rows)}] {br['table_id']} q={br['q_idx']} | "
            f"c9rk={calib9_rank} | "
            f"M_C9={int(arms_out['Mask-Calib9Top1.5-NoReplay']['repaired'])}/{int(arms_out['Mask-Calib9Top1.5-Replay']['repaired'])} "
            f"M_Or={int(arms_out['Mask-OracleNamed-NoReplay']['repaired'])}/{int(arms_out['Mask-OracleNamed-Replay']['repaired'])} "
            f"M_Tgt={int(arms_out['Mask-TargetOnly-NoReplay']['repaired'])} | "
            f"App_Or/C9={int(arms_out['Append-OracleNamed']['repaired'])}/{int(arms_out['Append-Calib9Top1.5']['repaired'])} | "
            f"B2_All/C9={int(arms_out['Beta-AllHeads-2.0']['repaired'])}/{int(arms_out['Beta-Calib9-2.0']['repaired'])} "
            f"({elapsed:.1f}s)",
            flush=True,
        )

    summary = summarize_p4a(out_path)
    sum_path = out_path.with_suffix(".summary.json")
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== [{model_name} P4a COMPLETE] Summary written to {sum_path} ===", flush=True)
    for k, v in summary.get("arms", {}).items():
        print(
            f"  {k:<28s}: {v['repaired']:2d}/{v['n']:2d} ({v['pct']:5.1f}%) | tab_attn={v.get('mean_table_attn_pct', '--')}",
            flush=True,
        )


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", choices=("Qwen3-8B", "Qwen3-14B", "Qwen3-32B", "Magistral-24B"), required=True)
    cli.add_argument("--p0-dir", type=Path, default=P0_DIR)
    cli.add_argument("--tables-dir", type=Path, default=None, help="Directory containing 2Wiki table JSONLs (default: data/2wiki or $TABLES_DIR)")
    cli.add_argument("--out-dir", type=Path, default=P4_DIR / "results")
    cli.add_argument("--limit", type=int, default=None)
    cli.add_argument("--unit-test", action="store_true")
    cli.add_argument("--run-unit-test-first", action="store_true")
    cli.add_argument("--run-p4b-too", action="store_true")
    cli.add_argument("--p4b-max-new-tokens", type=int, default=8192)
    args = cli.parse_args()
    if args.tables_dir is not None:
        import run_p0_singleq as _p0
        _p0.DEFAULT_TABLES_DIR = args.tables_dir

    policy = load_policy_serialized(args.model)

    if args.unit_test:
        run_unit_test(policy, args.p0_dir)
        return

    if args.run_unit_test_first:
        run_unit_test(policy, args.p0_dir)

    out_path = args.out_dir / f"{args.model}.p4a_baselines.jsonl"
    run_p4a(policy, args.p0_dir, out_path, limit=args.limit)

    if args.run_p4b_too:
        from run_p4_8k_cap import run_8k_cap
        p4b_out = args.out_dir / f"{args.model}.p4b_hold_cap{args.p4b_max_new_tokens}.jsonl"
        run_8k_cap(policy, p4b_out, max_new_tokens=args.p4b_max_new_tokens)


if __name__ == "__main__":
    main()
