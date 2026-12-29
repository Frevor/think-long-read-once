"""Exact shared-prefix multi-question batched decoder for Qwen3-8B (RTX 4090 24GB).

Given B questions sharing the exact same `prefix_snap` (length `lcp_len`), pads only the
short question suffixes (~100-150 tok) with `mask=0` gap tokens between prefix and suffix
while preserving exact per-question RoPE `position_ids`.
Supports Vanilla (T=0), T06 (T=0.6, top_p=0.95, top_k=20), and NoWait (T=0, banning
reflection triggers strictly inside <think> per sequence independently).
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


import hashlib
import time
from typing import Any

import torch
from transformers import DynamicCache

from singleq_runner import SingleQPolicy, sample_qwen3_t06


def decode_shared_batch(
    policy: SingleQPolicy,
    items: list[dict[str, Any]],
    arm: str,
    rendered_list: list[str],
    ids_list: list[list[int]],
    prefix_snap: list[tuple[torch.Tensor, torch.Tensor]],
    lcp_len: int,
    budget: int,
    base_seed: int = 42,
) -> list[dict[str, Any]]:
    """Decode B independent questions sharing `prefix_snap` in parallel (auto-splits on OOM)."""
    try:
        return _decode_shared_batch_impl(
            policy, items, arm, rendered_list, ids_list, prefix_snap, lcp_len, budget, base_seed
        )
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(items) == 1:
            raise
        mid = len(items) // 2
        print(f"  [batch_decode] CUDA OOM at B={len(items)} (lcp={lcp_len}); splitting -> {mid}+{len(items)-mid}", flush=True)
        return (
            decode_shared_batch(policy, items[:mid], arm, rendered_list[:mid], ids_list[:mid], prefix_snap, lcp_len, budget, base_seed)
            + decode_shared_batch(policy, items[mid:], arm, rendered_list[mid:], ids_list[mid:], prefix_snap, lcp_len, budget, base_seed)
        )


@torch.inference_mode()
def _decode_shared_batch_impl(
    policy: SingleQPolicy,
    items: list[dict[str, Any]],
    arm: str,
    rendered_list: list[str],
    ids_list: list[list[int]],
    prefix_snap: list[tuple[torch.Tensor, torch.Tensor]],
    lcp_len: int,
    budget: int,
    base_seed: int = 42,
) -> list[dict[str, Any]]:
    """Decode B independent questions sharing `prefix_snap` in parallel."""
    assert arm in ("Vanilla", "T06", "NoWait"), f"decode_shared_batch only supports Vanilla/T06/NoWait, got {arm}"
    bsz = len(items)
    if bsz == 1:
        q_seed = base_seed + int(hashlib.md5(items[0]["item_id"].encode()).hexdigest()[:8], 16) % 1000000
        return [
            policy.decode_single(
                items[0], arm, rendered_list[0], ids_list[0], prefix_snap, lcp_len, budget=budget, seed=q_seed
            )
        ]

    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats(policy.device)
    dev = policy.device

    suffixes = [ids[lcp_len:] for ids in ids_list]
    suf_lens = [len(s) for s in suffixes]
    max_suf = max(suf_lens)
    pad_id = policy.tok.pad_token_id if policy.tok.pad_token_id is not None else 0

    # Build padded suffix [B, max_suf], full 2D attention mask [B, lcp_len + max_suf],
    # and exact suffix position_ids [B, max_suf]
    suf_tensor = torch.full((bsz, max_suf), pad_id, dtype=torch.long, device=dev)
    attn_mask = torch.ones((bsz, lcp_len + max_suf), dtype=torch.long, device=dev)
    suf_pos = torch.zeros((bsz, max_suf), dtype=torch.long, device=dev)

    for b, (suf, slen) in enumerate(zip(suffixes, suf_lens, strict=True)):
        pad_n = max_suf - slen
        if pad_n > 0:
            attn_mask[b, lcp_len : lcp_len + pad_n] = 0
        suf_tensor[b, pad_n:] = torch.tensor(suf, dtype=torch.long, device=dev)
        suf_pos[b, pad_n:] = torch.arange(lcp_len, lcp_len + slen, dtype=torch.long, device=dev)

    # Expand shared prefix KV to [B, H, lcp_len, D]
    b_cache = DynamicCache()
    for i, (k, v) in enumerate(prefix_snap):
        kd = k.to(dev, non_blocking=False) if k.device != dev else k
        vd = v.to(dev, non_blocking=False) if v.device != dev else v
        b_cache.update(kd.expand(bsz, -1, -1, -1).clone(), vd.expand(bsz, -1, -1, -1).clone(), i)
        if k.device != dev:
            del kd, vd

    # Prefill suffixes in one batched forward pass
    out = policy.model(
        input_ids=suf_tensor,
        attention_mask=attn_mask,
        position_ids=suf_pos,
        past_key_values=b_cache,
        use_cache=True,
        logits_to_keep=1,
    )
    b_cache = out.past_key_values
    cur_logits = out.logits[:, -1]

    # Per-sequence state
    is_nowait = arm == "NoWait"
    is_t06 = arm == "T06"
    gens: list[torch.Generator | None] = []
    q_seeds: list[int | None] = []
    for it in items:
        if is_t06:
            qs = base_seed + int(hashlib.md5(it["item_id"].encode()).hexdigest()[:8], 16) % 1000000
            g = torch.Generator(device=dev)
            g.manual_seed(qs)
            gens.append(g)
            q_seeds.append(qs)
        else:
            gens.append(None)
            q_seeds.append(None)

    seqs: list[list[int]] = [[] for _ in range(bsz)]
    in_think = [True] * bsz
    prev_toks: list[int | None] = [None] * bsz
    next_pos = [lcp_len + slen for slen in suf_lens]
    active = list(range(bsz))

    for step in range(budget):
        chosen_ids: list[int] = []
        for pos_i, slot in enumerate(active):
            row_logits = cur_logits[pos_i : pos_i + 1]
            if is_nowait and in_think[slot]:
                row_logits = policy._apply_nowait(row_logits, prev_toks[slot])
            if is_t06:
                tid = int(sample_qwen3_t06(row_logits, gens[slot]).item())
            else:
                tid = int(row_logits.argmax(dim=-1).item())
            chosen_ids.append(tid)

        next_active: list[int] = []
        sel: list[int] = []
        next_toks: list[int] = []
        next_positions: list[int] = []

        for pos_i, (slot, tid) in enumerate(zip(active, chosen_ids, strict=True)):
            if tid in policy.eos:
                continue
            seqs[slot].append(tid)
            prev_toks[slot] = tid
            if tid == policy.close_id:
                in_think[slot] = False
            if step == budget - 1:
                continue
            next_active.append(slot)
            sel.append(pos_i)
            next_toks.append(tid)
            next_positions.append(next_pos[slot])
            next_pos[slot] += 1

        if not next_active:
            break

        if sel != list(range(len(active))):
            sel_t = torch.tensor(sel, dtype=torch.long, device=dev)
            b_cache.batch_select_indices(sel_t)
            attn_mask = attn_mask[sel_t]

        attn_mask = torch.cat([attn_mask, torch.ones((len(next_active), 1), dtype=torch.long, device=dev)], dim=1)
        tok_t = torch.tensor(next_toks, dtype=torch.long, device=dev)[:, None]
        pos_t = torch.tensor(next_positions, dtype=torch.long, device=dev)[:, None]

        out = policy.model(
            input_ids=tok_t,
            attention_mask=attn_mask,
            position_ids=pos_t,
            past_key_values=b_cache,
            use_cache=True,
            logits_to_keep=1,
        )
        b_cache = out.past_key_values
        cur_logits = out.logits[:, -1]
        active = next_active

    peak_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
    secs = time.monotonic() - t0
    del b_cache
    if lcp_len > 4000:
        torch.cuda.empty_cache()

    records: list[dict[str, Any]] = []
    for slot, (it, full_ids) in enumerate(zip(items, ids_list, strict=True)):
        records.append(
            policy.build_record(
                it,
                arm,
                full_ids,
                seqs[slot],
                [],
                secs / bsz,
                peak_gb,
                budget,
                seed=q_seeds[slot],
            )
        )
    return records
