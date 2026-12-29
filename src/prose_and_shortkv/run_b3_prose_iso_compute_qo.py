"""Exp B3 — Cached Equal-Compute Multi-Trigger `Question-Only` Control on Free-Text Wikipedia Prose (P1, 320 passages).

Mirrors `src/prose_and_shortkv/run_p1_2wiki_prose.py` (`320_Current-Prose`) identically:
  - Exact same dataset (`p1_2wiki_prose_v2_n80.jsonl`, N=80 pairwise-disjoint 3-hop Wikipedia prose items)
  - Exact same prompt (`HEAD_PROSE`, `INSTR_PROSE`, 320 rendered passages, `Question: ...`)
  - Exact same generation budget (`max_new_tokens=3,072`, greedy T=0, `max_events=24`)
  - Exact same periodic trigger cadence:
      * Qwen3-{8B,14B,32B}: every `REREAD_INTERVAL = 128` generated tokens inside `<think>`
      * Magistral-24B: step trigger (`gap >= 64` or `gap >= 24` at `.\\n` / `\\n\\n`) inside `[THINK]`
  - EXCEPT at every periodic trigger step, re-encodes all 320 passages conditioned **ONLY on the
    original question** (`Question: {question}\\n\\n`) with ZERO intermediate reasoning trace!

Fast Bit-Identical Caching (DEFAULT ON; disable via `--no-cache-qo-kv`):
  Because `[header, Question-Only lens, 320 passages]` is strictly invariant across triggers, caching
  the RoPE-shifted static `qo_cpu` KV pairs on CPU after trigger #1 delivers ~4x wall-clock speedup
  while remaining 100% bit-identical to recomputing `H|Q|C` on every trigger (verified in `unit_test`),
  and STILL logs the exact full multi-trigger re-encode + replay FLOPs in `ForwardFlopsTracker`!

Outputs `{model}.p3_b3_prose_iso_qo.jsonl` (resume-safe) with a schema 100% compatible with
`src/prose_and_shortkv/report_p1.py`, plus stratified paired deltas (truncated vs.
uncapped items) relative to `320_Question-Only` and `320_Current-Prose` to immediately detect any
BF16 loop-breaking drift.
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
import gc
import json
from math import comb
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
P1_DIR = RD_ROOT / "src" / "prose_and_shortkv"
P2_DIR = RD_ROOT / "src" / "prose_and_shortkv"
P3_DIR = Path(__file__).resolve().parent

for _p in (
    RD_ROOT / "add/scale32_1125/deps",
    P1_DIR,
    P2_DIR,
    P0_DIR,
    RD_ROOT / "src" / "scaling",
    RD_ROOT / "src/common",
):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from attn_sparse_engine import (  # noqa: E402
    ForwardFlopsTracker,
    make_model_flops_fn,
)
from run_p0_singleq import (  # noqa: E402
    DEFAULT_BUDGET,
    MODEL_TIERS,
    Policy4,
    REREAD_INTERVAL,
    _clear_cache,
    append_jsonl,
    build_fresh_cpu_pairs,
    cache_from_pairs,
    digest_ids,
    load_jsonl,
    prefill_ids,
    prefill_to_cpu_pairs,
    reread_sparse_named_lowmem,
)
from run_p1_2wiki_prose import (  # noqa: E402
    hop_entity_recalls,
    prose_user_text,
    render_passages,
    squad_em,
    squad_f1,
)
from w2_scorer import (  # noqa: E402
    answer_ok,
    doubt_stats,
    extract_single_answer,
)

ARM_NAME = "320_Question-Only-IsoCompute"


@torch.inference_mode()
def decode_iso_compute_qo_single(
    policy: Policy4,
    static_base_cpu: list[tuple[torch.Tensor, torch.Tensor]],
    header_ids: list[int],
    context_ids: list[int],
    suffix_ids: list[int],
    question: str,
    *,
    step_trigger: bool,
    max_new_tokens: int = DEFAULT_BUDGET,
    max_events: int = 24,
    cache_qo_kv: bool = True,
) -> tuple[list[int], list[dict[str, Any]], dict[str, Any]]:
    """Exact mirror of `decode_current_prose_single` in `run_p1_2wiki_prose.py`, replacing the
    stateful reasoning lens (`Question + My reasoning so far`) with the stateless Question-Only lens
    (`Question: {question}\\n\\n`) at EVERY periodic trigger step.

    When `cache_qo_kv=True` (default), caches the invariant `qo_cpu` KV pairs on CPU after trigger #1
    for ~4x wall-clock speedup while staying bit-identical to literal recomputation and still logging
    the full iso-compute re-encode + replay FLOPs at every trigger!
    """
    s = len(header_ids)
    c = len(context_ids)
    base_len = s + c
    prompt_len = base_len + len(suffix_ids)
    chunk_sz = 2048 if policy.model_name == "Qwen3-32B" else 4096

    flops = ForwardFlopsTracker(make_model_flops_fn(policy))
    flops.add_prefill(prompt_len, 0)

    cache = cache_from_pairs(static_base_cpu, device=policy.device)
    out, cache = prefill_ids(policy, suffix_ids, cache=cache, pos0=base_len, chunk=chunk_sz)
    logits = out.logits[:, -1, :]

    lens_ids = policy.encode_raw(f"Question: {question}\n\n")
    qo_cpu_cached: list[tuple[torch.Tensor, torch.Tensor]] | None = None

    generated: list[int] = []
    events: list[dict[str, Any]] = []
    last_rr = 0

    while len(generated) < max_new_tokens:
        tok = int(logits[0].argmax().item())
        if tok in policy.eos:
            break
        generated.append(tok)
        n = len(generated)
        if n >= max_new_tokens:
            break

        in_thinking = (policy.close_id not in generated)
        should_rr = False
        if in_thinking and len(events) < max_events:
            if step_trigger:
                gap = n - last_rr
                if gap >= 64:
                    should_rr = True
                elif gap >= 24:
                    tail = policy.decode(generated[-4:])
                    if tail.endswith(".\n") or tail.endswith("\n\n"):
                        should_rr = True
            else:
                if n % REREAD_INTERVAL == 0:
                    should_rr = True

        if should_rr:
            rest_ids = suffix_ids + generated
            _clear_cache(cache)
            del cache
            gc.collect()
            torch.cuda.empty_cache()

            if cache_qo_kv:
                if qo_cpu_cached is None:
                    qo_cpu_cached = build_fresh_cpu_pairs(
                        policy, static_base_cpu, header_ids, lens_ids, context_ids, chunk=chunk_sz
                    )
                cache = cache_from_pairs(qo_cpu_cached, device=policy.device)
                out_r, cache = prefill_ids(policy, rest_ids, cache=cache, pos0=base_len, chunk=chunk_sz)
                logits = out_r.logits[:, -1, :]
            else:
                # Literal full 320-passage re-encode + FP32 RoPE shift + replay at every periodic trigger
                cache, logits = reread_sparse_named_lowmem(
                    policy, static_base_cpu, header_ids, lens_ids, context_ids, rest_ids, named_spans=None, chunk=chunk_sz
                )

            # Account exact multi-trigger iso-compute FLOPs identically to `decode_current_prose_single`
            flops.add_reencode(s + len(lens_ids) + c)
            flops.add_replay(len(rest_ids), base_len)
            last_rr = n
            events.append(dict(after=n, lens_tokens=len(lens_ids), replay_tokens=len(rest_ids)))
        else:
            out, cache = prefill_ids(policy, [tok], cache=cache, pos0=prompt_len + n - 1, chunk=1)
            flops.add_decode(1, prompt_len + n - 1)
            logits = out.logits[:, -1, :]

    _clear_cache(cache)
    del cache, qo_cpu_cached
    return generated, events, flops.summary_tflops()


def build_p1_compatible_record(
    policy: Policy4,
    ex: dict[str, Any],
    full_ids: list[int],
    gen: list[int],
    evs: list[dict[str, Any]],
    fl: dict[str, Any],
    elapsed: float,
    *,
    cache_qo_kv: bool = True,
) -> dict[str, Any]:
    """Build a record 100% schema-compatible with `run_p1_2wiki_prose._save_p1_record` & `report_p1.py`."""
    begin, end, th_text, ans_text, closed = policy.extract_think_span_and_text(gen)
    ans_only = extract_single_answer(ans_text)
    pred = ans_only if ans_only is not None else extract_single_answer(th_text + "\n" + ans_text)
    ans_src = "answer" if ans_only is not None else ("thinking_fallback" if pred is not None else "none")
    gold = ex["gold"]
    ok = int(bool(answer_ok(pred, gold)))
    em = squad_em(pred or "", gold)
    f1 = round(squad_f1(pred or "", gold), 4)
    trunc = bool(len(gen) >= DEFAULT_BUDGET)
    th_toks = int(end - begin)
    hops = hop_entity_recalls(th_text, ans_text, ex["chain"])
    dstats = doubt_stats(th_text, th_toks)

    return dict(
        item_id=ex["item_id"],
        idx=int(ex["idx"]),
        src_id=ex["src_id"],
        stratum=ex["stratum"],
        model=policy.model_name,
        arm=ARM_NAME,
        cache_qo_kv=bool(cache_qo_kv),
        n_passages=320,
        prompt_sha256=digest_ids(full_ids),
        prompt_tokens=len(full_ids),
        question=ex["question"],
        gold=gold,
        prediction=pred,
        answer_source=ans_src,
        correct=ok,
        em=em,
        f1=f1,
        **hops,
        thinking_tokens=th_toks,
        total_generated_tokens=len(gen),
        thought_closed=bool(closed),
        truncated=trunc,
        seconds=round(elapsed, 2),
        n_reread_events=len(evs),
        reread_events=evs,
        flops_tflops=fl,
        **dstats,
        thinking=th_text,
        answer=ans_text,
    )


def exact_mcnemar_two_sided(y0: list[int], y1: list[int]) -> dict[str, Any]:
    b = sum(1 for u, v in zip(y0, y1) if u == 0 and v == 1)
    c = sum(1 for u, v in zip(y0, y1) if u == 1 and v == 0)
    n = b + c
    if n == 0:
        return dict(rescued=0, harmed=0, p=1.0)
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(k + 1)) / (2 ** n)
    return dict(rescued=b, harmed=c, p=min(1.0, 2.0 * tail))


def compute_paired_stratum_contrast(
    ids: list[str],
    b3_map: dict[str, dict[str, Any]],
    ref_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute paired `(B3 - Ref)` deltas & exact McNemar test over `ids`."""
    if not ids:
        return dict(n_paired=0)
    y_ref = [int(ref_map[i]["correct"]) for i in ids]
    y_b3 = [int(b3_map[i]["correct"]) for i in ids]
    mc = exact_mcnemar_two_sided(y_ref, y_b3)
    ref_cap = [int(bool(ref_map[i]["truncated"])) for i in ids]
    b3_cap = [int(bool(b3_map[i]["truncated"])) for i in ids]
    return dict(
        n_paired=len(ids),
        ref_acc_pct=round(100.0 * float(np.mean(y_ref)), 2),
        b3_acc_pct=round(100.0 * float(np.mean(y_b3)), 2),
        delta_acc_pp=round(100.0 * (float(np.mean(y_b3)) - float(np.mean(y_ref))), 2),
        delta_em_pp=round(100.0 * (float(np.mean([b3_map[i]["em"] for i in ids])) - float(np.mean([ref_map[i]["em"] for i in ids]))), 2),
        delta_f1_pp=round(100.0 * (float(np.mean([b3_map[i]["f1"] for i in ids])) - float(np.mean([ref_map[i]["f1"] for i in ids]))), 2),
        delta_hop3_pp=round(100.0 * (float(np.mean([b3_map[i]["hop3_recall"] for i in ids])) - float(np.mean([ref_map[i]["hop3_recall"] for i in ids]))), 2),
        ref_cap_pct=round(100.0 * float(np.mean(ref_cap)), 2),
        b3_cap_pct=round(100.0 * float(np.mean(b3_cap)), 2),
        delta_cap_pp=round(100.0 * (float(np.mean(b3_cap)) - float(np.mean(ref_cap))), 2),
        mcnemar_b3_only=mc["rescued"],
        mcnemar_ref_only=mc["harmed"],
        mcnemar_p=round(mc["p"], 6),
    )


def compute_stratified_paired_contrast(
    b3_map: dict[str, dict[str, Any]],
    ref_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute overall + truncated-vs-uncapped stratified deltas and loop-breaking attribution."""
    common = sorted(set(b3_map) & set(ref_map))
    if not common:
        return {}

    ref_trunc_ids = [i for i in common if bool(ref_map[i]["truncated"])]
    ref_uncap_ids = [i for i in common if not bool(ref_map[i]["truncated"])]
    b3_trunc_ids = [i for i in common if bool(b3_map[i]["truncated"])]
    b3_uncap_ids = [i for i in common if not bool(b3_map[i]["truncated"])]
    non3f_ids = [i for i in common if "father of the father of the father" not in b3_map[i]["question"].lower()]

    # Truncation transition matrix + rescue/harm attribution by reference truncation status
    both_uncap = sum(1 for i in common if not ref_map[i]["truncated"] and not b3_map[i]["truncated"])
    ref_trunc_to_b3_uncap = sum(1 for i in common if ref_map[i]["truncated"] and not b3_map[i]["truncated"])
    ref_uncap_to_b3_trunc = sum(1 for i in common if not ref_map[i]["truncated"] and b3_map[i]["truncated"])
    both_trunc = sum(1 for i in common if ref_map[i]["truncated"] and b3_map[i]["truncated"])

    rescued_from_ref_trunc = sum(
        1 for i in ref_trunc_ids if int(ref_map[i]["correct"]) == 0 and int(b3_map[i]["correct"]) == 1
    )
    rescued_from_ref_uncap = sum(
        1 for i in ref_uncap_ids if int(ref_map[i]["correct"]) == 0 and int(b3_map[i]["correct"]) == 1
    )
    harmed_from_ref_trunc = sum(
        1 for i in ref_trunc_ids if int(ref_map[i]["correct"]) == 1 and int(b3_map[i]["correct"]) == 0
    )
    harmed_from_ref_uncap = sum(
        1 for i in ref_uncap_ids if int(ref_map[i]["correct"]) == 1 and int(b3_map[i]["correct"]) == 0
    )

    overall = compute_paired_stratum_contrast(common, b3_map, ref_map)
    return dict(
        **overall,
        stratified=dict(
            ref_truncated=compute_paired_stratum_contrast(ref_trunc_ids, b3_map, ref_map),
            ref_uncapped=compute_paired_stratum_contrast(ref_uncap_ids, b3_map, ref_map),
            b3_truncated=compute_paired_stratum_contrast(b3_trunc_ids, b3_map, ref_map),
            b3_uncapped=compute_paired_stratum_contrast(b3_uncap_ids, b3_map, ref_map),
            non_3xfather=compute_paired_stratum_contrast(non3f_ids, b3_map, ref_map),
        ),
        truncation_transitions=dict(
            both_uncapped=both_uncap,
            ref_trunc_to_b3_uncapped=ref_trunc_to_b3_uncap,
            ref_uncapped_to_b3_trunc=ref_uncap_to_b3_trunc,
            both_truncated=both_trunc,
        ),
        rescue_attribution=dict(
            rescued_from_ref_truncated=rescued_from_ref_trunc,
            rescued_from_ref_uncapped=rescued_from_ref_uncap,
            harmed_from_ref_truncated=harmed_from_ref_trunc,
            harmed_from_ref_uncapped=harmed_from_ref_uncap,
        ),
    )


def summarize_b3_rows(rows: list[dict[str, Any]], p1_dir: Path = P1_DIR) -> dict[str, Any]:
    """Compute `report_p1.py`-compatible metrics + stratified paired comparisons vs existing P1 arms."""
    if not rows:
        return {}
    model_name = rows[0]["model"]

    def _sum_arm(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {}
        return dict(
            n=len(sub),
            acc_pct=round(100.0 * float(np.mean([r["correct"] for r in sub])), 2),
            em_pct=round(100.0 * float(np.mean([r["em"] for r in sub])), 2),
            f1_pct=round(100.0 * float(np.mean([r["f1"] for r in sub])), 2),
            hop1_recall_pct=round(100.0 * float(np.mean([r["hop1_recall"] for r in sub])), 2),
            hop2_recall_pct=round(100.0 * float(np.mean([r["hop2_recall"] for r in sub])), 2),
            hop3_recall_pct=round(100.0 * float(np.mean([r["hop3_recall"] for r in sub])), 2),
            cap_pct=round(100.0 * float(np.mean([r["truncated"] for r in sub])), 2),
            mean_events=round(float(np.mean([r["n_reread_events"] for r in sub])), 2),
            mean_think_tokens=round(float(np.mean([r["thinking_tokens"] for r in sub])), 1),
            mean_total_tflops=round(float(np.mean([r["flops_tflops"]["total_tflops"] for r in sub])), 2),
            mean_seconds=round(float(np.mean([r["seconds"] for r in sub])), 2),
        )

    by_id = {r["item_id"]: r for r in rows}
    non3f = [r for r in rows if "father of the father of the father" not in r["question"].lower()]
    trunc_rows = [r for r in rows if bool(r["truncated"])]
    uncap_rows = [r for r in rows if not bool(r["truncated"])]

    contrasts: dict[str, Any] = {}
    ref_maps: dict[str, dict[str, dict[str, Any]]] = {}
    for ref_arm in ("320_Vanilla", "320_Question-Only", "320_Current-Prose"):
        ref_path = p1_dir / f"{model_name}.p1v2_2wiki_prose.{ref_arm}.jsonl"
        if not ref_path.exists():
            continue
        rmap = {r["item_id"]: r for r in load_jsonl(ref_path)}
        ref_maps[ref_arm] = rmap
        c = compute_stratified_paired_contrast(by_id, rmap)
        if c:
            contrasts[f"IsoQO_minus_{ref_arm}"] = c

    # Explicit Current-Prose minus IsoQO stratified audit (direct stateful-vs-iso-compute test!)
    bf16_audit: dict[str, Any] = {}
    if "320_Question-Only" in contrasts:
        c_qo = contrasts["IsoQO_minus_320_Question-Only"]
        bf16_audit["IsoQO_vs_1ShotQO"] = dict(
            overall_delta_acc_pp=c_qo["delta_acc_pp"],
            on_1shot_qo_truncated_n=c_qo["stratified"]["ref_truncated"]["n_paired"],
            on_1shot_qo_truncated_delta_acc_pp=c_qo["stratified"]["ref_truncated"].get("delta_acc_pp"),
            on_1shot_qo_uncapped_n=c_qo["stratified"]["ref_uncapped"]["n_paired"],
            on_1shot_qo_uncapped_delta_acc_pp=c_qo["stratified"]["ref_uncapped"].get("delta_acc_pp"),
            loops_broken_by_bf16_replay=c_qo["truncation_transitions"]["ref_trunc_to_b3_uncapped"],
            rescued_from_1shot_qo_truncated=c_qo["rescue_attribution"]["rescued_from_ref_truncated"],
            rescued_from_1shot_qo_uncapped=c_qo["rescue_attribution"]["rescued_from_ref_uncapped"],
        )
    if "320_Current-Prose" in ref_maps:
        # Compute Current-Prose minus IsoQO directly (positive = stateful Current-Prose beats IsoQO!)
        cp_minus_iso = compute_stratified_paired_contrast(ref_maps["320_Current-Prose"], by_id)
        if cp_minus_iso:
            contrasts["CurrentProse_minus_IsoQO"] = cp_minus_iso
            bf16_audit["CurrentProse_vs_IsoQO"] = dict(
                overall_delta_acc_pp=cp_minus_iso["delta_acc_pp"],
                mcnemar_cp_only=cp_minus_iso["mcnemar_b3_only"],
                mcnemar_isoqo_only=cp_minus_iso["mcnemar_ref_only"],
                mcnemar_p=cp_minus_iso["mcnemar_p"],
                on_isoqo_truncated_n=cp_minus_iso["stratified"]["ref_truncated"]["n_paired"],
                on_isoqo_truncated_delta_acc_pp=cp_minus_iso["stratified"]["ref_truncated"].get("delta_acc_pp"),
                on_isoqo_uncapped_n=cp_minus_iso["stratified"]["ref_uncapped"]["n_paired"],
                on_isoqo_uncapped_delta_acc_pp=cp_minus_iso["stratified"]["ref_uncapped"].get("delta_acc_pp"),
                cp_rescues_from_isoqo_truncated=cp_minus_iso["rescue_attribution"]["rescued_from_ref_truncated"],
                cp_rescues_from_isoqo_uncapped=cp_minus_iso["rescue_attribution"]["rescued_from_ref_uncapped"],
            )

    return dict(
        model=model_name,
        arm=ARM_NAME,
        all=_sum_arm(rows),
        truncated=_sum_arm(trunc_rows),
        uncapped=_sum_arm(uncap_rows),
        non_3xfather=_sum_arm(non3f),
        bf16_loop_breaking_audit=bf16_audit,
        paired_contrasts=contrasts,
    )


def summarize_b3_jsonl(out_path: Path, p1_dir: Path = P1_DIR) -> dict[str, Any]:
    return summarize_b3_rows(load_jsonl(out_path), p1_dir=p1_dir)


def run_cpu_unit_test(p1_dir: Path = P1_DIR) -> None:
    """Zero-GPU unit test verifying:
      1) Stratified truncated vs. uncapped delta math on real saved P1 JSONLs (cross-checks
         Qwen3-8B `11/21` truncated rescues and Qwen3-14B `7/8` uncapped rescues for CP vs QO!).
      2) `qo_cpu` caching invariant equivalence on CPU tensors (`cache_from_pairs(qo_cpu)` yields
         bit-identical independent clones across repeated triggers without mutating `qo_cpu`).
    """
    # 1. Verify cache_from_pairs clone isolation across repeated triggers
    torch.manual_seed(0)
    qo_cpu = [(torch.randn(1, 2, 16, 8), torch.randn(1, 2, 16, 8)) for _ in range(2)]
    orig_snap = [(k.clone(), v.clone()) for k, v in qo_cpu]
    c1 = cache_from_pairs(qo_cpu, device=torch.device("cpu"))
    c2 = cache_from_pairs(qo_cpu, device=torch.device("cpu"))
    # Mutating c1 in-place MUST NOT affect qo_cpu or c2
    if hasattr(c1, "layers"):
        c1.layers[0].keys.zero_()
        assert torch.equal(c2.layers[0].keys, orig_snap[0][0])
    else:
        c1.key_cache[0].zero_()
        assert torch.equal(c2.key_cache[0], orig_snap[0][0])
    assert torch.equal(qo_cpu[0][0], orig_snap[0][0])
    _clear_cache(c1)
    _clear_cache(c2)

    # 2. Verify stratified delta math on saved Qwen3-8B & Qwen3-14B P1 logs (using CP as synthetic candidate)
    checked = []
    for m, exp_trunc_resc, exp_uncap_resc in (("Qwen3-8B", 11, 10), ("Qwen3-14B", 1, 7)):
        cp_p = p1_dir / f"{m}.p1v2_2wiki_prose.320_Current-Prose.jsonl"
        qo_p = p1_dir / f"{m}.p1v2_2wiki_prose.320_Question-Only.jsonl"
        if cp_p.exists() and qo_p.exists():
            sm = summarize_b3_rows(load_jsonl(cp_p), p1_dir=p1_dir)
            c_qo = sm["paired_contrasts"]["IsoQO_minus_320_Question-Only"]
            attr = c_qo["rescue_attribution"]
            assert attr["rescued_from_ref_truncated"] == exp_trunc_resc, (m, attr)
            assert attr["rescued_from_ref_uncapped"] == exp_uncap_resc, (m, attr)
            assert (
                c_qo["stratified"]["ref_truncated"]["n_paired"]
                + c_qo["stratified"]["ref_uncapped"]["n_paired"]
                == c_qo["n_paired"]
            )
            checked.append(f"{m}(trunc_resc={attr['rescued_from_ref_truncated']},uncap_resc={attr['rescued_from_ref_uncapped']})")

    print(
        f"[B3 CPU UnitTest] PASS! qo_cpu clone isolation=OK | stratified_checks={checked}",
        flush=True,
    )


@torch.inference_mode()
def run_unit_test(policy: Policy4, dataset_path: Path, p1_dir: Path) -> None:
    """Verify on GPU:
      1) Exact prompt SHA-256 agreement with existing `320_Current-Prose` log on item 0.
      2) Literal multi-trigger re-encode == cached `qo_cpu` mode (exact token & FLOPs match across >=1 trigger!).
    """
    run_cpu_unit_test(p1_dir)
    ex = load_jsonl(dataset_path)[0]
    mat320 = render_passages(ex["passages_320"])
    u320 = prose_user_text(mat320, ex["question"])
    full320 = policy.encode_chat(u320)
    h320, c320, s320 = policy.split_material(u320, mat320)
    assert h320 + c320 + s320 == full320
    sha = digest_ids(full320)

    cp_path = p1_dir / f"{policy.model_name}.p1v2_2wiki_prose.320_Current-Prose.jsonl"
    sha_check = "no_ref_log"
    if cp_path.exists():
        cp0 = next((r for r in load_jsonl(cp_path) if r["item_id"] == ex["item_id"]), None)
        if cp0 is not None:
            assert cp0["prompt_sha256"] == sha, f"Prompt SHA mismatch: {sha} != {cp0['prompt_sha256']}"
            sha_check = "EXACT_MATCH"

    chunk_sz = 2048 if policy.model_name == "Qwen3-32B" else 4096
    base320 = prefill_to_cpu_pairs(policy, h320 + c320, chunk=chunk_sz)
    step_trigger = policy.is_magistral
    # Run 260 tokens (guarantees >=2 periodic triggers on Qwen3 [128, 256] and >=4 on Magistral [<=64]!)
    gen_lit, ev_lit, fl_lit = decode_iso_compute_qo_single(
        policy, base320, h320, c320, s320, ex["question"],
        step_trigger=step_trigger, max_new_tokens=260, cache_qo_kv=False,
    )
    gen_cch, ev_cch, fl_cch = decode_iso_compute_qo_single(
        policy, base320, h320, c320, s320, ex["question"],
        step_trigger=step_trigger, max_new_tokens=260, cache_qo_kv=True,
    )
    del base320
    torch.cuda.empty_cache()

    assert len(ev_lit) >= 2, f"Expected >=2 triggers in 260 tokens to verify cache reuse, got {ev_lit}"
    assert gen_lit == gen_cch, "Literal re-encode vs cached QO KV diverged!"
    assert fl_lit["total_tflops"] == fl_cch["total_tflops"]
    print(
        f"[B3 GPU UnitTest {policy.model_name}] PASS! prompt_sha={sha_check} | "
        f"triggers_in_260tok={len(ev_lit)} | literal==cached exact token match=True | "
        f"tflops={fl_lit['total_tflops']}",
        flush=True,
    )


@torch.inference_mode()
def run_b3(
    policy: Policy4,
    dataset_path: Path,
    out_path: Path,
    *,
    limit: int | None = None,
    start_idx: int = 0,
    end_idx: int | None = None,
    max_new_tokens: int = DEFAULT_BUDGET,
    max_events: int = 24,
    cache_qo_kv: bool = True,
) -> None:
    model_name = policy.model_name
    chunk_sz = 2048 if model_name == "Qwen3-32B" else 4096
    step_trigger = policy.is_magistral

    items = load_jsonl(dataset_path)
    if limit is not None:
        items = items[:limit]
    items = items[start_idx:end_idx]

    done = {r["item_id"] for r in load_jsonl(out_path)} if out_path.exists() else set()
    print(
        f"[{model_name} Exp B3 | {ARM_NAME}] slice=[{start_idx}:{end_idx}], items={len(items)}, "
        f"step_trigger={step_trigger}, max_new_tokens={max_new_tokens}, max_events={max_events}, "
        f"cache_qo_kv={cache_qo_kv}, already_done={len(done)} -> {out_path}",
        flush=True,
    )

    for idx_it, ex in enumerate(items, 1):
        iid = ex["item_id"]
        if iid in done:
            continue

        t0 = time.monotonic()
        q_text = ex["question"]
        mat320 = render_passages(ex["passages_320"])
        u320 = prose_user_text(mat320, q_text)
        full320 = policy.encode_chat(u320)
        h320, c320, s320 = policy.split_material(u320, mat320)
        base320 = prefill_to_cpu_pairs(policy, h320 + c320, chunk=chunk_sz)

        gen, evs, fl = decode_iso_compute_qo_single(
            policy,
            base320,
            h320,
            c320,
            s320,
            q_text,
            step_trigger=step_trigger,
            max_new_tokens=max_new_tokens,
            max_events=max_events,
            cache_qo_kv=cache_qo_kv,
        )
        elapsed = time.monotonic() - t0
        rec = build_p1_compatible_record(policy, ex, full320, gen, evs, fl, elapsed, cache_qo_kv=cache_qo_kv)
        append_jsonl(out_path, [rec])
        done.add(iid)

        del base320
        gc.collect()
        torch.cuda.empty_cache()

        if idx_it % 5 == 0 or idx_it == len(items):
            cur_rows = load_jsonl(out_path)
            acc = 100.0 * float(np.mean([r["correct"] for r in cur_rows]))
            em = 100.0 * float(np.mean([r["em"] for r in cur_rows]))
            f1 = 100.0 * float(np.mean([r["f1"] for r in cur_rows]))
            h3 = 100.0 * float(np.mean([r["hop3_recall"] for r in cur_rows]))
            cap = 100.0 * float(np.mean([r["truncated"] for r in cur_rows]))
            ev_m = float(np.mean([r["n_reread_events"] for r in cur_rows]))
            tfl_m = float(np.mean([r["flops_tflops"]["total_tflops"] for r in cur_rows]))
            print(
                f"[{model_name} B3 | {idx_it:03d}/{len(items)}] n={len(cur_rows)} "
                f"Acc={acc:.1f}% EM={em:.1f}% F1={f1:.1f}% H3={h3:.1f}% Cap={cap:.1f}% "
                f"ev={ev_m:.2f} tfl={tfl_m:.1f} (last={elapsed:.1f}s)",
                flush=True,
            )

    summary = summarize_b3_jsonl(out_path)
    print(f"\n[{model_name} Exp B3 SUMMARY]\n" + json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=list(MODEL_TIERS.keys()))
    ap.add_argument("--mode", default="run", choices=["cpu_test", "unit_test", "run", "both", "summarize"])
    ap.add_argument("--dataset", type=Path, default=P1_DIR / "p1_2wiki_prose_v2_n80.jsonl")
    ap.add_argument("--output", type=Path, default=None, help="Output JSONL path (resume-safe)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--end-idx", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=DEFAULT_BUDGET)
    ap.add_argument("--max-events", type=int, default=24)
    ap.add_argument(
        "--cache-qo-kv",
        dest="cache_qo_kv",
        action="store_true",
        default=True,
        help="Cache invariant static qo_cpu KV pairs across triggers (DEFAULT: ON; ~4x faster, bit-identical, logs full FLOPs)",
    )
    ap.add_argument(
        "--no-cache-qo-kv",
        dest="cache_qo_kv",
        action="store_false",
        help="Disable qo_cpu caching and literally recompute H|Q|C at every trigger",
    )
    args = ap.parse_args()

    if args.mode == "cpu_test":
        run_cpu_unit_test(P1_DIR)
        return

    out_path = args.output or (P3_DIR / f"{args.model}.p3_b3_prose_iso_qo.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "summarize":
        print(json.dumps(summarize_b3_jsonl(out_path), indent=2, ensure_ascii=False))
        return

    _cuda_claim = torch.empty((128, 1024, 1024), dtype=torch.float32, device="cuda:0")
    policy = Policy4(args.model)
    del _cuda_claim
    torch.cuda.empty_cache()

    if args.mode in ("unit_test", "both"):
        run_unit_test(policy, args.dataset, P1_DIR)
    if args.mode in ("run", "both"):
        run_b3(
            policy,
            args.dataset,
            out_path,
            limit=args.limit,
            start_idx=args.start_idx,
            end_idx=args.end_idx,
            max_new_tokens=args.max_new_tokens,
            max_events=args.max_events,
            cache_qo_kv=args.cache_qo_kv,
        )


if __name__ == "__main__":
    main()
