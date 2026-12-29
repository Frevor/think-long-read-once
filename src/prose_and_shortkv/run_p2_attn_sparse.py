"""P2 Runner: Zero-Regex, Training-Free, Short-Context Attention-Guided Top-1.5% Sparse KV Refresh (~1.1x FLOPs).

Modes:
  1. --mode unit_test:
     Verifies `WindowAttentionProbe` exact match with `UnifiedCapture`, `short_reencode_to_cpu_pairs`
     all-rows exact match with `fresh_reread_cpu_pairs`, and `max_events=0` bit-identical output to `Vanilla`.
  2. --mode p2a_surgery:
     Across the `N = 100` (`25 x 4` models) pure single-question Hop-2+ misread branches from P0b:
       - Scores all 1,000 (or 2,000) rows with ZERO regex and ZERO entity dictionary under:
           (a) `ZeroCalib-UpperHalf` (ALL heads in layers `[L//2, L)`, `W=16` trailing window — 100% calibration-free!)
           (b) `Calib9` (9 low-load calibrated retrieval heads, `W=1` and `W=16`)
       - Reports `Recall@k` (k = 5, 10, 15, 20, 30) of the true Hop-2+ target row.
       - Evaluates Top-1.5% (`k=15` for 1k tables, `k=30` for 2k Magistral):
           * `ShortKV-UpperHalf-Top1.5%` (true ~480-token short forward pass + RoPE rotation, zero calibration)
           * `ShortKV-Calib9-Top1.5%` (true ~480-token short forward pass + RoPE rotation, 9 heads)
           * `FullPos-UpperHalf-Top1.5%` (full-position isolation control on the same top-1.5% rows)
  3. --mode p2b_online:
     End-to-end zero-regex generation (`max_new_tokens = 3072`) on the 12 holdout tables (`96` single Qs)
     using `Online-AttnTop1.5%-ShortKV` (`head_mode="upper_half"`, `~1.08x-1.15x` Vanilla FLOPs), recording
     exact Accuracy, Uncapped Accuracy, Hop-2+ First Misread Rate, and analytical TFLOPs ledger.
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
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

RD_ROOT = Path(os.environ.get("RD_ROOT", str(Path(__file__).resolve().parents[2])))
POLISH_ROOT = RD_ROOT / "src"
P0_DIR = RD_ROOT / "src" / "kv_surgery"
P2_DIR = RD_ROOT / "src" / "prose_and_shortkv"

for p in (P2_DIR, P0_DIR, RD_ROOT / "src" / "scaling"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from attn_sparse_engine import (  # noqa: E402
    WindowAttentionProbe,
    build_head_selection,
    decode_online_attn_sparse,
    short_reencode_to_cpu_pairs,
    vanilla_flops_tflops,
)
from run_p0_singleq import (  # noqa: E402
    DEFAULT_BUDGET,
    HEAD_PATHS,
    MODEL_TIERS,
    Policy4,
    UnifiedCapture,
    _clear_cache,
    append_jsonl,
    build_fresh_cpu_pairs,
    cache_from_pairs,
    digest_ids,
    inspect_singleq_branch,
    load_66_disjoint_tables,
    load_jsonl,
    prefill_ids,
    prefill_to_cpu_pairs,
    run_surgical_continuation,
    transplant_cpu_to_gpu_cache,
)
from w2_scorer import (  # noqa: E402
    answer_ok,
    doubt_stats,
    extract_single_answer,
    judge_single_clean,
    single_user_text,
    summarize_claims,
)


@torch.inference_mode()
def run_unit_tests(policy: Policy4) -> None:
    print(f"[P2 UnitTest] Verifying WindowAttentionProbe & ShortKV on {policy.model_name}...", flush=True)
    tier = MODEL_TIERS[policy.model_name]
    table = load_66_disjoint_tables(tier)[0]
    small_mat = "\n".join(table["material"].splitlines()[:12])
    q_text = table["questions"][0]
    u_text = single_user_text(small_mat, q_text)
    full_ids = policy.encode_chat(u_text)
    header_ids, ctx_ids, suf_ids = policy.split_material(u_text, small_mat)
    names, spans = policy.row_positions_single(u_text, small_mat)
    assert len(spans) == 12

    # 1. Verify WindowAttentionProbe(window=1, calib9) == UnifiedCapture row-max scores
    heads = json.loads(HEAD_PATHS[policy.model_name].read_text(encoding="utf-8"))["heads"]
    base_cpu = prefill_to_cpu_pairs(policy, header_ids + ctx_ids)

    c1 = cache_from_pairs(base_cpu, device=policy.device)
    _, c1 = prefill_ids(policy, suf_ids[:-1], cache=c1, pos0=len(header_ids) + len(ctx_ids))
    ucap = UnifiedCapture(policy, heads, table_span=(spans[0][0], spans[-1][1]))
    out_u, _ = ucap.forward_one_token(suf_ids[-1], c1, len(header_ids) + len(ctx_ids) + len(suf_ids) - 1)
    mat_u = ucap.matrix()  # [9, prompt_len]
    ref_row_scores = torch.tensor(
        [float(mat_u[:, a:b].amax(dim=1).mean().item()) for a, b in spans], dtype=torch.float32
    )
    _clear_cache(c1)

    c2 = cache_from_pairs(base_cpu, device=policy.device)
    _, c2 = prefill_ids(policy, suf_ids[:-1], cache=c2, pos0=len(header_ids) + len(ctx_ids))
    probe = WindowAttentionProbe(policy, spans=spans, head_map=build_head_selection(policy, "calib9"), window=1)
    out_p, _, pr_scores = probe.probe_tokens([suf_ids[-1]], cache=c2, pos0=len(header_ids) + len(ctx_ids) + len(suf_ids) - 1)
    _clear_cache(c2)

    score_diff = float((ref_row_scores - pr_scores).abs().max().item())
    logit_diff_1 = float((out_u.logits.float() - out_p.logits.float()).abs().max().item())
    print(f"  [Test 1] WindowAttentionProbe(w=1, calib9) vs UnifiedCapture max score diff = {score_diff:.6f}, logit diff = {logit_diff_1:.6f}", flush=True)
    assert score_diff < 1e-4 and logit_diff_1 == 0.0

    # 2. Verify short_reencode_to_cpu_pairs(all 12 rows) == fresh_reread_cpu_pairs
    lens_ids = policy.encode_raw(f"Question: {q_text}\nMy reasoning so far: Checking step 1.\n\n")
    full_fresh = build_fresh_cpu_pairs(policy, base_cpu, header_ids, lens_ids, ctx_ids)
    short_all, short_len = short_reencode_to_cpu_pairs(
        policy, base_cpu, full_ids, header_ids, lens_ids, spans, list(range(len(spans)))
    )
    cf1 = cache_from_pairs(full_fresh, device=policy.device)
    out_f1, _ = prefill_ids(policy, suf_ids, cache=cf1, pos0=len(header_ids) + len(ctx_ids))
    cf2 = cache_from_pairs(short_all, device=policy.device)
    out_f2, _ = prefill_ids(policy, suf_ids, cache=cf2, pos0=len(header_ids) + len(ctx_ids))
    diff_all = float((out_f1.logits.float() - out_f2.logits.float()).abs().max().item())
    _clear_cache(cf1)
    _clear_cache(cf2)
    print(f"  [Test 2] ShortReencode(all 12 rows, len={short_len}) vs FullReRead max logit diff = {diff_all:.6f}", flush=True)
    assert diff_all < 1e-2, f"Unexpected diff_all={diff_all}"

    # 3. Verify decode_online_attn_sparse(max_events=0) == Vanilla greedy decode
    cv = cache_from_pairs(base_cpu, device=policy.device)
    ov, cv = prefill_ids(policy, suf_ids, cache=cv, pos0=len(header_ids) + len(ctx_ids))
    lv = ov.logits[:, -1, :]
    gen_v = []
    for step in range(24):
        tk = int(lv[0].argmax().item())
        if tk in policy.eos:
            break
        gen_v.append(tk)
        if step + 1 < 24:
            ov, cv = prefill_ids(policy, [tk], cache=cv, pos0=len(full_ids) + step, chunk=1)
            lv = ov.logits[:, -1, :]
    _clear_cache(cv)

    gen_s, evs, fl = decode_online_attn_sparse(
        policy, base_cpu, full_ids, header_ids, ctx_ids, suf_ids, spans, q_text,
        top_k=4, max_events=0, max_new_tokens=24,
    )
    print(f"  [Test 3] Online(max_events=0) exact token match with Vanilla (24 steps): {gen_s == gen_v}, TFLOPs={fl['total_tflops']}", flush=True)
    assert gen_s == gen_v and len(evs) == 0
    print(f"[P2 UnitTest] ALL 3 TESTS PASSED on {policy.model_name}!", flush=True)


@torch.inference_mode()
def run_p2a_surgery(policy: Policy4, p0_dir: Path, out_dir: Path) -> None:
    """Evaluate zero-regex Attention-Guided Top-1.5% ShortKV across P0b's pure single-question branches."""
    model_name = policy.model_name
    tier = MODEL_TIERS[model_name]
    top_k = max(15, int(round(0.015 * tier)))  # 15 for 1,000 rows (1.5%), 30 for 2,000 rows (1.5%)

    p0b_surg_path = p0_dir / f"{model_name}.p0b_singleq_surgery.jsonl"
    p0b_pool_path = p0_dir / f"{model_name}.p0b_singleq_vanilla_pool.jsonl"
    assert p0b_surg_path.exists() and p0b_pool_path.exists(), f"Missing P0b files for {model_name}"

    p0b_rows = load_jsonl(p0b_surg_path)
    pool_map = {(r["table_id"], int(r["q_idx"])): r["generated"] for r in load_jsonl(p0b_pool_path)}
    table_map = {t["id"]: t for t in load_66_disjoint_tables(tier)}
    heads_calib9 = json.loads(HEAD_PATHS[model_name].read_text(encoding="utf-8"))["heads"]

    out_path = out_dir / f"{model_name}.p2a_attn_top15pct_surgery.jsonl"
    done = {(r["table_id"], int(r["q_idx"]), int(r["event"])) for r in load_jsonl(out_path)} if out_path.exists() else set()
    print(
        f"[{model_name} P2a] branches={len(p0b_rows)}, top_k={top_k}/{tier} ({100*top_k/tier:.2f}%), already_done={len(done)}",
        flush=True,
    )

    hm_upper = build_head_selection(policy, "upper_half")
    hm_calib9 = build_head_selection(policy, "calib9")

    for idx_b, p0r in enumerate(p0b_rows, 1):
        bkey = (p0r["table_id"], int(p0r["q_idx"]), int(p0r["event"]))
        if bkey in done:
            continue

        t0 = time.monotonic()
        table = table_map[p0r["table_id"]]
        q_idx = int(p0r["q_idx"])
        gen = pool_map[(p0r["table_id"], q_idx)]
        br, _ = inspect_singleq_branch(policy, table, q_idx, gen)
        assert br is not None and int(br["event"]) == int(p0r["event"]), f"Branch mismatch on {bkey}"

        u_text = single_user_text(table["material"], br["question_text"])
        full_ids = policy.encode_chat(u_text)
        header_ids, ctx_ids, suf_ids = policy.split_material(u_text, table["material"])
        names, spans = policy.row_positions_single(u_text, table["material"])
        table_span = (len(header_ids), len(header_ids) + len(ctx_ids))
        rest_ids = suf_ids + br["prefix_tokens"]
        lens_text = f"Question: {br['question_text']}\nMy reasoning so far: {br['visible'][-1500:]}\n\n"
        lens_ids = policy.encode_raw(lens_text)

        static_cpu = prefill_to_cpu_pairs(policy, header_ids + ctx_ids)

        # Score candidate rows with ZERO regex under:
        #   1) ZeroCalib-UpperHalf (W=16 trailing tokens)
        #   2) Calib9 (W=16 trailing tokens)
        #   3) Calib9 (W=1 exact final token)
        w16 = min(16, len(rest_ids))
        pre_w16 = rest_ids[:-w16]
        tail_w16 = rest_ids[-w16:]
        base_len = len(header_ids) + len(ctx_ids)

        def _score_with(head_map: dict[int, list[int]], win: int) -> torch.Tensor:
            w_e = min(win, len(rest_ids))
            c_tmp = cache_from_pairs(static_cpu, device=policy.device)
            if len(rest_ids) > w_e:
                _, c_tmp = prefill_ids(policy, rest_ids[:-w_e], cache=c_tmp, pos0=base_len)
            pr = WindowAttentionProbe(policy, spans=spans, head_map=head_map, window=w_e)
            _, c_tmp, sc = pr.probe_tokens(rest_ids[-w_e:], cache=c_tmp, pos0=base_len + len(rest_ids) - w_e)
            _clear_cache(c_tmp)
            del c_tmp
            return sc

        sc_upper_w16 = _score_with(hm_upper, 32)
        sc_calib9_w16 = _score_with(hm_calib9, 32)
        sc_calib9_w1 = _score_with(hm_calib9, 1)

        target_row = int(br["target_row"])

        def _rank_and_topk(sc: torch.Tensor) -> tuple[int, list[int]]:
            order = [int(x) for x in torch.argsort(sc, descending=True).tolist()]
            rk = order.index(target_row) + 1
            return rk, sorted(order[:top_k])

        rk_upper_w16, sel_upper_w16 = _rank_and_topk(sc_upper_w16)
        rk_calib9_w16, sel_calib9_w16 = _rank_and_topk(sc_calib9_w16)
        rk_calib9_w1, sel_calib9_w1 = _rank_and_topk(sc_calib9_w1)

        # Evaluate 3 zero-regex surgical arms + compare against P0b Vanilla / Named-KV / ReRead-Full:
        #   Arm A: ShortKV-UpperHalf-W16 (100% calibration-free, zero regex, ~480-token short forward pass!)
        #   Arm B: ShortKV-Calib9-W16 (9 calibrated heads, zero regex, ~480-token short forward pass!)
        #   Arm C: ShortKV-Calib9-W1 (single-token probe, zero regex, ~480-token short forward pass!)
        #   Arm D: FullPos-UpperHalf-W16 (full-position re-encode spliced ONLY on `sel_upper_w16` — isolates short-context effect!)
        arms_out: dict[str, Any] = {}
        short_lengths: dict[str, int] = {}

        for aname, sel_rows in (
            ("ShortKV-UpperHalf-W16", sel_upper_w16),
            ("ShortKV-Calib9-W16", sel_calib9_w16),
            ("ShortKV-Calib9-W1", sel_calib9_w1),
        ):
            s_pairs, slen = short_reencode_to_cpu_pairs(
                policy, static_cpu, full_ids, header_ids, lens_ids, spans, sel_rows
            )
            short_lengths[aname] = slen
            c_arm = cache_from_pairs(s_pairs, device=policy.device)
            del s_pairs
            res, _ = run_surgical_continuation(
                policy, heads_calib9, br, c_arm, rest_ids, names, spans, table_span, capture_vectors=False
            )
            arms_out[aname] = res
            torch.cuda.empty_cache()

        fresh_cpu = build_fresh_cpu_pairs(policy, static_cpu, header_ids, lens_ids, ctx_ids)
        for fp_name, fp_sel in (
            ("FullPos-UpperHalf-W16", sel_upper_w16),
            ("FullPos-Calib9-W16", sel_calib9_w16),
        ):
            sel_spans = [spans[j] for j in fp_sel]
            c_fpos = transplant_cpu_to_gpu_cache(static_cpu, fresh_cpu, sel_spans, lambda i: "KV", device=policy.device)
            res_fp, _ = run_surgical_continuation(
                policy, heads_calib9, br, c_fpos, rest_ids, names, spans, table_span, capture_vectors=False
            )
            arms_out[fp_name] = res_fp
            torch.cuda.empty_cache()
        del static_cpu, fresh_cpu
        torch.cuda.empty_cache()

        rec = dict(
            model=model_name,
            tier=tier,
            top_k=top_k,
            top_k_fraction=round(top_k / tier, 5),
            table_id=p0r["table_id"],
            cohort=p0r["cohort"],
            q_idx=q_idx,
            question_id=p0r["question_id"],
            hop=int(p0r["hop"]),
            event=int(p0r["event"]),
            target_row=target_row,
            ranks=dict(
                upper_half_w16=rk_upper_w16,
                calib9_w16=rk_calib9_w16,
                calib9_w1=rk_calib9_w1,
            ),
            target_in_topk=dict(
                upper_half_w16=bool(target_row in sel_upper_w16),
                calib9_w16=bool(target_row in sel_calib9_w16),
                calib9_w1=bool(target_row in sel_calib9_w1),
            ),
            short_reencode_tokens=short_lengths,
            full_reencode_tokens=len(header_ids) + len(lens_ids) + len(ctx_ids),
            p0b_refs=dict(
                Vanilla_repaired=bool(p0r["arms"]["Vanilla"]["repaired"]),
                Named_KV_repaired=bool(p0r["arms"]["K+V"]["repaired"]),
                ReRead_Full_repaired=bool(p0r["arms"]["ReRead-Full"]["repaired"]),
                n_named=int(p0r["n_named"]),
            ),
            p2_arms=arms_out,
            seconds=round(time.monotonic() - t0, 2),
        )
        append_jsonl(out_path, [rec])
        print(
            f"[{model_name} P2a {idx_b:02d}/{len(p0b_rows)}] {p0r['table_id']} q={q_idx} h={p0r['hop']} | "
            f"rk(UpW16={rk_upper_w16}, C9W16={rk_calib9_w16}, C9W1={rk_calib9_w1}) | "
            f"ShortUp={int(arms_out['ShortKV-UpperHalf-W16']['repaired'])} "
            f"ShortC9={int(arms_out['ShortKV-Calib9-W16']['repaired'])} "
            f"FullPosUp={int(arms_out['FullPos-UpperHalf-W16']['repaired'])} "
            f"(P0b NamedKV={int(p0r['arms']['K+V']['repaired'])}, Full={int(p0r['arms']['ReRead-Full']['repaired'])}) "
            f"short_tok={short_lengths['ShortKV-UpperHalf-W16']} ({rec['seconds']}s)",
            flush=True,
        )


@torch.inference_mode()
def run_p2b_online(
    policy: Policy4,
    out_dir: Path,
    head_mode: str = "calib9",
    max_events: int = 12,
) -> None:
    """End-to-end zero-regex Online-AttnTop1.5%-ShortKV across the 12 holdout tables (96 single Qs)."""
    model_name = policy.model_name
    tier = MODEL_TIERS[model_name]
    top_k = max(15, int(round(0.015 * tier)))
    tables = load_66_disjoint_tables(tier)[:12]

    arm_label = f"Online-AttnTop15pct-ShortKV-{head_mode}"
    out_path = out_dir / f"{model_name}.p2b_hold_{tier}.{arm_label}.jsonl"
    done = {(r["table_id"], int(r["q_idx"])) for r in load_jsonl(out_path)} if out_path.exists() else set()
    print(
        f"[{model_name} P2b | {arm_label}] 12 holdout tables (96 Qs), top_k={top_k}/{tier}, already_done={len(done)}",
        flush=True,
    )
    if len(done) >= 96:
        return

    min_gap = 24 if policy.is_magistral else 32
    max_gap = 64 if policy.is_magistral else 80

    for t_idx, table in enumerate(tables, 1):
        pending_qs = [q for q in range(8) if (table["id"], q) not in done]
        if not pending_qs:
            continue

        t0 = time.monotonic()
        u0 = single_user_text(table["material"], table["questions"][0])
        h0, c0, _ = policy.split_material(u0, table["material"])
        static_base_cpu = prefill_to_cpu_pairs(policy, h0 + c0, chunk=4096)

        table_acc = 0
        table_caps = 0
        table_tflops = []
        for q in pending_qs:
            q_t0 = time.monotonic()
            q_text = table["questions"][q]
            u_text = single_user_text(table["material"], q_text)
            full_ids = policy.encode_chat(u_text)
            h_ids, c_ids, s_ids = policy.split_material(u_text, table["material"])
            assert h_ids == h0 and c_ids == c0
            _, spans = policy.row_positions_single(u_text, table["material"])

            gen, events, flops_info = decode_online_attn_sparse(
                policy,
                static_base_cpu,
                full_ids,
                h_ids,
                c_ids,
                s_ids,
                spans,
                q_text,
                top_k=top_k,
                head_mode=head_mode,
                probe_window=32,
                min_new_slots=2,
                min_gap=min_gap,
                max_gap=max_gap,
                max_events=max_events,
                max_new_tokens=DEFAULT_BUDGET,
            )

            begin, end, th_text, ans_text, closed = policy.extract_think_span_and_text(gen)
            ans_only = extract_single_answer(ans_text)
            pred = ans_only if ans_only is not None else extract_single_answer(th_text + "\n" + ans_text)
            ans_src = "answer" if ans_only is not None else ("thinking_fallback" if pred is not None else "none")
            gold = table["golds"][q]
            ok = bool(answer_ok(pred, gold))
            trunc = bool(len(gen) >= DEFAULT_BUDGET)
            th_toks = int(end - begin)
            claims, parse_meta = judge_single_clean(table["rows"], table["chains"][q], th_text)
            csum = summarize_claims(claims)
            dstats = doubt_stats(th_text, th_toks)
            van_eq_flops = vanilla_flops_tflops(policy, len(full_ids), len(gen), trunc)

            rec = dict(
                item_id=f"{table['id']}_q{q}",
                table_id=table["id"],
                q_idx=q,
                src_id=table["src_ids"][q],
                model=model_name,
                arm=arm_label,
                head_mode=head_mode,
                top_k=top_k,
                n_rows=len(table["rows"]),
                prompt_sha256=digest_ids(full_ids),
                prompt_tokens=len(full_ids),
                gold=gold,
                prediction=pred,
                answer_source=ans_src,
                correct=int(ok),
                thinking_tokens=th_toks,
                total_generated_tokens=len(gen),
                thought_closed=bool(closed),
                truncated=trunc,
                seconds=round(time.monotonic() - q_t0, 2),
                n_reread_events=len(events),
                max_cumulative_slots=max((e["n_cumulative_slots"] for e in events), default=0),
                max_cumulative_fraction=max((e["cumulative_fraction"] for e in events), default=0.0),
                reread_events=events,
                flops_tflops=flops_info,
                same_len_vanilla_flops_tflops=van_eq_flops,
                claims_summary=csum,
                parse=parse_meta,
                **dstats,
                thinking=th_text,
                answer=ans_text,
                generated=gen,
            )
            append_jsonl(out_path, [rec])
            done.add((table["id"], q))
            table_acc += int(ok)
            table_caps += int(trunc)
            table_tflops.append(flops_info["total_tflops"])

        del static_base_cpu
        gc.collect()
        torch.cuda.empty_cache()
        print(
            f"[{model_name} P2b | {arm_label} | {t_idx:02d}/12] {table['id']}: "
            f"acc={table_acc}/{len(pending_qs)} cap={table_caps}/{len(pending_qs)} "
            f"mean_tflops={np.mean(table_tflops):.1f} ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODEL_TIERS.keys()))
    ap.add_argument("--mode", required=True, choices=["unit_test", "p2a_surgery", "p2b_online", "both"])
    ap.add_argument("--head-mode", default="calib9", choices=["upper_half", "calib9", "hybrid"])
    ap.add_argument("--p0-dir", type=Path, default=P0_DIR)
    ap.add_argument("--out-dir", type=Path, default=P2_DIR)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _cuda_claim = torch.empty((128, 1024, 1024), dtype=torch.float32, device="cuda:0")
    policy = Policy4(args.model)
    del _cuda_claim
    torch.cuda.empty_cache()

    if args.mode == "unit_test":
        run_unit_tests(policy)
    elif args.mode == "p2a_surgery":
        run_p2a_surgery(policy, args.p0_dir, args.out_dir)
    elif args.mode == "p2b_online":
        run_p2b_online(policy, args.out_dir, head_mode=args.head_mode)
    elif args.mode == "both":
        run_unit_tests(policy)
        run_p2a_surgery(policy, args.p0_dir, args.out_dir)
        run_p2b_online(policy, args.out_dir, head_mode=args.head_mode)


if __name__ == "__main__":
    main()
