"""Exp P4b — 8,192-Token Budget Sensitivity Control on the 12 Held-Out High-Load Tables.

Evaluates whether the 3,072-token generation cap in Table 1 / Appendix A confounds the
high-load accuracy drop or Hop-2+ lookup misread rate on the 12 held-out tables (n=96/model):
  - Qwen3-8B      (m=1,000, 12 holdout tables, 3072 cap rate was 14.6%)
  - Qwen3-14B     (m=1,000, 12 holdout tables, 3072 cap rate was  5.2%)
  - Qwen3-32B     (m=1,000, 12 holdout tables, 3072 cap rate was  9.4%)
  - Magistral-24B (m=2,000, 12 holdout tables, 3072 cap rate was  5.2%)

Uses exact Policy4 greedy decoding (`decode_shared_greedy_batch`, auto OOM batch fallback),
identical prompt construction (`single_user_text`), and identical deterministic scoring
(`w2_scorer`), verifying exact prefix consistency with the 3,072 baseline logs!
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

import torch

RD_ROOT = Path(os.environ.get("RD_ROOT", str(Path(__file__).resolve().parents[2])))
POLISH_ROOT = RD_ROOT / "src"
P0_DIR = RD_ROOT / "src" / "kv_surgery"
P4_DIR = Path(__file__).resolve().parent

for _p in (
    RD_ROOT / "add/scale32_1125/deps",
    P0_DIR,
    RD_ROOT / "src" / "scaling",
    RD_ROOT / "src" / "scaling",
    POLISH_ROOT / "common",
    RD_ROOT / "src/common",
):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from run_p0_singleq import (  # noqa: E402
    MODEL_TIERS,
    Policy4,
    append_jsonl,
    decode_shared_greedy_batch,
    digest_ids,
    load_66_disjoint_tables,
    load_jsonl,
    longest_common_prefix,
    prefill_to_cpu_pairs,
)
from w2_scorer import (  # noqa: E402
    answer_ok,
    doubt_stats,
    extract_single_answer,
    judge_single_clean,
    single_user_text,
    summarize_claims,
)

DEFAULT_8K_BATCH = {
    "Qwen3-8B": 8,
    "Qwen3-14B": 4,
    "Qwen3-32B": 1,
    "Magistral-24B": 2,
}


def score_8k_record(
    policy: Policy4,
    table: dict[str, Any],
    q_idx: int,
    prompt_ids: list[int],
    generated: list[int],
    max_new_tokens: int,
    seconds: float,
) -> dict[str, Any]:
    begin, end, thinking, answer, closed = policy.extract_think_span_and_text(generated)
    th_tokens = max(0, end - begin)
    full_text = policy.decode(generated)
    pred = extract_single_answer(answer if closed else full_text)
    gold = table["golds"][q_idx]
    correct = bool(answer_ok(pred, gold))
    claims, meta = judge_single_clean(table["rows"], table["chains"][q_idx], thinking, with_value_pos=False)
    cstats = summarize_claims(claims)
    dstats = doubt_stats(thinking, th_tokens)
    return dict(
        model=policy.model_name,
        table_id=table["id"],
        cohort=table["cohort"],
        tier=int(table["m"]),
        arm=f"Vanilla_cap{max_new_tokens}",
        q_idx=int(q_idx),
        src_id=table["src_ids"][q_idx],
        prompt_tokens=len(prompt_ids),
        prompt_sha256=digest_ids(prompt_ids),
        gen_tokens=len(generated),
        thinking_tokens=th_tokens,
        thought_closed=bool(closed),
        truncated=bool(len(generated) >= max_new_tokens),
        prediction=pred,
        gold=gold,
        correct=correct,
        claims_summary=cstats,
        doubt_summary=dstats,
        copy_lines=meta.get("copy_lines", 0.0),
        seconds=round(seconds, 2),
        thinking=thinking,
        answer=answer,
    )


def summarize_8k(path: Path) -> dict[str, Any]:
    rows = load_jsonl(path)
    if not rows:
        return {}
    n = len(rows)
    n_corr = sum(int(r["correct"]) for r in rows)
    n_cap = sum(int(r["truncated"]) for r in rows)
    uncap = [r for r in rows if not r["truncated"]]
    uncap_corr = sum(int(r["correct"]) for r in uncap)
    h2p_first_n = sum(int(r["claims_summary"]["n_first_h2p"]) for r in rows)
    h2p_first_err = sum(int(r["claims_summary"]["n_first_err_h2p"]) for r in rows)
    h2p_all_n = sum(int(r["claims_summary"]["n_claims_h2p"]) for r in rows)
    h2p_all_err = sum(int(r["claims_summary"]["n_err_h2p"]) for r in rows)
    mean_th = sum(int(r["thinking_tokens"]) for r in rows) / n
    mean_gen = sum(int(r["gen_tokens"]) for r in rows) / n
    max_gen = max(int(r["gen_tokens"]) for r in rows)
    return dict(
        model=rows[0]["model"],
        tier=rows[0]["tier"],
        arm=rows[0]["arm"],
        n=n,
        acc_k=n_corr,
        acc_pct=round(100.0 * n_corr / n, 2),
        uncapped_n=len(uncap),
        uncapped_acc_pct=round(100.0 * uncap_corr / len(uncap), 2) if uncap else None,
        cap_k=n_cap,
        cap_pct=round(100.0 * n_cap / n, 2),
        h2p_first_err=h2p_first_err,
        h2p_first_n=h2p_first_n,
        h2p_first_pct=round(100.0 * h2p_first_err / h2p_first_n, 2) if h2p_first_n else None,
        h2p_all_err=h2p_all_err,
        h2p_all_n=h2p_all_n,
        h2p_all_pct=round(100.0 * h2p_all_err / h2p_all_n, 2) if h2p_all_n else None,
        mean_thinking_tokens=round(mean_th, 1),
        mean_gen_tokens=round(mean_gen, 1),
        max_gen_tokens=max_gen,
    )


@torch.inference_mode()
def run_8k_cap(
    policy: Policy4,
    out_path: Path,
    *,
    max_new_tokens: int = 8192,
    batch: int | None = None,
) -> None:
    model_name = policy.model_name
    tier = MODEL_TIERS[model_name]
    bsz = batch if batch is not None else DEFAULT_8K_BATCH[model_name]

    hold_tables = [t for t in load_66_disjoint_tables(tier) if t["cohort"] == "hold"]
    assert len(hold_tables) == 12, f"Expected 12 holdout tables, got {len(hold_tables)}"

    done = {(r["table_id"], int(r["q_idx"])) for r in load_jsonl(out_path)} if out_path.exists() else set()
    print(
        f"[{model_name} P4b 8k-Cap] tier={tier}, tables=12 (96 Qs), budget={max_new_tokens}, "
        f"batch={bsz}, already_done={len(done)} -> {out_path}",
        flush=True,
    )

    for t_idx, table in enumerate(hold_tables, 1):
        pending_qs = [q for q in range(len(table["questions"])) if (table["id"], q) not in done]
        if not pending_qs:
            continue

        t0 = time.monotonic()
        user_texts = [single_user_text(table["material"], q) for q in table["questions"]]
        full_ids = [policy.encode_chat(u) for u in user_texts]
        lcp = longest_common_prefix(full_ids)
        shared_cpu = prefill_to_cpu_pairs(policy, full_ids[0][:lcp], chunk=4096)

        cur_bsz = max(1, bsz)
        ptr = 0
        while ptr < len(pending_qs):
            chunk_qs = pending_qs[ptr : ptr + cur_bsz]
            sub_sufs = [full_ids[q][lcp:] for q in chunk_qs]
            bt0 = time.monotonic()
            try:
                gens = decode_shared_greedy_batch(
                    policy, shared_cpu, lcp, sub_sufs, max_new_tokens=max_new_tokens
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                gc.collect()
                if cur_bsz == 1:
                    raise
                cur_bsz = max(1, cur_bsz // 2)
                print(f"  [OOM fallback] Reducing batch to {cur_bsz} on {table['id']}", flush=True)
                continue
            b_elapsed = time.monotonic() - bt0
            recs = [
                score_8k_record(policy, table, q, full_ids[q], gen, max_new_tokens, b_elapsed / len(chunk_qs))
                for q, gen in zip(chunk_qs, gens, strict=True)
            ]
            append_jsonl(out_path, recs)
            for q in chunk_qs:
                done.add((table["id"], q))
            ptr += len(chunk_qs)

        del shared_cpu
        gc.collect()
        torch.cuda.empty_cache()

        t_recs = [r for r in load_jsonl(out_path) if r["table_id"] == table["id"]]
        acc = sum(int(r["correct"]) for r in t_recs)
        caps = sum(int(r["truncated"]) for r in t_recs)
        mean_th = sum(int(r["thinking_tokens"]) for r in t_recs) / max(1, len(t_recs))
        print(
            f"[{model_name} 8k | {t_idx:02d}/12] {table['id']} (m={tier}): "
            f"acc={acc}/{len(t_recs)} cap={caps}/{len(t_recs)} mean_th={mean_th:.0f} ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )

    summary = summarize_8k(out_path)
    sum_path = out_path.with_suffix(".summary.json")
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== [{model_name} P4b 8k-Cap COMPLETE] {json.dumps(summary)} ===", flush=True)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", choices=("Qwen3-8B", "Qwen3-14B", "Qwen3-32B", "Magistral-24B"), required=True)
    cli.add_argument("--out-dir", type=Path, default=P4_DIR / "results")
    cli.add_argument("--max-new-tokens", type=int, default=8192)
    cli.add_argument("--tables-dir", type=Path, default=None, help="Directory containing 2Wiki table JSONLs (default: data/2wiki or $TABLES_DIR)")
    cli.add_argument("--batch", type=int, default=None)
    args = cli.parse_args()
    if args.tables_dir is not None:
        import run_p0_singleq as _p0
        _p0.DEFAULT_TABLES_DIR = args.tables_dir

    policy = Policy4(args.model)
    out_path = args.out_dir / f"{args.model}.p4b_hold_cap{args.max_new_tokens}.jsonl"
    run_8k_cap(policy, out_path, max_new_tokens=args.max_new_tokens, batch=args.batch)


if __name__ == "__main__":
    main()
