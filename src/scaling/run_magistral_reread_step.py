"""Magistral-24B 2,000-row Current-Table ReRead with step-boundary trigger (domain-agnostic: `.\n` or `\n\n` after >=24 tok, max_gap=64).

Directly tests why fixed 128-token cadence misses Magistral's concise ~150-token single-Q CoT
(where Hop 2 & Hop 3 occur at tokens 55..107 before the first 128-tok refresh fires), whereas
domain-agnostic step-boundary ReRead fires ~2-3x per question right between hops.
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
import json
import os
from pathlib import Path
import sys
import time

import torch

RD_ROOT = Path(os.environ.get("RD_ROOT", str(Path(__file__).resolve().parents[2])))
POLISH_ROOT = RD_ROOT / "src"
for p in (
    RD_ROOT / "add/scale32_1125/deps",
    RD_ROOT / "src" / "scaling",
    POLISH_ROOT / "common",
    RD_ROOT / "src/common",
    RD_ROOT / "src/common",
    RD_ROOT / "src/theory",
    RD_ROOT / "add/wiki2_1120",
    RD_ROOT / "add/scale32_1125",
):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from run_e2_large import (
    DEFAULT_BUDGET,
    UnifiedPolicy,
    _clear_cache,
    append_jsonl,
    clone_expand_cache,
    load_jsonl,
    load_tables_for_task,
    longest_common_prefix,
    prefill_chunked,
    reread_lowmem_unified,
    score_record,
)
from w2_scorer import single_user_text


@torch.inference_mode()
def decode_single_reread_step(
    policy: UnifiedPolicy,
    shared_pairs,
    shared_len: int,
    suffix_ids: list[int],
    user_content: str,
    material: str,
    question: str,
    max_new_tokens: int,
    min_gap: int = 24,
    max_gap: int = 64,
    max_events: int = 12,
) -> tuple[list[int], list[dict]]:
    """Domain-agnostic step-boundary ReRead: fires on `.\n` or `\n\n` after >=min_gap tokens (or max_gap fallback)."""
    device = policy.device
    header, context, suffix_mat = policy.split_material(user_content, material)
    header_t = torch.tensor([header], dtype=torch.long, device=device)
    context_t = torch.tensor([context], dtype=torch.long, device=device)

    cache = clone_expand_cache(shared_pairs, 1)
    suf_t = torch.tensor([suffix_ids], dtype=torch.long, device=device)
    pos = torch.arange(shared_len, shared_len + len(suffix_ids), device=device, dtype=torch.long)[None]
    out = policy.model(input_ids=suf_t, past_key_values=cache, position_ids=pos, use_cache=True, logits_to_keep=1)
    cache = out.past_key_values
    logits = out.logits[:, -1, :]
    prompt_len = shared_len + len(suffix_ids)

    generated: list[int] = []
    events: list[dict] = []
    last_rr = 0
    while len(generated) < max_new_tokens:
        tok = int(logits[0].argmax().item())
        if tok in policy.eos:
            break
        generated.append(tok)
        n = len(generated)
        if n >= max_new_tokens:
            break

        should_rr = False
        if policy.close_id not in generated and len(events) < max_events:
            gap = n - last_rr
            if gap >= max_gap:
                should_rr = True
            elif gap >= min_gap:
                tail = policy.decode(generated[-4:])
                if tail.endswith(".\n") or tail.endswith("\n\n"):
                    should_rr = True

        if should_rr:
            th_text, _, _, _ = policy.extract_think_answer(generated)
            lens_text = f"Question: {question}\nMy reasoning so far: {th_text[-1500:]}\n\n"
            lens_ids = policy.encode_raw(lens_text)
            rest = suffix_mat + generated
            cache, logits = reread_lowmem_unified(
                policy,
                cache,
                header_t,
                torch.tensor([lens_ids], dtype=torch.long, device=device),
                context_t,
                torch.tensor([rest], dtype=torch.long, device=device),
            )
            last_rr = n
            events.append(dict(after=n, lens_tokens=len(lens_ids), replay_tokens=len(rest)))
        else:
            step_pos = torch.tensor([[prompt_len + n - 1]], dtype=torch.long, device=device)
            out = policy.model(
                input_ids=torch.tensor([[tok]], dtype=torch.long, device=device),
                past_key_values=cache,
                position_ids=step_pos,
                use_cache=True,
                logits_to_keep=1,
            )
            cache = out.past_key_values
            logits = out.logits[:, -1, :]

    _clear_cache(cache)
    del cache
    return generated, events


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--input",
        type=Path,
        default=RD_ROOT / "data/2wiki/tables_hold_2000.jsonl",
    )
    cli.add_argument(
        "--out",
        type=Path,
        default=RD_ROOT / "src/scaling/Magistral-24B.hold_2000.Current-Table-Step.jsonl",
    )
    cli.add_argument("--max-tables", type=int, default=None)
    cli.add_argument("--max-new-tokens", type=int, default=DEFAULT_BUDGET)
    cli.add_argument("--min-gap", type=int, default=24)
    cli.add_argument("--max-gap", type=int, default=64)
    args = cli.parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(
            f"Missing input table JSONL: {args.input}. "
            "Build it with `python src/common/unbundle_2wiki.py` or pass `--input /path/to/tables_hold_2000.jsonl`."
        )

    policy = UnifiedPolicy("Magistral-24B")
    tables = load_tables_for_task(args.input, iso_arm=None)
    if args.max_tables is not None:
        tables = tables[: args.max_tables]

    done_keys = set()
    if args.out.exists():
        for r in load_jsonl(args.out):
            done_keys.add((r["table_id"], r["q_idx"]))
    print(
        f"[Magistral-24B | Current-Table-Step | {args.out.name}] tables={len(tables)} ({len(tables)*8} Qs), "
        f"already_done={len(done_keys)}, min_gap={args.min_gap}, max_gap={args.max_gap}",
        flush=True,
    )

    for t_idx, table in enumerate(tables, 1):
        pending_qs = [q for q in range(len(table["questions"])) if (table["id"], q) not in done_keys]
        if not pending_qs:
            continue
        t0 = time.monotonic()
        user_texts = [single_user_text(table["material"], q) for q in table["questions"]]
        full_ids = [policy.encode_chat(u) for u in user_texts]
        lcp = longest_common_prefix(full_ids)
        shared_pairs = prefill_chunked(policy, full_ids[0][:lcp], chunk=4096)

        for q in pending_qs:
            qt0 = time.monotonic()
            gen, evs = decode_single_reread_step(
                policy,
                shared_pairs,
                lcp,
                full_ids[q][lcp:],
                user_texts[q],
                table["material"],
                table["questions"][q],
                max_new_tokens=args.max_new_tokens,
                min_gap=args.min_gap,
                max_gap=args.max_gap,
            )
            rec = score_record(
                policy, table["id"], table["cohort"], table["m"], "Current-Table-Step", q,
                table["src_ids"][q], table["questions"][q], table["golds"][q],
                table["chains"][q], table["rows"], full_ids[q], gen,
                args.max_new_tokens, time.monotonic() - qt0, reread_events=evs,
            )
            append_jsonl(args.out, [rec])
            done_keys.add((table["id"], q))

        del shared_pairs
        torch.cuda.empty_cache()

        t_recs = [r for r in load_jsonl(args.out) if r["table_id"] == table["id"]]
        acc = sum(r["correct"] for r in t_recs)
        caps = sum(r["truncated"] for r in t_recs)
        mean_th = sum(r["thinking_tokens"] for r in t_recs) / max(1, len(t_recs))
        mean_rr = sum(r["n_reread_events"] for r in t_recs) / max(1, len(t_recs))
        print(
            f"[Magistral-24B | Current-Table-Step | {t_idx:02d}/{len(tables)}] {table['id']} (m={table['m']}): "
            f"acc={acc}/{len(t_recs)} cap={caps}/{len(t_recs)} mean_th={mean_th:.0f} mean_rr={mean_rr:.1f} ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
