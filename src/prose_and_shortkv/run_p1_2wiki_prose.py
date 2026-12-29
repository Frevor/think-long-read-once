"""P1 v2 Multi-Model Runner: Natural-Language Multi-Hop Wikipedia Prose (`20` vs `320` real Wikipedia passages).

Evaluates N = 80 strictly pairwise-disjoint, sentence-relation-verified 3-hop Wikipedia prose questions
(`p1_2wiki_prose_v2_n80.jsonl`, 25,600 distinct real biographical/film Wikipedia paragraphs, G = 80
independent items, ICC = 0 by construction) across protagonist models (`Qwen3-8B`, `Qwen3-14B`, `Magistral-24B`)
on 4 canonical arms:
  1. `20_Vanilla`        : Low-Load (20 real Wikipedia passages, ~1.2k tokens), static Read-Once
  2. `320_Vanilla`       : High-Load (320 real Wikipedia passages, ~19k tokens), static Read-Once
  3. `320_Question-Only` : High-Load, stateless question-only re-encoding (`Question: {q}`)
  4. `320_Current-Prose` : High-Load, stateful reasoning-conditioned re-encoding (`Question + My reasoning so far`)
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
P1_DIR = RD_ROOT / "src" / "prose_and_shortkv"
P2_DIR = RD_ROOT / "src" / "prose_and_shortkv"

for p in (P1_DIR, P2_DIR, P0_DIR, RD_ROOT / "src" / "scaling"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from attn_sparse_engine import (  # noqa: E402
    ForwardFlopsTracker,
    make_model_flops_fn,
    slot_positions_generic,
    vanilla_flops_tflops,
)
from run_p0_singleq import (  # noqa: E402
    DEFAULT_BUDGET,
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
from w2_scorer import (  # noqa: E402
    answer_ok,
    doubt_stats,
    extract_single_answer,
    norm,
)


def strip_par(x: str) -> str:
    return re.sub(r"\s*\([^)]*\)\s*$", "", x or "")


def keys2(x: str) -> set[str]:
    base = {norm(x), norm(strip_par(x))} - {""}
    k = set(base)
    for y in (x, strip_par(x)):
        if "," in y:
            k.add(norm(y.split(",")[0]))
    return {z for z in k if len(z) >= 3} or base


HEAD_PROSE = (
    "You will be given a collection of Wikipedia passages and a multi-hop question. "
    "Answer the question using only the provided Wikipedia passages, even if you remember something different."
)
INSTR_PROSE = (
    "Reason step by step through each hop of the question using the passages. "
    "Return the concise entity, date, or place answer in the very last line of your response. "
    "For example, if the answer were 12 May 1950, your response should end with:\n"
    "Final Answer: [12 May 1950]"
)
PASSAGE_LINE_PATTERN = r"(?m)^\[\d+\] .+$"
ALL_ARMS = (
    "20_Vanilla",
    "320_Vanilla",
    "320_Question-Only",
    "320_Current-Prose",
)


def render_passages(passages: list[dict[str, Any]]) -> str:
    return "\n".join(f"[{i}] {p['text']}" for i, p in enumerate(passages, 1))


def prose_user_text(material: str, question: str) -> str:
    return "\n\n".join([HEAD_PROSE, "Passages:\n" + material, "Question: " + question, INSTR_PROSE])


def squad_em(pred: str, gold: str) -> int:
    np_full, ng_full = norm(pred), norm(gold)
    if np_full and np_full == ng_full:
        return 1
    np_sp, ng_sp = norm(strip_par(pred)), norm(strip_par(gold))
    if np_sp and np_sp == ng_sp:
        return 1
    return 0


def squad_f1(pred: str, gold: str) -> float:
    def _best(p_str: str, g_str: str) -> float:
        pt = norm(p_str).split()
        gt = norm(g_str).split()
        if not pt or not gt:
            return float(pt == gt)
        common = sum(min(pt.count(w), gt.count(w)) for w in set(gt))
        if common == 0:
            return 0.0
        prec = common / len(pt)
        rec = common / len(gt)
        return 2.0 * prec * rec / (prec + rec)

    return max(_best(pred, gold), _best(strip_par(pred), strip_par(gold)))


def hop_entity_recalls(thinking: str, answer: str, chain: list[list[str]]) -> dict[str, int]:
    blob = f" {norm((thinking or '') + ' ' + (answer or ''))} "
    out: dict[str, int] = {}
    for h_idx, (_, _, obj) in enumerate(chain, 1):
        hit = int(any(len(k) >= 3 and f" {k} " in blob for k in keys2(obj)))
        out[f"hop{h_idx}_recall"] = hit
    return out


@torch.inference_mode()
def decode_vanilla_single(
    policy: Policy4,
    static_base_cpu: list[tuple[torch.Tensor, torch.Tensor]],
    base_len: int,
    suffix_ids: list[int],
    max_new_tokens: int = DEFAULT_BUDGET,
) -> list[int]:
    cache = cache_from_pairs(static_base_cpu, device=policy.device)
    out, cache = prefill_ids(policy, suffix_ids, cache=cache, pos0=base_len, chunk=4096)
    logits = out.logits[:, -1, :]
    prompt_len = base_len + len(suffix_ids)

    generated: list[int] = []
    for step in range(max_new_tokens):
        tok = int(logits[0].argmax().item())
        if tok in policy.eos:
            break
        generated.append(tok)
        if step + 1 >= max_new_tokens:
            break
        out, cache = prefill_ids(policy, [tok], cache=cache, pos0=prompt_len + step, chunk=1)
        logits = out.logits[:, -1, :]

    _clear_cache(cache)
    del cache
    return generated


@torch.inference_mode()
def decode_question_only_single(
    policy: Policy4,
    static_base_cpu: list[tuple[torch.Tensor, torch.Tensor]],
    header_ids: list[int],
    context_ids: list[int],
    suffix_ids: list[int],
    question: str,
    *,
    step_trigger: bool,
    max_new_tokens: int = DEFAULT_BUDGET,
) -> tuple[list[int], list[dict[str, Any]], dict[str, Any]]:
    s = len(header_ids)
    c = len(context_ids)
    base_len = s + c
    prompt_len = base_len + len(suffix_ids)
    flops = ForwardFlopsTracker(make_model_flops_fn(policy))
    flops.add_prefill(prompt_len, 0)
    cache = cache_from_pairs(static_base_cpu, device=policy.device)
    out, cache = prefill_ids(policy, suffix_ids, cache=cache, pos0=base_len, chunk=4096)
    logits = out.logits[:, -1, :]

    generated: list[int] = []
    events: list[dict[str, Any]] = []
    swapped = False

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
        if in_thinking and not swapped:
            if step_trigger:
                if n >= 64:
                    should_rr = True
                elif n >= 24:
                    tail = policy.decode(generated[-4:])
                    if tail.endswith(".\n") or tail.endswith("\n\n"):
                        should_rr = True
            else:
                if n % REREAD_INTERVAL == 0:
                    should_rr = True

        if should_rr:
            chunk_sz = 2048 if policy.model_name == "Qwen3-32B" else 4096
            lens_ids = policy.encode_raw(f"Question: {question}\n\n")
            rest_ids = suffix_ids + generated
            _clear_cache(cache)
            del cache
            gc.collect()
            torch.cuda.empty_cache()

            qo_cpu = build_fresh_cpu_pairs(policy, static_base_cpu, header_ids, lens_ids, context_ids, chunk=chunk_sz)
            cache = cache_from_pairs(qo_cpu, device=policy.device)
            del qo_cpu
            out_r, cache = prefill_ids(policy, rest_ids, cache=cache, pos0=base_len, chunk=chunk_sz)
            flops.add_reencode(s + len(lens_ids) + c)
            flops.add_replay(len(rest_ids), base_len)
            logits = out_r.logits[:, -1, :]
            swapped = True
            events.append(dict(after=n, lens_tokens=len(lens_ids), replay_tokens=len(rest_ids)))
        else:
            out, cache = prefill_ids(policy, [tok], cache=cache, pos0=prompt_len + n - 1, chunk=1)
            flops.add_decode(1, prompt_len + n - 1)
            logits = out.logits[:, -1, :]

    _clear_cache(cache)
    del cache
    return generated, events, flops.summary_tflops()


@torch.inference_mode()
def decode_current_prose_single(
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
) -> tuple[list[int], list[dict[str, Any]], dict[str, Any]]:
    s = len(header_ids)
    c = len(context_ids)
    base_len = s + c
    prompt_len = base_len + len(suffix_ids)

    flops = ForwardFlopsTracker(make_model_flops_fn(policy))
    flops.add_prefill(prompt_len, 0)

    cache = cache_from_pairs(static_base_cpu, device=policy.device)
    out, cache = prefill_ids(policy, suffix_ids, cache=cache, pos0=base_len, chunk=4096)
    logits = out.logits[:, -1, :]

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
            chunk_sz = 2048 if policy.model_name == "Qwen3-32B" else 4096
            _, _, th_text, _, _ = policy.extract_think_span_and_text(generated)
            lens_ids = policy.encode_raw(f"Question: {question}\nMy reasoning so far: {th_text[-1500:]}\n\n")
            rest_ids = suffix_ids + generated
            _clear_cache(cache)
            del cache
            gc.collect()
            torch.cuda.empty_cache()

            cache, logits = reread_sparse_named_lowmem(
                policy, static_base_cpu, header_ids, lens_ids, context_ids, rest_ids, named_spans=None, chunk=chunk_sz
            )
            flops.add_reencode(s + len(lens_ids) + c)
            flops.add_replay(len(rest_ids), base_len)
            last_rr = n
            events.append(dict(after=n, lens_tokens=len(lens_ids), replay_tokens=len(rest_ids)))
        else:
            out, cache = prefill_ids(policy, [tok], cache=cache, pos0=prompt_len + n - 1, chunk=1)
            flops.add_decode(1, prompt_len + n - 1)
            logits = out.logits[:, -1, :]

    _clear_cache(cache)
    del cache
    return generated, events, flops.summary_tflops()


@torch.inference_mode()
def run_unit_test(policy: Policy4, dataset_path: Path) -> None:
    print(f"[P1v2 UnitTest] Verifying passage span alignment on {policy.model_name}...", flush=True)
    ex = load_jsonl(dataset_path)[0]
    mat20 = render_passages(ex["passages_20"])
    u20 = prose_user_text(mat20, ex["question"])
    full_ids = policy.encode_chat(u20)
    h_ids, c_ids, _ = policy.split_material(u20, mat20)
    _, spans = slot_positions_generic(policy, u20, mat20, line_pattern=PASSAGE_LINE_PATTERN)
    assert len(spans) == 20, len(spans)
    assert spans[0][0] >= len(h_ids) and spans[-1][1] <= len(h_ids) + len(c_ids)
    assert all(spans[i][0] < spans[i][1] <= spans[i + 1][0] for i in range(19))

    mat320 = render_passages(ex["passages_320"])
    u320 = prose_user_text(mat320, ex["question"])
    full320 = policy.encode_chat(u320)
    _, spans320 = slot_positions_generic(policy, u320, mat320, line_pattern=PASSAGE_LINE_PATTERN)
    assert len(spans320) == 320, len(spans320)
    print(
        f"[P1v2 UnitTest] PASSED on {policy.model_name}: 20-passage len={len(full_ids)}, 320-passage len={len(full320)}!",
        flush=True,
    )


@torch.inference_mode()
def evaluate_p1(
    policy: Policy4,
    dataset_path: Path,
    out_dir: Path,
    arms: list[str],
    limit: int | None = None,
    start_idx: int = 0,
    end_idx: int | None = None,
    shard_tag: str = "",
) -> None:
    model_name = policy.model_name
    chunk_sz = 2048 if model_name == "Qwen3-32B" else 4096
    items = load_jsonl(dataset_path)
    if limit is not None:
        items = items[:limit]
    items = items[start_idx:end_idx]

    step_trigger = policy.is_magistral
    base_paths = {arm: out_dir / f"{model_name}.p1v2_2wiki_prose.{arm}.jsonl" for arm in arms}
    out_paths = {arm: out_dir / f"{model_name}.p1v2_2wiki_prose.{arm}{shard_tag}.jsonl" for arm in arms}
    done_by_arm = {
        arm: (
            ({r["item_id"] for r in load_jsonl(base_paths[arm])} if base_paths[arm].exists() else set())
            | ({r["item_id"] for r in load_jsonl(out_paths[arm])} if out_paths[arm].exists() else set())
        )
        for arm in arms
    }
    print(
        f"[{model_name} P1v2{shard_tag}] slice=[{start_idx}:{end_idx}], items={len(items)}, arms={arms}, done={{ {', '.join(f'{a}:{len(done_by_arm[a])}' for a in arms)} }}",
        flush=True,
    )

    for idx_it, ex in enumerate(items, 1):
        iid = ex["item_id"]
        need_arms = [a for a in arms if iid not in done_by_arm[a]]
        if not need_arms:
            continue

        t_item = time.monotonic()
        q_text = ex["question"]

        if "20_Vanilla" in need_arms:
            t0 = time.monotonic()
            mat20 = render_passages(ex["passages_20"])
            u20 = prose_user_text(mat20, q_text)
            full20 = policy.encode_chat(u20)
            h20, c20, s20 = policy.split_material(u20, mat20)
            base20 = prefill_to_cpu_pairs(policy, h20 + c20)
            gen20 = decode_vanilla_single(policy, base20, len(h20) + len(c20), s20, max_new_tokens=DEFAULT_BUDGET)
            del base20
            _save_p1_record(
                policy, out_paths["20_Vanilla"], ex, "20_Vanilla", 20, full20, gen20, [],
                vanilla_flops_tflops(policy, len(full20), len(gen20), len(gen20) >= DEFAULT_BUDGET),
                time.monotonic() - t0,
            )
            done_by_arm["20_Vanilla"].add(iid)

        need_320 = [a for a in need_arms if a.startswith("320_")]
        if need_320:
            mat320 = render_passages(ex["passages_320"])
            u320 = prose_user_text(mat320, q_text)
            full320 = policy.encode_chat(u320)
            h320, c320, s320 = policy.split_material(u320, mat320)
            base320 = prefill_to_cpu_pairs(policy, h320 + c320, chunk=chunk_sz)

            for arm in need_320:
                t0 = time.monotonic()
                if arm == "320_Vanilla":
                    gen = decode_vanilla_single(policy, base320, len(h320) + len(c320), s320, max_new_tokens=DEFAULT_BUDGET)
                    evs: list[dict[str, Any]] = []
                    fl = vanilla_flops_tflops(policy, len(full320), len(gen), len(gen) >= DEFAULT_BUDGET)
                elif arm == "320_Question-Only":
                    gen, evs, fl = decode_question_only_single(
                        policy, base320, h320, c320, s320, q_text, step_trigger=step_trigger, max_new_tokens=DEFAULT_BUDGET
                    )
                elif arm == "320_Current-Prose":
                    gen, evs, fl = decode_current_prose_single(
                        policy, base320, h320, c320, s320, q_text, step_trigger=step_trigger, max_new_tokens=DEFAULT_BUDGET
                    )
                else:
                    raise ValueError(f"Unknown arm: {arm}")

                _save_p1_record(
                    policy, out_paths[arm], ex, arm, 320, full320, gen, evs, fl, time.monotonic() - t0
                )
                done_by_arm[arm].add(iid)
                torch.cuda.empty_cache()

            del base320
            gc.collect()
            torch.cuda.empty_cache()

        if idx_it % 5 == 0 or idx_it == len(items):
            status_parts = []
            for a in arms:
                rows_a = load_jsonl(out_paths[a]) if out_paths[a].exists() else []
                if rows_a:
                    acc_a = 100.0 * sum(int(r["correct"]) for r in rows_a) / len(rows_a)
                    f1_a = 100.0 * float(np.mean([r["f1"] for r in rows_a]))
                    status_parts.append(f"{a}={acc_a:.1f}% (F1={f1_a:.1f}%, n={len(rows_a)})")
            print(
                f"[{model_name} P1v2 | {idx_it:03d}/{len(items)}] {' | '.join(status_parts)} (last_item={time.monotonic()-t_item:.1f}s)",
                flush=True,
            )


def _save_p1_record(
    policy: Policy4,
    out_path: Path,
    ex: dict[str, Any],
    arm: str,
    n_passages: int,
    full_ids: list[int],
    gen: list[int],
    evs: list[dict[str, Any]],
    fl: dict[str, Any],
    elapsed: float,
) -> None:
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

    rec = dict(
        item_id=ex["item_id"],
        idx=int(ex["idx"]),
        src_id=ex["src_id"],
        stratum=ex["stratum"],
        model=policy.model_name,
        arm=arm,
        n_passages=n_passages,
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
    append_jsonl(out_path, [rec])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["Qwen3-8B", "Qwen3-14B", "Qwen3-32B", "Magistral-24B"])
    ap.add_argument("--mode", default="eval", choices=["unit_test", "eval", "both"])
    ap.add_argument("--dataset", type=Path, default=P1_DIR / "p1_2wiki_prose_v2_n80.jsonl")
    ap.add_argument("--out-dir", type=Path, default=P1_DIR)
    ap.add_argument("--arms", nargs="+", default=list(ALL_ARMS), choices=list(ALL_ARMS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--end-idx", type=int, default=None)
    ap.add_argument("--shard-tag", type=str, default="")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _cuda_claim = torch.empty((128, 1024, 1024), dtype=torch.float32, device="cuda:0")
    policy = Policy4(args.model)
    del _cuda_claim
    torch.cuda.empty_cache()

    if args.mode == "unit_test":
        run_unit_test(policy, args.dataset)
    elif args.mode == "eval":
        evaluate_p1(
            policy, args.dataset, args.out_dir, arms=args.arms, limit=args.limit,
            start_idx=args.start_idx, end_idx=args.end_idx, shard_tag=args.shard_tag,
        )
    elif args.mode == "both":
        run_unit_test(policy, args.dataset)
        evaluate_p1(
            policy, args.dataset, args.out_dir, arms=args.arms, limit=args.limit,
            start_idx=args.start_idx, end_idx=args.end_idx, shard_tag=args.shard_tag,
        )


if __name__ == "__main__":
    main()
