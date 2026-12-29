"""Exp B2 Companion — Greedy `50_Vanilla` Generator for Bridge-Opaque MuSiQue (`musique_opaque_n120.jsonl`).

Generates resume-safe greedy (T=0, B=1) `50_Vanilla` traces for any of the 4 protagonist models
(`Qwen3-8B`, `Qwen3-14B`, `Qwen3-32B`, `Magistral-24B`) on `src/common/musique_opaque_n120.jsonl`
(`N = 120` items, ~53 passages/item, ~6.7k prompt tokens, `max_new_tokens = 3072`).

Stores exact `generated` token IDs alongside `thinking`, `answer_text`, format-independent `hop_recall`,
exact match (`em`), strict SQuAD EM/F1 (`squad_em`, `squad_f1`), and analytical TFLOPs so the output
JSONL feeds directly into `run_b2_prose_sparse_kv.py --benchmark e3_musique` with zero batching drift!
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
COMMON_DIR = POLISH_ROOT / "common"
P3_DIR = Path(__file__).resolve().parent

for _p in (
    RD_ROOT / "add/scale32_1125/deps",
    P0_DIR,
    P1_DIR,
    P2_DIR,
    RD_ROOT / "src" / "scaling",
    COMMON_DIR,
    RD_ROOT / "src/common",
):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from attn_sparse_engine import vanilla_flops_tflops  # noqa: E402
from run_p0_singleq import (  # noqa: E402
    DEFAULT_BUDGET,
    MODEL_TIERS,
    Policy4,
    _clear_cache,
    append_jsonl,
    digest_ids,
    load_jsonl,
    prefill_ids,
)
from run_p1_2wiki_prose import squad_em, squad_f1  # noqa: E402
from w2_scorer import doubt_stats  # noqa: E402

MUSIQUE_PROMPT = (
    "Use the paragraphs to answer the question. Rely on the given text. "
    "In your reasoning, report each evidence lookup on its own line as "
    "'Step N [paragraph ID]: short answer to the lookup', numbering steps in dependency order. "
    "Return your answer on a separate line as 'Final Answer: short answer'."
)
_MUSIQUE_FINAL_RE = re.compile(r"(?im)^\s*(?:[-*]\s*)?\**Final Answer\**\s*:\s*\**(.+?)\**\s*$")


def musique_words(s: str | None) -> str:
    return " ".join(re.findall(r"\w+", (s or "").casefold()))


def musique_material_paragraphs(ex: dict[str, Any], level: str = "50") -> list[dict[str, Any]]:
    paras = ex["paragraphs"]
    if level == "50":
        return paras
    return [p for p in paras if p.get("is_supporting") or p.get("low")]


def musique_render_paragraphs(ex: dict[str, Any], level: str = "50") -> str:
    return "\n\n".join(
        f"[Paragraph {p['label']}] {p['title']}\n{p['paragraph_text']}"
        for p in musique_material_paragraphs(ex, level)
    )


def musique_user_text(ex: dict[str, Any], level: str = "50") -> tuple[str, str]:
    material = musique_render_paragraphs(ex, level)
    user_content = f"Paragraphs:\n{material}\n\nQuestion: {ex['question']}\n\n{MUSIQUE_PROMPT}"
    return user_content, material


def _musique_token_f1(pred: str, gold: str) -> float:
    p = musique_words(pred).split()
    g = musique_words(gold).split()
    if not p or not g:
        return 0.0
    common = sum(min(p.count(w), g.count(w)) for w in set(g))
    if common == 0:
        return 0.0
    prec = common / len(p)
    rec = common / len(g)
    return 2.0 * prec * rec / (prec + rec)


def score_musique_record(ex: dict[str, Any], trace: str, answer: str) -> dict[str, Any]:
    """Format-independent hop recall + exact match + strict SQuAD EM/F1 (no fragile Step N regex)."""
    decomp = ex.get("decomp") or ex.get("question_decomposition") or []
    n_hops = len(decomp)
    hop_recall: dict[str, bool] = {}
    full_w = f" {musique_words(trace + ' ' + answer)} "
    aliases = [a for a in [ex["answer"], *(ex.get("aliases") or ex.get("answer_aliases") or [])] if a]
    for h in range(1, n_hops + 1):
        gold_h = musique_words(decomp[h - 1]["answer"])
        if h == n_hops:
            hop_recall[str(h)] = any(
                bool(musique_words(a)) and (f" {musique_words(a)} " in full_w)
                for a in [decomp[h - 1]["answer"], *aliases]
            )
        else:
            hop_recall[str(h)] = bool(gold_h) and (f" {gold_h} " in full_w)

    values = _MUSIQUE_FINAL_RE.findall(answer) or _MUSIQUE_FINAL_RE.findall(trace)
    final = values[-1].strip() if values else answer.strip()
    cand_w = musique_words(final)
    em = any(cand_w == musique_words(a) for a in aliases)
    f1 = max((_musique_token_f1(final, a) for a in aliases), default=0.0)
    sq_em = int(any(squad_em(final, a) for a in aliases))
    sq_f1 = max((float(squad_f1(final, a)) for a in aliases), default=0.0)
    contain = any(bool(musique_words(a)) and (f" {musique_words(a)} " in f" {cand_w} ") for a in aliases)
    return dict(
        em=bool(em),
        correct=bool(em),
        squad_em=sq_em,
        squad_f1=round(sq_f1, 4),
        token_f1=round(f1, 6),
        contain=bool(contain),
        answer=final,
        hop_recall=hop_recall,
        n_hops=n_hops,
    )


def summarize_musique_vanilla(path: Path) -> dict[str, Any]:
    rows = load_jsonl(path)
    if not rows:
        return {}
    n = len(rows)
    h1 = [int(r["hop_recall"].get("1", False)) for r in rows]
    h2 = [int(r["hop_recall"].get("2", False)) for r in rows]
    h3 = [int(r["hop_recall"].get("3", False)) for r in rows]
    return dict(
        model=rows[0].get("model"),
        n=n,
        em_pct=round(100.0 * float(np.mean([int(r["em"]) for r in rows])), 2),
        squad_em_pct=round(100.0 * float(np.mean([int(r.get("squad_em", r["em"])) for r in rows])), 2),
        token_f1_pct=round(100.0 * float(np.mean([float(r["token_f1"]) for r in rows])), 2),
        contain_pct=round(100.0 * float(np.mean([int(r["contain"]) for r in rows])), 2),
        hop1_recall_pct=round(100.0 * float(np.mean(h1)), 2),
        hop2_recall_pct=round(100.0 * float(np.mean(h2)), 2),
        hop3_recall_pct=round(100.0 * float(np.mean(h3)), 2),
        truncated_pct=round(100.0 * float(np.mean([int(r["truncated"]) for r in rows])), 2),
        mean_generated_tokens=round(float(np.mean([r["total_generated_tokens"] for r in rows])), 1),
        mean_seconds=round(float(np.mean([r["seconds"] for r in rows])), 2),
    )


@torch.inference_mode()
def run_gen_musique_vanilla(
    policy: Policy4,
    dataset_path: Path,
    out_path: Path,
    *,
    max_new_tokens: int = DEFAULT_BUDGET,
    limit: int | None = None,
    start_idx: int = 0,
    end_idx: int | None = None,
) -> None:
    model_name = policy.model_name
    chunk_sz = 2048 if model_name == "Qwen3-32B" else 4096

    items = load_jsonl(dataset_path)
    if limit is not None:
        items = items[:limit]
    items = items[start_idx:end_idx]

    done = {r["id"] for r in load_jsonl(out_path)} if out_path.exists() else set()
    print(
        f"[{model_name} MuSiQue 50_Vanilla] slice=[{start_idx}:{end_idx}], items={len(items)}, "
        f"max_new_tokens={max_new_tokens}, already_done={len(done)} -> {out_path}",
        flush=True,
    )

    for idx_i, ex in enumerate(items, 1):
        eid = ex["id"]
        if eid in done:
            continue

        t0 = time.monotonic()
        user_content, _ = musique_user_text(ex, level="50")
        full_ids = policy.encode_chat(user_content)
        prompt_len = len(full_ids)

        out, cache = prefill_ids(policy, full_ids, cache=None, pos0=0, chunk=chunk_sz)
        logits = out.logits[:, -1, :]

        generated: list[int] = []
        for step in range(max_new_tokens):
            tok = int(logits[0].argmax().item())
            if tok in policy.eos:
                break
            generated.append(tok)
            if step + 1 < max_new_tokens:
                out, cache = prefill_ids(policy, [tok], cache=cache, pos0=prompt_len + step, chunk=1)
                logits = out.logits[:, -1, :]

        _clear_cache(cache)
        del cache
        gc.collect()
        torch.cuda.empty_cache()

        elapsed = time.monotonic() - t0
        begin, end, th_text, ans_text, closed = policy.extract_think_span_and_text(generated)
        trunc = bool(len(generated) >= max_new_tokens)
        sc = score_musique_record(ex, th_text, ans_text)
        dstats = doubt_stats(th_text, int(end - begin))
        fl = vanilla_flops_tflops(policy, prompt_len, len(generated), trunc)

        rec = dict(
            id=eid,
            model=model_name,
            final_hop_title=ex.get("final_hop_title"),
            hop1_title=ex.get("hop1_title"),
            mode="50_Vanilla",
            level="50",
            arm="Vanilla",
            hop_type=ex.get("hop_type") or f"{sc['n_hops']}hop",
            gold=ex["answer"],
            prompt_sha256=digest_ids(full_ids),
            prompt_tokens=prompt_len,
            thinking_tokens=int(end - begin),
            total_generated_tokens=len(generated),
            thought_closed=bool(closed),
            truncated=trunc,
            seconds=round(elapsed, 2),
            rereads=[],
            thinking=th_text,
            answer_text=ans_text,
            generated=generated,
            budget=int(max_new_tokens),
            greedy=True,
            flops_tflops=fl,
            **sc,
            **dstats,
        )
        append_jsonl(out_path, [rec])
        done.add(eid)

        if idx_i % 5 == 0 or idx_i == len(items):
            sm = summarize_musique_vanilla(out_path)
            print(
                f"[{model_name} MuSiQue 50_Vanilla | {idx_i:03d}/{len(items)}] n={sm['n']} "
                f"EM={sm['em_pct']:.1f}% SqEM={sm['squad_em_pct']:.1f}% F1={sm['token_f1_pct']:.1f}% "
                f"H3={sm['hop3_recall_pct']:.1f}% trunc={sm['truncated_pct']:.1f}% (last={elapsed:.1f}s)",
                flush=True,
            )

    summary = summarize_musique_vanilla(out_path)
    print(f"\n[{model_name} MuSiQue 50_Vanilla SUMMARY]\n" + json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=list(MODEL_TIERS.keys()))
    ap.add_argument("--mode", default="run", choices=["run", "summarize"])
    ap.add_argument("--dataset", type=Path, default=COMMON_DIR / "musique_opaque_n120.jsonl")
    ap.add_argument("--output", type=Path, default=None, help="Output JSONL path (resume-safe)")
    ap.add_argument("--max-new-tokens", type=int, default=DEFAULT_BUDGET)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--end-idx", type=int, default=None)
    args = ap.parse_args()

    out_path = args.output or (P3_DIR / f"{args.model}.e3_musique_50_vanilla.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "summarize":
        print(json.dumps(summarize_musique_vanilla(out_path), indent=2, ensure_ascii=False))
        return

    _cuda_claim = torch.empty((128, 1024, 1024), dtype=torch.float32, device="cuda:0")
    policy = Policy4(args.model)
    del _cuda_claim
    torch.cuda.empty_cache()

    run_gen_musique_vanilla(
        policy,
        args.dataset,
        out_path,
        max_new_tokens=args.max_new_tokens,
        limit=args.limit,
        start_idx=args.start_idx,
        end_idx=args.end_idx,
    )


if __name__ == "__main__":
    main()
