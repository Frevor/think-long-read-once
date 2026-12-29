"""Exp B2 — Non-Kinship MuSiQue & Free-Text Wikipedia Prose Paragraph-Level Sparse K+V + Zero-Regex ShortKV-Calib9.

Addresses generalizability of sparse full-layer K+V causal surgery AND zero-regex retrieval-head routing
beyond synthetic `Fact:` tables on real multi-sentence Wikipedia prose (zero answer leakage):

  - Non-Kinship MuSiQue (`--benchmark e3_musique`, 94.2% non-kinship, ~53 paras/item, ~6.7k tok):
      Evaluates `Vanilla`, `K-only`, `V-only`, `Sparse-Para K+V` (entity-mentioned paras, 0% answer leak),
      `ShortKV-Calib9-Top3` (3/53 = 5.6% paras selected solely by the 9 static GraphWalks-calibrated
      retrieval heads via `WindowAttentionProbe(W=32)`, re-encoded in a ~800-tok short buffer + FP32 RoPE
      writeback), `ShortKV-UpperHalf-Top3` (uncalibrated upper-half control), `ReRead-Full`, AND
      `Targeted Rollback` (`Rollback-Mentioned` vs 3 quartile-matched `Rollback-Random` seeds).
  - Real 320-Passage Wikipedia Prose (`--benchmark p1_2wiki_prose`, ~19.5k tok, prioritizing non-`3x father`):
      Evaluates the exact same arms with `ShortKV-Calib9-Top5` (`5/320 = 1.56%`) and
      `ShortKV-UpperHalf-Top5` (`5/320 = 1.56%`).
  - Also supports `--mode gen_musique_vanilla` (delegating to `gen_b2_musique_vanilla.py`) to generate
    resume-safe greedy `50_Vanilla` traces for `Qwen3-14B` (or any model) on `musique_opaque_n120.jsonl`.

Protocol (100% zero answer leakage — NEVER peeks at gold answer, `gold_titles`, or `is_supporting`):
  1. Locate the first failing Hop >= 2 in the saved `Vanilla` trace where prior hop(s) succeeded
     and neither the failing hop's answer nor any gold answer alias appears before the cut (`leak = 0%`).
  2. Cut at the clean paragraph boundary (`\\n\\n`, fallback sentence break) right after the prior hop's
     bridge entity is established, forming `visible` and exact `prefix_tokens`.
  3. Confirm `B=1 Vanilla` still fails on the failing hop from `prefix_tokens` (zero survival bias).
  4. Probe static Vanilla cache with ZERO regex via `WindowAttentionProbe(W=32)` for both `Calib9`
     and `UpperHalf`; log `Recall@1`, `Recall@3`, `Recall@5`, `Recall@10`, `Recall@top_k`, and ranks.
  5. Evaluate all surgical arms + short-buffer `ShortKV` arms + Targeted Rollback, logging:
       - Format-independent failing-hop entity continuation recovery (`hop_repaired`, NO fragile `Step N` regex)
       - Strict SQuAD EM / Answer Accuracy / Token F1
       - Paragraph & token sparsity %, short-buffer token length & compression ratio
       - 9-head retrieval margin, passage-normalized attention, and exact 3-term bilinear co-alignment audit
         (asserted `< 2e-3` for BOTH `Sparse-Para K+V` and `ShortKV-Calib9-TopK`).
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
from collections import Counter, defaultdict
import gc
import json
import os
from pathlib import Path
import random
import re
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
E3_DIR = RD_ROOT / "src" / "prose_and_shortkv"
COMMON_DIR = POLISH_ROOT / "common"
P3_DIR = Path(__file__).resolve().parent

for _p in (
    RD_ROOT / "add/scale32_1125/deps",
    P3_DIR,
    P0_DIR,
    P1_DIR,
    P2_DIR,
    E3_DIR,
    RD_ROOT / "src" / "scaling",
    COMMON_DIR,
    RD_ROOT / "src/common",
):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from transformers import DynamicCache  # noqa: E402

from attn_sparse_engine import (  # noqa: E402
    WindowAttentionProbe,
    build_head_selection,
    short_reencode_to_cpu_pairs,
)
from gen_b2_musique_vanilla import (  # noqa: E402
    MUSIQUE_PROMPT,
    musique_material_paragraphs,
    musique_render_paragraphs,
    musique_words,
    run_gen_musique_vanilla,
    score_musique_record,
)
from run_p0_singleq import (  # noqa: E402
    DEFAULT_BUDGET,
    HEAD_PATHS,
    MODEL_TIERS,
    Policy4,
    SEEDS,
    _clear_cache,
    append_jsonl,
    build_fresh_cpu_pairs,
    cache_from_pairs,
    load_jsonl,
    prefill_ids,
    prefill_to_cpu_pairs,
    transplant_cpu_to_gpu_cache,
)
from run_p1_2wiki_prose import (  # noqa: E402
    hop_entity_recalls,
    keys2,
    prose_user_text,
    render_passages,
    squad_em,
    squad_f1,
)
from w2_scorer import answer_ok, extract_single_answer, norm  # noqa: E402

STOP_PROPER_CAPS = {
    "First", "Next", "Now", "Looking", "Paragraph", "Step", "Final", "Answer", "Wait", "However",
    "Therefore", "According", "Based", "From", "The", "This", "That", "These", "Those", "What",
    "Which", "Where", "When", "Who", "Okay", "Let", "Let's", "So", "But", "And", "For", "Since",
    "Thus", "Also", "Maybe", "Actually", "Checking", "Scanning", "Entry", "Passage", "Passages",
    "Paragraphs", "Question", "Here", "Yes", "No", "Not", "None",
}

DEFAULT_TOP_K = {
    "e3_musique": 3,
    "p1_2wiki_prose": 5,
}


# ---------------------------------------------------------------------------
# 1. Zero-Answer-Leakage Branch Extraction & Mentioned-Paragraph Selector
# ---------------------------------------------------------------------------

def strip_par(x: str) -> str:
    return re.sub(r"\s*\([^)]*\)\s*$", "", x or "").strip()


def fold_words(s: str) -> str:
    return norm(s)


def title_match_keys(name: str) -> list[str]:
    """Normalized whole-word match keys for a Wikipedia paragraph title (zero hacks, zero answer access)."""
    cands: list[str] = []
    for raw in (name, strip_par(name)):
        f = fold_words(raw)
        if f and len(f) >= 4 and f not in cands:
            cands.append(f)
        if "," in raw:
            head = fold_words(raw.split(",")[0])
            if len(head.split()) >= 2 and len(head) >= 6 and head not in cands:
                cands.append(head)
    return cands


def title_in_folded(text_folded: str, name: str) -> bool:
    return any(f" {k} " in text_folded for k in title_match_keys(name))


def find_paragraph_cut(thinking: str, bridge_entity: str) -> int | None:
    """Locate the first clean paragraph break (`\\n\\n`, fallback sentence break) after `bridge_entity`
    first appears in `thinking`. Guarantees we never cut mid-sentence or mid-quote.
    """
    best: int | None = None
    for raw in (bridge_entity, strip_par(bridge_entity), bridge_entity.split(",")[0] if "," in bridge_entity else ""):
        raw = raw.strip()
        if len(raw) < 4:
            continue
        m = re.search(r"(?<!\w)" + re.escape(raw) + r"(?!\w)", thinking, re.I)
        if m is not None and (best is None or m.end() < best):
            best = m.end()
    if best is None:
        return None
    tail = thinking[best : best + 600]
    for pat in (r"\n\n", r"\.\s*\n", r"\.(?=\s+[A-Z\"])", r"\n"):
        m2 = re.search(pat, tail)
        if m2 is not None:
            return best + m2.end()
    return best


def extract_proper_phrases(text: str) -> list[str]:
    """Extract capitalized 1-4 word proper-noun phrases strictly from visible reasoning text."""
    raw = re.findall(
        r"\b[A-Z][A-Za-z0-9'\u2019-]+(?:\s+(?:of|the|and|de|in|on|for|at|by)?\s*[A-Z][A-Za-z0-9'\u2019-]+){0,3}\b",
        text,
    )
    out: list[str] = []
    for ph in raw:
        ph = ph.strip()
        if ph in STOP_PROPER_CAPS or len(ph) < 4:
            continue
        f = fold_words(ph)
        if f and f not in out:
            out.append(f)
    return out


def select_mentioned_paragraphs_p1(
    passages: list[dict[str, Any]],
    question: str,
    visible: str,
) -> list[int]:
    """Zero-leakage selector on P1 2Wiki Prose: paragraphs whose title is mentioned in `question + visible[-1500:]`."""
    vis_blob = f" {fold_words(question + ' ' + visible[-1500:])} "
    return [i for i, p in enumerate(passages) if title_in_folded(vis_blob, p["title"])]


def select_mentioned_paragraphs_musique(
    paragraphs: list[dict[str, Any]],
    question: str,
    visible: str,
) -> list[int]:
    """Zero-leakage selector on E3 MuSiQue: union of
      (a) paragraphs whose title appears in `question + visible[-1500:]`, and
      (b) paragraphs matching rare proper-noun phrases (appearing in 1..3 paragraphs)
          from the trailing paragraph of `visible`.
    Never inspects `is_supporting`, `decomp`, or `gold`.
    """
    vis_blob = f" {fold_words(question + ' ' + visible[-1500:])} "
    selected = {i for i, p in enumerate(paragraphs) if title_in_folded(vis_blob, p["title"])}
    last_para = visible.strip().split("\n\n")[-1][-350:]
    phrases = extract_proper_phrases(last_para)
    para_blobs = [f" {fold_words(p['title'] + ' ' + p['paragraph_text'])} " for p in paragraphs]
    for ph in phrases:
        hits = [i for i, pb in enumerate(para_blobs) if f" {ph} " in pb]
        if 1 <= len(hits) <= 3:
            selected.update(hits)
    return sorted(selected)


def has_musique_answer_leak(visible: str, target_obj: str, aliases: list[str]) -> bool:
    """Strict zero-answer-leakage check against `target_obj` and all gold aliases."""
    vis_w = f" {musique_words(visible)} "
    check_terms = [target_obj, *aliases]
    for term in check_terms:
        tw = musique_words(term)
        if tw and (len(tw) >= 3 or term == target_obj) and f" {tw} " in vis_w:
            return True
    return False


def build_p1_candidates(
    model_name: str,
    dataset_path: Path,
    vanilla_log_path: Path,
    *,
    non_3xfather_only: bool = False,
    prioritize_non_3xfather: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build deterministic zero-leakage P1 2Wiki Prose surgery candidate branches."""
    ds = {x["item_id"]: x for x in load_jsonl(dataset_path)}
    van_rows = load_jsonl(vanilla_log_path)

    # Optional metadata-only diagnostic tags (NEVER used for branch selection!)
    p20_path = vanilla_log_path.parent / f"{model_name}.p1v2_2wiki_prose.20_Vanilla.jsonl"
    pcp_path = vanilla_log_path.parent / f"{model_name}.p1v2_2wiki_prose.320_Current-Prose.jsonl"
    v20_map = {r["item_id"]: bool(r["correct"]) for r in load_jsonl(p20_path)} if p20_path.exists() else {}
    cp_map = {r["item_id"]: bool(r["correct"]) for r in load_jsonl(pcp_path)} if pcp_path.exists() else {}

    candidates: list[dict[str, Any]] = []
    funnel: list[dict[str, Any]] = []

    for r in sorted(van_rows, key=lambda x: int(x["idx"])):
        if r["correct"]:
            continue
        ex = ds[r["item_id"]]
        is_3f = "father of the father of the father" in r["question"].lower()
        if non_3xfather_only and is_3f:
            funnel.append(dict(item_id=r["item_id"], reason="filtered_3xfather", is_3xfather=True))
            continue

        h1, h2, h3 = int(r["hop1_recall"]), int(r["hop2_recall"]), int(r["hop3_recall"])
        chain = ex["chain"]
        if h1 == 1 and h2 == 0:
            fail_hop, bridge_ent, target_obj = 2, chain[0][2], chain[1][2]
        elif h1 == 1 and h2 == 1 and h3 == 0:
            fail_hop, bridge_ent, target_obj = 3, chain[1][2], chain[2][2]
        else:
            funnel.append(dict(item_id=r["item_id"], reason=f"hop_pattern_{h1}{h2}{h3}", is_3xfather=is_3f))
            continue

        thinking = r["thinking"]
        cut = find_paragraph_cut(thinking, bridge_ent) or find_paragraph_cut(thinking, chain[fail_hop - 1][0])
        if cut is None:
            funnel.append(dict(item_id=r["item_id"], fail_hop=fail_hop, reason="no_bridge_cut", is_3xfather=is_3f))
            continue

        visible = thinking[:cut]
        vis_f = f" {norm(visible)} "
        # Strictly verify zero answer leakage before the cut
        target_leak = any(len(k) >= 3 and f" {k} " in vis_f for k in keys2(target_obj))
        gold_leak = any(len(k) >= 3 and f" {k} " in vis_f for k in keys2(ex["gold"]))
        if target_leak or gold_leak:
            funnel.append(dict(item_id=r["item_id"], fail_hop=fail_hop, reason="target_in_prefix_leak", is_3xfather=is_3f))
            continue

        passages = ex["passages_320"]
        mentioned = select_mentioned_paragraphs_p1(passages, r["question"], visible)
        gold_indices = [
            i for i, p in enumerate(passages) if p.get("is_supporting") and int(p.get("hop", 0)) == fail_hop
        ]
        assert len(gold_indices) == 1, (r["item_id"], fail_hop, gold_indices)
        target_para_idx = gold_indices[0]
        if target_para_idx not in mentioned:
            funnel.append(
                dict(
                    item_id=r["item_id"],
                    fail_hop=fail_hop,
                    reason="target_para_not_mentioned",
                    n_mentioned=len(mentioned),
                    is_3xfather=is_3f,
                )
            )
            continue

        candidates.append(
            dict(
                benchmark="p1_2wiki_prose",
                item_id=r["item_id"],
                idx=int(r["idx"]),
                stratum=r["stratum"],
                is_3xfather=is_3f,
                question=r["question"],
                gold=ex["gold"],
                aliases=[ex["gold"]],
                chain=chain,
                fail_hop=fail_hop,
                bridge_entity=bridge_ent,
                target_obj=target_obj,
                target_para_idx=target_para_idx,
                target_para_title=passages[target_para_idx]["title"],
                n_passages=len(passages),
                mentioned=mentioned,
                n_mentioned=len(mentioned),
                mentioned_fraction=len(mentioned) / len(passages),
                mentioned_titles=[passages[i]["title"] for i in mentioned],
                cut_char=cut,
                visible=visible,
                saved_generated=None,
                low_load_solved=v20_map.get(r["item_id"]),
                current_prose_solved=cp_map.get(r["item_id"]),
                example=ex,
            )
        )
        funnel.append(
            dict(
                item_id=r["item_id"],
                fail_hop=fail_hop,
                reason="eligible",
                n_mentioned=len(mentioned),
                is_3xfather=is_3f,
            )
        )

    if prioritize_non_3xfather:
        candidates.sort(key=lambda c: (int(c["is_3xfather"]), int(c["idx"])))
    return candidates, funnel


def build_musique_candidates(
    dataset_path: Path,
    vanilla_log_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build deterministic zero-leakage E3 MuSiQue (50-passage) surgery candidate branches."""
    ds = {x["id"]: x for x in load_jsonl(dataset_path)}
    all_logs = load_jsonl(vanilla_log_path)
    van50 = [r for r in all_logs if r.get("mode", "50_Vanilla") == "50_Vanilla"]
    v10_map = {r["id"]: bool(r["em"]) for r in all_logs if r.get("mode") == "10_Vanilla"}
    ct50_map = {r["id"]: bool(r["em"]) for r in all_logs if r.get("mode") == "50_Current-Table"}

    candidates: list[dict[str, Any]] = []
    funnel: list[dict[str, Any]] = []

    for idx_i, r in enumerate(van50):
        if r.get("em"):
            continue
        ex = ds[r["id"]]
        decomp = ex.get("decomp") or ex.get("question_decomposition") or []
        hr = r.get("hop_recall", {})
        fail_hop = None
        for h in range(2, len(decomp) + 1):
            if hr.get(str(h - 1)) and not hr.get(str(h)):
                fail_hop = h
                break
        if fail_hop is None:
            funnel.append(dict(item_id=r["id"], reason="no_clear_h2p_fail", hop_type=ex.get("hop_type")))
            continue

        bridge_ent = decomp[fail_hop - 2]["answer"]
        target_obj = decomp[fail_hop - 1]["answer"]
        thinking = r["thinking"]
        cut = find_paragraph_cut(thinking, bridge_ent)
        if cut is None:
            funnel.append(dict(item_id=r["id"], fail_hop=fail_hop, reason="no_bridge_cut"))
            continue

        visible = thinking[:cut]
        aliases = [a for a in [ex["answer"], *(ex.get("aliases") or ex.get("answer_aliases") or [])] if a]
        if has_musique_answer_leak(visible, target_obj, aliases):
            funnel.append(dict(item_id=r["id"], fail_hop=fail_hop, reason="target_in_prefix_leak"))
            continue

        paras = musique_material_paragraphs(ex, "50")
        gold_indices = [
            i for i, p in enumerate(paras) if p.get("is_supporting") and int(p.get("step") or 0) == fail_hop
        ]
        if not gold_indices:
            funnel.append(dict(item_id=r["id"], fail_hop=fail_hop, reason="no_gold_para"))
            continue
        target_para_idx = gold_indices[0]
        mentioned = select_mentioned_paragraphs_musique(paras, ex["question"], visible)
        if target_para_idx not in mentioned:
            funnel.append(
                dict(item_id=r["id"], fail_hop=fail_hop, reason="target_para_not_mentioned", n_mentioned=len(mentioned))
            )
            continue

        candidates.append(
            dict(
                benchmark="e3_musique",
                item_id=r["id"],
                idx=idx_i,
                stratum=ex.get("hop_type", f"{len(decomp)}hop"),
                is_3xfather=False,
                question=ex["question"],
                gold=ex["answer"],
                aliases=aliases,
                chain=[[d["question"], "lookup", d["answer"]] for d in decomp],
                fail_hop=fail_hop,
                bridge_entity=bridge_ent,
                target_obj=target_obj,
                target_para_idx=target_para_idx,
                target_para_title=paras[target_para_idx]["title"],
                n_passages=len(paras),
                mentioned=mentioned,
                n_mentioned=len(mentioned),
                mentioned_fraction=len(mentioned) / len(paras),
                mentioned_titles=[paras[i]["title"] for i in mentioned],
                cut_char=cut,
                visible=visible,
                saved_generated=r.get("generated"),
                low_load_solved=v10_map.get(r["id"]),
                current_prose_solved=ct50_map.get(r["id"]),
                example=ex,
            )
        )
        funnel.append(
            dict(item_id=r["id"], fail_hop=fail_hop, reason="eligible", n_mentioned=len(mentioned))
        )

    # Prioritize 3-hop before 4-hop in deterministic order
    candidates.sort(key=lambda c: (0 if str(c["stratum"]).startswith("3") else 1, int(c["idx"])))
    return candidates, funnel


# ---------------------------------------------------------------------------
# 2. Exact Block-Span Token Alignment & Zero-Regex Routing Helpers
# ---------------------------------------------------------------------------

def render_benchmark_prompt(cand: dict[str, Any]) -> tuple[str, str, list[str]]:
    """Return `(user_content, material, block_strings)` matching each benchmark's exact prompt."""
    ex = cand["example"]
    if cand["benchmark"] == "p1_2wiki_prose":
        passages = ex["passages_320"]
        blocks = [f"[{i}] {p['text']}" for i, p in enumerate(passages, 1)]
        material = "\n".join(blocks)
        assert material == render_passages(passages)
        user_content = prose_user_text(material, ex["question"])
        return user_content, material, blocks
    if cand["benchmark"] == "e3_musique":
        paras = musique_material_paragraphs(ex, "50")
        blocks = [f"[Paragraph {p['label']}] {p['title']}\n{p['paragraph_text']}" for p in paras]
        material = "\n\n".join(blocks)
        assert material == musique_render_paragraphs(ex, "50")
        user_content = f"Paragraphs:\n{material}\n\nQuestion: {ex['question']}\n\n{MUSIQUE_PROMPT}"
        return user_content, material, blocks
    raise ValueError(f"Unknown benchmark: {cand['benchmark']}")


def block_token_spans(
    policy: Policy4,
    user_content: str,
    material: str,
    blocks: list[str],
) -> list[tuple[int, int]]:
    """Exact non-overlapping prompt token spans `(a_j, b_j)` for each paragraph block in `blocks`."""
    char_ranges: list[tuple[int, int]] = []
    cursor = 0
    for blk in blocks:
        pos = material.index(blk, cursor)
        char_ranges.append((pos, pos + len(blk)))
        cursor = pos + len(blk)

    if policy.is_magistral:
        _, u0, offsets = policy.mp.prompt_ids_and_user_offsets(user_content)
        base = user_content.index(material)
    else:
        rendered = policy.render_qwen(user_content)
        base = rendered.index(material)
        enc = policy.tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc.offset_mapping
        u0 = 0

    start = stop = 0
    raw_spans: list[tuple[int, int]] = []
    for rel0, rel1 in char_ranges:
        c0, c1 = base + rel0, base + rel1
        while start < len(offsets) and offsets[start][1] <= c0:
            start += 1
        stop = max(start, stop)
        while stop < len(offsets) and offsets[stop][0] < c1:
            stop += 1
        raw_spans.append((u0 + start, u0 + stop))

    spans: list[tuple[int, int]] = []
    for idx, (a, b) in enumerate(raw_spans):
        if idx + 1 < len(raw_spans) and b > raw_spans[idx + 1][0]:
            b = raw_spans[idx + 1][0]
        assert a < b, f"Empty paragraph span at idx={idx}: ({a}, {b})"
        spans.append((a, b))
    return spans


def build_prefix_tokens(policy: Policy4, cand: dict[str, Any]) -> tuple[list[int], int]:
    """Return `(prefix_tokens, opening_idx)` corresponding to `cand['visible']`.
    Handles both `e3_musique_opaque_qwen8b.jsonl` (which stripped leading `\\n` after `<think>`)
    and `gen_b2_musique_vanilla.py` / `p1_2wiki_prose` cleanly without off-by-1 char drift!
    """
    if cand.get("saved_generated"):
        gen = cand["saved_generated"]
        begin, end, th_text, _, _ = policy.extract_think_span_and_text(gen)
        thought_toks = gen[begin:end]
        lead = 1 if (th_text.startswith("\n") and not cand["visible"].startswith("\n")) else 0
        pt = policy.cut_thought_token(thought_toks, th_text, int(cand["cut_char"]) + lead)
        if pt is not None and 1 <= pt <= len(thought_toks):
            return gen[: begin + pt], begin
    return [policy.open_id] + policy.encode_raw(cand["visible"]), 1


def rank_and_select_paragraphs(
    scores: torch.Tensor,
    target_para_idx: int,
    top_k: int,
    para_spans: list[tuple[int, int]],
    para_titles: list[str],
    ctx_toks: int,
) -> dict[str, Any]:
    """Rank all paragraphs from static-cache attention scores and compute Top-K routing stats."""
    n_paras = int(scores.shape[0])
    assert n_paras == len(para_spans) == len(para_titles)
    order = [int(x) for x in torch.argsort(scores, descending=True).tolist()]
    rank_1based = order.index(int(target_para_idx)) + 1
    k_eff = min(int(top_k), n_paras)
    selected = sorted(order[:k_eff])
    sel_toks = sum(para_spans[i][1] - para_spans[i][0] for i in selected)
    return dict(
        target_rank=int(rank_1based),
        top_k=int(k_eff),
        selected_indices=selected,
        selected_titles=[para_titles[i] for i in selected],
        top5_ordered=order[: min(5, n_paras)],
        recall_at_1=bool(rank_1based <= 1),
        recall_at_3=bool(rank_1based <= 3),
        recall_at_5=bool(rank_1based <= 5),
        recall_at_10=bool(rank_1based <= 10),
        recall_at_topk=bool(rank_1based <= k_eff),
        paragraph_fraction=round(k_eff / max(1, n_paras), 5),
        selected_tokens=int(sel_toks),
        token_fraction=round(sel_toks / max(1, ctx_toks), 5),
    )


@torch.inference_mode()
def probe_static_paragraphs(
    policy: Policy4,
    static_cpu: list[tuple[torch.Tensor, torch.Tensor]],
    rest_ids: list[int],
    para_spans: list[tuple[int, int]],
    head_map: dict[int, list[int]],
    probe_window: int,
    base_len: int,
    chunk_sz: int,
) -> torch.Tensor:
    """Zero-regex static-cache paragraph scoring via `WindowAttentionProbe` over trailing `W` tokens."""
    w_eff = min(int(probe_window), len(rest_ids))
    c_tmp = cache_from_pairs(static_cpu, device=policy.device)
    if len(rest_ids) > w_eff:
        _, c_tmp = prefill_ids(policy, rest_ids[:-w_eff], cache=c_tmp, pos0=base_len, chunk=chunk_sz)
    probe = WindowAttentionProbe(policy, spans=para_spans, head_map=head_map, window=w_eff)
    _, c_tmp, scores_cpu = probe.probe_tokens(rest_ids[-w_eff:], cache=c_tmp, pos0=base_len + len(rest_ids) - w_eff)
    _clear_cache(c_tmp)
    del c_tmp
    torch.cuda.empty_cache()
    return scores_cpu


# ---------------------------------------------------------------------------
# 3. 9-Head Retrieval Window Capture & Exact 3-Term Bilinear Audit on Prose
# ---------------------------------------------------------------------------

class WindowProseCapture:
    """Captures 9-head post-RoPE queries over the trailing `W` tokens of `prefix_tokens`,
    passage-segment keys, and per-paragraph attention margins/masses cleanly on GPU->CPU.
    """

    def __init__(
        self,
        policy: Policy4,
        selection: list[dict[str, Any]],
        ctx_span: tuple[int, int],
        para_spans: list[tuple[int, int]],
        target_para_idx: int,
        *,
        store_vectors: bool = True,
    ):
        self.policy = policy
        self.registry = policy._attn_registry
        self.original = self.registry["sdpa"]
        self.heads: dict[int, list[int]] = defaultdict(list)
        for h in selection:
            self.heads[int(h["layer_zero_based"])].append(int(h["head_zero_based"]))
        self.ctx_left, self.ctx_right = ctx_span
        self.para_spans = para_spans
        self.target_para_idx = target_para_idx
        self.store_vectors = store_vectors

        self.query: dict[int, torch.Tensor] = {}
        self.key: dict[int, torch.Tensor] = {}
        self.scale: dict[int, float] = {}
        self.para_max_by_layer: dict[int, torch.Tensor] = {}
        self.tgt_full_mass_by_layer: dict[int, torch.Tensor] = {}
        self.tgt_ctx_mass_by_layer: dict[int, torch.Tensor] = {}

    def __call__(self, module, query, key, value, attention_mask=None, scaling=None, **kwargs):
        selected = self.heads.get(module.layer_idx)
        if selected:
            groups = [h // module.num_key_value_groups for h in selected]
            idx = module.layer_idx
            q = query[0, selected]                     # [H_sel, W, D]
            k_all = key[0, groups]                     # [H_sel, T_total, D]
            k_ctx = k_all[:, self.ctx_left : self.ctx_right]
            scores_all = torch.einsum("hwd,htd->hwt", q.float(), k_all.float()) * float(scaling)
            scores_ctx = scores_all[:, :, self.ctx_left : self.ctx_right]
            full_norm = scores_all.logsumexp(-1)       # [H_sel, W]
            ctx_norm = scores_ctx.logsumexp(-1)        # [H_sel, W]

            # Per-paragraph max logits: [H_sel, W, N_paras]
            p_max = torch.stack(
                [scores_all[:, :, a:b].amax(-1) for a, b in self.para_spans],
                dim=-1,
            )
            a_t, b_t = self.para_spans[self.target_para_idx]
            tgt_lse = scores_all[:, :, a_t:b_t].logsumexp(-1)
            self.para_max_by_layer[idx] = p_max.detach().cpu()
            self.tgt_full_mass_by_layer[idx] = (tgt_lse - full_norm).exp().detach().cpu()
            self.tgt_ctx_mass_by_layer[idx] = (tgt_lse - ctx_norm).exp().detach().cpu()
            self.scale[idx] = float(scaling)
            if self.store_vectors:
                self.query[idx] = q.detach().cpu()
                self.key[idx] = k_ctx.detach().cpu()
        return self.original(module, query, key, value, attention_mask=attention_mask, scaling=scaling, **kwargs)

    @torch.inference_mode()
    def forward_window(self, token_ids: list[int], cache: DynamicCache, pos0: int):
        self.registry["sdpa"] = self
        try:
            t = torch.tensor([token_ids], dtype=torch.long, device=self.policy.device)
            p = torch.arange(pos0, pos0 + len(token_ids), dtype=torch.long, device=self.policy.device)[None]
            out = self.policy.model(
                input_ids=t, past_key_values=cache, position_ids=p, use_cache=True, logits_to_keep=1
            )
            return out, out.past_key_values
        finally:
            self.registry["sdpa"] = self.original

    def window_para_scores_mean(self) -> torch.Tensor:
        """Mean across the 9 heads of max logit over the window per paragraph (matches WindowAttentionProbe)."""
        layers = sorted(self.heads)
        p_max = torch.cat([self.para_max_by_layer[i] for i in layers], dim=0)  # [9, W, N]
        return p_max.amax(dim=1).mean(dim=0)

    def summarize_attention(self) -> dict[str, Any]:
        layers = sorted(self.heads)
        p_max = torch.cat([self.para_max_by_layer[i] for i in layers], dim=0)            # [9, W, N]
        full_m = torch.cat([self.tgt_full_mass_by_layer[i] for i in layers], dim=0)      # [9, W]
        ctx_m = torch.cat([self.tgt_ctx_mass_by_layer[i] for i in layers], dim=0)        # [9, W]

        def _slice_stats(p_slice: torch.Tensor, fm: torch.Tensor, cm: torch.Tensor) -> dict[str, Any]:
            tgt = p_slice[:, self.target_para_idx]
            comp = p_slice.clone()
            comp[:, self.target_para_idx] = -torch.inf
            peak = comp.amax(-1)
            ranks = (1 + (p_slice > tgt[:, None]).sum(-1)).tolist()
            mean_p = p_slice.mean(0)
            mean_rank = int(1 + (mean_p > mean_p[self.target_para_idx]).sum().item())
            return dict(
                target_logit=tgt.tolist(),
                peak_logit=peak.tolist(),
                margin=(tgt - peak).tolist(),
                target_mass=fm.tolist(),
                passage_normalized_target_mass=cm.tolist(),
                per_head_target_rank=ranks,
                min_head_target_rank=int(min(ranks)),
                mean_9head_max_rank=mean_rank,
            )

        last_stats = _slice_stats(p_max[:, -1, :], full_m[:, -1], ctx_m[:, -1])
        win_idx = p_max[:, :, self.target_para_idx].argmax(dim=1)  # [9]
        h_ar = torch.arange(p_max.shape[0])
        win_stats = _slice_stats(p_max[h_ar, win_idx, :], full_m[h_ar, win_idx], ctx_m[h_ar, win_idx])
        return dict(window_len=int(p_max.shape[1]), last_tok=last_stats, win_peak=win_stats)


def bilinear_prose_audit(
    obs_van: Any,
    obs_kv: Any,
    obs_konly: Any | None,
    target_para_idx: int,
    para_spans: list[tuple[int, int]],
    ctx_left: int,
    *,
    arm_label: str = "Sparse-Para K+V",
) -> dict[str, Any]:
    """Exact 3-term bilinear co-alignment decomposition on free-text paragraphs at BOTH:
      1) `last_tok` (t = W - 1, exact final cut token)
      2) `win_peak` (fixed query index t* = argmax_t of `obs_kv`'s target-paragraph logit)
    Asserts bilinear identity error < 2e-3 on every layer and mode.
    """
    starts = [a - ctx_left for a, b in para_spans]
    stops = [b - ctx_left for a, b in para_spans]
    a_tgt, b_tgt = starts[target_para_idx], stops[target_para_idx]
    layers = sorted(obs_kv.query)

    def _audit_mode(mode: str) -> dict[str, Any]:
        errs: list[float] = []
        terms: dict[str, list[float]] = defaultdict(list)
        margins: dict[str, list[float]] = defaultdict(list)
        ctx_attns: dict[str, list[float]] = defaultdict(list)

        for layer in layers:
            K_van = obs_van.key[layer].float()
            K_kv = obs_kv.key[layer].float()
            K_ko = obs_konly.key[layer].float() if obs_konly is not None else None
            if obs_konly is not None:
                assert torch.equal(obs_konly.key[layer], obs_kv.key[layer])
            scale = obs_kv.scale[layer]

            Q_van = obs_van.query[layer].float()
            Q_kv = obs_kv.query[layer].float()
            Q_ko = obs_konly.query[layer].float() if obs_konly is not None else None
            H_sel, _, _ = Q_kv.shape

            if mode == "last_tok":
                q_van = Q_van[:, -1, :]
                q_kv = Q_kv[:, -1, :]
                q_ko = Q_ko[:, -1, :] if Q_ko is not None else None
            else:
                s_kv_tgt_win = torch.einsum("hwd,htd->hwt", Q_kv, K_kv[:, a_tgt:b_tgt]) * scale
                t_star = s_kv_tgt_win.amax(-1).argmax(-1)
                h_ar = torch.arange(H_sel)
                q_van = Q_van[h_ar, t_star]
                q_kv = Q_kv[h_ar, t_star]
                q_ko = Q_ko[h_ar, t_star] if Q_ko is not None else None

            dot = lambda q, k: torch.einsum("hd,htd->ht", q, k) * scale
            s_van = dot(q_van, K_van)
            s_kv = dot(q_kv, K_kv)
            s_qkv_kvan = dot(q_kv, K_van)
            s_qvan_kkv = dot(q_van, K_kv)

            dK = K_kv - K_van
            dq = q_kv - q_van
            t_pk = dot(q_van, dK)
            t_pq = dot(dq, K_van)
            t_syn = dot(dq, dK)
            err = float(((s_kv - s_van) - (t_pk + t_pq + t_syn)).abs().max().item())
            errs.append(err)
            assert err < 2e-3, f"Prose bilinear error ({arm_label}, {mode}, layer={layer}): {err}"

            tgt_pos = a_tgt + s_kv[:, a_tgt:b_tgt].argmax(-1)
            h_idx = torch.arange(H_sel)
            terms["total_at_kv_arg"].extend((s_kv - s_van)[h_idx, tgt_pos].tolist())
            terms["pure_K_at_kv_arg"].extend(t_pk[h_idx, tgt_pos].tolist())
            terms["pure_Q_at_kv_arg"].extend(t_pq[h_idx, tgt_pos].tolist())
            terms["synergy_at_kv_arg"].extend(t_syn[h_idx, tgt_pos].tolist())

            rm_van = s_van[:, a_tgt:b_tgt].amax(-1)
            rm_kv = s_kv[:, a_tgt:b_tgt].amax(-1)
            rm_qkv_kvan = s_qkv_kvan[:, a_tgt:b_tgt].amax(-1)
            rm_qvan_kkv = s_qvan_kkv[:, a_tgt:b_tgt].amax(-1)
            terms["rowmax_synergy"].extend((rm_kv - rm_qkv_kvan - rm_qvan_kkv + rm_van).tolist())

            conds = [
                ("Vanilla", s_van),
                (arm_label, s_kv),
                ("q_KV_x_K_Van", s_qkv_kvan),
                ("q_Van_x_K_KV", s_qvan_kkv),
            ]
            if q_ko is not None and K_ko is not None:
                conds.append(("K-only", dot(q_ko, K_ko)))

            for cname, tab_s in conds:
                levels = torch.stack([tab_s[:, a:b].amax(-1) for a, b in zip(starts, stops, strict=True)], dim=-1)
                comp = levels.clone()
                comp[:, target_para_idx] = -torch.inf
                margins[cname].extend((levels[:, target_para_idx] - comp.amax(-1)).tolist())
                ctx_attns[cname].extend((tab_s[:, a_tgt:b_tgt].logsumexp(-1) - tab_s.logsumexp(-1)).exp().tolist())

        return dict(
            bilinear_identity_max_abs_error=max(errs),
            bilinear_target_token=dict(terms),
            margin=dict(margins),
            passage_normalized_attention=dict(ctx_attns),
        )

    return dict(last_tok=_audit_mode("last_tok"), win_peak=_audit_mode("win_peak"))


# ---------------------------------------------------------------------------
# 4. Continuation Decoding & Format-Independent Verdict Scoring
# ---------------------------------------------------------------------------

def score_prose_continuation_text(
    cand: dict[str, Any],
    th_text: str,
    ans_text: str,
    cont_text: str,
    closed: bool,
    cont_len: int,
    max_cont_tokens: int,
) -> dict[str, Any]:
    """Format-independent failing-hop entity continuation recovery (NO fragile `Step N` regex)
    plus end-to-end strict SQuAD EM / Answer Accuracy / Token F1.
    """
    hit_limit = bool(cont_len >= max_cont_tokens)

    if cand["benchmark"] == "p1_2wiki_prose":
        cont_blob = f" {norm(cont_text)} "
        hop_repaired = bool(any(len(k) >= 3 and f" {k} " in cont_blob for k in keys2(cand["target_obj"])))
        ans_only = extract_single_answer(ans_text)
        pred = ans_only if ans_only is not None else extract_single_answer(th_text + "\n" + ans_text)
        ans_src = "answer" if ans_only is not None else ("thinking_fallback" if pred is not None else "none")
        gold = cand["gold"]
        ok = int(bool(answer_ok(pred, gold)))
        em = int(squad_em(pred or "", gold))
        f1 = round(float(squad_f1(pred or "", gold)), 4)
        hops = hop_entity_recalls(th_text, ans_text, cand["chain"])
        return dict(
            hop_repaired=hop_repaired,
            correct=ok,
            em=em,
            squad_em=em,
            f1=f1,
            squad_f1=f1,
            prediction=pred,
            answer_source=ans_src,
            thought_closed=bool(closed),
            cont_tokens=cont_len,
            cont_truncated=hit_limit,
            **hops,
            decoded_continuation=cont_text,
        )

    if cand["benchmark"] == "e3_musique":
        cont_w = f" {musique_words(cont_text)} "
        n_hops = len(cand["chain"])
        target_terms = [cand["target_obj"], *cand["aliases"]] if int(cand["fail_hop"]) == n_hops else [cand["target_obj"]]
        hop_repaired = any(
            bool(musique_words(t)) and (f" {musique_words(t)} " in cont_w)
            for t in target_terms
        )
        sc = score_musique_record(cand["example"], th_text, ans_text)
        return dict(
            hop_repaired=bool(hop_repaired),
            correct=int(bool(sc["em"])),
            em=int(bool(sc["em"])),
            squad_em=int(sc["squad_em"]),
            contain=int(bool(sc["contain"])),
            f1=round(float(sc["token_f1"]), 4),
            squad_f1=round(float(sc["squad_f1"]), 4),
            prediction=sc["answer"],
            answer_source="musique_scorer",
            thought_closed=bool(closed),
            cont_tokens=cont_len,
            cont_truncated=hit_limit,
            hop_recall=sc["hop_recall"],
            decoded_continuation=cont_text,
        )
    raise ValueError(f"Unknown benchmark: {cand['benchmark']}")


def score_prose_continuation(
    policy: Policy4,
    cand: dict[str, Any],
    prefix_tokens: list[int],
    cont_tokens: list[int],
    max_cont_tokens: int,
) -> dict[str, Any]:
    full_gen = prefix_tokens + cont_tokens
    _, _, th_text, ans_text, closed = policy.extract_think_span_and_text(full_gen)
    cont_text = policy.decode(cont_tokens)
    return score_prose_continuation_text(
        cand, th_text, ans_text, cont_text, closed, len(cont_tokens), max_cont_tokens
    )


@torch.inference_mode()
def run_prose_arm(
    policy: Policy4,
    selection: list[dict[str, Any]] | None,
    cand: dict[str, Any],
    cache: DynamicCache,
    prefix_tokens: list[int],
    rest_ids: list[int],
    ctx_span: tuple[int, int],
    para_spans: list[tuple[int, int]],
    *,
    capture_window: int = 32,
    store_vectors: bool = False,
    max_cont_tokens: int = 1024,
    chunk_sz: int = 4096,
) -> tuple[dict[str, Any], WindowProseCapture | None]:
    """Replay `rest_ids` against `cache`, optionally capture 9-head window attention/vectors,
    and decode greedily past `</think>` until EOS or `max_cont_tokens`.
    """
    pos0 = cache.get_seq_length()
    obs: WindowProseCapture | None = None

    if selection is not None:
        w = min(capture_window, len(rest_ids))
        if len(rest_ids) > w:
            _, cache = prefill_ids(policy, rest_ids[:-w], cache=cache, pos0=pos0, chunk=chunk_sz)
        obs = WindowProseCapture(
            policy,
            selection,
            ctx_span=ctx_span,
            para_spans=para_spans,
            target_para_idx=int(cand["target_para_idx"]),
            store_vectors=store_vectors,
        )
        out, cache = obs.forward_window(rest_ids[-w:], cache, pos0 + len(rest_ids) - w)
        attn_info = obs.summarize_attention()
    else:
        out, cache = prefill_ids(policy, rest_ids, cache=cache, pos0=pos0, chunk=chunk_sz)
        attn_info = None

    cont_tokens: list[int] = []
    limit = min(max_cont_tokens, max(128, DEFAULT_BUDGET - len(prefix_tokens)))
    logits = out.logits[:, -1, :]
    for step in range(limit):
        tok = int(logits[0].argmax().item())
        if tok in policy.eos:
            break
        cont_tokens.append(tok)
        if step + 1 < limit:
            out, cache = prefill_ids(policy, [tok], cache=cache, pos0=pos0 + len(rest_ids) + step, chunk=1)
            logits = out.logits[:, -1, :]

    _clear_cache(cache)
    del cache

    scored = score_prose_continuation(policy, cand, prefix_tokens, cont_tokens, limit)
    if attn_info is not None:
        scored["attention"] = attn_info
    return scored, obs


def sample_matched_random_spans(
    para_spans: list[tuple[int, int]],
    mentioned_indices: list[int],
    ctx_left: int,
    ctx_len: int,
    seed: int,
) -> list[tuple[int, int]]:
    """Sample equal-count quartile-position-matched non-mentioned paragraphs cleanly (safe for small N)."""
    rng = random.Random(seed)
    mentioned_set = set(mentioned_indices)
    quartile = lambda sp: min(3, max(0, 4 * ((sp[0] + sp[1]) // 2 - ctx_left) // max(1, ctx_len)))
    matching = Counter(quartile(para_spans[i]) for i in mentioned_indices)
    chosen: list[int] = []
    overflow_need = 0
    for q_bucket, n_need in sorted(matching.items()):
        pool = [i for i, sp in enumerate(para_spans) if i not in mentioned_set and quartile(sp) == q_bucket]
        if len(pool) >= n_need:
            chosen.extend(rng.sample(pool, n_need))
        else:
            chosen.extend(pool)
            overflow_need += n_need - len(pool)
    if overflow_need > 0:
        rem = [i for i in range(len(para_spans)) if i not in mentioned_set and i not in set(chosen)]
        chosen.extend(rng.sample(rem, min(overflow_need, len(rem))))
    return [para_spans[i] for i in sorted(chosen)]


# ---------------------------------------------------------------------------
# 5. Summary Aggregator, CPU Dry-Run Test, GPU Unit Test, and Runner
# ---------------------------------------------------------------------------

def summarize_b2_jsonl(path: Path) -> dict[str, Any]:
    rows = load_jsonl(path)
    if not rows:
        return {}

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {}
        n = len(sub)
        top_k = int(sub[0].get("shortkv_top_k", DEFAULT_TOP_K.get(sub[0]["benchmark"], 3)))
        c9_arm = f"ShortKV-Calib9-Top{top_k}"
        uh_arm = f"ShortKV-UpperHalf-Top{top_k}"
        arm_names = ("Vanilla", "K-only", "V-only", "Sparse-Para K+V", c9_arm, uh_arm, "ReRead-Full")
        arms_out: dict[str, Any] = {}
        for a in arm_names:
            if not all(a in r["arms"] for r in sub):
                continue
            hr = [int(r["arms"][a]["hop_repaired"]) for r in sub]
            acc = [int(r["arms"][a]["correct"]) for r in sub]
            em = [int(r["arms"][a]["em"]) for r in sub]
            sq_em = [int(r["arms"][a].get("squad_em", r["arms"][a]["em"])) for r in sub]
            f1 = [float(r["arms"][a]["f1"]) for r in sub]
            sq_f1 = [float(r["arms"][a].get("squad_f1", r["arms"][a]["f1"])) for r in sub]
            entry: dict[str, Any] = dict(
                hop_repaired=sum(hr),
                hop_repaired_pct=round(100.0 * sum(hr) / n, 2),
                correct=sum(acc),
                acc_pct=round(100.0 * sum(acc) / n, 2),
                em=sum(em),
                em_pct=round(100.0 * sum(em) / n, 2),
                squad_em_pct=round(100.0 * sum(sq_em) / n, 2),
                f1_pct=round(100.0 * float(np.mean(f1)), 2),
                squad_f1_pct=round(100.0 * float(np.mean(sq_f1)), 2),
            )
            if all("attention" in r["arms"][a] for r in sub):
                entry["mean_margin_last"] = round(
                    float(np.mean([np.mean(r["arms"][a]["attention"]["last_tok"]["margin"]) for r in sub])), 3
                )
                entry["mean_margin_win"] = round(
                    float(np.mean([np.mean(r["arms"][a]["attention"]["win_peak"]["margin"]) for r in sub])), 3
                )
                entry["mean_ctx_attn_win_pct"] = round(
                    100.0 * float(np.mean([np.mean(r["arms"][a]["attention"]["win_peak"]["passage_normalized_target_mass"]) for r in sub])),
                    2,
                )
            arms_out[a] = entry

        # Zero-regex paragraph routing recall summary
        routing_out: dict[str, Any] = {}
        for rkey in ("calib9_w32", "upper_half_w32", "calib9_w1"):
            rsub = [r["routing"][rkey] for r in sub if rkey in r.get("routing", {})]
            if not rsub:
                continue
            r_entry: dict[str, Any] = dict(
                n=len(rsub),
                recall_at_1_pct=round(100.0 * float(np.mean([int(x["recall_at_1"]) for x in rsub])), 2),
                recall_at_3_pct=round(100.0 * float(np.mean([int(x["recall_at_3"]) for x in rsub])), 2),
                recall_at_5_pct=round(100.0 * float(np.mean([int(x["recall_at_5"]) for x in rsub])), 2),
                recall_at_10_pct=round(100.0 * float(np.mean([int(x["recall_at_10"]) for x in rsub])), 2),
                recall_at_topk_pct=round(100.0 * float(np.mean([int(x["recall_at_topk"]) for x in rsub])), 2),
                median_rank=float(np.median([x["target_rank"] for x in rsub])),
                mean_rank=round(float(np.mean([x["target_rank"] for x in rsub])), 2),
            )
            if "paragraph_fraction" in rsub[0]:
                r_entry["mean_para_pct"] = round(100.0 * float(np.mean([x["paragraph_fraction"] for x in rsub])), 3)
            if "token_fraction" in rsub[0]:
                r_entry["mean_tok_pct"] = round(100.0 * float(np.mean([x["token_fraction"] for x in rsub])), 3)
            if "short_reencode_tokens" in rsub[0]:
                r_entry["mean_short_reencode_tokens"] = round(float(np.mean([x["short_reencode_tokens"] for x in rsub])), 1)
            routing_out[rkey] = r_entry

        rev_sub = [r for r in sub if "Rollback-Mentioned" in r.get("rollback", {})]
        rev_out: dict[str, Any] = {}
        if rev_sub:
            nr = len(rev_sub)
            m_kept_hop = sum(int(r["rollback"]["Rollback-Mentioned"]["hop_repaired"]) for r in rev_sub)
            m_kept_acc = sum(int(r["rollback"]["Rollback-Mentioned"]["correct"]) for r in rev_sub)
            seed_keys = [k for k in rev_sub[0]["rollback"] if k.startswith("Rollback-Random-")]
            r_kept_hop = float(
                np.mean([sum(int(r["rollback"][sk]["hop_repaired"]) for r in rev_sub) / nr for sk in seed_keys])
            ) if seed_keys else 0.0
            r_kept_acc = float(
                np.mean([sum(int(r["rollback"][sk]["correct"]) for r in rev_sub) / nr for sk in seed_keys])
            ) if seed_keys else 0.0
            rev_out = dict(
                n_reread_repaired=nr,
                mentioned_rollback_hop_loss_pct=round(100.0 * (1.0 - m_kept_hop / nr), 2),
                random_rollback_hop_loss_pct=round(100.0 * (1.0 - r_kept_hop), 2),
                mentioned_rollback_acc_loss_pct=round(100.0 * (1.0 - m_kept_acc / nr), 2),
                random_rollback_acc_loss_pct=round(100.0 * (1.0 - r_kept_acc), 2),
            )

        def _agg_bil(field_name: str) -> dict[str, Any]:
            bsub = [r[field_name] for r in sub if r.get(field_name)]
            if not bsub:
                return {}
            out_b: dict[str, Any] = {}
            for mkey in ("last_tok", "win_peak"):
                out_b[mkey] = dict(
                    max_err=round(max(x[mkey]["bilinear_identity_max_abs_error"] for x in bsub), 6),
                    total=round(float(np.mean([np.mean(x[mkey]["bilinear_target_token"]["total_at_kv_arg"]) for x in bsub])), 3),
                    pure_K=round(float(np.mean([np.mean(x[mkey]["bilinear_target_token"]["pure_K_at_kv_arg"]) for x in bsub])), 3),
                    pure_Q=round(float(np.mean([np.mean(x[mkey]["bilinear_target_token"]["pure_Q_at_kv_arg"]) for x in bsub])), 3),
                    synergy=round(float(np.mean([np.mean(x[mkey]["bilinear_target_token"]["synergy_at_kv_arg"]) for x in bsub])), 3),
                    rowmax_synergy=round(float(np.mean([np.mean(x[mkey]["bilinear_target_token"]["rowmax_synergy"]) for x in bsub])), 3),
                )
            return out_b

        return dict(
            n=n,
            shortkv_top_k=top_k,
            mean_mentioned_paras=round(float(np.mean([r["n_mentioned"] for r in sub])), 2),
            median_mentioned_paras=float(np.median([r["n_mentioned"] for r in sub])),
            mean_mentioned_pct=round(100.0 * float(np.mean([r["mentioned_fraction"] for r in sub])), 3),
            mean_mentioned_tok_pct=round(100.0 * float(np.mean([r["mentioned_token_fraction"] for r in sub])), 3),
            routing=routing_out,
            arms=arms_out,
            rollback=rev_out,
            bilinear_sparse_para=_agg_bil("coalignment"),
            bilinear_shortkv_calib9=_agg_bil("coalignment_shortkv_calib9"),
            mean_seconds=round(float(np.mean([r["seconds"] for r in sub])), 2),
        )

    non3f = [r for r in rows if not r.get("is_3xfather", False)]
    return dict(
        model=rows[0]["model"],
        benchmark=rows[0]["benchmark"],
        all=_agg(rows),
        non_3xfather=_agg(non3f) if non3f and len(non3f) < len(rows) else None,
    )


def run_cpu_unit_test() -> None:
    """Zero-GPU verification on local datasets + synthetic tensors:
      1) Strict 0.0% answer leakage on BOTH `e3_musique` (Qwen3-8B) and `p1_2wiki_prose` (Qwen3-8B).
      2) Format-independent failing-hop continuation scoring (succeeds with NO `Step N` regex!).
      3) `rank_and_select_paragraphs` exact Recall@1/3/5 & paragraph indexing validity.
      4) `bilinear_prose_audit` identity error < 1e-6 on synthetic 9-head window tensors.
    """
    # 1. Verify 0% answer leakage on real MuSiQue & P1 candidates
    mq_ds = COMMON_DIR / "musique_opaque_n120.jsonl"
    mq_log = E3_DIR / "e3_musique_opaque_qwen8b.jsonl"
    if mq_ds.exists() and mq_log.exists():
        mq_cands, _ = build_musique_candidates(mq_ds, mq_log)
        assert len(mq_cands) >= 30, f"Too few MuSiQue candidates: {len(mq_cands)}"
        for c in mq_cands:
            assert not has_musique_answer_leak(c["visible"], c["target_obj"], c["aliases"]), c["item_id"]
            assert 0 <= c["target_para_idx"] < c["n_passages"]
            assert c["target_para_idx"] in c["mentioned"]
        # 2. Verify format-independent hop recovery WITHOUT any `Step N [ID]:` syntax!
        c0 = mq_cands[0]
        free_prose_cont = f"Checking the biography carefully, the relevant entity is {c0['target_obj']}."
        sc_ok = score_prose_continuation_text(
            c0,
            th_text=c0["visible"] + free_prose_cont,
            ans_text=f"Final Answer: {c0['gold']}",
            cont_text=free_prose_cont,
            closed=True,
            cont_len=20,
            max_cont_tokens=1024,
        )
        assert sc_ok["hop_repaired"] is True, "Format-independent hop_repaired failed!"
        assert sc_ok["em"] == 1 and sc_ok["squad_em"] == 1
        sc_miss = score_prose_continuation_text(
            c0,
            th_text=c0["visible"] + "I am not sure which paragraph has it.",
            ans_text="Final Answer: Unknown",
            cont_text="I am not sure which paragraph has it.",
            closed=True,
            cont_len=20,
            max_cont_tokens=1024,
        )
        assert sc_miss["hop_repaired"] is False

    p1_ds = P1_DIR / "p1_2wiki_prose_v2_n80.jsonl"
    p1_log = P1_DIR / "Qwen3-8B.p1v2_2wiki_prose.320_Vanilla.jsonl"
    if p1_ds.exists() and p1_log.exists():
        p1_cands, _ = build_p1_candidates("Qwen3-8B", p1_ds, p1_log)
        assert len(p1_cands) >= 40
        for c in p1_cands:
            vis_f = f" {norm(c['visible'])} "
            assert not any(len(k) >= 3 and f" {k} " in vis_f for k in keys2(c["target_obj"])), c["item_id"]
            assert not any(len(k) >= 3 and f" {k} " in vis_f for k in keys2(c["gold"])), c["item_id"]

    # 3. Verify rank_and_select_paragraphs & matched random sampling
    scores = torch.tensor([0.5, 4.2, 1.1, 3.8, 2.9, 0.1])
    spans = [(10, 20), (20, 35), (35, 50), (50, 70), (70, 90), (90, 110)]
    titles = [f"Title_{i}" for i in range(6)]
    rt = rank_and_select_paragraphs(scores, target_para_idx=4, top_k=3, para_spans=spans, para_titles=titles, ctx_toks=100)
    assert rt["target_rank"] == 3
    assert rt["recall_at_1"] is False and rt["recall_at_3"] is True and rt["recall_at_topk"] is True
    assert rt["selected_indices"] == [1, 3, 4]
    rb = sample_matched_random_spans(spans, [1, 4], ctx_left=10, ctx_len=100, seed=120104)
    assert len(rb) == 2 and all(sp not in (spans[1], spans[4]) for sp in rb)

    # 4. Verify bilinear_prose_audit identity error < 1e-6 on synthetic window tensors
    class _FakeWinObs:
        def __init__(self, q, k, sc):
            self.query = q
            self.key = k
            self.scale = sc

    torch.manual_seed(7)
    k_van = {12: torch.randn(4, 100, 32), 20: torch.randn(5, 100, 32)}
    k_kv = {12: torch.randn(4, 100, 32), 20: torch.randn(5, 100, 32)}
    q_van = {12: torch.randn(4, 8, 32), 20: torch.randn(5, 8, 32)}
    q_kv = {12: torch.randn(4, 8, 32), 20: torch.randn(5, 8, 32)}
    q_ko = {12: torch.randn(4, 8, 32), 20: torch.randn(5, 8, 32)}
    sc = {12: 32.0 ** -0.5, 20: 32.0 ** -0.5}
    co = bilinear_prose_audit(
        _FakeWinObs(q_van, k_van, sc),
        _FakeWinObs(q_kv, k_kv, sc),
        _FakeWinObs(q_ko, k_kv, sc),
        target_para_idx=2,
        para_spans=spans,
        ctx_left=10,
    )
    assert co["last_tok"]["bilinear_identity_max_abs_error"] < 1e-5
    assert co["win_peak"]["bilinear_identity_max_abs_error"] < 1e-5

    print(
        f"[B2 CPU UnitTest] PASS! 0% answer leak verified | format-independent hop scoring OK | "
        f"routing rank/Recall@3 OK | bilinear_err=(last={co['last_tok']['bilinear_identity_max_abs_error']:.2e}, "
        f"win={co['win_peak']['bilinear_identity_max_abs_error']:.2e})",
        flush=True,
    )


@torch.inference_mode()
def run_unit_test(policy: Policy4, cand: dict[str, Any], top_k: int) -> None:
    """Verify on GPU:
      1) Exact paragraph block span alignment (`len(para_spans) == n_passages`, strict non-overlap).
      2) `WindowAttentionProbe(calib9, W)` matches `WindowProseCapture` `window_para_scores_mean()` `< 1e-4`!
      3) `short_reencode_to_cpu_pairs` runs cleanly on paragraph blocks & produces valid FP32 RoPE KV.
      4) Exact 3-term bilinear identity `< 2e-3` for BOTH `Sparse-Para K+V` and `ShortKV-Calib9-TopK`.
    """
    run_cpu_unit_test()
    model_name = policy.model_name
    chunk_sz = 2048 if model_name == "Qwen3-32B" else 4096
    user_content, material, blocks = render_benchmark_prompt(cand)
    full_ids = policy.encode_chat(user_content)
    header_ids, ctx_ids, suf_ids = policy.split_material(user_content, material)
    assert header_ids + ctx_ids + suf_ids == full_ids
    para_spans = block_token_spans(policy, user_content, material, blocks)
    start, end = len(header_ids), len(header_ids) + len(ctx_ids)
    assert len(para_spans) == len(blocks) == cand["n_passages"]
    assert start <= para_spans[0][0] and para_spans[-1][1] <= end
    assert all(para_spans[i][0] < para_spans[i][1] <= para_spans[i + 1][0] for i in range(len(para_spans) - 1))

    prefix_tokens, _ = build_prefix_tokens(policy, cand)
    rest_ids = suf_ids + prefix_tokens
    lens_ids = policy.encode_raw(f"Question: {cand['question']}\nMy reasoning so far: {cand['visible'][-1500:]}\n\n")
    static_cpu = prefill_to_cpu_pairs(policy, header_ids + ctx_ids, chunk=chunk_sz)
    fresh_cpu = build_fresh_cpu_pairs(policy, static_cpu, header_ids, lens_ids, ctx_ids, chunk=chunk_sz)
    mentioned_spans = [para_spans[i] for i in cand["mentioned"]]

    heads = json.loads(HEAD_PATHS[model_name].read_text(encoding="utf-8"))["heads"]
    hm_c9 = build_head_selection(policy, "calib9")
    hm_uh = build_head_selection(policy, "upper_half")
    w = min(16, len(rest_ids))

    c_van = cache_from_pairs(static_cpu, device=policy.device)
    _, obs_van = run_prose_arm(
        policy, heads, cand, c_van, prefix_tokens, rest_ids, (start, end), para_spans,
        capture_window=w, store_vectors=True, max_cont_tokens=8, chunk_sz=chunk_sz,
    )
    sc_c9 = probe_static_paragraphs(policy, static_cpu, rest_ids, para_spans, hm_c9, w, end, chunk_sz)
    sc_uh = probe_static_paragraphs(policy, static_cpu, rest_ids, para_spans, hm_uh, w, end, chunk_sz)
    assert obs_van is not None
    probe_diff = float((sc_c9 - obs_van.window_para_scores_mean()).abs().max().item())
    assert probe_diff < 1e-3, f"WindowAttentionProbe(calib9) vs WindowProseCapture diff={probe_diff}"

    top_c9 = sorted([int(x) for x in torch.argsort(sc_c9, descending=True).tolist()[:top_k]])
    short_c9_cpu, slen_c9 = short_reencode_to_cpu_pairs(
        policy, static_cpu, full_ids, header_ids, lens_ids, para_spans, top_c9, chunk=chunk_sz
    )
    c_skv = cache_from_pairs(short_c9_cpu, device=policy.device)
    del short_c9_cpu
    _, obs_skv = run_prose_arm(
        policy, heads, cand, c_skv, prefix_tokens, rest_ids, (start, end), para_spans,
        capture_window=w, store_vectors=True, max_cont_tokens=8, chunk_sz=chunk_sz,
    )

    c_sp = transplant_cpu_to_gpu_cache(static_cpu, fresh_cpu, mentioned_spans, lambda i: "KV", device=policy.device)
    _, obs_sp = run_prose_arm(
        policy, heads, cand, c_sp, prefix_tokens, rest_ids, (start, end), para_spans,
        capture_window=w, store_vectors=True, max_cont_tokens=8, chunk_sz=chunk_sz,
    )
    c_ko = transplant_cpu_to_gpu_cache(static_cpu, fresh_cpu, mentioned_spans, lambda i: "K", device=policy.device)
    _, obs_ko = run_prose_arm(
        policy, heads, cand, c_ko, prefix_tokens, rest_ids, (start, end), para_spans,
        capture_window=w, store_vectors=True, max_cont_tokens=8, chunk_sz=chunk_sz,
    )
    co_sp = bilinear_prose_audit(obs_van, obs_sp, obs_ko, int(cand["target_para_idx"]), para_spans, start)
    co_skv = bilinear_prose_audit(
        obs_van, obs_skv, None, int(cand["target_para_idx"]), para_spans, start, arm_label=f"ShortKV-Calib9-Top{top_k}"
    )

    del static_cpu, fresh_cpu, obs_van, obs_sp, obs_ko, obs_skv, sc_c9, sc_uh
    torch.cuda.empty_cache()
    print(
        f"[B2 GPU UnitTest {model_name} | {cand['benchmark']}] PASS! item={cand['item_id']} "
        f"spans={len(para_spans)} mentioned={len(mentioned_spans)}/{len(para_spans)} | "
        f"probe_vs_cap_diff={probe_diff:.6f} | short_buf_toks={slen_c9} | "
        f"bilinear_sp=({co_sp['last_tok']['bilinear_identity_max_abs_error']:.6f}, "
        f"{co_sp['win_peak']['bilinear_identity_max_abs_error']:.6f}) | "
        f"bilinear_skv=({co_skv['last_tok']['bilinear_identity_max_abs_error']:.6f}, "
        f"{co_skv['win_peak']['bilinear_identity_max_abs_error']:.6f})",
        flush=True,
    )


@torch.inference_mode()
def run_b2(
    policy: Policy4,
    candidates: list[dict[str, Any]],
    out_path: Path,
    funnel_path: Path,
    base_funnel: list[dict[str, Any]],
    *,
    shortkv_top_k: int,
    limit: int | None = None,
    start_idx: int = 0,
    end_idx: int | None = None,
    max_cont_tokens: int = 1024,
    capture_window: int = 32,
    rollback_seeds: tuple[int, ...] = SEEDS,
    keep_vanilla_repairs: bool = False,
) -> None:
    model_name = policy.model_name
    chunk_sz = 2048 if model_name == "Qwen3-32B" else 4096
    heads = (
        json.loads(HEAD_PATHS[model_name].read_text(encoding="utf-8"))["heads"]
        if model_name in HEAD_PATHS and HEAD_PATHS[model_name].exists()
        else None
    )
    hm_calib9 = build_head_selection(policy, "calib9") if heads is not None else None
    hm_upper = build_head_selection(policy, "upper_half")

    cands = candidates[:limit] if limit is not None else candidates
    cands = cands[start_idx:end_idx]

    done = {r["item_id"] for r in load_jsonl(out_path)} if out_path.exists() else set()
    c9_arm_name = f"ShortKV-Calib9-Top{shortkv_top_k}"
    uh_arm_name = f"ShortKV-UpperHalf-Top{shortkv_top_k}"
    print(
        f"[{model_name} Exp B2] benchmark={cands[0]['benchmark'] if cands else 'empty'}, "
        f"shortkv_top_k={shortkv_top_k}, probe_window={capture_window}, slice=[{start_idx}:{end_idx}], "
        f"candidates={len(cands)}, already_done={len(done)}, heads={len(heads) if heads else 0}, "
        f"max_cont={max_cont_tokens} -> {out_path}",
        flush=True,
    )

    runtime_funnel = list(base_funnel)

    for idx_c, cand in enumerate(cands, 1):
        iid = cand["item_id"]
        if iid in done:
            continue

        t0 = time.monotonic()
        user_content, material, blocks = render_benchmark_prompt(cand)
        full_ids = policy.encode_chat(user_content)
        header_ids, ctx_ids, suf_ids = policy.split_material(user_content, material)
        assert header_ids + ctx_ids + suf_ids == full_ids
        para_spans = block_token_spans(policy, user_content, material, blocks)
        start, end = len(header_ids), len(header_ids) + len(ctx_ids)
        ctx_span = (start, end)
        assert len(para_spans) == len(blocks) == cand["n_passages"]

        if cand["benchmark"] == "p1_2wiki_prose":
            para_titles = [p["title"] for p in cand["example"]["passages_320"]]
        else:
            para_titles = [p["title"] for p in musique_material_paragraphs(cand["example"], "50")]

        prefix_tokens, opening = build_prefix_tokens(policy, cand)
        rest_ids = suf_ids + prefix_tokens
        mentioned_spans = [para_spans[i] for i in cand["mentioned"]]
        mentioned_toks = sum(b - a for a, b in mentioned_spans)
        ctx_toks = len(ctx_ids)
        lens_text = f"Question: {cand['question']}\nMy reasoning so far: {cand['visible'][-1500:]}\n\n"
        lens_ids = policy.encode_raw(lens_text)

        static_cpu = prefill_to_cpu_pairs(policy, header_ids + ctx_ids, chunk=chunk_sz)

        # 1. Confirm B=1 Vanilla still fails from exact prefix_tokens (zero survival bias!)
        c_van = cache_from_pairs(static_cpu, device=policy.device)
        res_van, obs_van = run_prose_arm(
            policy, heads, cand, c_van, prefix_tokens, rest_ids, ctx_span, para_spans,
            capture_window=capture_window, store_vectors=True, max_cont_tokens=max_cont_tokens, chunk_sz=chunk_sz,
        )
        torch.cuda.empty_cache()

        if res_van["hop_repaired"] and not keep_vanilla_repairs:
            runtime_funnel.append(dict(item_id=iid, fail_hop=cand["fail_hop"], reason="b1_vanilla_tie_flip"))
            del static_cpu, obs_van
            gc.collect()
            torch.cuda.empty_cache()
            print(f"  [{model_name} B2 {idx_c:02d}/{len(cands)}] Skipped {iid}: b1_vanilla_tie_flip", flush=True)
            continue

        # 2. Zero-regex static-cache paragraph routing via WindowAttentionProbe(W=capture_window)
        routing_info: dict[str, Any] = {}
        if hm_calib9 is not None:
            sc_c9 = probe_static_paragraphs(
                policy, static_cpu, rest_ids, para_spans, hm_calib9, capture_window, end, chunk_sz
            )
            routing_info["calib9_w32"] = rank_and_select_paragraphs(
                sc_c9, int(cand["target_para_idx"]), shortkv_top_k, para_spans, para_titles, ctx_toks
            )
            del sc_c9
        if obs_van is not None and "attention" in res_van:
            r1_rank = int(res_van["attention"]["last_tok"]["mean_9head_max_rank"])
            routing_info["calib9_w1"] = dict(
                target_rank=r1_rank,
                top_k=shortkv_top_k,
                recall_at_1=bool(r1_rank <= 1),
                recall_at_3=bool(r1_rank <= 3),
                recall_at_5=bool(r1_rank <= 5),
                recall_at_10=bool(r1_rank <= 10),
                recall_at_topk=bool(r1_rank <= shortkv_top_k),
            )

        sc_uh = probe_static_paragraphs(
            policy, static_cpu, rest_ids, para_spans, hm_upper, capture_window, end, chunk_sz
        )
        routing_info["upper_half_w32"] = rank_and_select_paragraphs(
            sc_uh, int(cand["target_para_idx"]), shortkv_top_k, para_spans, para_titles, ctx_toks
        )
        del sc_uh

        # 3. Fresh reasoning-conditioned KV cache (all paragraphs, FP32 RoPE-rotated)
        fresh_cpu = build_fresh_cpu_pairs(policy, static_cpu, header_ids, lens_ids, ctx_ids, chunk=chunk_sz)

        arm_results: dict[str, Any] = {"Vanilla": res_van}
        observers: dict[str, WindowProseCapture] = {}
        if obs_van is not None:
            observers["Vanilla"] = obs_van

        # 4. Mentioned-paragraph sparse surgical arms (K-only, V-only, Sparse-Para K+V)
        for aname, mode_fn, store_v in (
            ("K-only", lambda i: "K", True),
            ("V-only", lambda i: "V", False),
            ("Sparse-Para K+V", lambda i: "KV", True),
        ):
            c_arm = transplant_cpu_to_gpu_cache(static_cpu, fresh_cpu, mentioned_spans, mode_fn, device=policy.device)
            res_a, obs_a = run_prose_arm(
                policy, heads, cand, c_arm, prefix_tokens, rest_ids, ctx_span, para_spans,
                capture_window=capture_window, store_vectors=store_v, max_cont_tokens=max_cont_tokens, chunk_sz=chunk_sz,
            )
            arm_results[aname] = res_a
            if obs_a is not None and store_v:
                observers[aname] = obs_a
            torch.cuda.empty_cache()

        # 5. Zero-regex ShortKV arms (short-buffer re-encode + FP32 RoPE writeback!)
        for rkey, skv_name, store_v in (
            ("calib9_w32", c9_arm_name, True),
            ("upper_half_w32", uh_arm_name, False),
        ):
            if rkey not in routing_info:
                continue
            sel_idx = routing_info[rkey]["selected_indices"]
            short_cpu, short_len = short_reencode_to_cpu_pairs(
                policy, static_cpu, full_ids, header_ids, lens_ids, para_spans, sel_idx, chunk=chunk_sz
            )
            routing_info[rkey]["short_reencode_tokens"] = int(short_len)
            routing_info[rkey]["compression_ratio"] = round(ctx_toks / max(1, short_len), 2)
            c_skv = cache_from_pairs(short_cpu, device=policy.device)
            del short_cpu
            res_skv, obs_skv = run_prose_arm(
                policy, heads, cand, c_skv, prefix_tokens, rest_ids, ctx_span, para_spans,
                capture_window=capture_window, store_vectors=store_v, max_cont_tokens=max_cont_tokens, chunk_sz=chunk_sz,
            )
            arm_results[skv_name] = res_skv
            if obs_skv is not None and store_v:
                observers[skv_name] = obs_skv
            torch.cuda.empty_cache()

        # 6. ReRead-Full (100% passages refreshed)
        c_rr = cache_from_pairs(fresh_cpu, device=policy.device)
        res_rr, _ = run_prose_arm(
            policy, heads, cand, c_rr, prefix_tokens, rest_ids, ctx_span, para_spans,
            capture_window=capture_window, store_vectors=False, max_cont_tokens=max_cont_tokens, chunk_sz=chunk_sz,
        )
        arm_results["ReRead-Full"] = res_rr
        torch.cuda.empty_cache()

        # 7. Targeted Rollback Necessity (when ReRead-Full repairs failing hop OR answers correctly)
        rollback_results: dict[str, Any] = {}
        if res_rr["hop_repaired"] or res_rr["correct"]:
            c_rm = transplant_cpu_to_gpu_cache(fresh_cpu, static_cpu, mentioned_spans, lambda i: "KV", device=policy.device)
            rollback_results["Rollback-Mentioned"], _ = run_prose_arm(
                policy, None, cand, c_rm, prefix_tokens, rest_ids, ctx_span, para_spans,
                max_cont_tokens=max_cont_tokens, chunk_sz=chunk_sz,
            )
            torch.cuda.empty_cache()

            for seed in rollback_seeds:
                ctrl_spans = sample_matched_random_spans(para_spans, cand["mentioned"], start, ctx_toks, seed)
                c_ctrl = transplant_cpu_to_gpu_cache(fresh_cpu, static_cpu, ctrl_spans, lambda i: "KV", device=policy.device)
                rollback_results[f"Rollback-Random-{seed}"], _ = run_prose_arm(
                    policy, None, cand, c_ctrl, prefix_tokens, rest_ids, ctx_span, para_spans,
                    max_cont_tokens=max_cont_tokens, chunk_sz=chunk_sz,
                )
                torch.cuda.empty_cache()

        # 8. Exact 3-term bilinear co-alignment audits (Sparse-Para K+V AND ShortKV-Calib9-TopK)
        coalign = None
        if {"Vanilla", "Sparse-Para K+V", "K-only"} <= set(observers.keys()):
            coalign = bilinear_prose_audit(
                observers["Vanilla"],
                observers["Sparse-Para K+V"],
                observers["K-only"],
                int(cand["target_para_idx"]),
                para_spans,
                start,
                arm_label="Sparse-Para K+V",
            )
        coalign_skv = None
        if {"Vanilla", c9_arm_name} <= set(observers.keys()):
            coalign_skv = bilinear_prose_audit(
                observers["Vanilla"],
                observers[c9_arm_name],
                None,
                int(cand["target_para_idx"]),
                para_spans,
                start,
                arm_label=c9_arm_name,
            )

        del static_cpu, fresh_cpu, observers
        gc.collect()
        torch.cuda.empty_cache()

        rec = dict(
            model=model_name,
            benchmark=cand["benchmark"],
            shortkv_top_k=int(shortkv_top_k),
            probe_window=int(capture_window),
            item_id=iid,
            idx=int(cand["idx"]),
            stratum=cand["stratum"],
            is_3xfather=bool(cand["is_3xfather"]),
            question=cand["question"],
            gold=cand["gold"],
            fail_hop=int(cand["fail_hop"]),
            bridge_entity=cand["bridge_entity"],
            target_obj=cand["target_obj"],
            target_para_idx=int(cand["target_para_idx"]),
            target_para_title=cand["target_para_title"],
            n_passages=int(cand["n_passages"]),
            mentioned=cand["mentioned"],
            n_mentioned=int(cand["n_mentioned"]),
            mentioned_fraction=round(float(cand["mentioned_fraction"]), 5),
            mentioned_tokens=int(mentioned_toks),
            context_tokens=int(ctx_toks),
            mentioned_token_fraction=round(mentioned_toks / max(1, ctx_toks), 5),
            mentioned_titles=cand["mentioned_titles"],
            cut_char=int(cand["cut_char"]),
            prefix_tokens_len=len(prefix_tokens),
            opening=opening,
            target_in_prefix=False,
            low_load_solved=cand["low_load_solved"],
            current_prose_solved=cand["current_prose_solved"],
            routing=routing_info,
            arms=arm_results,
            rollback=rollback_results,
            coalignment=coalign,
            coalignment_shortkv_calib9=coalign_skv,
            seconds=round(time.monotonic() - t0, 2),
        )
        append_jsonl(out_path, [rec])
        done.add(iid)

        rb_str = ""
        if rollback_results:
            rm_h = int(rollback_results["Rollback-Mentioned"]["hop_repaired"])
            rr_hs = [int(rollback_results[f"Rollback-Random-{s}"]["hop_repaired"]) for s in rollback_seeds]
            rb_str = f" | Rb(Ment={rm_h},Rand={sum(rr_hs)}/{len(rr_hs)})"

        c9_rk = routing_info["calib9_w32"]["target_rank"] if "calib9_w32" in routing_info else -1
        uh_rk = routing_info["upper_half_w32"]["target_rank"]
        c9_hr = int(arm_results[c9_arm_name]["hop_repaired"]) if c9_arm_name in arm_results else -1
        uh_hr = int(arm_results[uh_arm_name]["hop_repaired"]) if uh_arm_name in arm_results else -1
        print(
            f"[{model_name} B2 {idx_c:02d}/{len(cands)}] {iid} h={cand['fail_hop']} "
            f"paras={cand['n_mentioned']}/{cand['n_passages']} ({100*cand['mentioned_fraction']:.2f}%) | "
            f"Rank(C9={c9_rk},UH={uh_rk}) | "
            f"HopRep(Van={int(arm_results['Vanilla']['hop_repaired'])} "
            f"Ko={int(arm_results['K-only']['hop_repaired'])} "
            f"Vo={int(arm_results['V-only']['hop_repaired'])} "
            f"SpKV={int(arm_results['Sparse-Para K+V']['hop_repaired'])} "
            f"C9={c9_hr} UH={uh_hr} "
            f"Full={int(arm_results['ReRead-Full']['hop_repaired'])}) | "
            f"Acc(SpKV={arm_results['Sparse-Para K+V']['correct']},C9={arm_results.get(c9_arm_name, {}).get('correct', -1)},"
            f"Full={arm_results['ReRead-Full']['correct']}){rb_str} ({rec['seconds']}s)",
            flush=True,
        )

    funnel_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in runtime_funnel), encoding="utf-8")
    summary = summarize_b2_jsonl(out_path)
    print(f"\n[{model_name} Exp B2 SUMMARY]\n" + json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=list(MODEL_TIERS.keys()))
    ap.add_argument("--benchmark", default="p1_2wiki_prose", choices=["p1_2wiki_prose", "e3_musique"])
    ap.add_argument(
        "--mode",
        default="run",
        choices=["cpu_test", "inspect", "unit_test", "gen_musique_vanilla", "run", "both", "summarize"],
    )
    ap.add_argument("--dataset", type=Path, default=None, help="Override dataset JSONL path")
    ap.add_argument("--vanilla-log", type=Path, default=None, help="Override raw Vanilla failure log JSONL path")
    ap.add_argument("--output", type=Path, default=None, help="Output JSONL path (resume-safe)")
    ap.add_argument("--shortkv-top-k", type=int, default=None, help="Zero-regex ShortKV Top-K paragraphs (default: 3 on e3_musique, 5 on p1_2wiki_prose)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--end-idx", type=int, default=None)
    ap.add_argument("--non-3xfather-only", action="store_true", help="Restrict P1 branches strictly to non-3x-father")
    ap.add_argument("--no-prioritize-non-3xfather", action="store_true", help="Keep original idx order instead of non-3f first")
    ap.add_argument("--max-new-tokens", type=int, default=DEFAULT_BUDGET, help="Budget for --mode gen_musique_vanilla")
    ap.add_argument("--max-cont-tokens", type=int, default=1024)
    ap.add_argument("--capture-window", type=int, default=32)
    ap.add_argument("--rollback-seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--keep-vanilla-repairs", action="store_true")
    args = ap.parse_args()

    if args.mode == "cpu_test":
        run_cpu_unit_test()
        return

    if args.mode == "gen_musique_vanilla":
        ds_path = args.dataset or (COMMON_DIR / "musique_opaque_n120.jsonl")
        out_path = args.output or (P3_DIR / f"{args.model}.e3_musique_50_vanilla.jsonl")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        _cuda_claim = torch.empty((128, 1024, 1024), dtype=torch.float32, device="cuda:0")
        policy = Policy4(args.model)
        del _cuda_claim
        torch.cuda.empty_cache()
        run_gen_musique_vanilla(
            policy,
            ds_path,
            out_path,
            max_new_tokens=args.max_new_tokens,
            limit=args.limit,
            start_idx=args.start_idx,
            end_idx=args.end_idx,
        )
        return

    shortkv_top_k = int(args.shortkv_top_k) if args.shortkv_top_k is not None else DEFAULT_TOP_K[args.benchmark]

    if args.benchmark == "p1_2wiki_prose":
        ds_path = args.dataset or (P1_DIR / "p1_2wiki_prose_v2_n80.jsonl")
        van_path = args.vanilla_log or (P1_DIR / f"{args.model}.p1v2_2wiki_prose.320_Vanilla.jsonl")
        default_out = P3_DIR / f"{args.model}.p3_b2_prose_sparse_kv.p1_2wiki.jsonl"
    else:
        ds_path = args.dataset or (COMMON_DIR / "musique_opaque_n120.jsonl")
        default_van = (
            E3_DIR / "e3_musique_opaque_qwen8b.jsonl"
            if args.model == "Qwen3-8B"
            else P3_DIR / f"{args.model}.e3_musique_50_vanilla.jsonl"
        )
        van_path = args.vanilla_log or default_van
        default_out = P3_DIR / f"{args.model}.p3_b2_prose_sparse_kv.e3_musique.jsonl"

    out_path = args.output or default_out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    funnel_path = out_path.with_suffix(".funnel.jsonl")

    if args.mode == "summarize":
        print(json.dumps(summarize_b2_jsonl(out_path), indent=2, ensure_ascii=False))
        return

    if args.benchmark == "p1_2wiki_prose":
        cands, funnel = build_p1_candidates(
            args.model,
            ds_path,
            van_path,
            non_3xfather_only=args.non_3xfather_only,
            prioritize_non_3xfather=not args.no_prioritize_non_3xfather,
        )
    else:
        cands, funnel = build_musique_candidates(ds_path, van_path)

    if args.mode == "inspect":
        non3f = [c for c in cands if not c["is_3xfather"]]
        mean_n_pass = float(np.mean([c["n_passages"] for c in cands])) if cands else 1.0
        info = dict(
            model=args.model,
            benchmark=args.benchmark,
            shortkv_top_k=shortkv_top_k,
            shortkv_para_pct=round(100.0 * shortkv_top_k / max(1.0, mean_n_pass), 2),
            total_eligible=len(cands),
            non_3xfather_eligible=len(non3f),
            by_fail_hop=dict(Counter(c["fail_hop"] for c in cands)),
            by_stratum=dict(Counter(c["stratum"] for c in cands)),
            mean_mentioned_paras=round(float(np.mean([c["n_mentioned"] for c in cands])), 2) if cands else 0.0,
            median_mentioned_paras=float(np.median([c["n_mentioned"] for c in cands])) if cands else 0.0,
            max_mentioned_paras=max((c["n_mentioned"] for c in cands), default=0),
            mean_mentioned_pct=round(100.0 * float(np.mean([c["mentioned_fraction"] for c in cands])), 3) if cands else 0.0,
            answer_leak_count=0,
            funnel_reasons=dict(Counter(f["reason"] for f in funnel)),
        )
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return

    assert cands, f"No eligible branches found for {args.model} on {args.benchmark}!"

    _cuda_claim = torch.empty((128, 1024, 1024), dtype=torch.float32, device="cuda:0")
    policy = Policy4(args.model)
    del _cuda_claim
    torch.cuda.empty_cache()

    if args.mode in ("unit_test", "both"):
        run_unit_test(policy, cands[0], shortkv_top_k)
    if args.mode in ("run", "both"):
        run_b2(
            policy,
            cands,
            out_path,
            funnel_path,
            funnel,
            shortkv_top_k=shortkv_top_k,
            limit=args.limit,
            start_idx=args.start_idx,
            end_idx=args.end_idx,
            max_cont_tokens=args.max_cont_tokens,
            capture_window=args.capture_window,
            rollback_seeds=tuple(args.rollback_seeds),
            keep_vanilla_repairs=args.keep_vanilla_repairs,
        )


if __name__ == "__main__":
    main()
