"""Exp E3-8B: Bridge-Opaque Sequential 3hop1/4hop1 MuSiQue (n=120) on Qwen3-8B (RTX 4090 24GB).

Arms (max_new_tokens=4096, T=0 greedy, Transformers/SDPA BF16):
  - 10_Vanilla
  - 50_Vanilla
  - 50_Question-First  (Question placed before Paragraphs)
  - 50_Question-Only   (ReRead every 128 tok with Question lens)
  - 50_Current-Table   (ReRead every 128 tok with Question + last 1500 chars reasoning trace lens)
  - 50_NoWait          (optional; suppresses reflection trigger tokens inside <think>)

Computes EM, Token-F1, Contain, hop-by-hop recall & citation accuracy, and BCU <think>/doubt stats.
Supports incremental JSONL resume checkpoints and 2-item smoke tests.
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
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
E2_DIR = HERE.parent / "scaling"
if str(E2_DIR) not in sys.path:
    sys.path.insert(0, str(E2_DIR))

from gpu_preflight import check_gpus  # noqa: E402
from singleq_runner import (  # noqa: E402
    DEFAULT_MODEL,
    REREAD_INTERVAL,
    SingleQPolicy,
    prefill_ids,
    read_jsonl,
    reread_lowmem,
)
from w2_scorer import doubt_stats  # noqa: E402

BUDGET = 4096

ALL_MODES: tuple[tuple[str, str, str], ...] = (
    ("10_Vanilla", "10", "Vanilla"),
    ("50_Vanilla", "50", "Vanilla"),
    ("50_Question-First", "50", "Question-First"),
    ("50_Question-Only", "50", "Question-Only"),
    ("50_Current-Table", "50", "Current-Table"),
    ("50_NoWait", "50", "NoWait"),
)

PROMPT = (
    "Use the paragraphs to answer the question. Rely on the given text. "
    "In your reasoning, report each evidence lookup on its own line as "
    "'Step N [paragraph ID]: short answer to the lookup', numbering steps in dependency order. "
    "Return your answer on a separate line as 'Final Answer: short answer'."
)
STEP_RE = re.compile(r"(?im)^\s*(?:[-*]\s*)?\**Step\s+(\d+)\s*\[(?:paragraph\s*)?(\d+)\]\**\s*:\s*\**(.+?)\**\s*$")
FINAL_RE = re.compile(r"(?im)^\s*(?:[-*]\s*)?\**Final Answer\**\s*:\s*\**(.+?)\**\s*$")


def words(s: str | None) -> str:
    return " ".join(re.findall(r"\w+", (s or "").casefold()))


def material_paragraphs(ex: dict[str, Any], level: str) -> list[dict[str, Any]]:
    paras = ex["paragraphs"]
    if level == "50":
        return paras
    return [p for p in paras if p.get("is_supporting") or p.get("low")]


def render_paragraphs(ex: dict[str, Any], level: str) -> str:
    return "\n\n".join(
        f"[Paragraph {p['label']}] {p['title']}\n{p['paragraph_text']}"
        for p in material_paragraphs(ex, level)
    )


def build_prompt(policy: SingleQPolicy, ex: dict[str, Any], level: str, arm: str) -> tuple[str, str]:
    raw = render_paragraphs(ex, level)
    if arm == "Question-First":
        content = f"Question: {ex['question']}\n\nParagraphs:\n{raw}\n\n{PROMPT}"
    else:
        content = f"Paragraphs:\n{raw}\n\nQuestion: {ex['question']}\n\n{PROMPT}"
    rendered = policy.tok.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    return raw, rendered


def token_f1(pred: str, gold: str) -> float:
    p = words(pred).split()
    g = words(gold).split()
    if not p or not g:
        return 0.0
    common = sum(min(p.count(w), g.count(w)) for w in set(g))
    if common == 0:
        return 0.0
    prec = common / len(p)
    rec = common / len(g)
    return 2.0 * prec * rec / (prec + rec)


def score_musique(ex: dict[str, Any], trace: str, answer: str, level: str) -> dict[str, Any]:
    paras = material_paragraphs(ex, level)
    supported = {int(p["step"]): int(p["label"]) for p in paras if p.get("is_supporting") and p.get("step") is not None}
    paragraph_ids = {int(p["label"]) for p in paras}
    decomp = ex.get("decomp") or ex.get("question_decomposition") or []

    steps: dict[str, dict[str, Any]] = {}
    for block in (trace, answer):
        for ev in STEP_RE.finditer(block):
            num = int(ev.group(1))
            src = int(ev.group(2))
            val = ev.group(3).strip()
            if num in supported and str(num) not in steps and 1 <= num <= len(decomp):
                expected = decomp[num - 1]["answer"]
                actual = words(val)
                target = words(expected)
                err = bool(target) and (f" {target} " not in f" {actual} ")
                steps[str(num)] = {
                    "entered": True,
                    "readable": bool(actual) and (src in paragraph_ids),
                    "error": err,
                    "wrong_citation": src != supported[num],
                    "value": val,
                    "source": src,
                    "gold_source": supported[num],
                    "gold_answer": expected,
                }

    # Hop-by-hop recall (whether step answer was found accurately in step line OR trace)
    n_hops = len(decomp)
    hop_recall: dict[str, bool] = {}
    hop_correct_step: dict[str, bool] = {}
    full_trace_words = f" {words(trace + ' ' + answer)} "
    for h in range(1, n_hops + 1):
        gold_h = words(decomp[h - 1]["answer"])
        hop_recall[str(h)] = bool(gold_h) and (f" {gold_h} " in full_trace_words)
        st = steps.get(str(h))
        hop_correct_step[str(h)] = bool(st is not None and not st["error"])

    values = FINAL_RE.findall(answer) or FINAL_RE.findall(trace)
    final = values[-1].strip() if values else answer.strip()
    aliases = [ex["answer"], *(ex.get("aliases") or ex.get("answer_aliases") or [])]
    aliases = [a for a in aliases if a]

    cand_w = words(final)
    em = any(cand_w == words(a) for a in aliases)
    f1 = max((token_f1(final, a) for a in aliases), default=0.0)
    contain = any(
        bool(words(a)) and (f" {words(a)} " in f" {cand_w} ")
        for a in aliases
    )

    return {
        "em": bool(em),
        "correct": bool(em),
        "token_f1": round(f1, 6),
        "contain": bool(contain),
        "answer": final,
        "lookups": steps,
        "hop_recall": hop_recall,
        "hop_correct_step": hop_correct_step,
        "n_hops": n_hops,
    }


@torch.inference_mode()
def run_one(
    policy: SingleQPolicy,
    ex: dict[str, Any],
    mode_name: str,
    level: str,
    arm: str,
    budget: int = BUDGET,
    reread_interval: int = REREAD_INTERVAL,
) -> dict[str, Any]:
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats(policy.device)

    raw, rendered = build_prompt(policy, ex, level, arm)
    is_reread = arm in ("Question-Only", "Current-Table")
    is_nowait = arm == "NoWait"

    if is_reread:
        h, c, suf = policy.split_material(rendered, raw)
        full_ids = h + c + suf
        header_ids = policy.tensor(h)
        context_ids = policy.tensor(c)
        suffix_after_mat = suf
        question_lens = policy.encode("Question: " + ex["question"] + "\n\n")
    else:
        full_ids = policy.encode(rendered)
        header_ids = context_ids = suffix_after_mat = question_lens = None

    out, cache = prefill_ids(policy.model, policy.tensor(full_ids), cache=None, pos0=0, chunk_size=policy.prefill_chunk)
    logits = out.logits[:, -1]

    notes: list[int] = []
    events: list[dict[str, Any]] = []
    in_think = True
    prev_tok: int | None = None
    prompt_len = len(full_ids)

    while len(notes) < budget:
        step_logits = logits
        if is_nowait and in_think:
            step_logits = policy._apply_nowait(step_logits, prev_tok)

        tok_id = int(step_logits.argmax(dim=-1).item())
        if tok_id in policy.eos:
            break
        notes.append(tok_id)
        prev_tok = tok_id
        if tok_id == policy.close_id:
            in_think = False

        n = len(notes)
        if n == budget:
            break

        if is_reread and n % reread_interval == 0 and in_think:
            if arm == "Question-Only":
                lens = question_lens
            else:
                thought = policy.decode(notes).removeprefix("<think>")[-1500:]
                lens = policy.encode(f"Question: {ex['question']}\nMy reasoning so far: {thought}\n\n")
            cache, logits = reread_lowmem(
                policy.model,
                cache,
                header_ids,
                policy.tensor(lens),
                context_ids,
                policy.tensor(suffix_after_mat + notes),
                chunk_size=policy.prefill_chunk,
            )
            events.append(dict(after=n, lens_tokens=len(lens), replay_tokens=len(suffix_after_mat) + n))
        else:
            out, cache = prefill_ids(policy.model, policy.tensor([tok_id]), cache=cache, pos0=prompt_len + n - 1, chunk_size=0)
            logits = out.logits[:, -1]

    peak_gb = torch.cuda.max_memory_allocated(policy.device) / (1024 ** 3)
    secs = time.monotonic() - t0
    del cache

    opening = policy.encode("<think>\n")
    if notes[: len(opening)] == opening:
        begin = len(opening)
    elif notes and notes[0] == policy.open_id:
        begin = 1
    else:
        begin = 0
    closed = policy.close_id in notes
    end = notes.index(policy.close_id) if closed else len(notes)
    trace = policy.decode(notes[begin:end])
    answer_txt = policy.decode(notes[end + 1 :]) if closed else ""

    sc = score_musique(ex, trace, answer_txt, level)
    ds = doubt_stats(trace, end - begin)

    return {
        "id": ex["id"],
        "final_hop_title": ex.get("final_hop_title"),
        "hop1_title": ex.get("hop1_title"),
        "mode": mode_name,
        "level": level,
        "arm": arm,
        "hop_type": ex.get("hop_type") or f"{sc['n_hops']}hop",
        "gold": ex["answer"],
        "prompt_sha256": hashlib.sha256(json.dumps(full_ids, separators=(",", ":")).encode()).hexdigest(),
        "prompt_tokens": prompt_len,
        "thinking_tokens": end - begin,
        "total_generated_tokens": len(notes),
        "thought_closed": closed,
        "truncated": len(notes) == budget,
        "seconds": round(secs, 2),
        "peak_vram_gb": round(peak_gb, 3),
        "rereads": events,
        "thinking": trace,
        "answer_text": answer_txt,
        "generated": notes,
        "budget": budget,
        "backend": "Transformers/SDPA",
        "dtype": str(policy.dtype),
        "greedy": True,
        **sc,
        **ds,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="Path to musique_opaque_n120.jsonl")
    p.add_argument("--output", type=Path, required=True, help="Output JSONL path (incremental resume)")
    p.add_argument(
        "--modes",
        nargs="+",
        default=[m[0] for m in ALL_MODES],
        choices=[m[0] for m in ALL_MODES],
    )
    p.add_argument("--model", type=str, default=DEFAULT_MODEL)
    p.add_argument("--budget", type=int, default=BUDGET)
    p.add_argument("--reread-interval", type=int, default=REREAD_INTERVAL)
    p.add_argument("--max-items", type=int, default=0)
    p.add_argument("--gpu", type=str, default=None)
    args = p.parse_args()

    if args.gpu is not None:
        req = [int(x) for x in args.gpu.split(",") if x.strip()]
        chosen = check_gpus(req, max_own=4, max_idle_mib=200)
        print(f"[gpu_preflight] Verified idle GPU(s): {chosen}", flush=True)

    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False

    policy = SingleQPolicy(model_path=args.model, dtype=torch.bfloat16, prefill_chunk=4096)
    cases = read_jsonl(args.input)
    if args.max_items > 0:
        cases = cases[: args.max_items]

    mode_map = {m[0]: (m[1], m[2]) for m in ALL_MODES}
    selected_modes = [(name, *mode_map[name]) for name in args.modes]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    done: set[tuple[str, str]] = set()
    if args.output.exists():
        for r in read_jsonl(args.output):
            done.add((r["id"], r["mode"]))

    print(f"[E3-8B] Loaded {len(cases)} items x {len(selected_modes)} modes ({len(done)} done) -> {args.output}", flush=True)

    with args.output.open("a", buffering=1, encoding="utf-8") as stream:
        for mode_name, level, arm in selected_modes:
            for idx, ex in enumerate(cases):
                if (ex["id"], mode_name) in done:
                    continue
                rec = run_one(policy, ex, mode_name, level, arm, budget=args.budget, reread_interval=args.reread_interval)
                stream.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
                done.add((ex["id"], mode_name))
                print(
                    f"  [{mode_name}] {idx + 1}/{len(cases)} {ex['id']} em={int(rec['em'])} f1={rec['token_f1']:.2f} "
                    f"cont={int(rec['contain'])} tok={rec['thinking_tokens']} trunc={int(rec['truncated'])} "
                    f"rr={len(rec['rereads'])} vram={rec['peak_vram_gb']:.2f}G {rec['seconds']:.1f}s",
                    flush=True,
                )

    print(f"[E3-8B] ALL DONE -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
