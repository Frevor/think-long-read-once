"""Prompt, pieces and per-question scoring for the wiki2_1120 v2 pre-smoke (K questions on one fact table; see
PROTOCOL_v2.md). No torch. Imports normalisation / matching from w2_common (v1, unchanged).

User message (questions AFTER the material):
    HEAD \n\n Facts:\n material \n\n Questions:\n question \n\n INSTR
ex["question"] = the numbered questions "1. Who is ...?\n2. ...", so ReRead's Z (train4k.Policy.zr, unchanged) is
"Question: 1. Who ...?\n2. ...\nMy reasoning so far: <last 1500 chars>".
Per-question answers (preds()):
  1. the text after the LAST "Final Answer:" up to the end of that line, square brackets and ** removed, split on ";";
     if it has exactly K non-empty parts, part k is the prediction for question k;
  2. otherwise (no Final Answer line, wrong number of parts) and for any empty part: the last "Answer k: X" line.
Per-question correctness: w2_common.answer_ok (lenient, as v1). Strict (the records' "reward"): the last
"Final Answer: [...]" WITH brackets has exactly K parts and part k equals gold k after norm(); reward = share of the
K questions that are strictly correct.
"""

# Ensure sibling `src/*` modules resolve cleanly when invoked from repository root
from pathlib import Path as _SrcPath
import sys as _src_sys
_SRC_ROOT = _SrcPath(__file__).resolve().parents[1]
for _sub in ("common", "theory", "scaling", "kv_surgery", "prose_and_shortkv"):
    _cand = _SRC_ROOT / _sub
    if _cand.is_dir() and str(_cand) not in _src_sys.path:
        _src_sys.path.insert(0, str(_cand))

import re

from w2_common import answer_ok, norm  # noqa: F401  (re-exported for w2v2_sum)

K_DEFAULT = 8
HEAD = ("You will be given a table of facts, one fact per line, and {k} questions. Every fact has the form \"The "
        "<relation> of <subject> is <value>.\" Answer every question using only the facts in the table, even if you "
        "remember something different.")
# fictional example answers (not placeholders, not real entities; checked against every gold in build_w2v2.py)
EXAMPLE = ["12 May 1950", "Port Talvin", "Edwin Harrow", "Mirela Castavan", "Oskar Venndel", "Bellmoor Abbey",
           "3 March 1702", "Ilsa Corrent"]
INSTR = ("Answer the questions one at a time, in order, reasoning step by step. Each time you look up a fact in the "
         "table, write it on its own line, in the form\nFact: The <relation> of <subject> is <value>.\nWhen you have "
         "finished question k, write its answer on its own line as \"Answer k: <answer>\". After the last question, "
         "return all {k} answers, in order and separated by semicolons, in the very last line of your response. For "
         "example, if the answers were {ex}, your response should end with:\nFinal Answer: [{exl}]")


def instr(k):
    ex = EXAMPLE[:k]
    return INSTR.format(k=k, ex=", ".join(ex[:-1]) + " and " + ex[-1], exl="; ".join(ex))


def user_text(ex):
    k = len(ex["golds"])
    return "\n\n".join([HEAD.format(k=k), "Facts:\n" + ex["material"], "Questions:\n" + ex["question"], instr(k)])


def prompt(tok, ex):
    return tok.apply_chat_template([{"role": "user", "content": user_text(ex)}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def pieces(tok, ex):
    p = prompt(tok, ex)
    enc = lambda t: tok.encode(t, add_special_tokens=False)
    i = p.index(ex["material"])
    return enc(p[:i]), enc(ex["material"]), enc(p[i + len(ex["material"]):])


FA_LINE = re.compile(r"Final Answer\**\s*:?\**\s*:?\s*([^\n]*)")
ANS_K = re.compile(r"(?:^|\n)[\s>*#-]*\**\s*Answer\s*(\d+)\s*\**\s*:\s*\**\s*([^\n]*)", re.I)


def _clean(x):
    return x.replace("**", "").strip().strip("[]").strip().rstrip(".").strip()


def final_parts(text):
    m = FA_LINE.findall(text or "")
    if not m:
        return None, False
    line = m[-1]
    br = "[" in line
    line = line.replace("**", "").replace("[", "").replace("]", "")
    return [p.strip().rstrip(".").strip() for p in line.split(";")], br


def preds(text, k):
    """list of k predictions (None = none found) and the source of each ('final' | 'answer_k' | None)"""
    parts, _ = final_parts(text)
    per = {}
    for m in ANS_K.finditer(text or ""):
        per[int(m.group(1))] = _clean(m.group(2))
    out, src = [], []
    use_final = parts is not None and len(parts) == k
    for i in range(k):
        if use_final and parts[i]:
            out.append(parts[i]); src.append("final")
        elif per.get(i + 1):
            out.append(per[i + 1]); src.append("answer_k")
        else:
            out.append(None); src.append(None)
    return out, src


def score(ex, ans):
    """strict: bracketed last Final Answer with exactly K parts; share of parts equal to gold after norm()"""
    k = len(ex["golds"])
    m = FA_LINE.findall(ans or "")
    if not m or "[" not in m[-1]:
        return 0.0
    parts = [p.strip() for p in m[-1].replace("**", "").replace("[", "").replace("]", "").split(";")]
    if len(parts) != k:
        return 0.0
    return sum(norm(p) == norm(g) for p, g in zip(parts, ex["golds"])) / k


def f1(ex, ans):
    """mean token F1 over the K questions (predictions from preds())"""
    k = len(ex["golds"])
    ps, _ = preds(ans, k)
    tot = 0.0
    for p, g in zip(ps, ex["golds"]):
        p, g = norm(p or "").split(), norm(g).split()
        if not p or not g:
            continue
        common = sum(min(p.count(w), g.count(w)) for w in set(g))
        if common:
            pr, rc = common / len(p), common / len(g)
            tot += 2 * pr * rc / (pr + rc)
    return tot / k
