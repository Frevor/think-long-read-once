"""Prompt, pieces, normalisation and scoring for wiki2_1120 items (no torch: imported by w2_eval.py, w2_parse.py,
w2_sum.py, build_w2.py). See PROTOCOL.md.

User message (question AFTER the material, as in GraphWalks / bench2):
    HEAD \n\n Facts:\n material \n\n Question: question \n\n INSTR
Closed-book items (material == ""): CB_HEAD \n\n Question: question \n\n CB_INSTR (no table at all).
The material C (what ReRead re-encodes) is exactly ex["material"]: one fact per line, "The <relation> of <subject> is
<value>." Z (ReRead) is train4k.Policy.zr unchanged: "Question: " + question + "\nMy reasoning so far: <last 1500 chars>".
Strict score (the "reward" field of the records): content of the LAST "Final Answer: [...]" equals the gold after norm().
The primary (lenient) score is answer_ok() on answer2() (also accepts a bare "Final Answer: X"); computed in w2_sum.py.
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
import unicodedata

FA = re.compile(r"Final Answer:?\**\s*:?\s*\[+([^\]\n]*)\]")
FA_BARE = re.compile(r"Final Answer:?\**\s*:?\s*([^\n\[]+)")

HEAD = ("You will be given a table of facts, one fact per line, and a question. Every fact has the form \"The "
        "<relation> of <subject> is <value>.\" Answer the question using only the facts in the table, even if you "
        "remember something different.")
INSTR = ("You should reason step by step. Each time you look up a fact in the table, write it on its own line, in the "
         "form\nFact: The <relation> of <subject> is <value>.\nThen return the answer in the very last line of your "
         "response. For example, if the answer were 12 May 1950, your response should end with:\n"
         "Final Answer: [12 May 1950]")
CB_HEAD = "Answer the following question."
CB_INSTR = ("You should reason step by step. Each time you use a fact, write it on its own line, in the form\n"
            "Fact: The <relation> of <subject> is <value>.\nThen return the answer in the very last line of your "
            "response. For example, if the answer were 12 May 1950, your response should end with:\n"
            "Final Answer: [12 May 1950]")

# relations used in the tables (2WikiMultiHopQA evidence relations) -> question wording ("Who" for persons)
PERSON_VALUED = {"director", "father", "mother", "spouse", "composer", "performer", "founder", "creator", "editor",
                 "producer", "child", "sibling", "presenter", "doctoral advisor", "teacher"}


def user_text(ex):
    if not ex["material"]:
        return "\n\n".join([CB_HEAD, "Question: " + ex["question"], CB_INSTR])
    return "\n\n".join([HEAD, "Facts:\n" + ex["material"], "Question: " + ex["question"], INSTR])


def prompt(tok, ex):
    return tok.apply_chat_template([{"role": "user", "content": user_text(ex)}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def pieces(tok, ex):
    """(S, C, Q) token lists as CotPolicy.pieces builds them: split the chat prompt at the material. Closed-book:
    C = [] and the split is at "Question:" (normal arm only; S + C + Q is the whole prompt either way)."""
    p = prompt(tok, ex)
    enc = lambda t: tok.encode(t, add_special_tokens=False)
    if not ex["material"]:
        i = p.index("Question: ")
        return enc(p[:i]), [], enc(p[i:])
    i = p.index(ex["material"])
    return enc(p[:i]), enc(ex["material"]), enc(p[i + len(ex["material"]):])


# ---------------------------------------------------------------- normalisation
def fold(s):
    """accent-fold + lowercase (keeps all characters' positions only approximately; use on whole strings)"""
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


def norm(s):
    s = fold(s or "")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if s.startswith("the "):
        s = s[4:]
    return s


MONTHS = {m: i + 1 for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                          "september", "october", "november", "december"])}
MONTHS.update({m[:3]: v for m, v in list(MONTHS.items())})
MONTHS["sept"] = 9


def parse_date(s):
    """(day, month, year) with None for missing parts, or None if s does not look like a date. Accepts
    '28 August 1921', 'August 28, 1921', '1921-08-28', 'August 1921', '1921', '28 Aug. 1921'."""
    t = fold(s or "").replace(",", " ").replace(".", " ")
    t = re.sub(r"(\d+)(st|nd|rd|th)\b", r"\1", t)
    m = re.fullmatch(r"\s*(\d{3,4})-(\d{1,2})-(\d{1,2})\s*", t)
    if m:
        return int(m.group(3)), int(m.group(2)), int(m.group(1))
    toks = t.split()
    if not toks or len(toks) > 4:
        return None
    d = mo = y = None
    for x in toks:
        if x in MONTHS and mo is None:
            mo = MONTHS[x]
        elif x.isdigit() and len(x) >= 3 and y is None:
            y = int(x)
        elif x.isdigit() and len(x) <= 2 and d is None:
            d = int(x)
        elif x in ("of", "on", "in", "the", "ad", "bc", "bce", "ce"):
            continue
        else:
            return None
    if y is None:
        return None
    return d, mo, y


def date_compatible(a, b):
    """both parsed dates; equal on every field present in both, years always present"""
    return a[2] == b[2] and all(x is None or y is None or x == y for x, y in zip(a[:2], b[:2]))


def value_match(claimed, true):
    """lenient consistency of a claimed value with the true value: 'ok' | 'bad' | 'unparsed'"""
    c, t = norm(claimed), norm(true)
    if not c:
        return "unparsed"
    if c == t:
        return "ok"
    dt = parse_date(true)
    if dt is not None:
        dc = parse_date(claimed)
        if dc is None:
            # e.g. "born in 1921 in Madrid": find a date-like span inside
            m = re.search(r"(\d{1,2}\s+[a-z]+\s+\d{3,4}|[a-z]+\s+\d{1,2}\s+\d{3,4}|[a-z]+\s+\d{3,4}|\d{3,4})",
                          c)
            dc = parse_date(m.group(1)) if m else None
        if dc is None:
            return "unparsed"
        return "ok" if date_compatible(dc, dt) else "bad"
    ct, tt = set(c.split()), set(t.split())
    if ct <= tt or tt <= ct:
        return "ok"
    return "bad"


def answer2(ans):
    """last bracketed 'Final Answer: [X]', else last bare 'Final Answer: X' (to the end of the line)"""
    m = FA.findall(ans or "")
    if m:
        return m[-1].strip()
    m = FA_BARE.findall(ans or "")
    if m:
        return m[-1].strip().strip("*").strip()
    return None


def answer_ok(pred, gold):
    """primary (lenient) correctness: normalised equality, compatible full dates, or the gold's tokens contained in the
    prediction (prediction at most 4 tokens longer than the gold)"""
    if pred is None:
        return 0
    p, g = norm(pred), norm(gold)
    if not p:
        return 0
    if p == g:
        return 1
    dg, dp = parse_date(gold), parse_date(pred)
    if dg is not None and dp is not None:
        return int(dg == dp)
    pt, gt = p.split(), g.split()
    if set(gt) <= set(pt) and len(pt) <= len(gt) + 4:
        return 1
    return 0


def parse(ans):
    m = FA.findall(ans or "")
    return m[-1] if m else None


def score(ex, ans):
    """strict: bracketed final answer, norm() equality"""
    p = parse(ans)
    return int(p is not None and norm(p) == norm(ex["gold"]))


def f1(ex, ans):
    p = norm(parse(ans) or "").split()
    g = norm(ex["gold"]).split()
    if not p or not g:
        return 0.0
    common = sum(min(p.count(w), g.count(w)) for w in set(g))
    if common == 0:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)
