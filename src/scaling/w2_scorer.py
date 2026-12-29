"""Self-contained 2Wiki single-question scorer, patched w2_parse_clean (with ^wait\\b fix),
and backtracking/self-doubt counters for src/scaling.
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


import re
import unicodedata
from typing import Any

# ---------------------------------------------------------------------------
# Single-question 2Wiki prompt templates (matching add/wiki2_1120/w2_common.py)
# ---------------------------------------------------------------------------

HEAD_SINGLE = (
    'You will be given a table of facts, one fact per line, and a question. Every fact has the form "The '
    '<relation> of <subject> is <value>." Answer the question using only the facts in the table, even if you '
    "remember something different."
)
INSTR_SINGLE = (
    "You should reason step by step. Each time you look up a fact in the table, write it on its own line, in the "
    "form\nFact: The <relation> of <subject> is <value>.\nThen return the answer in the very last line of your "
    "response. For example, if the answer were 12 May 1950, your response should end with:\n"
    "Final Answer: [12 May 1950]"
)


def single_user_text(material: str, question: str, question_first: bool = False) -> str:
    if question_first:
        return "\n\n".join([HEAD_SINGLE, "Question: " + question, "Facts:\n" + material, INSTR_SINGLE])
    return "\n\n".join([HEAD_SINGLE, "Facts:\n" + material, "Question: " + question, INSTR_SINGLE])


# ---------------------------------------------------------------------------
# Normalisation & answer matching (exact w2_common.py semantics)
# ---------------------------------------------------------------------------

FA = re.compile(r"Final Answer:?\**\s*:?\s*\[+([^\]\n]*)\]")
FA_BARE = re.compile(r"Final Answer:?\**\s*:?\s*([^\n\[]+)")
ANS_1 = re.compile(r"(?:^|\n)[\s>*#-]*\**\s*Answer(?:\s+1)?\s*\**\s*:\s*\**\s*([^\n]*)", re.I)


def fold(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


def norm(s: str | None) -> str:
    s = fold(s or "")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if s.startswith("the "):
        s = s[4:]
    return s


MONTHS = {
    m: i + 1
    for i, m in enumerate(
        [
            "january", "february", "march", "april", "may", "june",
            "july", "august", "september", "october", "november", "december",
        ]
    )
}
MONTHS.update({m[:3]: v for m, v in list(MONTHS.items())})
MONTHS["sept"] = 9


def parse_date(s: str) -> tuple[int | None, int | None, int] | None:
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


def date_compatible(a: tuple[int | None, int | None, int], b: tuple[int | None, int | None, int]) -> bool:
    return a[2] == b[2] and all(x is None or y is None or x == y for x, y in zip(a[:2], b[:2]))


def value_match(claimed: str, true: str) -> str:
    c, t = norm(claimed), norm(true)
    if not c:
        return "unparsed"
    if c == t:
        return "ok"
    dt = parse_date(true)
    if dt is not None:
        dc = parse_date(claimed)
        if dc is None:
            m = re.search(
                r"(\d{1,2}\s+[a-z]+\s+\d{3,4}|[a-z]+\s+\d{1,2}\s+\d{3,4}|[a-z]+\s+\d{3,4}|\d{3,4})",
                c,
            )
            dc = parse_date(m.group(1)) if m else None
        if dc is None:
            return "unparsed"
        return "ok" if date_compatible(dc, dt) else "bad"
    ct, tt = set(c.split()), set(t.split())
    if ct <= tt or tt <= ct:
        return "ok"
    return "bad"


def extract_single_answer(text: str | None) -> str | None:
    if not text:
        return None
    m = FA.findall(text)
    if m:
        val = m[-1].replace("**", "").strip().rstrip(".").strip()
        if val:
            return val
    m = FA_BARE.findall(text)
    if m:
        val = m[-1].replace("**", "").strip().strip("[]").strip().rstrip(".").strip()
        if val:
            return val
    m = list(ANS_1.finditer(text))
    if m:
        val = m[-1].group(1).replace("**", "").strip().strip("[]").strip().rstrip(".").strip()
        if val:
            return val
    return None


def answer_ok(pred: str | None, gold: str) -> int:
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


# ---------------------------------------------------------------------------
# Clean 2Wiki Lookup Parser (w2_parse_clean.py + ^wait\b patch from Audit #9)
# ---------------------------------------------------------------------------

SYN = {
    "director": ["director", "directed by"], "father": ["father"], "mother": ["mother"],
    "spouse": ["spouse", "wife", "husband", "consort"],
    "date of birth": ["date of birth", "birth date", "birthdate", "born on"],
    "date of death": ["date of death", "death date"],
    "place of birth": ["place of birth", "birthplace", "birth place"],
    "place of death": ["place of death", "death place"],
    "place of burial": ["place of burial", "burial place"],
    "cause of death": ["cause of death"],
    "country of citizenship": ["country of citizenship", "citizenship", "nationality"],
    "alma mater": ["alma mater", "educated at"], "employer": ["employer"], "composer": ["composer"],
    "performer": ["performer"], "producer": ["producer"], "editor": ["editor"], "creator": ["creator"],
    "founder": ["founder", "founded by"], "publication date": ["publication date"],
    "country of origin": ["country of origin"], "country": ["country"],
    "award": ["award", "award received"], "publisher": ["publisher"], "inception": ["inception"],
    "child": ["child"], "sibling": ["sibling"], "occupation": ["occupation"], "presenter": ["presenter"],
    "manufacturer": ["manufacturer"], "doctoral advisor": ["doctoral advisor"],
    "teacher": ["teacher"], "record label": ["record label"],
}
CANON: dict[str, str] = {}
for _k, _vs in SYN.items():
    for _v in _vs:
        CANON[_v] = _k
REL_RE = "|".join(sorted(map(re.escape, CANON), key=len, reverse=True))
PAT_A = re.compile(r"(?:the\s+)?\b(" + REL_RE + r")\s+of\s+(?:the\s+)?(?:film\s+|movie\s+)?(?:\*\*)?$")
NESTED = re.compile(r"(?:\bof\s+(?:the\s+)?|'s\s+)$")
COP_CLEAN = re.compile(
    r"^(?:\*\*)?\s*(?:\)\s*)?(?:\s+(?:is|was|are|were)\b|\s*:|\s*=|\s*->|\s*→|\s+-|\s+—|\s+–)\s*(?:\*\*)?\s*"
)
PAT_B = re.compile(r"^'s\s+(" + REL_RE + r")(?:\*\*)?(?:\s+is|\s+was|\s*:|\s*=|\s*->|\s*→)\s*(?:\*\*)?\s*")
PAT_C = re.compile(
    r"^\s+(?:was|is)\s+(born\s+on|born\s+in|buried\s+in|buried\s+at|directed\s+by|married\s+to)\s+|"
    r"^\s+(died\s+on|died\s+in|married)\s+"
)
PAT_D = re.compile(
    r"^(?:\*\*)?\s*(?:->|→|\||:|—|–)\s*(?:the\s+)?(" + REL_RE + r")\s*(?:->|→|\||:|=|\s+is|\s+was)\s*(?:\*\*)?\s*"
)
CUE = re.compile(
    r"\b(not|no|never|neither|nor|none|if|suppose|assume|assuming|would|whether|might|"
    r"(?:need|needs|want|have)\s+to\s+(?:find|determine|identify|look|check)|"
    r"(?:let's|lets|let\s+us|we\s+will|we'll|i\s+will|i'll)\s+(?:find|look|determine|identify|search|check)|"
    r"look\s+for|looking\s+for|search|searching|check\s+(?:if|whether))\b|n't\b"
)
# Includes ^wait\b patch from Audit #9 (filters "wait, the fact is incomplete" / "wait, the table does not...")
NEG_VAL_CLEAN = re.compile(
    r"^(?:"
    r"wait\b|"
    r"not\b|no\b|n't\b|unknown\b|none\b|missing\b|n/a\b|neither\b|unclear\b|"
    r"needed\b|required\b|mentioned\b|given\b|listed\b|stated\b|shown\b|found\b|"
    r"provided\b|specified\b|described\b|indicated\b|"
    r"someone\b|somebody\b|anyone\b|nobody\b|something\b|"
    r"himself\b|herself\b|themselves\b|itself\b|"
    r"the\s+one\b|"
    r"(?:his|her|their)\s+(?:father|mother|spouse|wife|husband|son|daughter|child|parent|brother|sister)\b|"
    r"fact(?:\s*:|\s*$)|(?:a|the)\s+fact\b|"
    r"i\s+(?:can't|cannot|don't|need|will|would|am|have)\b|"
    r"[a-z](?:\.|\s|$)"
    r")"
)
STOP_CLEAN = re.compile(
    r"\n|;|\?|!|\s\(|\s\[|,\s*and\s|\sand\s|,\s*so\s|,\s*which|,\s*who|,\s*whose|,\s*but\s|,\s*not\s|"
    r"\sbut\s|\sbecause|\ssince\s|\sso\s|\stherefore|\swhich\s|\swho\s|\swhose\s|\s->|\s→|\*\*|\"|"
    r"(?<!\b[a-z])\.(?:\s|$)|"
    r"\.(?=\s+(?:now\b|the\b|that\b|this\b|let\b|we\b|then\b|so\b|next\b|looking\b|check\b))|"
    r"\sfrom\s+the\s+table|\saccording|\sin\s+the\s+table"
)
CITE = re.compile(r"^\s*(?:[-*\d.)\s]*)\s*(?:\*\*)?\s*fact\b|\btable\b|\blisted\b|\bgiven\b|\baccording\b")


def folded_with_map(text: str) -> tuple[str, list[int]]:
    out, mp = [], []
    for i, ch in enumerate(text):
        f = fold(ch)
        out.append(f)
        mp.extend([i] * len(f))
    return "".join(out), mp


def sent_start(t: str, a: int) -> int:
    base = max(t.rfind("\n", 0, a), t.rfind("? ", 0, a), t.rfind("! ", 0, a)) + 1
    last = base
    for m in re.finditer(r"(?<!\b[a-z])\.\s", t[base:a]):
        last = base + m.end()
    return last


def sent_end_q(t: str, b: int) -> bool:
    m = re.search(r"\n|(?<!\b[a-z])[.!?](?:\s|$)", t[b:])
    return m is not None and t[b + m.start()] == "?"


def cut_value_clean(t: str, i: int) -> str:
    m = STOP_CLEAN.search(t, i)
    return t[i : m.start() if m else len(t)].strip(" *:'`,")


def build_aliases(names: set[str]) -> dict[str, str]:
    al: dict[str, set[str]] = {}
    for n in names:
        f = fold(n)
        cand = {f, fold(re.sub(r"\s*\([^)]*\)\s*$", "", n))}
        if "," in n and len(n.split(",")[0].split()) >= 2:
            cand.add(fold(n.split(",")[0]))
        for c in cand:
            c = c.strip()
            if len(c) >= 3:
                al.setdefault(c, set()).add(n)
    out: dict[str, str] = {}
    for a, ns in al.items():
        exact = [n for n in ns if fold(n).strip() == a]
        if len(ns) == 1:
            out[a] = next(iter(ns))
        elif len(exact) == 1:
            out[a] = exact[0]
    return out


def judge_single_clean(
    rows_raw: list[list[str] | tuple[str, str, str]],
    chain_raw: list[list[str] | tuple[str, str, str]],
    text: str,
    *,
    with_value_pos: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = [tuple(r) for r in rows_raw]
    chain = [tuple(t) for t in chain_raw]
    table = {(s, r): o for s, r, o in rows}
    core = {t[:2]: k + 1 for k, t in enumerate(chain) if table.get(t[:2]) == t[2]}
    ents_chain = {x for t in chain for x in (t[0], t[2])}
    names = {s for s, _, _ in rows} | ents_chain
    in_table_vals = {norm(x) for s, r, o in rows for x in (s, o)}
    t, mp = folded_with_map(text or "")
    al = build_aliases(names)
    occ, taken = [], [False] * (len(t) + 1)
    for a in sorted(al, key=len, reverse=True):
        for m in re.finditer(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", t):
            if any(taken[m.start() : m.end()]):
                continue
            for j in range(m.start(), m.end()):
                taken[j] = True
            occ.append((m.start(), m.end(), al[a]))
    occ.sort()
    claims, seen = [], set()
    for a, b, subj in occ:
        rel, vstart, start = None, None, a
        pre = t[max(0, a - 80) : a]
        m = PAT_A.search(pre)
        if m:
            before = pre[: m.start()]
            mc = COP_CLEAN.match(t[b:])
            if not mc or NESTED.search(before):
                continue
            rel, vstart, start = CANON[m.group(1)], b + mc.end(), a - len(pre) + m.start()
        if rel is None:
            post = t[b : b + 120]
            for pat in (PAT_B, PAT_D):
                m = pat.match(post)
                if m:
                    rel, vstart = CANON[m.group(1)], b + m.end()
                    break
            if rel is None:
                m = PAT_C.match(post)
                if m:
                    verb = re.sub(r"\s+", " ", m.group(1) or m.group(2))
                    vstart = b + m.end()
                    nxt = t[vstart : vstart + 40]
                    datey = bool(
                        re.match(r"\s*(?:\d|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d)", nxt)
                    )
                    rel = {
                        "born on": "date of birth", "died on": "date of death",
                        "buried in": "place of burial", "buried at": "place of burial",
                        "directed by": "director", "married to": "spouse", "married": "spouse",
                    }.get(verb)
                    if verb in ("born in", "died in"):
                        rel = ("date of " if datey else "place of ") + verb.split()[0].replace("born", "birth").replace(
                            "died", "death"
                        )
        if rel is None:
            continue
        s0 = sent_start(t, start)
        if CUE.search(t[s0:start]) or sent_end_q(t, vstart):
            continue
        v_full = cut_value_clean(t, vstart)
        if not v_full or NEG_VAL_CLEAN.match(v_full):
            continue
        sentence = t[s0 : vstart + len(v_full)]
        o0 = mp[min(s0, len(mp) - 1)] if mp else 0
        o1 = mp[min(vstart + len(v_full), len(mp) - 1)] if mp else 0
        rec: dict[str, Any] = {
            "subj": subj,
            "rel": rel,
            "value": v_full,
            "pos": mp[min(start, len(mp) - 1)] if mp else 0,
            "ctx": text[max(0, o0 - 200) : o1 + 120],
        }
        if with_value_pos:
            rec["value_pos"] = mp[min(vstart, len(mp) - 1)] if mp else 0
        if (subj, rel) in table:
            true = table[(subj, rel)]
            vm = value_match(v_full, true)
            if vm == "bad" and "," in v_full and norm(v_full) not in in_table_vals:
                v2, rest = v_full.split(",", 1)
                if (
                    (
                        re.match(
                            r"\s*(?:the|a|an|his|her|their|whose|who|which|born|as|from|per|i\.e|that|this|then)\b",
                            rest,
                        )
                        or re.match(r"\s*" + re.escape(v2.strip()) + r"'s\s+", rest)
                    )
                    and len(v2.strip()) >= 3
                    and value_match(v2, true) == "ok"
                ):
                    vm, v_full = "ok", v2
            if vm == "unparsed":
                continue
            rec.update(
                kind="core" if (subj, rel) in core else "dis",
                hop=core.get((subj, rel), 0),
                true=true,
                err=int(vm == "bad"),
            )
            if rec["err"]:
                rec["etype"] = "other_row" if norm(v_full) in in_table_vals else "outside"
        elif subj in ents_chain:
            rec.update(
                kind="absent",
                hop=0,
                true=None,
                err=None,
                cited=bool(CITE.search(sentence)),
                val_in_table=norm(v_full) in in_table_vals,
            )
        else:
            continue
        key = (subj, rel, norm(rec["value"]))
        if key in seen:
            continue
        seen.add(key)
        claims.append(rec)
    lines = [fold(f"The {r} of {s} is {o}") for s, r, o in rows]
    meta = {"copy_lines": sum(l in t for l in lines) / max(1, len(lines))}
    return claims, meta


# ---------------------------------------------------------------------------
# Self-doubt / backtracking regexes (matching token_efficiency_probe)
# ---------------------------------------------------------------------------

CORE_BACKTRACK_TERMS = [
    r"\bno,?\s+wait\b",
    r"\boh,?\s+wait\b",
    r"\bwait(?:\s+a\s+(?:minute|second|sec|moment))?\b",
    r"\bhold\s+on\b",
    r"\bhmm+\b",
    r"\bactually\b",
    r"\bdouble[- ]?check(?:ing|ed)?\b",
    r"\bre[- ]?check(?:ing|ed)?\b",
    r"\bre[- ]?read(?:ing)?\b",
    r"\blet\s+me\s+(?:double[- ]?check|re[- ]?check|check\s+again|check|verify|re[- ]?read|reread|look\s+again|confirm)\b",
    r"\blet(?:'s| us)\s+(?:double[- ]?check|re[- ]?check|check\s+again|verify|re[- ]?read|reread|look\s+again)\b",
    r"\bcheck\s+again\b",
    r"\blook\s+again\b",
    r"\bread\s+again\b",
    r"\bgo\s+back\b",
]
CORE_BACKTRACK_RE = re.compile("(?:" + "|".join(CORE_BACKTRACK_TERMS) + ")", re.IGNORECASE)

PURE_DOUBT_TERMS = [
    r"\bno,?\s+wait\b",
    r"\boh,?\s+wait\b",
    r"\bwait(?:\s+a\s+(?:minute|second|sec|moment))?\b",
    r"\bhold\s+on\b",
    r"\bhmm+\b",
    r"\bactually\b",
    r"\bdouble[- ]?check(?:ing|ed)?\b",
    r"\bre[- ]?check(?:ing|ed)?\b",
    r"\bre[- ]?read(?:ing)?\b",
    r"\bcheck\s+again\b",
    r"\blook\s+again\b",
    r"\bread\s+again\b",
    r"\bgo\s+back\b",
    r"\blet\s+me\s+(?:double[- ]?check|re[- ]?check|check\s+again|verify|re[- ]?read|reread|look\s+again)\b",
    r"\bmistake\b",
    r"\bconfused\b",
    r"\bnot\s+sure\b",
    r"\bdoesn(?:'t| not)\s+match\b",
    r"\bcan(?:'t|not)\s+find\b",
    r"\bcouldn(?:'t| not)\s+find\b",
    r"\bdidn(?:'t| not)\s+find\b",
    r"\bdon(?:'t| not)\s+see\b",
]
PURE_DOUBT_RE = re.compile("(?:" + "|".join(PURE_DOUBT_TERMS) + ")", re.IGNORECASE)


def doubt_stats(thinking: str, thinking_tokens: int) -> dict[str, Any]:
    core_bt = len(CORE_BACKTRACK_RE.findall(thinking or ""))
    pure_doubt = len(PURE_DOUBT_RE.findall(thinking or ""))
    denom = max(1, thinking_tokens) / 1000.0
    return {
        "core_bt": core_bt,
        "pure_doubt": pure_doubt,
        "core_bt_per_1k": core_bt / denom,
        "pure_doubt_per_1k": pure_doubt / denom,
    }


def summarize_claims(claims: list[dict[str, Any]]) -> dict[str, Any]:
    core_h1 = [c for c in claims if c.get("kind") == "core" and c.get("hop") == 1]
    core_h2p = [c for c in claims if c.get("kind") == "core" and (c.get("hop") or 0) >= 2]
    # Per-hop first claim (earliest position) for canonical lookup error rate
    by_hop: dict[int, dict[str, Any]] = {}
    for c in sorted(claims, key=lambda x: x.get("pos", 0)):
        if c.get("kind") == "core" and c.get("hop") in (1, 2, 3):
            if c["hop"] not in by_hop:
                by_hop[c["hop"]] = c
    h2p_first = [by_hop[h] for h in (2, 3) if h in by_hop]
    return {
        "n_claims_h1": len(core_h1),
        "n_err_h1": sum(int(c["err"]) for c in core_h1),
        "n_claims_h2p": len(core_h2p),
        "n_err_h2p": sum(int(c["err"]) for c in core_h2p),
        "n_first_h2p": len(h2p_first),
        "n_first_err_h2p": sum(int(c["err"]) for c in h2p_first),
        "h1_err": int(by_hop[1]["err"]) if 1 in by_hop else None,
        "h2_err": int(by_hop[2]["err"]) if 2 in by_hop else None,
        "h3_err": int(by_hop[3]["err"]) if 3 in by_hop else None,
    }
