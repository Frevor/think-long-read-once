"""Upgraded 2Wiki lookup parser filtering meta-language planning false positives.

Preserves the exact structure and matching semantics of add/wiki2_1120/w2_parse.py
while fixing three general grammatical failure modes observed on official Qwen3 models:
  1. Copula word boundary: `is|was|are|were` requires a trailing word boundary so
     contractions like `isn't listed` are not split as `is` + `n't listed`.
  2. Meta-language planning / placeholder values (NEG_VAL_CLEAN): excludes non-entity
     planning predicates (`needed`, `required`, `mentioned...`, `given...`, `listed...`),
     indefinite/reflexive/relational pronouns (`someone`, `himself`, `the one`, `his father`),
     and meta-nouns/placeholders (`fact`, `a fact`, single-letter algebraic variables `x.`).
  3. Sentence-final Roman numeral period & comma-joined chain summaries: prevents single-letter
     Roman numeral `I.` followed by a new clause (`Now,`, `The `, `That`, `Let `, etc.) from
     swallowing the next sentence, and allows comma-joined summaries whose leading clause
     already matches the ground-truth entity.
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
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (ROOT / "add/wiki2_1120", ROOT / "src/theory"):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from w2_common import fold, norm, value_match
from w2_parse import (
    CANON,
    CITE,
    CUE,
    NESTED,
    PAT_A,
    PAT_B,
    PAT_C,
    PAT_D,
    SYN,
    build_aliases,
    folded_with_map,
    sent_end_q,
    sent_start,
)

# 1. Word-bounded copula so "isn't" / "wasn't" are not matched as "is" + "n't".
COP_CLEAN = re.compile(
    r"^(?:\*\*)?\s*(?:\)\s*)?(?:\s+(?:is|was|are|were)\b|\s*:|\s*=|\s*->|\s*→|\s+-|\s+—|\s+–)\s*(?:\*\*)?\s*"
)

# 2. Transparent, principled non-entity meta-language / planning / placeholder values.
NEG_VAL_CLEAN = re.compile(
    r"^(?:"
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

# 3. Stop cut: preserve initials like "John F. Kennedy", but stop at sentence-final "I."
#    followed by sentence-initial discourse cues ("Now,", "The ", "That", "This", "Let ", "We ", "Then ", "So ").
STOP_CLEAN = re.compile(
    r"\n|;|\?|!|\s\(|\s\[|,\s*and\s|\sand\s|,\s*so\s|,\s*which|,\s*who|,\s*whose|,\s*but\s|,\s*not\s|"
    r"\sbut\s|\sbecause|\ssince\s|\sso\s|\stherefore|\swhich\s|\swho\s|\swhose\s|\s->|\s→|\*\*|\"|"
    r"(?<!\b[a-z])\.(?:\s|$)|"
    r"\.(?=\s+(?:now\b|the\b|that\b|this\b|let\b|we\b|then\b|so\b|next\b|looking\b|check\b))|"
    r"\sfrom\s+the\s+table|\saccording|\sin\s+the\s+table"
)


def cut_value_clean(t, i):
    m = STOP_CLEAN.search(t, i)
    return t[i:m.start() if m else len(t)].strip(" *:'`,")


def is_meta_value(value):
    """Check whether a raw extracted claim value matches the clean meta-language filter."""
    return not value or bool(NEG_VAL_CLEAN.match(value.strip().lower()))


def judge_v1_clean(ex, text, rows=None, *, with_value_pos=False):
    rows = [tuple(r) for r in (rows if rows is not None else ex["rows"])]
    chain = [tuple(t) for t in ex["chain"]]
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
            if any(taken[m.start():m.end()]):
                continue
            for j in range(m.start(), m.end()):
                taken[j] = True
            occ.append((m.start(), m.end(), al[a]))
    occ.sort()
    claims, seen = [], set()
    for a, b, subj in occ:
        rel, vstart, start = None, None, a
        pre = t[max(0, a - 80):a]
        m = PAT_A.search(pre)
        if m:
            before = pre[:m.start()]
            mc = COP_CLEAN.match(t[b:])
            if not mc or NESTED.search(before):
                continue
            rel, vstart, start = CANON[m.group(1)], b + mc.end(), a - len(pre) + m.start()
        if rel is None:
            post = t[b:b + 120]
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
                    nxt = t[vstart:vstart + 40]
                    datey = bool(re.match(r"\s*(?:\d|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d)", nxt))
                    rel = {
                        "born on": "date of birth", "died on": "date of death",
                        "buried in": "place of burial", "buried at": "place of burial",
                        "directed by": "director", "married to": "spouse", "married": "spouse",
                    }.get(verb)
                    if verb in ("born in", "died in"):
                        rel = ("date of " if datey else "place of ") + verb.split()[0].replace("born", "birth").replace("died", "death")
        if rel is None:
            continue
        s0 = sent_start(t, start)
        if CUE.search(t[s0:start]) or sent_end_q(t, vstart):
            continue
        v_full = cut_value_clean(t, vstart)
        if not v_full or NEG_VAL_CLEAN.match(v_full):
            continue
        sentence = t[s0:vstart + len(v_full)]
        o0 = mp[min(s0, len(mp) - 1)]
        o1 = mp[min(vstart + len(v_full), len(mp) - 1)]
        rec = {
            "subj": subj, "rel": rel, "value": v_full,
            "pos": mp[min(start, len(mp) - 1)],
            "ctx": text[max(0, o0 - 200):o1 + 120],
        }
        if with_value_pos:
            rec["value_pos"] = mp[vstart]
        if (subj, rel) in table:
            true = table[(subj, rel)]
            vm = value_match(v_full, true)
            if vm == "bad" and "," in v_full and norm(v_full) not in in_table_vals:
                v2, rest = v_full.split(",", 1)
                if (
                    (
                        re.match(r"\s*(?:the|a|an|his|her|their|whose|who|which|born|as|from|per|i\.e|that|this|then)\b", rest)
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
                kind="absent", hop=0, true=None, err=None,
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


def judge_clean(ex, text, *, with_value_pos=False):
    """Multi-chain wrapper mirroring w2v2_parse.judge."""
    chains = [[tuple(t) for t in ch] for ch in ex["chains"]]
    flat = [t for ch in chains for t in ch]
    ent2q = {}
    for q, ch in enumerate(chains):
        for t in ch:
            ent2q[t[0]] = q
            ent2q[t[2]] = q
    claims, meta = judge_v1_clean({"rows": ex["rows"], "chain": flat}, text, with_value_pos=with_value_pos)
    for c in claims:
        if c["kind"] == "core":
            k = c["hop"]
            c["q"], c["hop"] = (k - 1) // 3, (k - 1) % 3 + 1
        elif c["kind"] == "absent":
            c["q"] = ent2q.get(c["subj"])
        else:
            c["q"] = None
    return claims, meta
