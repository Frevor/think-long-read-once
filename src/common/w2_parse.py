"""Lookup parser for wiki2_1120 (PROTOCOL.md section 4). CPU only, no tokenizer.

judge(ex, text) -> (claims, meta). A claim is a (subject, relation, value) statement in the response about a known
entity: a table subject or a chain entity (aliases: the name without a trailing "(...)", and the part before the first
comma when it has >= 2 tokens; an alias shared by two names is dropped). Recognised forms (accent-folded, lowercase):
  A  "[the] <rel> of [the] [film] <subj> <copula> <value>"     copula: is / was / are / : / = / -> / - / (bold marks)
  B  "<subj>'s <rel> <copula> <value>"
  C  "<subj> was born on|in <value>", "died on|in", "was buried in|at", "was directed by", "married"
  D  "<subj> -> | : <rel> -> | : | = <value>"
Relation synonyms: see SYN. Not claims (skipped):
  - nested phrases: "<rel> of" preceded by "of [the]" or "'s" (e.g. "the mother of the father of X is Y" is a derived
    conclusion, not a row);
  - sentences ending with "?" (questions), or with a negation / hypothesis / search cue between the sentence start and
    the claim (not, no, n't, never, if, suppose, assume, would, whether, might, need/want to find, let's find, look for,
    search, check whether);
  - values starting with a negation or "unknown / not listed / not given / missing / none".
Value cut: at newline ; ? ! " (" ", and" " and " ", so" ", which" ", who" ", but" ", not" " because" " since" " so "
" therefore" " which" " who" " -> " "**" or a sentence-final period (not after a one-letter initial). If the cut value
is not consistent with the row it is retried up to the first comma (names such as "Edmund Butler, 11th Viscount ...").
Judgement of a claim whose (subject, relation) is a table row: w2_common.value_match lenient consistency;
  ok -> correct; bad -> read error (err=1), typed "other_row" (the value is another table entity) or "outside" (the value
  appears nowhere in the table); unparsed -> not counted.
  kind = "core" (row on the chain; hop = 1, 2, 3) or "dis" (distractor row).
(subject, relation) not in the table, subject a chain entity: kind = "absent"; cited = the sentence starts with "Fact:"
or mentions table / listed / given / according (claimed as read from the table -> fabricated); else unsupported.
Claims are de-duplicated per response on (subject, relation, normalised value); pos = character offset in the response.
meta["copy_lines"]: share of table lines whose sentence occurs verbatim (folded) in the response."""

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w2_common import fold, norm, value_match  # noqa: E402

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
    "alma mater": ["alma mater", "educated at"], "employer": ["employer"], "composer": ["composer"], "performer": ["performer"],
    "producer": ["producer"], "editor": ["editor"], "creator": ["creator"], "founder": ["founder", "founded by"],
    "publication date": ["publication date"], "country of origin": ["country of origin"], "country": ["country"],
    "award": ["award", "award received"], "publisher": ["publisher"], "inception": ["inception"],
    "child": ["child"], "sibling": ["sibling"], "occupation": ["occupation"], "presenter": ["presenter"],
    "manufacturer": ["manufacturer"], "doctoral advisor": ["doctoral advisor"],
    "teacher": ["teacher"], "record label": ["record label"],
}
CANON = {}
for k, vs in SYN.items():
    for v in vs:
        CANON[v] = k
REL_RE = "|".join(sorted(map(re.escape, CANON), key=len, reverse=True))
PAT_A = re.compile(r"(?:the\s+)?\b(" + REL_RE + r")\s+of\s+(?:the\s+)?(?:film\s+|movie\s+)?(?:\*\*)?$")
NESTED = re.compile(r"(?:\bof\s+(?:the\s+)?|'s\s+)$")
COP = re.compile(r"^(?:\*\*)?\s*(?:\)\s*)?(?:\s+is|\s+was|\s+are|\s+were|\s*:|\s*=|\s*->|\s*→|\s+-|\s+—|\s+–)\s*(?:\*\*)?\s*")
PAT_B = re.compile(r"^'s\s+(" + REL_RE + r")(?:\*\*)?(?:\s+is|\s+was|\s*:|\s*=|\s*->|\s*→)\s*(?:\*\*)?\s*")
PAT_C = re.compile(r"^\s+(?:was|is)\s+(born\s+on|born\s+in|buried\s+in|buried\s+at|directed\s+by|married\s+to)\s+|"
                   r"^\s+(died\s+on|died\s+in|married)\s+")
PAT_D = re.compile(r"^(?:\*\*)?\s*(?:->|→|\||:|—|–)\s*(?:the\s+)?(" + REL_RE + r")\s*(?:->|→|\||:|=|\s+is|\s+was)\s*(?:\*\*)?\s*")
CUE = re.compile(r"\b(not|no|never|neither|nor|none|if|suppose|assume|assuming|would|whether|might|"
                 r"(?:need|needs|want|have)\s+to\s+(?:find|determine|identify|look|check)|"
                 r"(?:let's|lets|let\s+us|we\s+will|we'll|i\s+will|i'll)\s+(?:find|look|determine|identify|search|check)|"
                 r"look\s+for|looking\s+for|search|searching|check\s+(?:if|whether))\b|n't\b")
NEG_VAL = re.compile(r"^(?:not\b|no\b|unknown|none\b|missing|n/a|neither)")
STOP = re.compile(r"\n|;|\?|!|\s\(|\s\[|,\s*and\s|\sand\s|,\s*so\s|,\s*which|,\s*who|,\s*whose|,\s*but\s|,\s*not\s|"
                  r"\sbut\s|\sbecause|\ssince\s|\sso\s|\stherefore|\swhich\s|\swho\s|\swhose\s|\s->|\s→|\*\*|\"|"
                  r"(?<!\b[a-z])\.(?:\s|$)|\sfrom\s+the\s+table|\saccording|\sin\s+the\s+table")
CITE = re.compile(r"^\s*(?:[-*\d.)\s]*)\s*(?:\*\*)?\s*fact\b|\btable\b|\blisted\b|\bgiven\b|\baccording\b")


def folded_with_map(text):
    out, mp = [], []
    for i, ch in enumerate(text):
        f = fold(ch)
        out.append(f)
        mp.extend([i] * len(f))
    return "".join(out), mp


def sent_start(t, a):
    base = max(t.rfind("\n", 0, a), t.rfind("? ", 0, a), t.rfind("! ", 0, a)) + 1
    last = base
    for m in re.finditer(r"(?<!\b[a-z])\.\s", t[base:a]):
        last = base + m.end()
    return last


def sent_end_q(t, b):
    m = re.search(r"\n|(?<!\b[a-z])[.!?](?:\s|$)", t[b:])
    return m is not None and t[b + m.start()] == "?"


def cut_value(t, i):
    m = STOP.search(t, i)
    v = t[i:m.start() if m else len(t)].strip(" *:'`")
    return v


def build_aliases(names):
    al = {}
    for n in names:
        f = fold(n)
        cand = {f, fold(re.sub(r"\s*\([^)]*\)\s*$", "", n))}
        if "," in n and len(n.split(",")[0].split()) >= 2:
            cand.add(fold(n.split(",")[0]))
        for c in cand:
            c = c.strip()
            if len(c) >= 3:
                al.setdefault(c, set()).add(n)
    out = {}
    for a, ns in al.items():
        exact = [n for n in ns if fold(n).strip() == a]
        if len(ns) == 1:
            out[a] = next(iter(ns))
        elif len(exact) == 1:          # an alias that is some name's full form belongs to that name
            out[a] = exact[0]
    return out


def judge(ex, text, rows=None, *, with_value_pos=False):
    """rows: the table to check against (default ex["rows"]; closed-book: the chain itself)"""
    rows = [tuple(r) for r in (rows if rows is not None else ex["rows"])]
    chain = [tuple(t) for t in ex["chain"]]
    table = {(s, r): o for s, r, o in rows}
    core = {t[:2]: k + 1 for k, t in enumerate(chain) if table.get(t[:2]) == t[2]}
    ents_chain = {x for t in chain for x in (t[0], t[2])}
    names = {s for s, _, _ in rows} | ents_chain
    in_table_vals = {norm(x) for s, r, o in rows for x in (s, o)}
    t, mp = folded_with_map(text or "")
    al = build_aliases(names)
    # subject occurrences, longest alias first, no overlaps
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
            mc = COP.match(t[b:])
            if not mc or NESTED.search(before):
                continue                      # nested phrase, or "<rel> of X" without a value: no claim about X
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
                    rel = {"born on": "date of birth", "died on": "date of death", "buried in": "place of burial",
                           "buried at": "place of burial", "directed by": "director", "married to": "spouse",
                           "married": "spouse"}.get(verb)
                    if verb in ("born in", "died in"):
                        rel = ("date of " if datey else "place of ") + verb.split()[0].replace("born", "birth").replace("died", "death")
        if rel is None:
            continue
        s0 = sent_start(t, start)
        if CUE.search(t[s0:start]) or sent_end_q(t, vstart):
            continue
        v_full = cut_value(t, vstart)
        if not v_full or NEG_VAL.match(v_full):
            continue
        sentence = t[s0:vstart + len(v_full)]
        o0 = mp[min(s0, len(mp) - 1)]
        o1 = mp[min(vstart + len(v_full), len(mp) - 1)]
        rec = {"subj": subj, "rel": rel, "value": v_full, "pos": mp[min(start, len(mp) - 1)],
               "ctx": text[max(0, o0 - 200):o1 + 120]}
        if with_value_pos:
            rec["value_pos"] = mp[vstart]
        if (subj, rel) in table:
            true = table[(subj, rel)]
            vm = value_match(v_full, true)
            if vm == "bad" and "," in v_full and norm(v_full) not in in_table_vals:
                v2, rest = v_full.split(",", 1)
                if (re.match(r"\s*(?:the|a|an|his|her|their|whose|who|which|born|as|from|per|i\.e|that|this)\b", rest)
                        and value_match(v2, true) == "ok"):
                    vm, v_full = "ok", v2
            if vm == "unparsed":
                continue
            rec.update(kind="core" if (subj, rel) in core else "dis", hop=core.get((subj, rel), 0), true=true,
                       err=int(vm == "bad"))
            if rec["err"]:
                rec["etype"] = "other_row" if norm(v_full) in in_table_vals else "outside"
        elif subj in ents_chain:
            rec.update(kind="absent", hop=0, true=None, err=None, cited=bool(CITE.search(sentence)),
                       val_in_table=norm(v_full) in in_table_vals)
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
