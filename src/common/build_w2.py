"""Build the wiki2_1120 pre-smoke items from 2WikiMultiHopQA dev evidence triples (PROTOCOL.md section 2). CPU only.
Reads the parquet with pandas only (no dataset code is executed). Run with python -I from a directory other than dl/:
  python -I build_w2.py --dev dl/dev.parquet --tok ../../models/Qwen3-4B --out data
Writes data/w2_{S,M,L}.jsonl (16 items each, nested; random selection, <= 3 per final relation), data/w2_CB.jsonl (closed-book: the same 16 questions, no table),
data/smoke_w2_L.jsonl (2 items), data/cand_rest.jsonl (unused candidate chains, for the formal 96-item set).

Chain = 2Wiki seed (compositional / inference, 2 evidence triples e1=(S,r1,X), e2=(X,r2,P), P = the 2Wiki answer,
r2 person-valued) + one extension triple e3=(P,r3,V) taken from another dev item's evidence, P matched by exact string.
Question: "Who/What is the r3 of the r2 of the r1 of S?" Gold = V. Facts render as "The r of s is o."
Inert distractors: other dev evidence triples whose subject and object share no name (after accent folding, case,
and stripping a trailing "(...)") with any chain entity; at most one row per (subject, relation)."""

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
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from w2_common import PERSON_VALUED, norm, user_text, prompt  # noqa: E402

SEED = 112011
SIZES = {"S": 60, "M": 120, "L": 250}
N_ITEMS = 16
# relation names whose literal form reads badly in "The <relation> of <subject> is <value>." get a noun form
DISPLAY = {"educated at": "alma mater", "founded by": "founder", "award received": "award", "student of": "teacher"}
DROP_REL = {"has part"}             # "The has part of X" has no clean noun form; such triples are not used at all
HOP2_REL = {"director", "father", "mother", "spouse", "composer", "performer", "founder", "creator", "editor",
            "producer"}            # hop-2 value must be a person (it is the subject of hop 3)
BAD_REL = {"child", "sibling"}      # many-valued kinship, never on a chain
EXT_REL = {"father", "mother", "spouse", "date of birth", "date of death", "place of birth", "place of death",
           "place of burial", "cause of death", "country of citizenship", "alma mater", "employer"}
FILM_R1 = {"director", "composer", "performer", "producer", "editor", "creator", "founder"}
KIN_R1 = {"father", "mother", "spouse"}


def strip_par(x):
    return re.sub(r"\s*\([^)]*\)\s*$", "", x)


def keys(x):
    return {norm(x), norm(strip_par(x))} - {""}


def safe_name(n):
    """bridge name used for the exact-string link: at least two tokens and not 'Name + regnal numeral' only"""
    return len(n.split()) >= 2 and not re.fullmatch(r"\S+ [IVXL]+", n)


def ok_str(x):
    """renderable: non-empty, one line, no ' is ' inside (the solver splits a row at the first ' is ')"""
    return bool(x) and x == x.strip() and "\n" not in x and " is " not in f" {x} "


def render(t):
    return f"The {t[1]} of {t[0]} is {t[2]}."


def question(chain):
    r1, r2, r3 = (t[1] for t in chain)
    wh = "Who" if r3 in PERSON_VALUED else "What"
    return f"{wh} is the {r3} of the {r2} of the {r1} of {chain[0][0]}?"


def parse_rows(material, rels):
    pat = re.compile(r"^The (" + "|".join(sorted(map(re.escape, rels), key=len, reverse=True)) + r") of (.+?) is (.+)\.$")
    rows = []
    for line in material.split("\n"):
        m = pat.match(line)
        assert m, line
        rows.append((m.group(2), m.group(1), m.group(3)))
    return rows


def solve(material, rels, head, path):
    """follow path (relations) from head on the rendered table; every lookup must hit exactly one row"""
    rows = parse_rows(material, rels)
    idx = defaultdict(list)
    for i, (s, r, o) in enumerate(rows):
        idx[(s, r)].append(i)
    assert all(len(v) == 1 for v in idx.values()), "duplicate (subject, relation)"
    cur, hit = head, []
    for r in path:
        i = idx[(cur, r)]
        assert len(i) == 1, (cur, r)
        hit.append(i[0])
        cur = rows[i[0]][2]
    return cur, hit, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--out", default=str(HERE / "data"))
    a = ap.parse_args()
    import pandas as pd
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok)
    d = pd.read_parquet(a.dev)
    recs = [dict(id=r["_id"], type=r["type"], q=r["question"], ans=r["answer"],
                 ev=[[t[0], DISPLAY.get(t[1], t[1]), t[2]] for t in json.loads(r["evidences"])])
            for _, r in d.iterrows()]
    # ---------------- pool of evidence triples
    pool, src = [], {}
    for r in recs:
        for t in r["ev"]:
            t = tuple(t)
            if t[1] in DROP_REL:
                continue
            if t not in src:
                src[t] = r["id"]
                pool.append(t)
    bysub = defaultdict(list)
    for t in pool:
        bysub[t[0]].append(t)
    nval = Counter((s, r) for s, r, o in pool)
    rels = sorted({t[1] for t in pool})
    print("dev items", len(recs), "pool triples", len(pool), "relations", len(rels))
    # ---------------- chains
    cands, seen = [], set()
    stat = Counter()
    for r in recs:
        if r["type"] not in ("compositional", "inference"):
            continue
        ev = [tuple(t) for t in r["ev"]]
        if any(t[1] in DROP_REL for t in ev):
            continue
        if len(ev) != 2 or ev[0][2] != ev[1][0]:
            stat["not_2chain"] += 1
            continue
        e1, e2 = ev
        if norm(e2[2]) != norm(r["ans"]):
            stat["answer_mismatch"] += 1
            continue
        if e1[1] in BAD_REL or e2[1] not in HOP2_REL:
            stat["rel"] += 1
            continue
        P = e2[2]
        if not safe_name(P) or P not in bysub:
            stat["no_link"] += 1
            continue
        names = {e1[0], e1[2], e2[2]}
        exts = [t for t in bysub[P] if t[1] in EXT_REL and nval[(P, t[1])] == 1 and t[2] not in names
                and not (keys(t[2]) & set().union(*map(keys, names)))]
        if not exts:
            stat["no_ext"] += 1
            continue
        if not all(ok_str(x) for t in ev for x in (t[0], t[2])):
            stat["bad_str"] += 1
            continue
        for e3 in sorted(exts):
            if not ok_str(e3[2]):
                continue
            chain = (e1, e2, e3)
            if chain in seen:
                continue
            seen.add(chain)
            st = "film" if e1[1] in FILM_R1 else "kin" if e1[1] in KIN_R1 else "other"
            cands.append(dict(src_id=r["id"], type=r["type"], q2wiki=r["q"], gold_2wiki=r["ans"], chain=chain,
                              stratum=st, ext_src=src[e3]))
    print("chain stats", dict(stat), "candidates", len(cands), Counter(c["stratum"] for c in cands),
          Counter(c["chain"][2][1] for c in cands))
    # ---------------- selection: one chain per seed question, per head and per bridge person, <= 3 items per r3
    # (not stratified: only 15 film-headed chains exist, see PROTOCOL 2.2)
    rng = random.Random(SEED)
    rng.shuffle(cands)
    pick, used_q, used_e, r3c = [], set(), set(), Counter()
    for c in cands:
        if len(pick) == N_ITEMS:
            break
        h, p, r3 = c["chain"][0][0], c["chain"][1][2], c["chain"][2][1]
        if c["src_id"] in used_q or h in used_e or p in used_e or r3c[r3] >= 3:
            continue
        pick.append(c); used_q.add(c["src_id"]); used_e |= {h, p}; r3c[r3] += 1
    assert len(pick) == N_ITEMS, len(pick)
    rest = [c for c in cands if c["src_id"] not in used_q]
    # ---------------- tables
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = {m: [] for m in SIZES}
    for n, c in enumerate(pick):
        chain = [tuple(t) for t in c["chain"]]
        ents = set().union(*[keys(x) for t in chain for x in (t[0], t[2])])
        drng = random.Random(SEED * 1000 + n)
        cand = [t for t in pool if t not in chain and t[1] not in ("", None)
                and not (keys(t[0]) & ents) and not (keys(t[2]) & ents)
                and ok_str(t[0]) and ok_str(t[2]) and t[0] != t[2]
                and not any('"' in x or x.endswith(".") for x in (t[0], t[2]))]   # tidy rows: no stray quotes / ".." 
        drng.shuffle(cand)
        dis, sr = [], {(norm(t[0]), t[1]) for t in chain}
        for t in cand:
            k = (norm(t[0]), t[1])
            if k in sr:
                continue
            sr.add(k)
            dis.append(t)
            if len(dis) == SIZES["L"] - 3:
                break
        L = chain + dis
        drng.shuffle(L)
        dL = [t for t in L if t not in chain]
        keepM = set(drng.sample(dL, SIZES["M"] - 3))
        M = [t for t in L if t in chain or t in keepM]
        dM = [t for t in M if t not in chain]
        keepS = set(drng.sample(dM, SIZES["S"] - 3))
        S = [t for t in M if t in chain or t in keepS]
        q = question(chain)
        for m, rows in (("S", S), ("M", M), ("L", L)):
            assert len(rows) == SIZES[m]
            material = "\n".join(map(render, rows))
            gold, hit, parsed = solve(material, rels, chain[0][0], [t[1] for t in chain])
            assert parsed == rows, "render does not round-trip"
            assert gold == chain[2][2] and norm(chain[1][2]) == norm(c["gold_2wiki"])
            assert [rows[i] for i in hit] == chain
            for i, t in enumerate(rows):         # chain names appear on core rows only
                if i not in hit:
                    assert not (keys(t[0]) & ents) and not (keys(t[2]) & ents)
            ex = dict(bench="w2", id=f"w2_{n:02d}", src_id=c["src_id"], type=c["type"], stratum=c["stratum"],
                      ext_src=c["ext_src"], q2wiki=c["q2wiki"], gold_2wiki=c["gold_2wiki"], msize=m, m=len(rows),
                      question=q, gold=gold, chain=chain, core=hit, rows=rows, material=material)
            ex["n_tok"] = len(tok.encode(material, add_special_tokens=False))
            ex["n_tok_prompt"] = len(tok.encode(prompt(tok, ex), add_special_tokens=False))
            files[m].append(ex)
    # nesting: S subsequence of M subsequence of L, core order identical
    for i in range(N_ITEMS):
        s, mm, l = (files[k][i]["rows"] for k in "SML")
        it = iter(mm); assert all(x in it for x in s)
        it = iter(l); assert all(x in it for x in mm)
        assert [s[j] for j in files["S"][i]["core"]] == [l[j] for j in files["L"][i]["core"]]
    for m, xs in files.items():
        with open(out / f"w2_{m}.jsonl", "w", encoding="utf-8") as f:
            for ex in xs:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        print(m, "n_tok", min(x["n_tok"] for x in xs), max(x["n_tok"] for x in xs),
              "prompt", max(x["n_tok_prompt"] for x in xs))
    with open(out / "w2_CB.jsonl", "w", encoding="utf-8") as f:
        for ex in files["S"]:
            cb = {k: v for k, v in ex.items() if k not in ("rows", "core")}
            cb.update(material="", msize="CB", m=0, n_tok=0)
            cb["n_tok_prompt"] = len(tok.encode(prompt(tok, cb), add_special_tokens=False))
            f.write(json.dumps(cb, ensure_ascii=False) + "\n")
    with open(out / "smoke_w2_L.jsonl", "w", encoding="utf-8") as f:
        for ex in (files["L"][0], files["L"][N_ITEMS // 2]):
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    with open(out / "cand_rest.jsonl", "w", encoding="utf-8") as f:
        for c in rest:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    for ex in files["S"]:
        print(ex["id"], ex["stratum"], "|", ex["question"], "->", ex["gold"], "| core", ex["core"])
    print("cand_rest", len(rest), Counter(c["stratum"] for c in rest))
    print("example prompt:\n" + user_text(files["S"][0])[:1200])


if __name__ == "__main__":
    main()
