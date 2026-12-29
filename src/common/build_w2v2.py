"""Build the wiki2_1120 v2 pre-smoke items (PROTOCOL_v2.md section 2): K mutually unrelated 3-hop questions on ONE
fact table. CPU only. Reads the parquet with pandas only. Run with python -I from add/ (not from dl/):
  python -I wiki2_1120/build_w2v2.py --dev wiki2_1120/dl/dev.parquet --tok ../models/Qwen3-4B --out wiki2_1120/data
Chains: exactly v1's chain rule (build_w2.py, unchanged and only imported) re-run on dev, plus: the 4 chain entities
are pairwise distinct (also after short forms). Chains of v1's cand_rest.jsonl are used first; the other qualifying
dev chains only if needed. No train data.
Items: N_ITEMS items of K chains; inside an item no two chains share an entity (short forms included); across items
every 2Wiki seed question, head and bridge person is used at most once.
Tables: 3K core rows + inert distractor rows from the dev evidence pool (v1 exclusions, with "same name" now also
covering short forms: name without trailing "(...)" and the part before the first comma, on both sides).
Sizes S 60 / L 250 / XL 500, nested (S subsequence of L subsequence of XL, core order identical).
Writes data/w2v2_{S,L,XL}.jsonl and data/smoke_w2v2_XL.jsonl (items 0 and N_ITEMS // 2 of XL)."""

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
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from w2_common import norm  # noqa: E402
from build_w2 import (DISPLAY, DROP_REL, HOP2_REL, BAD_REL, EXT_REL, FILM_R1, KIN_R1, strip_par, keys, safe_name,  # noqa: E402
                      ok_str, render, question, solve)
import w2v2_common as C2  # noqa: E402

SEED = 112012
SIZES = {"S": 60, "L": 250, "XL": 500}
N_ITEMS = 16


def keys2(x):
    """name keys incl. short forms: full, without trailing '(...)', part before the first comma"""
    k = set(keys(x))
    for y in (x, strip_par(x)):
        if "," in y:
            k.add(norm(y.split(",")[0]))
    return {z for z in k if len(z) >= 3} or keys(x)


def chain_keys(chain):
    return set().union(*[keys2(x) for t in chain for x in (t[0], t[2])])


def gen_chains(recs, bysub, nval, src):
    """v1's chain generation (build_w2.main), verbatim logic"""
    cands, seen = [], set()
    for r in recs:
        if r["type"] not in ("compositional", "inference"):
            continue
        ev = [tuple(t) for t in r["ev"]]
        if any(t[1] in DROP_REL for t in ev):
            continue
        if len(ev) != 2 or ev[0][2] != ev[1][0]:
            continue
        e1, e2 = ev
        if norm(e2[2]) != norm(r["ans"]) or e1[1] in BAD_REL or e2[1] not in HOP2_REL:
            continue
        P = e2[2]
        if not safe_name(P) or P not in bysub:
            continue
        names = {e1[0], e1[2], e2[2]}
        exts = [t for t in bysub[P] if t[1] in EXT_REL and nval[(P, t[1])] == 1 and t[2] not in names
                and not (keys(t[2]) & set().union(*map(keys, names)))]
        if not exts or not all(ok_str(x) for t in ev for x in (t[0], t[2])):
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
    return cands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--out", default=str(HERE / "data"))
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--items", type=int, default=N_ITEMS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--prefix", default="w2v2")
    ap.add_argument("--exclude-pilot", type=Path)
    a = ap.parse_args()
    K = a.k
    if a.items < 2 or K < 1:
        ap.error("--items must be at least 2 and --k must be positive")
    import pandas as pd
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok)
    d = pd.read_parquet(a.dev)
    recs = [dict(id=r["_id"], type=r["type"], q=r["question"], ans=r["answer"],
                 ev=[[t[0], DISPLAY.get(t[1], t[1]), t[2]] for t in json.loads(r["evidences"])])
            for _, r in d.iterrows()]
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
    cands = gen_chains(recs, bysub, nval, src)
    rest = {tuple(map(tuple, json.loads(l)["chain"])) for l in open(HERE / "data" / "cand_rest.jsonl", encoding="utf-8")}
    n_all = len(cands)
    # new rule 1: the 4 chain entities pairwise distinct, short forms included
    ok = []
    for c in cands:
        e = [c["chain"][0][0], c["chain"][0][2], c["chain"][1][2], c["chain"][2][2]]
        if all(not (keys2(e[i]) & keys2(e[j])) for i in range(4) for j in range(i + 1, 4)):
            ok.append(c)
    print("dev pool", len(pool), "chains (v1 rule)", n_all, "in cand_rest", sum(c["chain"] in rest for c in cands),
          "after distinct-entity rule", len(ok), "of which cand_rest", sum(c["chain"] in rest for c in ok))
    used_q, used_e = set(), set()
    if a.exclude_pilot:
        for line in a.exclude_pilot.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            used_q.update(item["src_ids"])
            for chain in item["chains"]:
                used_e.update((chain[0][0], chain[1][2]))
    rng = random.Random(a.seed)
    A = [c for c in ok if c["chain"] in rest]
    B = [c for c in ok if c["chain"] not in rest]
    rng.shuffle(A); rng.shuffle(B)
    order = A + B
    items, used_c = [], set()
    exl = {norm(x) for x in C2.EXAMPLE}
    for n in range(a.items):
        it, ik = [], set()
        for ci, c in enumerate(order):
            if len(it) == K:
                break
            if ci in used_c:
                continue
            ch = c["chain"]
            ck = chain_keys(ch)
            h, p = ch[0][0], ch[1][2]
            if c["src_id"] in used_q or h in used_e or p in used_e or (ck & (ik | exl)):
                continue
            it.append(ci); ik |= ck
        if len(it) < K:
            break
        for ci in it:
            c = order[ci]
            used_c.add(ci); used_q.add(c["src_id"]); used_e |= {c["chain"][0][0], c["chain"][1][2]}
        items.append([order[ci] for ci in it])
    print("items formed", len(items), "of", a.items, "with K =", K,
          "chains from cand_rest", sum(c["chain"] in rest for it in items for c in it))
    assert len(items) == a.items, "not enough eligible chains for the requested number of tables"
    out = Path(a.out)
    files = {m: [] for m in SIZES}
    for n, it in enumerate(items):
        chains = [[tuple(t) for t in c["chain"]] for c in it]
        flat = [t for ch in chains for t in ch]
        ents = set().union(*map(chain_keys, chains))
        golds = [ch[2][2] for ch in chains]
        assert len({norm(g) for g in golds}) == K and not ({norm(g) for g in golds} & exl)
        assert not (exl & ents), "example answer collides with a chain entity"
        drng = random.Random(a.seed * 1000 + n)
        cand = [t for t in pool if t not in flat and t[1] not in ("", None)
                and not (keys2(t[0]) & ents) and not (keys2(t[2]) & ents)
                and ok_str(t[0]) and ok_str(t[2]) and t[0] != t[2]
                and not any('"' in x or x.endswith(".") for x in (t[0], t[2]))]
        drng.shuffle(cand)
        dis, sr = [], {(norm(t[0]), t[1]) for t in flat}
        for t in cand:
            kk = (norm(t[0]), t[1])
            if kk in sr:
                continue
            sr.add(kk)
            dis.append(t)
            if len(dis) == SIZES["XL"] - 3 * K:
                break
        XL = flat + dis
        drng.shuffle(XL)
        dX = [t for t in XL if t not in flat]
        keepL = set(drng.sample(dX, SIZES["L"] - 3 * K))
        L = [t for t in XL if t in flat or t in keepL]
        dL = [t for t in L if t not in flat]
        keepS = set(drng.sample(dL, SIZES["S"] - 3 * K))
        S = [t for t in L if t in flat or t in keepS]
        qs = [question(ch) for ch in chains]
        qtext = "\n".join(f"{i + 1}. {q}" for i, q in enumerate(qs))
        for m, rows in (("S", S), ("L", L), ("XL", XL)):
            assert len(rows) == SIZES[m]
            material = "\n".join(map(render, rows))
            hits = []
            for ch in chains:
                gold, hit, parsed = solve(material, rels, ch[0][0], [t[1] for t in ch])   # each step hits exactly one row
                assert parsed == rows, "render does not round-trip"
                assert gold == ch[2][2] and [rows[i] for i in hit] == ch
                hits.append(hit)
            core = {i for h in hits for i in h}
            for i, t in enumerate(rows):           # chain names (short forms included) appear on core rows only
                if i not in core:
                    assert not (keys2(t[0]) & ents) and not (keys2(t[2]) & ents)
            ex = dict(bench="w2v2", id=f"{a.prefix}_{n:02d}", msize=m, m=len(rows), k=K, questions=qs, question=qtext,
                      golds=golds, gold="; ".join(golds), chains=chains, core=hits, rows=rows, material=material,
                      src_ids=[c["src_id"] for c in it], strata=[c["stratum"] for c in it],
                      from_rest=[c["chain"] in rest for c in it])
            ex["n_tok"] = len(tok.encode(material, add_special_tokens=False))
            ex["n_tok_prompt"] = len(tok.encode(C2.prompt(tok, ex), add_special_tokens=False))
            files[m].append(ex)
    for i in range(a.items):
        s, l, x = (files[k][i]["rows"] for k in ("S", "L", "XL"))
        itr = iter(l); assert all(r in itr for r in s)
        itr = iter(x); assert all(r in itr for r in l)
        for k in ("S", "L"):
            assert [[files[k][i]["rows"][j] for j in h] for h in files[k][i]["core"]] == \
                   [[x[j] for j in h] for h in files["XL"][i]["core"]]
        assert files["S"][i]["golds"] == files["L"][i]["golds"] == files["XL"][i]["golds"]
    for m, xs in files.items():
        with open(out / f"{a.prefix}_{m}.jsonl", "w", encoding="utf-8") as f:
            for ex in xs:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        print(m, "n_tok", min(x["n_tok"] for x in xs), max(x["n_tok"] for x in xs),
              "prompt max", max(x["n_tok_prompt"] for x in xs))
    with open(out / f"smoke_{a.prefix}_XL.jsonl", "w", encoding="utf-8") as f:
        for ex in (files["XL"][0], files["XL"][a.items // 2]):
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    allc = [c for it in items for c in it]
    print("strata", Counter(c["stratum"] for c in allc), "r3", Counter(c["chain"][2][1] for c in allc))
    print("example prompt:\n" + C2.user_text(files["S"][0])[-1800:])


if __name__ == "__main__":
    main()
