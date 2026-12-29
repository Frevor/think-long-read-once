"""Build P1 v2 Natural-Language Multi-Hop Wikipedia Prose Benchmark (N = 80 strictly disjoint 3-hop items).

Upgrades over v1 based on pilot trace audit:
  1. 100% Explicit Natural-Language Relation Verification inside the exact `supporting_facts` sentence:
     eliminates Wikidata-vs-prose mismatches (e.g. "starost of Warsaw" vs. "born in Warsaw", or bare year
     "1322" vs. "born between 1322 and 1327").
  2. True High-Interference Same-Domain Competitor Density (`20` vs `320` all-biographical/film real Wikipedia
     prose paragraphs, ~1.2k vs ~18.5k tokens), formatted naturally as `[k] <Wikipedia prose paragraph>` without
     redundant `[Article k] <Exact Title>: <Exact Title>...` dictionary headers.
  3. 100% Pairwise Disjointness across ALL N = 80 items (`80 x 320 = 25,600` distinct real Wikipedia paragraphs,
     G = 80 independent items, ICC = 0 by construction) and Strict Bridge Opacity across hops.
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
import json
from pathlib import Path
import random
import re
import sys
from typing import Any

import pandas as pd

RD_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RD_ROOT / "add/wiki2_1120"))

from build_w2 import BAD_REL, DISPLAY, DROP_REL, EXT_REL, FILM_R1, HOP2_REL, KIN_R1, question, safe_name, strip_par
from build_w2v2 import chain_keys, keys2
from w2_common import norm

SEED = 202708
N_TARGET = 80
LOW_M = 20
HIGH_M = 320
CLEAN_EXT_REL = EXT_REL - {"country of citizenship"}

REL_CUES = {
    "father": re.compile(r"\b(father|son of|daughter of|child of|children of|parents)\b", re.I),
    "mother": re.compile(r"\b(mother|son of|daughter of|child of|children of|parents)\b", re.I),
    "spouse": re.compile(r"\b(married|spouse|wife|husband|consort|wedding)\b", re.I),
    "director": re.compile(r"\b(directed by|director)\b", re.I),
    "composer": re.compile(r"\b(composed by|composer|music by|score by)\b", re.I),
    "performer": re.compile(r"\b(performed by|performer|starring|stars)\b", re.I),
    "producer": re.compile(r"\b(produced by|producer)\b", re.I),
    "creator": re.compile(r"\b(created by|creator)\b", re.I),
    "founder": re.compile(r"\b(founded by|founder)\b", re.I),
    "editor": re.compile(r"\b(edited by|editor)\b", re.I),
    "date of birth": re.compile(r"\b(born|\()", re.I),
    "date of death": re.compile(r"\b(died|–|-|\()", re.I),
    "place of birth": re.compile(r"\bborn\b[^.]{0,55}\bin\b", re.I),
    "place of death": re.compile(r"\bdied\b[^.]{0,55}\bin\b", re.I),
    "place of burial": re.compile(r"\b(buried|interred|entombed|burial)\b", re.I),
    "cause of death": re.compile(r"\b(died of|died from|death from|cause of death)\b", re.I),
    "alma mater": re.compile(r"\b(educated at|graduated from|attended|studied at|alma mater)\b", re.I),
}
FULL_DATE_RE = re.compile(r"^(\d{1,2}\s+[A-Za-z]+\s+\d{3,4}|[A-Za-z]+\s+\d{1,2},\s*\d{3,4})$")
AMBIG_DATE_CTX = re.compile(r"(between\s+\d|\d\s*[/–-]\s*\d{3,4}\s*[/–-]|\bc\.\s*\d)", re.I)
BIO_FILM_CUE = re.compile(
    r"\b(was a|is a|born|died|son of|daughter of|married|wife|husband|directed by|film|king|queen|duke|prince|princess|count|earl|baron)\b",
    re.I,
)


def clean_sent(s: str) -> str:
    s = re.sub(r"\s+", " ", str(s)).strip()
    if s and s[-1] not in ".?!:;":
        s += "."
    return s


def clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def mentions_entity(text: str, ent: str) -> bool:
    nt = f" {norm(text)} "
    return any(len(k) >= 3 and f" {k} " in nt for k in keys2(ent))


def mentions_any_keyset(text: str, keyset: set[str]) -> bool:
    nt = f" {norm(text)} "
    return any(len(k) >= 3 and f" {k} " in nt for k in keyset)


def place_three_interior(m: int, rng: random.Random) -> tuple[int, int, int]:
    lo = max(1, int(round(0.10 * m)))
    hi = min(m - 1, int(round(0.90 * m)))
    span = hi - lo
    b1 = lo + span // 3
    b2 = lo + (2 * span) // 3
    p1 = rng.randrange(lo, max(lo + 1, b1))
    p2 = rng.randrange(max(p1 + 1, b1), max(p1 + 2, b2))
    p3 = rng.randrange(max(p2 + 1, b2), max(p2 + 2, hi))
    slots = [p1, p2, p3]
    rng.shuffle(slots)
    return slots[0], slots[1], slots[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=Path, default=RD_ROOT / "data" / "2wiki_dev.parquet")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--n", type=int, default=N_TARGET)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    df = pd.read_parquet(args.dev)
    bio_articles: dict[str, str] = {}
    triple_to_art: dict[tuple[str, str, str], tuple[str, str]] = {}
    recs: list[dict[str, Any]] = []

    for _, r in df.iterrows():
        ctx = json.loads(r["context"]) if isinstance(r["context"], str) else r["context"]
        sf = json.loads(r["supporting_facts"]) if isinstance(r["supporting_facts"], str) else r["supporting_facts"]
        ev_raw = json.loads(r["evidences"]) if isinstance(r["evidences"], str) else r["evidences"]

        sents_by_title: dict[str, list[str]] = {}
        for title, sents in ctx:
            t_clean = clean_ws(title)
            s_clean = [clean_sent(s) for s in sents if clean_ws(s)]
            if not t_clean or not s_clean:
                continue
            sents_by_title[t_clean] = s_clean
            if t_clean not in bio_articles:
                acc = []
                for sc in s_clean:
                    acc.append(sc)
                    if len(" ".join(acc)) >= 210:
                        break
                para_d = clean_ws(" ".join(acc))
                if norm(strip_par(t_clean)) not in norm(para_d):
                    para_d = f"{t_clean} — {para_d}"
                if 80 <= len(para_d) <= 420 and BIO_FILM_CUE.search(para_d):
                    bio_articles[t_clean] = para_d

        sf_pairs = [(clean_ws(t), int(idx)) for t, idx in sf]
        ev_clean = []
        for t in ev_raw:
            s, rel_raw, o = clean_ws(t[0]), str(t[1]), clean_ws(t[2])
            rel = DISPLAY.get(rel_raw, rel_raw)
            ev_clean.append((s, rel, o))
            if rel in DROP_REL or rel not in REL_CUES:
                continue
            if rel in ("date of birth", "date of death") and not FULL_DATE_RE.match(o):
                continue
            tup = (s, rel, o)
            if tup in triple_to_art:
                continue
            for st, sidx in sf_pairs:
                slist = sents_by_title.get(st, [])
                if not slist or not (0 <= sidx < len(slist)):
                    continue
                sent = slist[sidx]
                if not REL_CUES[rel].search(sent):
                    continue
                if rel in ("date of birth", "date of death") and AMBIG_DATE_CTX.search(sent):
                    continue
                if not (norm(o) in norm(sent) or norm(strip_par(o)) in norm(sent)):
                    continue
                chosen_idxs = sorted({0, sidx, min(len(slist) - 1, sidx + 1)})
                para = clean_ws(" ".join(slist[k] for k in chosen_idxs))
                if norm(strip_par(s)) not in norm(para):
                    para = f"{st} — {para}"
                if norm(strip_par(s)) not in norm(para):
                    continue
                if 75 <= len(para) <= 520:
                    triple_to_art[tup] = (st, para)
                    break

        recs.append(dict(id=str(r["_id"]), type=str(r["type"]), ans=str(r["answer"]), ev=ev_clean))

    bysub: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for t in triple_to_art:
        bysub[t[0]].append(t)
    nval = Counter((s, r) for s, r, _ in triple_to_art)

    cands = []
    seen = set()
    for r in recs:
        if r["type"] not in ("compositional", "inference") or len(r["ev"]) != 2:
            continue
        e1, e2 = r["ev"][0], r["ev"][1]
        if e1 not in triple_to_art or e2 not in triple_to_art:
            continue
        if e1[2] != e2[0] or norm(e2[2]) != norm(r["ans"]):
            continue
        if e1[1] in BAD_REL or e2[1] not in HOP2_REL:
            continue
        P = e2[2]
        if not safe_name(P) or P not in bysub:
            continue
        for e3 in sorted(t for t in bysub[P] if t[1] in CLEAN_EXT_REL and nval[(P, t[1])] == 1):
            chain = (e1, e2, e3)
            if chain in seen:
                continue
            seen.add(chain)
            ents = [e1[0], e1[2], e2[2], e3[2]]
            ksets = [keys2(x) for x in ents]
            if any(ksets[i] & ksets[j] for i in range(4) for j in range(i + 1, 4)):
                continue
            t1, p1 = triple_to_art[e1]
            t2, p2 = triple_to_art[e2]
            t3, p3 = triple_to_art[e3]
            if len({t1, t2, t3}) < 3:
                continue
            if mentions_entity(p2, ents[0]) or mentions_entity(p3, ents[0]):
                continue
            if mentions_entity(p1, ents[2]) or mentions_entity(p1, ents[3]):
                continue
            if mentions_entity(p2, ents[3]):
                continue
            stratum = "film" if e1[1] in FILM_R1 else "kin" if e1[1] in KIN_R1 else "other"
            cands.append(dict(src_id=r["id"], stratum=stratum, chain=chain, titles=(t1, t2, t3)))

    rng = random.Random(args.seed)
    rng.shuffle(cands)
    cands.sort(key=lambda x: 0 if x["stratum"] != "kin" else 1)

    used_keys: set[str] = set()
    used_gold_titles: set[str] = set()
    chosen: list[dict[str, Any]] = []
    for c in cands:
        ck = chain_keys(c["chain"])
        tset = set(c["titles"])
        if (ck & used_keys) or (tset & used_gold_titles):
            continue
        used_keys |= ck
        used_gold_titles |= tset
        chosen.append(c)
        if len(chosen) >= args.n:
            break

    assert len(chosen) == args.n, f"Found {len(chosen)} < {args.n} disjoint verified chains"

    avail_distractors = [
        (title, txt) for title, txt in sorted(bio_articles.items()) if title not in used_gold_titles
    ]
    rng.shuffle(avail_distractors)

    items: list[dict[str, Any]] = []
    dist_ptr = 0
    need_dist = HIGH_M - 3

    for idx, c in enumerate(chosen):
        ch = c["chain"]
        ck = chain_keys(ch)
        t1, t2, t3 = c["titles"]
        gold_objs = [
            dict(title=t1, text=triple_to_art[ch[0]][1], hop=1, is_supporting=True),
            dict(title=t2, text=triple_to_art[ch[1]][1], hop=2, is_supporting=True),
            dict(title=t3, text=triple_to_art[ch[2]][1], hop=3, is_supporting=True),
        ]

        item_dists: list[dict[str, Any]] = []
        while len(item_dists) < need_dist:
            assert dist_ptr < len(avail_distractors), "Exhausted disjoint biographical distractor pool"
            dt, dtxt = avail_distractors[dist_ptr]
            dist_ptr += 1
            if mentions_any_keyset(f"{dt} {dtxt}", ck):
                continue
            item_dists.append(dict(title=dt, text=dtxt, hop=0, is_supporting=False))

        low_dists = item_dists[: LOW_M - 3]
        low_slots = place_three_interior(LOW_M, rng)
        low_list: list[dict[str, Any] | None] = [None] * LOW_M
        for h_i, slot in enumerate(low_slots):
            low_list[slot] = dict(gold_objs[h_i])
        d_iter = iter(low_dists)
        for s_i in range(LOW_M):
            if low_list[s_i] is None:
                low_list[s_i] = dict(next(d_iter))

        high_slots = place_three_interior(HIGH_M, rng)
        high_list: list[dict[str, Any] | None] = [None] * HIGH_M
        for h_i, slot in enumerate(high_slots):
            high_list[slot] = dict(gold_objs[h_i])
        shuffled_dists = list(item_dists)
        rng.shuffle(shuffled_dists)
        hd_iter = iter(shuffled_dists)
        for s_i in range(HIGH_M):
            if high_list[s_i] is None:
                high_list[s_i] = dict(next(hd_iter))

        items.append(dict(
            item_id=f"w2prose_v2_{idx:03d}",
            idx=idx,
            src_id=c["src_id"],
            stratum=c["stratum"],
            question=question(ch),
            gold=ch[2][2],
            chain=[list(t) for t in ch],
            gold_titles=[t1, t2, t3],
            low_gold_positions=[int(low_slots[0]), int(low_slots[1]), int(low_slots[2])],
            high_gold_positions=[int(high_slots[0]), int(high_slots[1]), int(high_slots[2])],
            passages_20=low_list,
            passages_320=high_list,
        ))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out_dir / f"p1_2wiki_prose_v2_n{args.n}.jsonl"
    out_meta = args.out_dir / f"p1_2wiki_prose_v2_n{args.n}.meta.json"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    all_titles = [a["title"] for it in items for a in it["passages_320"]]
    meta = dict(
        dataset="p1_2wiki_prose_v2",
        n_items=len(items),
        independent_clusters_g=len(items),
        low_m=LOW_M,
        high_m=HIGH_M,
        seed=args.seed,
        total_distinct_articles_used=len(set(all_titles)),
        total_article_slots=len(all_titles),
        pairwise_article_disjoint=bool(len(set(all_titles)) == len(all_titles)),
        strata=dict(Counter(it["stratum"] for it in items)),
        hop3_relations=dict(Counter(it["chain"][2][1] for it in items)),
        mean_low_chars=round(sum(sum(len(a["text"]) + 8 for a in it["passages_20"]) for it in items) / len(items), 1),
        mean_high_chars=round(sum(sum(len(a["text"]) + 8 for a in it["passages_320"]) for it in items) / len(items), 1),
    )
    out_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_jsonl} ({len(items)} items) and {out_meta}:")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
