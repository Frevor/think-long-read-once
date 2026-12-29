"""Build 24 strictly disjoint nested 2Wiki tables (192 unbundled single-question items).

Combines:
  - 12 base holdout tables (`w2v2_hold_00..11`) nested `60 c 500 c 1000 c 2000`
  - 12 expansion tables (`w2v2_exp_00..11`, from `src/common/module04/cohort.json`)
    nested `60 c 500 c 1000` (deriving deterministic 60-row subset from `expansion_500.jsonl`
    preserving all 24 core chain facts and exact relative row order).

Outputs into `src/common/data/`:
  - Table-level files: `tables_24_{60,500,1000}.jsonl`, `tables_hold_2000.jsonl`
  - Single-question files: `unbundled_2wiki_{60,500,1000}.jsonl` (192 items each),
    `unbundled_2wiki_hold_2000.jsonl` (96 items)

Every single-question item in a table shares the exact same `table_prefix` so runners can
prefill each table ONCE and clone/reuse `past_key_values` across all 8 questions.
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


import json
from pathlib import Path
import random
import re
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA_DIR = REPO / "data" / "2wiki"

for _p in (REPO / "add/wiki2_1120", REPO / "src/theory", REPO / "src/common"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from w2_common import HEAD as SINGLE_HEAD, INSTR as SINGLE_INSTR, norm


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")


def render_row(row: list[str] | tuple[str, str, str]) -> str:
    return f"The {row[1]} of {row[0]} is {row[2]}."


def strip_par(x: str) -> str:
    return re.sub(r"\s*\([^)]*\)\s*$", "", x)


def keys2(x: str) -> set[str]:
    base = {norm(x), norm(strip_par(x))} - {""}
    k = set(base)
    for y in (x, strip_par(x)):
        if "," in y:
            k.add(norm(y.split(",")[0]))
    return {z for z in k if len(z) >= 3} or base


def chain_keys(chain) -> set[str]:
    return set().union(*(keys2(x) for t in chain for x in (t[0], t[2])))


def derive_nested_60(ex_500: dict, seed: int) -> dict:
    """Derive a strictly nested 60-row table from a 500-row table keeping all 24 core facts in exact order."""
    rows500 = [tuple(r) for r in ex_500["rows"]]
    assert len(rows500) == 500, (ex_500["id"], len(rows500))
    core_indices = sorted({idx for ch in ex_500["core"] for idx in ch})
    assert len(core_indices) == 24, (ex_500["id"], len(core_indices))
    non_core = [i for i in range(500) if i not in set(core_indices)]
    rng = random.Random(seed)
    chosen_non_core = rng.sample(non_core, 60 - len(core_indices))
    keep_idx = sorted(core_indices + chosen_non_core)
    assert len(keep_idx) == 60

    old_to_new = {old_i: new_i for new_i, old_i in enumerate(keep_idx)}
    rows60 = [list(rows500[i]) for i in keep_idx]
    material60 = "\n".join(render_row(r) for r in rows60)
    core60 = [[old_to_new[i] for i in ch] for ch in ex_500["core"]]

    # Verify every chain recovers its exact triples at core60
    for chain, hit in zip(ex_500["chains"], core60, strict=True):
        assert [rows60[i] for i in hit] == [list(t) for t in chain]

    out = {k: v for k, v in ex_500.items() if k not in {"n_tok", "n_tok_prompt"}}
    return dict(out, m=60, msize="S", rows=rows60, material=material60, core=core60)


def unbundle_table(table: dict, cohort: str) -> list[dict]:
    """Expand an 8-question table into 8 single-question records sharing the exact same `table_prefix`."""
    material = table["material"]
    table_prefix = f"{SINGLE_HEAD}\n\nFacts:\n{material}\n\nQuestion: "
    # Extract individual question strings
    if "questions" in table and len(table["questions"]) == len(table["golds"]):
        qs = list(table["questions"])
    else:
        qs = [re.sub(r"^\d+\.\s*", "", ln).strip() for ln in table["question"].splitlines() if ln.strip()]
    assert len(qs) == len(table["golds"]) == len(table["chains"]) == len(table["core"]) == len(table["src_ids"]) == 8

    items = []
    for q_idx in range(8):
        q_text = qs[q_idx]
        q_suffix = f"{q_text}\n\n{SINGLE_INSTR}"
        user_text = table_prefix + q_suffix
        items.append(dict(
            id=f"{table['id']}__q{q_idx}",
            table_id=table["id"],
            cohort=cohort,
            q_idx=q_idx,
            m=table["m"],
            bench="w2v2_single",
            src_id=table["src_ids"][q_idx],
            question=q_text,
            gold=table["golds"][q_idx],
            chain=table["chains"][q_idx],
            core=table["core"][q_idx],
            table_prefix=table_prefix,
            question_suffix=q_suffix,
            user_text=user_text,
            rows=table["rows"],
            material=material,
        ))
    return items


def build_all(tables_dir: Path | None = None, out_dir: Path | None = None) -> dict:
    in_dir = Path(tables_dir) if tables_dir is not None else DATA_DIR
    target_dir = Path(out_dir) if out_dir is not None else in_dir

    def _req(fname: str) -> Path:
        p = in_dir / fname
        if not p.is_file():
            raise FileNotFoundError(
                f"Missing required 2Wiki table JSONL: {p}. "
                "Build the 2Wiki tables (see README.md / src/common/build_w2v2.py) or pass --tables-dir DIR."
            )
        return p

    hold_60 = sorted(load_jsonl(_req("w2v2_hold_S.jsonl")), key=lambda x: x["id"])
    hold_500 = sorted(load_jsonl(_req("w2v2_hold_XL.jsonl")), key=lambda x: x["id"])
    hold_1000 = sorted(load_jsonl(_req("w2v2_hold_1000.jsonl")), key=lambda x: x["id"])
    hold_2000_path = in_dir / "w2v2_hold_2000.jsonl"
    hold_2000 = sorted(load_jsonl(hold_2000_path), key=lambda x: x["id"]) if hold_2000_path.is_file() else []

    exp_500_all = sorted(load_jsonl(_req("expansion_500.jsonl")), key=lambda x: x["id"])
    exp_1000_all = sorted(load_jsonl(_req("expansion_1000.jsonl")), key=lambda x: x["id"])
    # Take first 12 expansion tables (`w2v2_exp_00..11`) -> 12 hold + 12 exp = 24 tables (192 Qs)
    exp_500 = exp_500_all[:12]
    exp_1000 = exp_1000_all[:12]
    exp_60 = [derive_nested_60(ex, seed=202700 + i) for i, ex in enumerate(exp_500)]

    assert len(hold_60) == len(hold_500) == len(hold_1000) == 12
    assert len(exp_60) == len(exp_500) == len(exp_1000) == 12

    tables_by_tier = {
        60: [dict(t, cohort="hold") for t in hold_60] + [dict(t, cohort="expansion") for t in exp_60],
        500: [dict(t, cohort="hold") for t in hold_500] + [dict(t, cohort="expansion") for t in exp_500],
        1000: [dict(t, cohort="hold") for t in hold_1000] + [dict(t, cohort="expansion") for t in exp_1000],
    }

    # Verify strict 24-table question-ID disjointness, hold-vs-expansion & within-expansion entity disjointness,
    # and strict 60 c 500 c 1000 nesting
    all_qids = []
    hold_entities: set[str] = set()
    exp_entities: set[str] = set()
    for t60, t500, t1000 in zip(tables_by_tier[60], tables_by_tier[500], tables_by_tier[1000], strict=True):
        assert t60["id"] == t500["id"] == t1000["id"]
        assert t60["src_ids"] == t500["src_ids"] == t1000["src_ids"]
        all_qids.extend(t60["src_ids"])
        ents = set().union(*(chain_keys(c) for c in t60["chains"]))
        if t60["cohort"] == "hold":
            hold_entities.update(ents)
        else:
            assert not (ents & hold_entities), (t60["id"], "Entity overlap with hold cohort!", ents & hold_entities)
            assert not (ents & exp_entities), (t60["id"], "Entity overlap across expansion tables!", ents & exp_entities)
            exp_entities.update(ents)

        r60 = [tuple(x) for x in t60["rows"]]
        r500 = [tuple(x) for x in t500["rows"]]
        r1000 = [tuple(x) for x in t1000["rows"]]
        assert [x for x in r500 if x in set(r60)] == r60, (t60["id"], "60 c 500 failed")
        assert [x for x in r1000 if x in set(r500)] == r500, (t60["id"], "500 c 1000 failed")

    assert len(all_qids) == len(set(all_qids)) == 24 * 8 == 192

    summary = {"tiers": {}}
    for tier, tables in tables_by_tier.items():
        write_jsonl(target_dir / f"tables_24_{tier}.jsonl", tables)
        flat = [item for t in tables for item in unbundle_table(t, t["cohort"])]
        assert len(flat) == 192
        write_jsonl(target_dir / f"unbundled_2wiki_{tier}.jsonl", flat)
        summary["tiers"][str(tier)] = dict(tables=len(tables), questions=len(flat))

    if hold_2000:
        assert len(hold_2000) == 12
        for t1000, t2000 in zip(hold_1000, hold_2000, strict=True):
            assert t1000["id"] == t2000["id"]
            r1000 = [tuple(x) for x in t1000["rows"]]
            r2000 = [tuple(x) for x in t2000["rows"]]
            assert [x for x in r2000 if x in set(r1000)] == r1000, (t2000["id"], "1000 c 2000 failed")
        t2k = [dict(t, cohort="hold") for t in hold_2000]
        write_jsonl(target_dir / "tables_hold_2000.jsonl", t2k)
        flat2k = [item for t in t2k for item in unbundle_table(t, "hold")]
        assert len(flat2k) == 96
        write_jsonl(target_dir / "unbundled_2wiki_hold_2000.jsonl", flat2k)
        summary["tiers"]["2000_hold"] = dict(tables=len(t2k), questions=len(flat2k))

    (target_dir / "unbundle_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Built unbundled 2Wiki datasets:", json.dumps(summary), flush=True)
    return summary


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Unbundle 2Wiki multi-question tables into independent single-question prompts.")
    ap.add_argument("--tables-dir", type=Path, default=DATA_DIR, help="Input directory containing w2v2_hold_*.jsonl & expansion_*.jsonl (default: data/2wiki)")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for unbundled JSONLs (default: same as --tables-dir)")
    args = ap.parse_args()
    build_all(tables_dir=args.tables_dir, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
