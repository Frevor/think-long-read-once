"""2Wiki clean lookup parser v2: patches the `^wait\\b` meta-interjection edge case in `w2_parse_clean.py`.

Does NOT modify `src/common/w2_parse_clean.py`. Drops discourse interjections
starting with `wait` (e.g., `"wait, the fact is incomplete"`, `"wait, the table does not provide..."`)
discovered in `Magistral-24B` `Trace-Before` audit (`#9`).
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
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _p in (REPO / "src/common", REPO / "add/wiki2_1120", REPO / "src/theory"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import w2_parse_clean as _base

NEG_VAL_V2 = re.compile(
    r"^(?:"
    + _base.NEG_VAL_CLEAN.pattern[3:-1]
    + r"|wait\b|hold\s+on\b|hmm+\b|let\s+me\b|let's\b"
    + r")"
)


def is_meta_value_v2(value: str) -> bool:
    return not value or bool(NEG_VAL_V2.match(value.strip().lower()))


def judge_v1_clean_v2(ex, text, rows=None, *, with_value_pos=False):
    old = _base.NEG_VAL_CLEAN
    _base.NEG_VAL_CLEAN = NEG_VAL_V2
    try:
        return _base.judge_v1_clean(ex, text, rows=rows, with_value_pos=with_value_pos)
    finally:
        _base.NEG_VAL_CLEAN = old


def judge_clean_v2(ex, text, *, with_value_pos=False):
    old = _base.NEG_VAL_CLEAN
    _base.NEG_VAL_CLEAN = NEG_VAL_V2
    try:
        return _base.judge_clean(ex, text, with_value_pos=with_value_pos)
    finally:
        _base.NEG_VAL_CLEAN = old
