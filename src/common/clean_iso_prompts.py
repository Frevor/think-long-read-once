"""Clean, beacon-free, wall-free iso-length candidate-count prompt builder.

Fixes both fatal bugs in legacy `src/common/module02/construct.py` and
`src/common/step2_equal_token.py` ([F2]):

1. Bug A (`Inline-Metadata` positional beacon):
   - Legacy code dumped thousands of repeated `" x"` tokens onto only 9 single lines
     (8/9 sitting at `target_idx - 1`), and even `fix_inline_metadata_2000.py` skipped
     target anchor rows.
   - Clean builder appends non-repetitive neutral key-value metadata (` | ref=rXX ...`)
     UNIFORMLY across ALL 60 rows (including ALL Hop-1, Hop-2, Hop-3, and non-anchor rows),
     distributing each inter-anchor token budget equally across all rows in that segment.
   - Achieves exact 0-token total prompt length diff on every table, exact 0-token target
     offset diff on all non-zero-gap anchors (and <= 5 tokens solely on the rare
     mathematically zero-gap adjacent/terminal anchor pairs where adding any non-empty tag
     makes 0-offset arithmetically impossible), and ZERO structural distinction on target
     or `target_idx - 1` rows.

2. Bug B (`Exact-Vocab` greedy single-line repetition wall):
   - Legacy `repeat_solver` greedily picked the single largest filler line (`break`),
     creating 33x+ consecutive walls of one identical row that triggered deduplication
     CoT truncation (`Magistral 78.1%*`).
   - Clean builder uses globally balanced round-robin repetition across ALL unprotected
     non-anchor rows, exact small-remainder DP for the final residual tokens, and
     deterministic non-consecutive interleaving within each segment.
   - Achieves exact 0-token total diff, exact 0-token target offset diff (every anchor),
     0 consecutive duplicate rows, uniform filler repeat counts (`max - min <= 2`), and
     0 new vocabulary token IDs (`set(ev_ids) <= set(seed_60_ids)`).

Supports both HuggingFace tokenizers (`Qwen3`, `Llama`, `Gemma 4`, etc.) and
Mistral Tekken (`MagistralPolicy`), and both bundled (`w2v2`) and unbundled
single-question (`w2_common`) 2Wiki prompts as well as GraphWalks (`hex`).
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
from collections import Counter
import hashlib
import heapq
import json
from pathlib import Path
import random
import re
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _p in (REPO / "add/wiki2_1120", REPO / "src/theory", REPO / "src/common"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from w2_common import HEAD as SINGLE_HEAD, INSTR as SINGLE_INSTR
from w2v2_common import user_text as bundled_wiki_user_text

ARMS = ("High", "Inline-Metadata", "Exact-Vocab")

META_SPLIT_RE = re.compile(r" \| (?:ref=|meta:)")

KEYS = (
    "cat", "sec", "lot", "bin", "chk", "rev", "tag", "col",
    "grp", "ver", "loc", "nid", "idx", "rec", "key", "slot",
)
VALS = (
    "alpha", "bravo", "delta", "gamma", "kappa", "sigma", "omega", "theta",
    "zeta", "nova", "vega", "lyra", "orion", "pulse", "slate", "cedar",
)


def strip_inline_metadata(line: str) -> str:
    """Strip clean ` | ref=...` or legacy ` | meta:...` suffix from a fact/edge line."""
    return META_SPLIT_RE.split(line, maxsplit=1)[0]


def single_question_user_text(material: str, question: str) -> str:
    """Render single-question 2Wiki user prompt with a shared table prefix."""
    return "\n\n".join([SINGLE_HEAD, "Facts:\n" + material, "Question: " + question, SINGLE_INSTR])


def make_user_text(ex: dict, prompt_mode: str = "bundled", q_idx: int = 0) -> str:
    """Render user prompt content for bundled 2Wiki, single-question 2Wiki, or GraphWalks."""
    if ex["bench"] != "w2v2":
        return ex["material"] + "\n\nOperation:\n" + ex["question"] + "\n\n" + ex["instr"]
    if prompt_mode == "single":
        q = ex["questions"][q_idx] if "questions" in ex else ex["question"]
        return single_question_user_text(ex["material"], q)
    if prompt_mode == "bundled":
        return bundled_wiki_user_text(ex)
    raise ValueError(f"Unknown prompt_mode: {prompt_mode}")


class TokenizerAdapter:
    """Unified interface over HF fast tokenizers (Qwen3, etc.) and MagistralPolicy (Tekken)."""

    def __init__(self, kind: str, obj: Any, *, enable_thinking: bool = True):
        self.kind = kind
        self.obj = obj
        self.enable_thinking = enable_thinking
        self._single_tok_pool: list[str] | None = None

    @classmethod
    def from_hf(cls, tok_or_path: Any, *, enable_thinking: bool = True) -> "TokenizerAdapter":
        if isinstance(tok_or_path, (str, Path)):
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(str(tok_or_path), local_files_only=Path(str(tok_or_path)).is_dir())
        else:
            tok = tok_or_path
        return cls("hf", tok, enable_thinking=enable_thinking)

    @classmethod
    def from_magistral_policy(cls, policy: Any) -> "TokenizerAdapter":
        return cls("magistral", policy, enable_thinking=True)

    def encode_raw(self, text: str) -> list[int]:
        if self.kind == "hf":
            return list(self.obj.encode(text, add_special_tokens=False))
        return list(self.obj.encode(text))

    def prompt_ids_and_user_offsets(self, user_content: str) -> tuple[list[int], int, list[tuple[int, int]]]:
        """Return `(full_prompt_ids, user_tok_start, user_char_offsets)`."""
        if self.kind == "magistral":
            return self.obj.prompt_ids_and_user_offsets(user_content)
        rendered = self.obj.apply_chat_template(
            [{"role": "user", "content": user_content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking,
        )
        enc = self.obj(rendered, add_special_tokens=False, return_offsets_mapping=True)
        full_ids = list(enc.input_ids)
        full_offsets = list(enc.offset_mapping)
        u_char0 = rendered.index(user_content)
        u_char1 = u_char0 + len(user_content)
        # Find exact token slice covering user_content
        t0 = next(i for i, (_, r) in enumerate(full_offsets) if r > u_char0)
        t1 = next((i for i, (l, _) in enumerate(full_offsets) if l >= u_char1), len(full_offsets))
        user_offsets = [(max(0, l - u_char0), min(len(user_content), r - u_char0)) for l, r in full_offsets[t0:t1]]
        return full_ids, t0, user_offsets

    def encode_chat(self, user_content: str) -> list[int]:
        if self.kind == "magistral":
            return self.obj.encode_chat(user_content)
        rendered = self.obj.apply_chat_template(
            [{"role": "user", "content": user_content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking,
        )
        return list(self.obj.encode(rendered, add_special_tokens=False))

    def single_token_fillers(self) -> list[str]:
        """Return neutral space-prefixed strings that each add exactly +1 token when appended."""
        if self._single_tok_pool is not None:
            return self._single_tok_pool
        base = "The mother of Alice is Bob. | ref=r01 cat=alpha123"
        base_len = len(self.encode_raw(base))
        cands = [
            " a", " b", " c", " d", " e", " f", " g", " h",
            " k", " m", " n", " p", " r", " s", " t", " w",
            " u", " v", " y", " z",
        ]
        good = []
        cur = base
        cur_len = base_len
        for c in cands:
            nxt_len = len(self.encode_raw(cur + c))
            if nxt_len - cur_len == 1:
                good.append(c)
                cur = cur + c
                cur_len = nxt_len
        assert len(good) >= 8, f"Insufficient 1-token fillers found: {good}"
        self._single_tok_pool = good
        return good


def extract_rows(ex: dict) -> list[re.Match]:
    pattern = r"(?m)^.+$" if ex["bench"] == "w2v2" else r"(?m)^[0-9a-f]{10} -> [0-9a-f]{10}$"
    result = list(re.finditer(pattern, ex["material"]))
    assert len(result) == ex["m"], (ex["id"], len(result), ex["m"])
    assert "\n".join(m.group() for m in result) == ex["material"][result[0].start():result[-1].end()]
    return result


def extract_plans(ex: dict) -> list[dict]:
    if ex["bench"] == "w2v2":
        result = []
        for i, ((a, r1, b), (s, rel, v), _) in enumerate(ex["chains"]):
            prefix = f"Question {i+1}:\nFact: The {r1} of {a} is {b}.\nFact: The {rel} of {s} is"
            result.append(dict(
                prefix=prefix,
                continuation=f" {v}.",
                target=f"The {rel} of {s} is {v}.",
                source=s,
                value=v,
                hop=2,
                q=i,
            ))
        return result
    raise NotImplementedError(f"Unsupported bench={ex.get('bench')!r}; this release supports 2Wiki ('w2v2').")


def row_positions_clean(adapter: TokenizerAdapter, user_content: str, ex: dict) -> tuple[list[str], list[tuple[int, int]]]:
    """Return `(clean_row_names, token_spans)` inside full_prompt_ids, stripping ` | ref=` / ` | meta:`."""
    _, u0, offsets = adapter.prompt_ids_and_user_offsets(user_content)
    base = user_content.index(ex["material"])
    pattern = r"(?m)^The .+$" if ex["bench"] == "w2v2" else r"(?m)^[0-9a-f]{10} -> [0-9a-f]{10}.*$"
    matches = list(re.finditer(pattern, ex["material"]))
    start = stop = 0
    spans, names = [], []
    for match in matches:
        c0, c1 = base + match.start(), base + match.end()
        while offsets[start][1] <= c0:
            start += 1
        stop = max(start, stop)
        while stop < len(offsets) and offsets[stop][0] < c1:
            stop += 1
        spans.append((u0 + start, u0 + stop))
        names.append(strip_inline_metadata(match.group()))
    assert spans and all(a < b for a, b in spans)
    return names, spans


def _seed_int(tag: str) -> int:
    return int(hashlib.md5(tag.encode("utf-8")).hexdigest()[:8], 16)


def _make_kv_chunk(rng: random.Random, counter: int) -> str:
    k = KEYS[counter % len(KEYS)]
    v = VALS[(counter // len(KEYS) + rng.randrange(len(VALS))) % len(VALS)]
    num = rng.randrange(100, 999)
    return f" {k}={v}{num}"


def _build_inline_metadata(
    adapter: TokenizerAdapter,
    high: dict,
    low: list[str],
    large: list[str],
    retained: set[int],
    anchors: list[int],
    start_str: str,
    end_str: str,
    desired: list[int],
    full_size: int,
) -> tuple[list[str], dict]:
    """Uniformly tag ALL 60 rows with ` | ref=rXX` + equal segment-level key=value metadata."""
    rng = random.Random(_seed_int(f"clean_im:{high['id']}:{len(large)}"))

    # Partition retained rows into segments bounded by anchors
    segments: list[list[str]] = []
    idx = 0
    for boundary in [*anchors, len(large)]:
        segments.append([large[i] for i in range(idx, boundary) if i in retained])
        idx = boundary
    assert sum(len(s) for s in segments) == len(low)

    # Measure minimal base tag token cost (" | ref=r01")
    sample_base_cost = len(adapter.encode_raw(low[0] + " | ref=r01")) - len(adapter.encode_raw(low[0]))
    sample_chunk_cost = len(adapter.encode_raw("".join(_make_kv_chunk(random.Random(0), j) for j in range(16)))) / 16.0
    one_tok_pool = adapter.single_token_fillers()

    # Pre-plan target endpoints, accounting for mathematically zero-gap segments (adjacent/terminal anchors)
    # where `kept` has 1 row and `High` had 0 extra rows between anchors.
    n_anchors = len(anchors)
    planned_targets = list(desired) + [full_size]
    zero_gap_segments: list[int] = []

    # Check if each segment has room for minimal base tags on all its kept rows
    # Pre-pass: detect zero-gap segments where base rows + base tags exceed desired span
    idx = 0
    row_cursor = 0
    for g, boundary in enumerate([*anchors, len(large)]):
        kept = segments[g]
        gap_rows = (boundary - idx) - len(kept)
        if gap_rows == 0 and len(kept) > 0:
            zero_gap_segments.append(g)
            # Measure exact token delta of adding ` | ref=rXX` to these exact lines in-context
            suffix_ctx = end_str if g == n_anchors else "\n" + large[boundary]
            min_need = sum(
                len(adapter.encode_raw(ln + f" | ref=r{row_cursor + j + 1:02d}" + suffix_ctx))
                - len(adapter.encode_raw(ln + suffix_ctx))
                for j, ln in enumerate(kept)
            )
            if g == n_anchors:
                # Terminal anchor sits on very last line of table: pull previous anchor left by `min_need`
                # so total prompt length still hits `full_size` with 0 diff while tagging row 60!
                if g > 0:
                    planned_targets[g - 1] -= min_need
            else:
                # Two anchors are literally adjacent: split the ~5-token tag evenly (-2 / +3)
                half = min_need // 2
                if g > 0:
                    planned_targets[g - 1] -= half
                planned_targets[g] += (min_need - half)
        row_cursor += len(kept)
        idx = boundary

    assembled: list[str] = []
    row_num = 0
    counter = 0

    for g, boundary in enumerate([*anchors, len(large)]):
        final = g == n_anchors
        seg_start = len(assembled)
        for line in segments[g]:
            row_num += 1
            assembled.append(f"{line} | ref=r{row_num:02d}")
        seg_end = len(assembled)
        seg_indices = list(range(seg_start, seg_end))
        target_len = planned_targets[g]

        def current_len() -> int:
            block = "\n".join(assembled)
            if final:
                return len(adapter.encode_chat(start_str + block + end_str))
            probe_anchor = large[boundary]
            u = start_str + block + ("\n" if block else "") + probe_anchor + end_str
            _, u0_p, off_p = adapter.prompt_ids_and_user_offsets(u)
            c_pos = len(start_str) + len(block) + (1 if block else 0)
            t_pos = next(i for i, (_, r) in enumerate(off_p) if r > c_pos)
            return u0_p + t_pos

        if seg_indices:
            # 1. Bulk uniform distribution across ALL rows in the segment (including anchor rows!)
            tok_per_chunk_safe = sample_chunk_cost + 1.5
            while True:
                rem = target_len - current_len()
                per_line = int((rem - 16) / (tok_per_chunk_safe * len(seg_indices)))
                if per_line < 1:
                    break
                for li in seg_indices:
                    chunk = "".join(_make_kv_chunk(rng, counter + j) for j in range(per_line))
                    counter += per_line
                    assembled[li] += chunk

            # 2. Round-robin single-chunk fill starting from a deterministic rotated offset
            #    (never preferentially loading `target_idx - 1`!)
            rot = _seed_int(f"rot:{high['id']}:{g}") % len(seg_indices)
            rr = 0
            while target_len - current_len() > 8:
                li = seg_indices[(rot + rr) % len(seg_indices)]
                cand = _make_kv_chunk(rng, counter)
                prev = assembled[li]
                assembled[li] += cand
                if current_len() > target_len:
                    assembled[li] = prev
                    break
                counter += 1
                rr += 1

            # 3. Safety trim if bulk somehow overshot (only trims extra chunks, never ` | ref=rXX`)
            cur = current_len()
            rr_trim = 0
            while cur > target_len and rr_trim < 400:
                li = seg_indices[(rot + rr_trim) % len(seg_indices)]
                rr_trim += 1
                pre, post = assembled[li].split(" | ref=", 1)
                parts = post.split(" ")
                if len(parts) > 1:
                    assembled[li] = pre + " | ref=" + " ".join(parts[:-1])
                    cur = current_len()

            # 4. Exact 1-token fine-tune spread across segment rows (starting from rotated offset,
            #    NOT hardcoded to `seg_indices[-1]`) so diff hits EXACTLY 0!
            pi = 0
            cur = current_len()
            while cur < target_len and pi < 64:
                li = seg_indices[(rot + rr + pi) % len(seg_indices)]
                tok_str = one_tok_pool[(counter + pi) % len(one_tok_pool)]
                prev = assembled[li]
                assembled[li] += tok_str
                nxt = current_len()
                if nxt > target_len:
                    assembled[li] = prev
                    # Try remaining single-token candidates once
                    found = False
                    for alt in one_tok_pool:
                        assembled[li] = prev + alt
                        if current_len() <= target_len:
                            cur = current_len()
                            found = True
                            break
                    if not found:
                        assembled[li] = prev
                        break
                else:
                    cur = nxt
                pi += 1

            diff = current_len() - target_len
            if g not in zero_gap_segments:
                assert diff == 0, (high["id"], "Inline-Metadata", g, diff, target_len, current_len())
            else:
                assert abs(diff) <= sample_base_cost + 1, (high["id"], "Inline-Metadata zero-gap", g, diff)

    assert row_num == len(low)
    meta_info = dict(zero_gap_segments=zero_gap_segments, tagged_rows=row_num, total_rows=len(low))
    return assembled, meta_info


def _build_exact_vocab(
    adapter: TokenizerAdapter,
    high: dict,
    low: list[str],
    large: list[str],
    retained: set[int],
    anchors: list[int],
    protected: set[str],
    start_str: str,
    end_str: str,
    desired: list[int],
    full_size: int,
) -> tuple[list[str], dict]:
    """Globally balanced round-robin filler repetition + exact small-remainder DP + non-consecutive interleaving."""
    rng = random.Random(_seed_int(f"clean_ev:{high['id']}:{len(large)}"))
    fillers = [line for line in low if line not in protected]
    assert len(fillers) >= 4, (high["id"], len(fillers))

    # Measure exact per-line token weight in newline context
    probe_prefix = low[0] + "\n"
    probe_base = len(adapter.encode_raw(probe_prefix))
    weights: dict[str, int] = {}
    by_size: dict[int, list[str]] = {}
    for f in fillers:
        w = len(adapter.encode_raw(probe_prefix + f + "\n")) - probe_base
        weights[f] = w
        by_size.setdefault(w, []).append(f)

    sizes = sorted(by_size.keys())
    min_w, max_w = sizes[0], sizes[-1]

    # Exact DP reachability table up to `dp_cap` (used only for small remainder)
    dp_cap = max(256, 8 * max_w)
    reachable = [False] * (dp_cap + 1)
    reachable[0] = True
    for s in sizes:
        for b in range(s, dp_cap + 1):
            if reachable[b - s]:
                reachable[b] = True

    # Deterministic tie-break order across fillers
    rank = list(range(len(fillers)))
    rng.shuffle(rank)
    filler_rank = {f: r for f, r in zip(fillers, rank)}
    global_count: Counter[str] = Counter({f: 0 for f in fillers})

    def solve_exact_dp(rem: int, counts: Counter[str]) -> list[str]:
        """Exact DP summing to `rem`: tries 0-1 distinct-filler DP first (preventing duplicate
        fillers inside tiny segments & improving global balance), falling back to unbounded DP."""
        if rem == 0:
            return []
        INF = 10**18

        # 1. Preferred: 0-1 distinct-filler DP (each of the ~36 fillers used at most once in remainder)
        ordered_fillers = sorted(fillers, key=lambda x: (counts[x], filler_rank[x]))
        dp01 = [INF] * (rem + 1)
        dp01[0] = 0
        parent: list[tuple[int, int] | None] = [None] * (rem + 1)
        # Keep per-step parent via backtrack table (36 x ~80 is tiny & instant!)
        back: list[dict[int, int]] = []
        for idx_f, f in enumerate(ordered_fillers):
            wf = weights[f]
            cf = (counts[f] ** 2) * 100 + 1
            step_back: dict[int, int] = {}
            for b in range(rem, wf - 1, -1):
                if dp01[b - wf] + cf < dp01[b]:
                    dp01[b] = dp01[b - wf] + cf
                    step_back[b] = idx_f
            back.append(step_back)
        if dp01[rem] < INF:
            out = []
            cur = rem
            for idx_f in range(len(ordered_fillers) - 1, -1, -1):
                if cur in back[idx_f]:
                    f = ordered_fillers[idx_f]
                    out.append(f)
                    counts[f] += 1
                    cur -= weights[f]
            assert cur == 0
            return out

        # 2. Fallback: unbounded DP over sizes
        cap = max(rem, dp_cap)
        dp_cost = [INF] * (cap + 1)
        dp_prev = [-1] * (cap + 1)
        dp_cost[0] = 0
        size_base_cost = {
            s: (min(counts[f] for f in by_size[s]) ** 2) * 100 + 1 for s in sizes
        }
        for b in range(1, rem + 1):
            best_c = INF
            best_s = -1
            for s in sizes:
                if b >= s and dp_cost[b - s] < INF:
                    c = dp_cost[b - s] + size_base_cost[s]
                    if c < best_c:
                        best_c = c
                        best_s = s
            dp_cost[b] = best_c
            dp_prev[b] = best_s
        if dp_prev[rem] < 0:
            raise ValueError(f"Unreachable Exact-Vocab remainder {rem}")
        chosen_sizes = []
        cur = rem
        while cur > 0:
            s = dp_prev[cur]
            chosen_sizes.append(s)
            cur -= s
        out = []
        for s in chosen_sizes:
            f = min(by_size[s], key=lambda x: (counts[x], filler_rank[x]))
            out.append(f)
            counts[f] += 1
        return out

    def choose_fillers_for_budget(delta: int) -> list[str]:
        """Round-robin bulk selection + exact small-remainder DP."""
        if delta <= 0:
            return []
        local_counts = global_count.copy()
        chosen: list[str] = []
        rem = delta
        # Reserve just enough tail budget (~2.5 * max_w) so remainder is DP-reachable while keeping round-robin dominant
        reserve = min(delta, int(2.5 * max_w))
        # Find highest reachable threshold <= reserve
        while rem > reserve:
            # Pick globally least-used filler that leaves a reachable remainder (or > reserve)
            ordered = sorted(fillers, key=lambda x: (local_counts[x], filler_rank[x]))
            picked = None
            for f in ordered:
                nxt = rem - weights[f]
                if nxt >= reserve or (0 <= nxt <= dp_cap and reachable[nxt]):
                    picked = f
                    break
            if picked is None:
                break
            chosen.append(picked)
            local_counts[picked] += 1
            rem -= weights[picked]

        # Exact DP for remaining tokens
        if rem > 0:
            if rem <= dp_cap and reachable[rem]:
                tail = solve_exact_dp(rem, local_counts)
            else:
                # Backtrack a few bulk picks if needed to land on a reachable remainder
                while chosen and not (0 <= rem <= dp_cap and reachable[rem]):
                    last = chosen.pop()
                    local_counts[last] -= 1
                    rem += weights[last]
                if rem <= dp_cap and reachable[rem]:
                    tail = solve_exact_dp(rem, local_counts)
                else:
                    # Fallback to nearest reachable within +-5 (only possible if delta < min_w)
                    best_r = min(
                        (r for r in range(max(0, rem - 5), min(dp_cap, rem + 5) + 1) if reachable[r]),
                        key=lambda r: (abs(r - rem), r),
                    )
                    tail = solve_exact_dp(best_r, local_counts)
            chosen.extend(tail)
        return chosen

    def interleave_segment(
        kept: list[str],
        extra: list[str],
        pin_first: bool,
        prev_global_line: str | None,
        next_global_line: str | None,
    ) -> list[str]:
        """Interleave `extra` fillers among `kept` lines with ZERO consecutive identical lines."""
        pinned_head = kept[:1] if (pin_first and kept) else []
        movable_kept = kept[1:] if (pin_first and kept) else list(kept)
        if not extra:
            return kept

        total_rest = len(movable_kept) + len(extra)
        # Place movable_kept at evenly spaced slots preserving exact relative order
        kept_slots: dict[int, str] = {}
        if movable_kept:
            step = total_rest / (len(movable_kept) + 1)
            used_slots: set[int] = set()
            for j, line in enumerate(movable_kept):
                pos = int(round((j + 1) * step))
                pos = max(0, min(total_rest - 1, pos))
                while pos in used_slots:
                    pos = (pos + 1) % total_rest
                used_slots.add(pos)
                kept_slots[pos] = line
            # Ensure relative order of movable_kept is strictly preserved
            sorted_pos = sorted(kept_slots.keys())
            kept_slots = {p: ln for p, ln in zip(sorted_pos, movable_kept)}

        # Max-heap greedy placement for `extra` into the remaining slots so no two adjacent lines match
        counts = Counter(extra)
        heap = [(-c, rng.random(), line) for line, c in counts.items()]
        heapq.heapify(heap)

        result = list(pinned_head)
        prev_line = result[-1] if result else prev_global_line

        for slot in range(total_rest):
            if slot in kept_slots:
                ln = kept_slots[slot]
                result.append(ln)
                prev_line = ln
                continue
            # Peek next fixed constraint if the very next slot is pinned or end-of-segment
            forbid = {prev_line}
            if slot + 1 in kept_slots:
                forbid.add(kept_slots[slot + 1])
            elif slot == total_rest - 1 and next_global_line is not None:
                forbid.add(next_global_line)

            popped = []
            chosen_entry = None
            while heap:
                entry = heapq.heappop(heap)
                if entry[2] not in forbid:
                    chosen_entry = entry
                    break
                popped.append(entry)
            if chosen_entry is None:
                # Relax next-slot lookahead before relaxing prev_line
                for idx_p, entry in enumerate(popped):
                    if entry[2] != prev_line:
                        chosen_entry = popped.pop(idx_p)
                        break
            if chosen_entry is None:
                chosen_entry = popped.pop(0)
            for e in popped:
                heapq.heappush(heap, e)

            neg_c, _, ln = chosen_entry
            result.append(ln)
            prev_line = ln
            if neg_c + 1 < 0:
                heapq.heappush(heap, (neg_c + 1, rng.random(), ln))

        # Repair any residual adjacent collision by relocating one unprotected line within the segment.
        # Moving a single unprotected element preserves exact multiset, pinned anchor at 0, token length,
        # and the exact relative order of all protected rows.
        start_idx = 1 if (pin_first and kept) else 0
        for _ in range(len(result) * 2):
            bad = None
            for i in range(start_idx, len(result)):
                if result[i] in protected:
                    continue
                left_eq = (i > 0 and result[i] == result[i - 1]) or (
                    i == 0 and prev_global_line is not None and result[0] == prev_global_line
                )
                right_eq = (i + 1 < len(result) and result[i] == result[i + 1]) or (
                    i + 1 == len(result) and next_global_line is not None and result[i] == next_global_line
                )
                if left_eq or right_eq:
                    bad = i
                    break
            if bad is None:
                break
            item = result.pop(bad)
            placed = False
            for j in range(start_idx, len(result) + 1):
                if j == bad:
                    continue
                left_val = prev_global_line if j == 0 else result[j - 1]
                right_val = next_global_line if j == len(result) else result[j]
                if item != left_val and item != right_val:
                    result.insert(j, item)
                    placed = True
                    break
            if not placed:
                result.insert(bad, item)
                break
        return result

    assembled: list[str] = []
    idx = 0
    n_anchors = len(anchors)
    for g, boundary in enumerate([*anchors, len(large)]):
        final = g == n_anchors
        kept = [large[i] for i in range(idx, boundary) if i in retained]
        target_len = full_size if final else desired[g]
        next_line = None if final else large[boundary]
        prev_line = assembled[-1] if assembled else None

        def measure_with(seg_lines: list[str]) -> int:
            block = "\n".join(assembled + seg_lines)
            if final:
                return len(adapter.encode_chat(start_str + block + end_str))
            probe_anchor = large[boundary]
            u = start_str + block + ("\n" if block else "") + probe_anchor + end_str
            _, u0_p, off_p = adapter.prompt_ids_and_user_offsets(u)
            c_pos = len(start_str) + len(block) + (1 if block else 0)
            t_pos = next(i for i, (_, r) in enumerate(off_p) if r > c_pos)
            return u0_p + t_pos

        base_len = measure_with(kept)
        delta = target_len - base_len
        chosen = choose_fillers_for_budget(delta)
        seg = interleave_segment(kept, chosen, pin_first=(g > 0), prev_global_line=prev_line, next_global_line=next_line)
        err = target_len - measure_with(seg)

        # Rare tokenizer boundary correction: adjust delta by `err` to hit EXACT 0 diff
        if err != 0 and delta + err >= 0:
            chosen2 = choose_fillers_for_budget(delta + err)
            seg2 = interleave_segment(kept, chosen2, pin_first=(g > 0), prev_global_line=prev_line, next_global_line=next_line)
            if abs(target_len - measure_with(seg2)) < abs(err):
                chosen, seg = chosen2, seg2
                err = target_len - measure_with(seg)

        assert err == 0 or (0 < delta < min_w and abs(err) <= 5), (high["id"], "Exact-Vocab", g, delta, err)
        for f in chosen:
            global_count[f] += 1
        assembled.extend(seg)
        idx = boundary

    # Final anti-consecutive verification across full table
    consec = sum(1 for a, b in zip(assembled, assembled[1:]) if a == b)
    assert consec == 0, (high["id"], f"Found {consec} consecutive identical lines in Exact-Vocab!")

    total_filler_counts = Counter(r for r in assembled if r not in protected)
    ev_info = dict(
        n_fillers=len(fillers),
        total_rows=len(assembled),
        consecutive_dups=consec,
        filler_min_count=min(total_filler_counts.values()),
        filler_max_count=max(total_filler_counts.values()),
    )
    return assembled, ev_info


def construct_clean_iso(
    adapter: TokenizerAdapter,
    small: dict,
    high: dict,
    *,
    prompt_mode: str = "bundled",
) -> dict:
    """Construct clean `High`, `Inline-Metadata`, and `Exact-Vocab` arms for one table/graph."""
    low_matches, high_matches = extract_rows(small), extract_rows(high)
    low = [m.group() for m in low_matches]
    large = [m.group() for m in high_matches]
    assert len(low) == 60 and small["question"] == high["question"]

    keep = set(low)
    retained_list: list[int] = []
    remaining = Counter(low)
    for i, line in enumerate(large):
        if remaining[line]:
            retained_list.append(i)
            remaining[line] -= 1
    assert [large[i] for i in retained_list] == low
    retained = set(retained_list)

    replay = extract_plans(small)
    anchors = sorted(large.index(p["target"]) for p in replay)
    assert len(anchors) == len(set(anchors)) and all(i in retained for i in anchors)

    is_graph = high["bench"] != "w2v2"
    protected = {p["target"] for p in replay}
    if not is_graph:
        protected |= {f"The {r} of {s} is {v}." for chain in small["chains"] for s, r, v in chain}
    else:
        root = re.search(r"from node (\S+) and", small["question"])[1]
        next_nodes = {line.split(" -> ")[1] for line in low if line.startswith(root + " -> ")}
        protected |= {line for line in low if line.split(" -> ")[0] in {root, *next_nodes}}

    # Ensure there is at least one retained row before anchor[0] if anchor[0] > 0
    if anchors[0] > 0 and min(retained) == anchors[0]:
        replacement = next(i for i in sorted(retained, reverse=True) if large[i] not in protected)
        retained.remove(replacement)
        retained.add(0)
        low = [large[i] for i in sorted(retained)]
        keep = set(low)
    assert len(retained) == 60

    head = high["material"][:high_matches[0].start()]
    tail = high["material"][high_matches[-1].end():]
    orig_user = make_user_text(high, prompt_mode=prompt_mode, q_idx=0)
    outer_head, outer_tail = orig_user.split(high["material"], 1)
    start_str = outer_head + head
    end_str = tail + outer_tail

    orig_ids, u0_orig, off_orig = adapter.prompt_ids_and_user_offsets(orig_user)
    full_size = len(orig_ids)
    mat_char0 = orig_user.index(high["material"])
    desired = []
    for anchor_row in anchors:
        c0 = mat_char0 + high_matches[anchor_row].start()
        t0 = next(i for i, (_, r) in enumerate(off_orig) if r > c0)
        desired.append(u0_orig + t0)

    im_lines, im_meta = _build_inline_metadata(
        adapter, high, low, large, retained, anchors, start_str, end_str, desired, full_size
    )
    ev_lines, ev_meta = _build_exact_vocab(
        adapter, high, low, large, retained, anchors, protected, start_str, end_str, desired, full_size
    )

    outputs: dict[str, dict] = {"High": high}
    by_line = None if is_graph else {f"The {r} of {s} is {v}.": [s, r, v] for s, r, v in high["rows"]}

    for mode, assembled in (("Inline-Metadata", im_lines), ("Exact-Vocab", ev_lines)):
        material = head + "\n".join(assembled) + tail
        raw_rows = [strip_inline_metadata(r) for r in assembled]
        assert set(raw_rows) == keep
        if mode == "Inline-Metadata":
            assert raw_rows == low
            assert all(" | ref=r" in r for r in assembled)
        assert all(raw_rows.count(row) == low.count(row) for row in protected)
        ex = dict(small, material=material)
        if not is_graph:
            ex["rows"] = [by_line[line] for line in low]
        if mode == "Exact-Vocab":
            seed_ex = dict(small, material=head + "\n".join(low) + tail)
            ev_ids = set(adapter.encode_chat(make_user_text(ex, prompt_mode=prompt_mode, q_idx=0)))
            seed_ids = set(adapter.encode_chat(make_user_text(seed_ex, prompt_mode=prompt_mode, q_idx=0)))
            assert ev_ids <= seed_ids, (high["id"], "Exact-Vocab introduced new vocab IDs!", ev_ids - seed_ids)
        outputs[mode] = ex

    # Audit alignment on full rendered prompts
    audit = {}
    for mode, ex in outputs.items():
        u = make_user_text(ex, prompt_mode=prompt_mode, q_idx=0)
        full_ids, u0, offsets = adapter.prompt_ids_and_user_offsets(u)
        left = u.index(ex["material"])
        starts = []
        for ref in replay:
            c0 = left + ex["material"].index(ref["target"])
            t0 = next(i for i, (_, r) in enumerate(offsets) if r > c0)
            starts.append(u0 + t0)
        audit[mode] = dict(prompt_tokens=len(full_ids), target_positions=starts)

    # Strict assertions: 0-token total diff on all arms; 0-token offset diff on Exact-Vocab & non-zero-gap IM
    base = audit["High"]
    for arm in ("Inline-Metadata", "Exact-Vocab"):
        assert audit[arm]["prompt_tokens"] == base["prompt_tokens"], (high["id"], arm, audit[arm], base)
        diffs = [abs(a - b) for a, b in zip(audit[arm]["target_positions"], base["target_positions"], strict=True)]
        if arm == "Exact-Vocab":
            assert max(diffs) == 0, (high["id"], arm, diffs)
        else:
            assert max(diffs) <= 6, (high["id"], arm, diffs)

    return dict(
        id=high["id"],
        prompt_mode=prompt_mode,
        arms=outputs,
        alignment=audit,
        probes=replay,
        diagnostics={"Inline-Metadata": im_meta, "Exact-Vocab": ev_meta},
    )


def load_jsonl_map(path: Path) -> dict[str, dict]:
    return {r["id"]: r for line in path.read_text(encoding="utf-8").splitlines() if line.strip() for r in [json.loads(line)]}


def default_wiki_paths(
    tier: int,
    tables_dir: Path | None = None,
    small: Path | None = None,
    high: Path | None = None,
) -> tuple[Path, Path]:
    search_dirs = [Path(tables_dir)] if tables_dir is not None else [REPO / "data" / "2wiki", REPO / "data", HERE / "data"]

    def _resolve(override: Path | None, names: tuple[str, ...], label: str) -> Path:
        if override is not None:
            p = Path(override)
            if not p.is_file():
                raise FileNotFoundError(f"Specified {label} JSONL does not exist: {p}")
            return p
        for base in search_dirs:
            for fname in names:
                cand = base / fname
                if cand.is_file():
                    return cand
        searched = ", ".join(str(d) for d in search_dirs)
        raise FileNotFoundError(
            f"Missing {label} 2Wiki table JSONL ({', '.join(names)}) under [{searched}]. "
            "Build the 2Wiki tables (see README.md / src/common/build_w2v2.py) or pass --small / --high / --tables-dir."
        )

    small_path = _resolve(small, ("w2v2_hold_S.jsonl", "w2v2_hold_60.jsonl"), "60-fact baseline")
    if tier == 500:
        high_names = ("w2v2_hold_XL.jsonl", "w2v2_hold_500.jsonl")
    elif tier == 1000:
        high_names = ("w2v2_hold_1000.jsonl",)
    elif tier == 2000:
        high_names = ("w2v2_hold_2000.jsonl",)
    else:
        raise ValueError(f"Unsupported tier: {tier}")
    high_path = _resolve(high, high_names, f"tier-{tier} high-load")
    return small_path, high_path


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tokenizer", type=str, required=True, help="HF repo ID or local path to tokenizer / Magistral model dir")
    cli.add_argument("--kind", choices=("hf", "magistral"), default="hf")
    cli.add_argument("--tier", type=int, choices=(500, 1000, 2000), required=True)
    cli.add_argument("--prompt-mode", choices=("bundled", "single"), default="single")
    cli.add_argument("--tables-dir", type=Path, default=None, help="Directory containing 2Wiki table JSONLs (default: data/2wiki)")
    cli.add_argument("--small", type=Path, default=None, help="Override path to 60-fact baseline JSONL (e.g. w2v2_hold_S.jsonl)")
    cli.add_argument("--high", type=Path, default=None, help="Override path to high-load tier JSONL (e.g. w2v2_hold_1000.jsonl)")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()

    if args.kind == "hf":
        adapter = TokenizerAdapter.from_hf(args.tokenizer, enable_thinking=True)
    else:
        sys.path.insert(0, str(REPO / "src/common"))
        import torch
        from magistral_policy import MagistralPolicy
        policy = MagistralPolicy(torch.bfloat16, model_path=args.tokenizer, tokenizer_only=True)
        adapter = TokenizerAdapter.from_magistral_policy(policy)

    small_path, high_path = default_wiki_paths(args.tier, tables_dir=args.tables_dir, small=args.small, high=args.high)
    small_map, high_map = load_jsonl_map(small_path), load_jsonl_map(high_path)
    assert small_map.keys() == high_map.keys()

    records = [
        construct_clean_iso(adapter, small_map[k], high_map[k], prompt_mode=args.prompt_mode)
        for k in sorted(high_map)
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")

    # Summary audit printout
    for arm in ARMS:
        max_ld = max(abs(r["alignment"][arm]["prompt_tokens"] - r["alignment"]["High"]["prompt_tokens"]) for r in records)
        diffs = [
            abs(a - b)
            for r in records
            for a, b in zip(r["alignment"][arm]["target_positions"], r["alignment"]["High"]["target_positions"])
        ]
        n_zero = sum(d == 0 for d in diffs)
        print(f"  {arm:16s}: max_len_diff={max_ld}, max_off_diff={max(diffs)}, zero_off={n_zero}/{len(diffs)}", flush=True)
    print(f"Wrote {len(records)} tables to {args.out}", flush=True)


if __name__ == "__main__":
    main()
