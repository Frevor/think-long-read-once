"""Build deterministic n=120 Sequential Bridge-Opaque Multi-Hop MuSiQue benchmark (Exp E3).

Fixes [H2] (`CT ~= QO` lexical-shortcut confound in 2-hop-dominated `module05/pairs.jsonl`):
  1. Strictly sequential chains ONLY:
     - `3hop1`: dependency refs `([], ['#1'], ['#2'])`
     - `4hop1`: dependency refs `([], ['#1'], ['#2'], ['#3'])`
     - ZERO `2hop` and ZERO parallel (`3hop2`, `4hop2`, `4hop3`) questions.
  2. Strict lexical opacity on ALL later hops (`hop >= 2`):
     - Every supporting paragraph for `hop >= 2` (`support[1:]`) has `<= 1` non-stopword
       content-word overlap with the surface `Question` (so `Question-Only` and
       `Question-First` cannot lexically shortcut Hop 2/3/4 without first resolving
       intermediate bridge entities!).
  3. Clean distractors (10 vs 50 nested paragraphs):
     - All 50 distractors (`10` with `low=True`, `40` with `low=False`) are scrubbed of
       every hop's gold answer (`len >= 3`), bridge entities, and supporting titles.
     - Hop-1 supporting titles are 100% strictly disjoint across all `n=120` selected items,
       and terminal/shared supporting titles have bounded multiplicity (greedy balanced by
       `final_hop_title` frequency to maximize cluster diversity / effective sample size).
  4. Schema is 100% drop-in compatible with `src/common/module05/run.py` and
     adds clean renderers for `Vanilla`, `Question-First`, `Question-Only`, and `Current-Table`.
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


from collections import Counter
import json
from pathlib import Path
import random
import re

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SRC = REPO / "data" / "musique_ans_v1.0_dev.jsonl"
OUT = HERE / "musique_opaque_n120.jsonl"

STOPWORDS = frozenset({
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "with", "by", "from", "as",
    "is", "was", "are", "were", "be", "been", "being", "who", "what", "which", "where",
    "when", "why", "how", "that", "this", "these", "those", "it", "its", "he", "she",
    "they", "his", "her", "their", "and", "or", "but", "not", "no", "into", "out", "up",
    "down", "over", "under", "between", "through", "during", "before", "after", "above",
    "below", "about", "against", "did", "do", "does", "had", "has", "have", "name",
    "called", "known", "also", "such", "than", "then", "there", "here", "one", "two",
    "would", "could", "should", "will", "whose", "whom", "first", "located", "born",
    "year", "years", "city", "county", "state", "country",
})

PROMPT_INSTR = (
    "Use the paragraphs to answer the question. Rely on the given text. "
    "In your reasoning, report each evidence lookup on its own line as "
    "'Step N [paragraph ID]: short answer to the lookup', numbering steps in dependency order. "
    "Return your answer on a separate line as 'Final Answer: short answer'."
)


def words(s: str) -> str:
    return " ".join(re.findall(r"\w+", (s or "").casefold()))


def content_words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", (s or "").lower()) if len(w) >= 3 and w not in STOPWORDS}


def is_strictly_sequential(record: dict) -> tuple[bool, str]:
    """Return `(ok, hop_type)` iff record is strictly sequential `3hop1` or `4hop1`."""
    hop_type = record["id"].split("__")[0]
    if hop_type not in ("3hop1", "4hop1"):
        return False, hop_type
    decomp = record["question_decomposition"]
    expected_len = 3 if hop_type == "3hop1" else 4
    if len(decomp) != expected_len:
        return False, hop_type
    refs = [re.findall(r"#\d+", h["question"]) for h in decomp]
    expected_refs = [[]] + [[f"#{i}"] for i in range(1, expected_len)]
    return refs == expected_refs, hop_type


def later_hop_overlaps(question: str, support_paragraphs: list[dict]) -> list[int]:
    """Return content-word overlap counts with surface `question` for each hop >= 2 paragraph."""
    qw = content_words(question)
    return [len(qw & content_words(p["title"] + " " + p["paragraph_text"])) for p in support_paragraphs[1:]]


def select_paragraphs(ex: dict, level: str) -> list[dict]:
    assert level in ("10", "50"), level
    return [p for p in ex["paragraphs"] if level == "50" or p["is_supporting"] or p.get("low")]


def render_paragraphs(ex: dict, level: str) -> str:
    return "\n\n".join(
        f"[Paragraph {p['label']}] {p['title']}\n{p['paragraph_text']}"
        for p in select_paragraphs(ex, level)
    )


def render_user_content(ex: dict, level: str, arm: str = "Vanilla") -> tuple[str, str]:
    """Return `(raw_paragraphs, user_content)` for `Vanilla`, `Question-First`, `Question-Only`, `Current-Table`."""
    raw = render_paragraphs(ex, level)
    if arm == "Question-First":
        content = f"Question: {ex['question']}\n\nParagraphs:\n{raw}\n\nQuestion: {ex['question']}\n\n{PROMPT_INSTR}"
    elif arm in ("Vanilla", "Question-Only", "Current-Table", "NoWait"):
        content = f"Paragraphs:\n{raw}\n\nQuestion: {ex['question']}\n\n{PROMPT_INSTR}"
    else:
        raise ValueError(f"Unknown MuSiQue arm: {arm}")
    return raw, content


def build(target_n: int = 120, max_later_hop_overlap: int = 1, seed: int = 202705) -> list[dict]:
    with SRC.open(encoding="utf-8") as stream:
        src = [json.loads(line) for line in stream if line.strip()]

    # Build clean global distractor pool from non-supporting paragraphs (>= 30 words)
    distractor_pool: dict[str, tuple[str, str]] = {}
    for record in src:
        for p in record["paragraphs"]:
            if not p["is_supporting"] and len(p["paragraph_text"].split()) >= 30:
                distractor_pool.setdefault(words(p["title"]), (p["title"], p["paragraph_text"]))

    # Filter all strictly sequential, bridge-opaque eligible records
    eligible = []
    for record in src:
        if not record.get("answerable"):
            continue
        ok_seq, hop_type = is_strictly_sequential(record)
        if not ok_seq:
            continue
        decomp = record["question_decomposition"]
        by_key = {p["idx"]: p for p in record["paragraphs"]}
        ids = [h["paragraph_support_idx"] for h in decomp]
        if len(set(ids)) != len(decomp):
            continue
        support = [by_key[k] for k in ids]
        if not all(p["is_supporting"] for p in support):
            continue
        answers = [words(h["answer"]) for h in decomp]
        if not all(
            a and (" " + a + " ") in (" " + words(p["title"] + " " + p["paragraph_text"]) + " ")
            for a, p in zip(answers, support, strict=True)
        ):
            continue
        ovs = later_hop_overlaps(record["question"], support)
        if max(ovs) > max_later_hop_overlap:
            continue
        eligible.append((hop_type, max(ovs), sum(ovs), record, support, answers, ovs))

    rng = random.Random(seed)
    # Assign deterministic tie-break rank; greedily maximize supporting-title diversity
    # while requiring 100% unique hop-1 supporting titles and prioritizing max_ov=0 first.
    ranked = [(rng.random(), item) for item in eligible]

    seen_hop1_titles: set[str] = set()
    title_counts: Counter[str] = Counter()
    final_title_counts: Counter[str] = Counter()
    max_title_freq = 6
    max_final_freq = 5
    cases: list[dict] = []
    remaining = list(ranked)

    while remaining and len(cases) < target_n:
        # Greedily select eligible item balancing terminal-chain (`final_hop_title`) diversity first,
        # then max shared supporting-title count, then lowest opacity overlap
        best_idx = None
        best_key = None
        for idx, (tie, item) in enumerate(remaining):
            hop_type, max_ov, sum_ov, record, support, answers, ovs = item
            h1_title = words(support[0]["title"])
            if h1_title in seen_hop1_titles:
                continue
            final_title = words(support[-1]["title"])
            titles = {words(p["title"]) for p in support}
            cur_final_freq = final_title_counts[final_title]
            cur_max_freq = max(title_counts[t] for t in titles)
            if cur_final_freq >= max_final_freq or cur_max_freq >= max_title_freq:
                continue
            key = (cur_final_freq, cur_max_freq, sum(title_counts[t] for t in titles), max_ov, sum_ov, tie)
            if best_key is None or key < best_key:
                best_key = key
                best_idx = idx
        if best_idx is None:
            break
        _, item = remaining.pop(best_idx)
        hop_type, max_ov, sum_ov, record, support, answers, ovs = item
        h1_title = words(support[0]["title"])
        final_title = words(support[-1]["title"])
        titles = {words(p["title"]) for p in support}

        decomp = record["question_decomposition"]
        # Ban all hop answers, aliases, and supporting titles from distractors
        all_ans = answers + [words(record["answer"])] + [words(a) for a in record.get("answer_aliases", [])]
        lexemes = {a for a in all_ans if len(a) >= 3} | {t for t in titles if len(t) >= 3}
        own_titles = {words(p["title"]) for p in record["paragraphs"]}
        candidates = sorted(distractor_pool.keys() - own_titles)
        rng.shuffle(candidates)

        distractors = []
        for key in candidates:
            title, body = distractor_pool[key]
            normalized = " " + words(title + " " + body) + " "
            if not any((" " + term + " ") in normalized for term in lexemes):
                distractors.append(dict(title=title, paragraph_text=body, is_supporting=False))
            if len(distractors) == 50:
                break
        if len(distractors) < 50:
            continue

        supported = [dict(p, step=i + 1) for i, p in enumerate(support)]
        distractors = [dict(p, low=(i < 10)) for i, p in enumerate(distractors)]
        paragraphs = supported + distractors
        rng.shuffle(paragraphs)
        for i, p in enumerate(paragraphs):
            p["label"] = i + 1

        cases.append(dict(
            id=record["id"],
            hop_type=hop_type,
            n_hops=len(decomp),
            question=record["question"],
            answer=record["answer"],
            aliases=record.get("answer_aliases", []),
            decomp=decomp,
            later_hop_q_overlaps=ovs,
            max_later_hop_q_overlap=max_ov,
            hop1_title=support[0]["title"],
            final_hop_title=support[-1]["title"],
            paragraphs=paragraphs,
        ))
        seen_hop1_titles.add(h1_title)
        final_title_counts[final_title] += 1
        for t in titles:
            title_counts[t] += 1

    assert len(cases) == target_n, f"Only found {len(cases)} opaque cases (wanted {target_n})"
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in cases), encoding="utf-8")

    type_counts = Counter(c["hop_type"] for c in cases)
    ov_counts = Counter(c["max_later_hop_q_overlap"] for c in cases)
    n_unique_final = len(final_title_counts)
    n_unique_ans = len({words(c["answer"]) for c in cases})
    cluster_sizes = list(final_title_counts.values())
    deff_05 = 1.0 + 0.5 * (sum(m * m for m in cluster_sizes) / sum(cluster_sizes) - 1.0)
    meta = dict(
        path=str(OUT.relative_to(REPO)).replace("\\", "/"),
        n=len(cases),
        seed=seed,
        max_later_hop_overlap=max_later_hop_overlap,
        hop_types=dict(type_counts),
        max_overlap_hist=dict(ov_counts),
        unique_hop1_titles=len(seen_hop1_titles),
        unique_final_hop_titles=n_unique_final,
        unique_gold_answers=n_unique_ans,
        unique_support_titles=len(title_counts),
        max_final_hop_title_freq=max(final_title_counts.values()),
        max_shared_title_freq=max(title_counts.values()),
        deff_icc05=round(deff_05, 3),
        neff_icc05=round(len(cases) / deff_05, 2),
        eligible_pool_size=len(eligible),
    )
    (HERE / "musique_opaque_n120.meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Built {OUT}: n={len(cases)}, hop_types={dict(type_counts)}, max_ov={dict(ov_counts)}", flush=True)
    return cases


def main() -> None:
    import argparse

    global SRC, OUT
    ap = argparse.ArgumentParser(description="Build n=120 bridge-opaque sequential MuSiQue benchmark.")
    ap.add_argument("--input", type=Path, default=SRC, help="Path to musique_ans_v1.0_dev.jsonl")
    ap.add_argument("--out", type=Path, default=OUT, help="Output JSONL path")
    ap.add_argument("--target-n", type=int, default=120)
    ap.add_argument("--seed", type=int, default=20260409)
    args = ap.parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(
            f"Missing MuSiQue dev JSONL: {args.input}. Download MuSiQue v1.0 dev and pass `--input /path/to/musique_ans_v1.0_dev.jsonl`."
        )
    SRC = args.input
    OUT = args.out
    build(target_n=args.target_n, seed=args.seed)


if __name__ == "__main__":
    main()
