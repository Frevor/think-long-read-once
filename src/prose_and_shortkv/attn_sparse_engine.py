"""Shared Zero-Regex, Training-Free, Short-Context Attention-Guided Sparse KV Refresh Engine (P2 & P1).

Key mechanisms:
  1. Zero-Regex Candidate Scoring (`WindowAttentionProbe`):
     Ranks candidate slots (table rows or natural-language Wikipedia articles) purely using the model's
     own post-RoPE query-key dot-product logits over a trailing window of `W` tokens (`W=1` for surgical
     single-step probes; `W=16` for online sentence-boundary probes), vectorized on GPU via `scatter_reduce_`
     (`amax` over tokens inside each slot and across the `W`-token window, averaged across heads).
     Supports both:
       - `head_mode="upper_half"` (100% calibration-free: ALL attention heads in layers `[L//2, L)`)
       - `head_mode="calib9"` (the 9 low-load calibrated retrieval heads from `mechanism.heads.json`)
  2. True Low-Compute Short-Context Re-Prefill (`short_reencode_and_splice`, ~1.08x-1.15x total FLOPs):
     Instead of re-encoding all `16,500` context tokens, runs a forward pass ONLY on:
       `short_ids = header_ids + lens_ids + concat(slot_tokens[j] for j in top_k_slots)` (~450-650 tokens!)
     Then shifts each selected slot's freshly computed keys from its contiguous short-buffer offset `u_j`
     to its exact original prompt offset `a_j` via orthogonal FP32 RoPE group rotation `R(a_j - u_j)`,
     splices `(K_rot, V_fresh)` across all layers `0..L-1` into the working static KV cache, and replays
     `rest_ids` (`question_suffix + generated_so_far`) so decoding queries co-align (`Delta_q . Delta_k`).
  3. Exact Analytical Forward FLOPs Ledger (`ForwardFlopsTracker`):
     Tracks every forward pass `(queries, history)` using the exact linear + quadratic attention + LM-head
     equation from `extract_gems_z1_z4.py`.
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


from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import re
import sys
from typing import Any, Callable

import torch
from transformers import DynamicCache

RD_ROOT = Path(__file__).resolve().parents[2]
POLISH_ROOT = RD_ROOT / "src"
P0_DIR = RD_ROOT / "src" / "kv_surgery"
if str(P0_DIR) not in sys.path:
    sys.path.insert(0, str(P0_DIR))

from run_p0_singleq import (  # noqa: E402
    HEAD_PATHS,
    Policy4,
    _clear_cache,
    _layers,
    cache_from_pairs,
    prefill_ids,
)


# ---------------------------------------------------------------------------
# 1. Exact Analytical Forward FLOPs Accounting (matching extract_gems_z1_z4.py)
# ---------------------------------------------------------------------------

def make_model_flops_fn(policy: Policy4) -> Callable[[int, int], float]:
    """Build exact per-call forward FLOPs function `(queries, history) -> flops` from model config."""
    cfg = policy._lm.config
    L = int(cfg.num_hidden_layers)
    d = int(cfg.hidden_size)
    H = int(cfg.num_attention_heads)
    H_kv = int(getattr(cfg, "num_key_value_heads", H))
    D = int(getattr(cfg, "head_dim", None) or (d // H))
    ff = int(cfg.intermediate_size)
    V = int(getattr(cfg, "vocab_size", None) or policy.model.config.vocab_size)
    width = H * D
    linear_per_tok = 2 * L * (d * (H * D + 2 * H_kv * D + H * D) + 3 * d * ff)
    output_head = 2 * V * d  # logits_to_keep=1

    def flops_call(queries: int, history: int) -> float:
        if queries <= 0:
            return 0.0
        pairs = queries * history + (queries * (queries + 1)) // 2
        return float(linear_per_tok * queries + 4 * L * width * pairs + output_head)

    return flops_call


@dataclass
class ForwardFlopsTracker:
    flops_fn: Callable[[int, int], float]
    prefill_flops: float = 0.0
    decode_flops: float = 0.0
    probe_flops: float = 0.0
    reencode_flops: float = 0.0
    replay_flops: float = 0.0
    n_reencodes: int = 0
    reencoded_tokens_total: int = 0
    replay_tokens_total: int = 0

    def add_prefill(self, queries: int, history: int = 0) -> None:
        self.prefill_flops += self.flops_fn(queries, history)

    def add_decode(self, queries: int, history: int) -> None:
        self.decode_flops += self.flops_fn(queries, history)

    def add_probe(self, queries: int, history: int) -> None:
        self.probe_flops += self.flops_fn(queries, history)

    def add_reencode(self, short_tokens: int) -> None:
        self.reencode_flops += self.flops_fn(short_tokens, 0)
        self.n_reencodes += 1
        self.reencoded_tokens_total += short_tokens

    def add_replay(self, replay_tokens: int, base_len: int) -> None:
        self.replay_flops += self.flops_fn(replay_tokens, base_len)
        self.replay_tokens_total += replay_tokens

    @property
    def incremental_flops(self) -> float:
        return self.decode_flops + self.probe_flops + self.reencode_flops + self.replay_flops

    @property
    def total_flops(self) -> float:
        return self.prefill_flops + self.incremental_flops

    def summary_tflops(self) -> dict[str, Any]:
        return dict(
            prefill_tflops=round(self.prefill_flops / 1e12, 3),
            decode_tflops=round(self.decode_flops / 1e12, 3),
            probe_tflops=round(self.probe_flops / 1e12, 3),
            reencode_tflops=round(self.reencode_flops / 1e12, 3),
            replay_tflops=round(self.replay_flops / 1e12, 3),
            incremental_tflops=round(self.incremental_flops / 1e12, 3),
            total_tflops=round(self.total_flops / 1e12, 3),
            n_reencodes=self.n_reencodes,
            reencoded_tokens_total=self.reencoded_tokens_total,
            replay_tokens_total=self.replay_tokens_total,
        )


def vanilla_flops_tflops(policy: Policy4, prompt_tokens: int, gen_tokens: int, truncated: bool) -> dict[str, float]:
    fn = make_model_flops_fn(policy)
    pf = fn(prompt_tokens, 0)
    steps = gen_tokens + (0 if truncated else 1)
    inc = sum(fn(1, prompt_tokens + step - 1) for step in range(1, steps))
    return dict(
        prefill_tflops=round(pf / 1e12, 3),
        incremental_tflops=round(inc / 1e12, 3),
        total_tflops=round((pf + inc) / 1e12, 3),
    )


# ---------------------------------------------------------------------------
# 2. Generic Token-Exact Slot Span Finder (Tables AND Wikipedia Prose, Qwen & Magistral)
# ---------------------------------------------------------------------------

def slot_positions_generic(
    policy: Policy4,
    user_content: str,
    material: str,
    line_pattern: str = r"(?m)^The .+$",
) -> tuple[list[str], list[tuple[int, int]]]:
    """Return `(slot_headers, non_overlapping_prompt_token_spans)` for both Qwen3 and Magistral-24B."""
    matches = list(re.finditer(line_pattern, material))
    assert matches, f"No slot matches for pattern {line_pattern!r}"

    if policy.is_magistral:
        _, u0, offsets = policy.mp.prompt_ids_and_user_offsets(user_content)
        base = user_content.index(material)
    else:
        rendered = policy.render_qwen(user_content)
        base = rendered.index(material)
        enc = policy.tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc.offset_mapping
        u0 = 0

    start = stop = 0
    raw_spans: list[tuple[int, int]] = []
    labels: list[str] = []
    for m in matches:
        c0, c1 = base + m.start(), base + m.end()
        while start < len(offsets) and offsets[start][1] <= c0:
            start += 1
        stop = max(start, stop)
        while stop < len(offsets) and offsets[stop][0] < c1:
            stop += 1
        raw_spans.append((u0 + start, u0 + stop))
        labels.append(m.group()[:120])

    # Guarantee strict non-overlap `a_0 < b_0 <= a_1 < b_1 ...`
    spans: list[tuple[int, int]] = []
    for idx, (a, b) in enumerate(raw_spans):
        if idx + 1 < len(raw_spans) and b > raw_spans[idx + 1][0]:
            b = raw_spans[idx + 1][0]
        assert a < b, f"Empty slot span at idx={idx}: ({a}, {b})"
        spans.append((a, b))
    return labels, spans


# ---------------------------------------------------------------------------
# 3. Vectorized GPU Window Attention Scorer (Zero Regex, Calib9 & Zero-Calib UpperHalf)
# ---------------------------------------------------------------------------

def build_head_selection(policy: Policy4, head_mode: str = "upper_half") -> dict[int, list[int]]:
    """Build `{layer_idx: [head_idx, ...]}` map.
      - `calib9`: 9 low-load calibrated retrieval heads from `mechanism.heads.json`
      - `upper_half`: 100% calibration-free — all heads across layers `[L // 2, L)`
      - `hybrid`: union of `calib9` and all heads in `[L // 2, (3 * L) // 4)`
    """
    cfg = policy._lm.config
    L = int(cfg.num_hidden_layers)
    H = int(cfg.num_attention_heads)
    head_map: dict[int, set[int]] = defaultdict(set)

    if head_mode in ("calib9", "hybrid"):
        import json
        hdata = json.loads(HEAD_PATHS[policy.model_name].read_text(encoding="utf-8"))
        for h in hdata["heads"]:
            head_map[int(h["layer_zero_based"])].add(int(h["head_zero_based"]))

    if head_mode == "upper_half":
        for l_idx in range(L // 2, L):
            head_map[l_idx].update(range(H))
    elif head_mode == "hybrid":
        for l_idx in range(L // 2, (3 * L) // 4):
            head_map[l_idx].update(range(H))
    elif head_mode != "calib9":
        raise ValueError(f"Unknown head_mode: {head_mode}")

    return {l_idx: sorted(hs) for l_idx, hs in sorted(head_map.items())}


class WindowAttentionProbe:
    """Zero-regex GPU slot scorer aggregating max query-key logits over a trailing `W`-token window."""

    def __init__(
        self,
        policy: Policy4,
        spans: list[tuple[int, int]],
        head_map: dict[int, list[int]],
        window: int = 16,
    ):
        self.policy = policy
        self.registry = policy._attn_registry
        self.original = self.registry["sdpa"]
        self.spans = spans
        self.n_slots = len(spans)
        self.left = spans[0][0]
        self.right = spans[-1][1]
        self.head_map = head_map
        self.total_heads = sum(len(v) for v in head_map.values())
        self.window = max(1, int(window))

        # Precompute token -> slot_id lookup tensor on GPU (`n_slots` is sentinel bucket for any inter-slot tokens)
        ctx_len = self.right - self.left
        tok_to_slot = torch.full((ctx_len,), self.n_slots, dtype=torch.long, device=policy.device)
        for j, (a, b) in enumerate(spans):
            tok_to_slot[a - self.left : b - self.left] = j
        self.tok_to_slot = tok_to_slot
        self.slot_score_sum = torch.zeros((self.n_slots,), dtype=torch.float32, device=policy.device)
        self.heads_counted = 0

    def reset(self) -> None:
        self.slot_score_sum.zero_()
        self.heads_counted = 0

    def __call__(self, module, query, key, value, attention_mask=None, scaling=None, **kwargs):
        selected = self.head_map.get(module.layer_idx)
        if selected:
            w = min(self.window, int(query.shape[2]))
            groups = [h // module.num_key_value_groups for h in selected]
            q = query[0, selected, -w:, :].float()                     # [H_sel, w, D]
            k = key[0, groups, self.left : self.right, :].float()      # [H_sel, T_ctx, D]
            # Logits over trailing window: [H_sel, w, T_ctx] -> max over window `w`: [H_sel, T_ctx]
            scores_tok = (torch.einsum("hwd,htd->hwt", q, k) * float(scaling)).amax(dim=1)
            H_sel = scores_tok.shape[0]
            slot_max = torch.full(
                (H_sel, self.n_slots + 1), -1e9, dtype=torch.float32, device=scores_tok.device
            )
            idx_expand = self.tok_to_slot.unsqueeze(0).expand(H_sel, -1)
            slot_max.scatter_reduce_(1, idx_expand, scores_tok, reduce="amax", include_self=True)
            self.slot_score_sum += slot_max[:, : self.n_slots].sum(dim=0)
            self.heads_counted += H_sel
        return self.original(module, query, key, value, attention_mask=attention_mask, scaling=scaling, **kwargs)

    @torch.inference_mode()
    def probe_tokens(
        self,
        token_ids: list[int],
        cache: DynamicCache,
        pos0: int,
    ) -> tuple[Any, DynamicCache, torch.Tensor]:
        """Forward `token_ids` (length 1..W) with SDPA hook active and return `(out, cache, slot_scores_cpu)`."""
        self.reset()
        self.registry["sdpa"] = self
        try:
            t = torch.tensor([token_ids], dtype=torch.long, device=self.policy.device)
            p = torch.arange(pos0, pos0 + len(token_ids), dtype=torch.long, device=self.policy.device)[None]
            out = self.policy.model(
                input_ids=t,
                past_key_values=cache,
                position_ids=p,
                use_cache=True,
                logits_to_keep=1,
            )
            assert self.heads_counted == self.total_heads, f"Counted {self.heads_counted} != {self.total_heads}"
            scores_cpu = (self.slot_score_sum / float(max(1, self.heads_counted))).detach().cpu()
            return out, out.past_key_values, scores_cpu
        finally:
            self.registry["sdpa"] = self.original


def truncate_cache_inplace(cache: DynamicCache, keep_len: int) -> None:
    """Truncate a live `DynamicCache` back to `keep_len` tokens in-place."""
    if hasattr(cache, "layers"):
        for layer in cache.layers:
            layer.keys = layer.keys[:, :, :keep_len, :]
            layer.values = layer.values[:, :, :keep_len, :]
    else:
        for i in range(len(cache.key_cache)):
            cache.key_cache[i] = cache.key_cache[i][:, :, :keep_len, :]
            cache.value_cache[i] = cache.value_cache[i][:, :, :keep_len, :]


# ---------------------------------------------------------------------------
# 4. Short-Context Re-Prefill & RoPE-Aligned Splice (~1.08x-1.15x FLOPs)
# ---------------------------------------------------------------------------

def build_short_reencode_buffer(
    policy: Policy4,
    full_prompt_ids: list[int],
    header_ids: list[int],
    lens_ids: list[int],
    spans: list[tuple[int, int]],
    selected_indices: list[int],
) -> tuple[list[int], list[tuple[int, int, int, int]]]:
    """Construct `short_ids = header_ids + lens_ids + selected_slots` directly in token-ID space.

    Returns `(short_ids, slices)` where each entry in `slices` is `(orig_a, orig_b, short_u, short_v)`
    satisfying `(short_v - short_u) == (orig_b - orig_a)` by construction.
    """
    sorted_sel = sorted(set(selected_indices))
    short_ids = list(header_ids) + list(lens_ids)
    slices: list[tuple[int, int, int, int]] = []
    nl_ids = policy.encode_raw("\n")

    for k_i, j in enumerate(sorted_sel):
        a, b = spans[j]
        u = len(short_ids)
        short_ids.extend(full_prompt_ids[a:b])
        v = len(short_ids)
        assert (v - u) == (b - a)
        slices.append((a, b, u, v))

        # Preserve exact inter-slot separator token if `spans[j]` did not absorb trailing newline
        if k_i + 1 < len(sorted_sel):
            next_j = sorted_sel[k_i + 1]
            if next_j == j + 1 and spans[j + 1][0] > b:
                short_ids.extend(full_prompt_ids[b : spans[j + 1][0]])
            elif "\n" not in policy.decode([full_prompt_ids[b - 1]]):
                short_ids.extend(nl_ids)

    return short_ids, slices


@torch.inference_mode()
def short_reencode_to_cpu_pairs(
    policy: Policy4,
    working_base_cpu: list[tuple[torch.Tensor, torch.Tensor]],
    full_prompt_ids: list[int],
    header_ids: list[int],
    lens_ids: list[int],
    spans: list[tuple[int, int]],
    selected_indices: list[int],
    *,
    update_working_inplace: bool = False,
    flops: ForwardFlopsTracker | None = None,
    chunk: int = 4096,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], int]:
    """Run short forward pass on `header + lens + selected_slots` (~450-650 tokens) and splice `(K_rot, V)`
    into a CPU KV pair list of length `len(header_ids) + len(context_ids)`.
    """
    if not selected_indices:
        return working_base_cpu, 0

    short_ids, slices = build_short_reencode_buffer(
        policy, full_prompt_ids, header_ids, lens_ids, spans, selected_indices
    )
    if flops is not None:
        flops.add_reencode(len(short_ids))

    _, scache = prefill_ids(policy, short_ids, cache=None, pos0=0, chunk=chunk)
    s_layers = _layers(scache)

    out_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for i, ((bk, bv), (sk, sv)) in enumerate(zip(working_base_cpu, s_layers, strict=True)):
        k_dst = bk if update_working_inplace else bk.clone()
        v_dst = bv if update_working_inplace else bv.clone()
        for a, b, u, v in slices:
            # sk[:, :, u:v] is at RoPE position `u..v-1`; rotate by `+(a - u)` to match slot `a..b-1`!
            k_rot = policy.rotate_keys_fp32(sk[:, :, u:v], a - u).detach().cpu()
            k_dst[:, :, a:b] = k_rot
            v_dst[:, :, a:b] = sv[:, :, u:v].detach().cpu()
        out_pairs.append((k_dst, v_dst))

    _clear_cache(scache)
    del scache
    torch.cuda.empty_cache()
    return out_pairs, len(short_ids)


# ---------------------------------------------------------------------------
# 5. End-to-End Online Zero-Regex Attention-Guided Sparse KV Decoder
# ---------------------------------------------------------------------------

@torch.inference_mode()
def decode_online_attn_sparse(
    policy: Policy4,
    static_base_cpu: list[tuple[torch.Tensor, torch.Tensor]],
    full_prompt_ids: list[int],
    header_ids: list[int],
    context_ids: list[int],
    suffix_ids: list[int],
    spans: list[tuple[int, int]],
    question: str,
    *,
    top_k: int = 15,
    head_mode: str = "calib9",
    probe_window: int = 32,
    min_new_slots: int = 2,
    min_gap: int = 32,
    max_gap: int = 80,
    max_events: int = 12,
    max_new_tokens: int = 3072,
    include_shared_prefill_in_flops: bool = True,
) -> tuple[list[int], list[dict[str, Any]], dict[str, Any]]:
    """Zero-regex, training-free online decoding with short-context attention-guided Top-K KV refresh."""
    device = policy.device
    s = len(header_ids)
    c = len(context_ids)
    base_len = s + c
    prompt_len = base_len + len(suffix_ids)

    flops = ForwardFlopsTracker(make_model_flops_fn(policy))
    if include_shared_prefill_in_flops:
        flops.add_prefill(prompt_len, 0)
    else:
        flops.add_prefill(len(suffix_ids), base_len)

    # Persistent working copy of `(header + context)` KV so earlier-hop refreshed slots stay alive!
    working_cpu = [(k.clone(), v.clone()) for k, v in static_base_cpu]
    head_map = build_head_selection(policy, head_mode=head_mode)
    probe = WindowAttentionProbe(policy, spans=spans, head_map=head_map, window=probe_window)

    cache = cache_from_pairs(working_cpu, device=device)
    out, cache = prefill_ids(policy, suffix_ids, cache=cache, pos0=base_len, chunk=4096)
    logits = out.logits[:, -1, :]

    generated: list[int] = []
    events: list[dict[str, Any]] = []
    refreshed_ever: set[int] = set()
    last_check = 0

    while len(generated) < max_new_tokens:
        tok = int(logits[0].argmax().item())
        if tok in policy.eos:
            break
        generated.append(tok)
        n = len(generated)
        if n >= max_new_tokens:
            break

        in_thinking = (policy.close_id not in generated)
        should_probe = False
        if in_thinking and len(events) < max_events:
            gap = n - last_check
            if gap >= max_gap:
                should_probe = True
            elif gap >= min_gap:
                tail = policy.decode(generated[-4:])
                if ".\n" in tail or "\n\n" in tail or tail.endswith(".") or tail.endswith("?\n"):
                    should_probe = True

        if should_probe:
            last_check = n
            # Re-probe the trailing `W` tokens (including `tok` which has not been forwarded yet!)
            all_tail = suffix_ids + generated
            w_eff = min(probe_window, len(all_tail))
            # Current cache holds `base_len + len(suffix_ids) + (n - 1)` tokens (everything before `tok`).
            keep_len = prompt_len + n - w_eff
            truncate_cache_inplace(cache, keep_len)
            probe_ids = all_tail[-w_eff:]
            out_p, cache, slot_scores = probe.probe_tokens(probe_ids, cache=cache, pos0=keep_len)
            flops.add_probe(w_eff, keep_len)

            k_eff = min(top_k, len(spans))
            top_idx = [int(x) for x in torch.topk(slot_scores, k=k_eff).indices.tolist()]
            new_slots = [j for j in top_idx if j not in refreshed_ever]

            if len(new_slots) >= min_new_slots:
                _, _, th_text, _, _ = policy.extract_think_span_and_text(generated)
                lens_text = f"Question: {question}\nMy reasoning so far: {th_text[-1500:]}\n\n"
                lens_ids = policy.encode_raw(lens_text)
                rest_ids = suffix_ids + generated

                _clear_cache(cache)
                del cache
                torch.cuda.empty_cache()

                # Refresh all `top_idx` slots (~1.5% of table / ~3.3% of articles) in a ~480-token short pass
                working_cpu, short_len = short_reencode_to_cpu_pairs(
                    policy,
                    working_cpu,
                    full_prompt_ids,
                    header_ids,
                    lens_ids,
                    spans,
                    top_idx,
                    update_working_inplace=True,
                    flops=flops,
                )
                refreshed_ever.update(top_idx)

                cache = cache_from_pairs(working_cpu, device=device)
                out_r, cache = prefill_ids(policy, rest_ids, cache=cache, pos0=base_len, chunk=4096)
                flops.add_replay(len(rest_ids), base_len)
                logits = out_r.logits[:, -1, :]

                events.append(dict(
                    after=n,
                    short_reencode_tokens=short_len,
                    lens_tokens=len(lens_ids),
                    replay_tokens=len(rest_ids),
                    n_refreshed_pass=len(top_idx),
                    n_new_slots=len(new_slots),
                    n_cumulative_slots=len(refreshed_ever),
                    pass_fraction=round(len(top_idx) / len(spans), 5),
                    cumulative_fraction=round(len(refreshed_ever) / len(spans), 5),
                    top5_slots=top_idx[:5],
                ))
            else:
                # Probe left `cache` at `prompt_len + n` (including `tok`!) so `out_p` already has next logits!
                logits = out_p.logits[:, -1, :]
        else:
            out, cache = prefill_ids(policy, [tok], cache=cache, pos0=prompt_len + n - 1, chunk=1)
            flops.add_decode(1, prompt_len + n - 1)
            logits = out.logits[:, -1, :]

    _clear_cache(cache)
    del cache, working_cpu
    torch.cuda.empty_cache()
    return generated, events, flops.summary_tflops()
