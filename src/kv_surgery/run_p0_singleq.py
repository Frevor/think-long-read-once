"""P0b & P0c Unified Runner: Pure Single-Question 4-Model KV Surgery + End-to-End Online Sparse (~0.4%) KV Refresh.

Covers all 4 protagonist open-weight reasoning models on single-question unbundled 2Wiki:
  - Qwen3-8B      (1,000 rows, L_split = 20)
  - Qwen3-14B     (1,000 rows, L_split = 23)
  - Qwen3-32B     (1,000 rows, L_split = 45)
  - Magistral-24B (2,000 rows, L_split = 18)

Modes:
  1. --mode unit_test:
     Verifies row-span alignment, FP32 RoPE slice shift == full shift, sparse-all == full ReRead,
     sparse-empty == untouched Vanilla, and Capture hook compatibility.
  2. --mode surgery (P0b):
     Accrues `target_branches` (default 25) pure single-question Hop-2+ entity-misread branches from the
     66 strictly disjoint tables in fixed deterministic order (using ONLY the single question `q_text`
     for both prompting and `named` entity matching — zero 8-question bundled contamination!), then runs:
       - Vanilla (Static Read-Once)
       - ReRead-Full (100% table rows refreshed, lens dropped)
       - K+V (Full-layer K+V refreshed ONLY on ~0.4% single-question named rows)
       - Up-Vanilla_Down-KV (Coherent Late-Layer KV Only on named rows)
       - Up-KV_Down-Vanilla (Coherent Early-Layer KV Only on named rows)
       - Up-KV_Down-K (Early K+V + Late K Only, 100% Frozen Late Static V on named rows)
       - K-only, V-only, Trace-Before
       - Reverse Necessity: Rev-Named vs 3-seed quartile-matched Rev-Matched
       - Exact 3-term q.k co-alignment bilinear decomposition + Vanilla target-row rank (P2 recall@k probe)
  3. --mode online_sparse (P0c):
     Zero-oracle end-to-end single-question generation (`max_new_tokens = 3072`) on the 12 holdout tables (96 Qs):
       - Refreshing ONLY cumulative single-question named rows (~0.3%-0.5% of table; >99.4% frozen static KV)
       - Optionally also running full `Current-Table` (100% rows) for models missing a 12-table `Current-Table` baseline.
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
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

RD_ROOT = Path(os.environ.get("RD_ROOT", str(Path(__file__).resolve().parents[2])))
POLISH_ROOT = RD_ROOT / "src"
MAG_ROOT = RD_ROOT / "src/common"
ACL_ROOT = RD_ROOT / "src/common"
TIER_ROOT = RD_ROOT / "src/theory"
DEFAULT_OUT_DIR = RD_ROOT / "src" / "kv_surgery"
DEFAULT_TABLES_DIR = Path(os.environ.get("TABLES_DIR", str(RD_ROOT / "data" / "2wiki")))

for p in (
    RD_ROOT / "add/scale32_1125/deps",
    RD_ROOT / "src" / "scaling",
    RD_ROOT / "src" / "scaling",
    POLISH_ROOT / "common",
    MAG_ROOT,
    ACL_ROOT,
    TIER_ROOT,
    RD_ROOT / "add/wiki2_1120",
    RD_ROOT / "add/scale32_1125",
):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from w2_scorer import (
    answer_ok,
    doubt_stats,
    extract_single_answer,
    fold,
    judge_single_clean,
    single_user_text,
    summarize_claims,
)

MODELS_DIR = Path(os.environ.get("MODELS_DIR", str(RD_ROOT / "models")))
MODEL_PATHS = {
    "Qwen3-8B": os.environ.get("QWEN3_8B_MODEL", "Qwen/Qwen3-8B"),
    "Qwen3-14B": os.environ.get("QWEN3_14B_MODEL", "Qwen/Qwen3-14B"),
    "Qwen3-32B": os.environ.get("QWEN3_32B_MODEL", "Qwen/Qwen3-32B"),
    "Magistral-24B": os.environ.get(
        "MAGISTRAL_24B_MODEL",
        os.environ.get("MAGISTRAL_MODEL_DIR", "mistralai/Magistral-Small-2509"),
    ),
}
HEAD_PATHS = {
    "Qwen3-8B": RD_ROOT / "data" / "heads" / "Qwen3-8B.heads.json",
    "Qwen3-14B": RD_ROOT / "data" / "heads" / "Qwen3-14B.heads.json",
    "Qwen3-32B": RD_ROOT / "data" / "heads" / "Qwen3-32B.heads.json",
    "Magistral-24B": RD_ROOT / "data" / "heads" / "Magistral-24B.heads.json",
}
MODEL_TIERS = {
    "Qwen3-8B": 1000,
    "Qwen3-14B": 1000,
    "Qwen3-32B": 1000,
    "Magistral-24B": 2000,
}
DEFAULT_BATCH = {
    "Qwen3-8B": 8,
    "Qwen3-14B": 8,
    "Qwen3-32B": 2,
    "Magistral-24B": 4,
}

DEFAULT_BUDGET = 3072
REREAD_INTERVAL = 128
SEEDS = (120104, 120105, 120106)
EXTRA_META_BLOCK = re.compile(
    r"^(?:the\s+subject\b|this\s+subject\b|the\s+answer\b|this\s+question\b|not\s+applicable\b)",
    re.I,
)


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", buffering=1) as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")


def digest_ids(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(list(ids), separators=(",", ":")).encode()).hexdigest()


def has_entity(text: str, name: str) -> bool:
    return bool(re.search(rf"(?<!\w){re.escape(fold(name))}(?!\w)", fold(text)))


def _layers(cache: DynamicCache) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if hasattr(cache, "layers"):
        return [(layer.keys, layer.values) for layer in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache))


def _clear_cache(cache: DynamicCache | None) -> None:
    if cache is None:
        return
    if hasattr(cache, "layers"):
        for layer in cache.layers:
            layer.keys = None
            layer.values = None
        cache.layers.clear()
    else:
        cache.key_cache.clear()
        cache.value_cache.clear()


def cache_from_pairs(pairs: list[tuple[torch.Tensor, torch.Tensor]], device: torch.device | None = None) -> DynamicCache:
    cache = DynamicCache()
    for i, (k, v) in enumerate(pairs):
        kk = k.to(device) if (device is not None and k.device != device) else k.clone()
        vv = v.to(device) if (device is not None and v.device != device) else v.clone()
        if kk is k:
            kk = kk.clone()
        if vv is v:
            vv = vv.clone()
        cache.update(kk, vv, i)
    return cache


def clone_expand_cache(pairs: list[tuple[torch.Tensor, torch.Tensor]], batch_size: int, device: torch.device) -> DynamicCache:
    cache = DynamicCache()
    for i, (k, v) in enumerate(pairs):
        kk = k.to(device) if k.device != device else k
        vv = v.to(device) if v.device != device else v
        if batch_size == 1:
            cache.update(kk.clone(), vv.clone(), i)
        else:
            cache.update(kk.repeat(batch_size, 1, 1, 1), vv.repeat(batch_size, 1, 1, 1), i)
    return cache


class Policy4:
    """Unified 4-model policy supporting Qwen3-{8B,14B,32B} and Magistral-Small-2509."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model_path = MODEL_PATHS[model_name]
        self.is_magistral = (model_name == "Magistral-24B")

        if self.is_magistral:
            from magistral_policy import MagistralPolicy, get_language_model
            from transformers.models.mistral.modeling_mistral import ALL_ATTENTION_FUNCTIONS as MISTRAL_ATTN
            torch.backends.cuda.matmul.allow_tf32 = False
            self.mp = MagistralPolicy(
                torch.bfloat16,
                model_path=self.model_path,
                device_map="cuda:0",
                offload_vision_to_cpu=True,
            )
            self.model = self.mp.model
            self.tok = self.mp.tok
            self.open_id = self.mp.open
            self.close_id = self.mp.close
            self.eos = set(self.mp.eos)
            self.pad_id = self.mp.pad_id
            self._lm = get_language_model(self.model)
            self._attn_registry = MISTRAL_ATTN
        else:
            from transformers.models.qwen3.modeling_qwen3 import ALL_ATTENTION_FUNCTIONS as QWEN_ATTN
            self.mp = None
            self.tok = AutoTokenizer.from_pretrained(self.model_path, local_files_only=os.path.isdir(str(self.model_path)))
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                dtype=torch.bfloat16,
                device_map="cuda:0",
                local_files_only=os.path.isdir(str(self.model_path)),
                attn_implementation="sdpa",
            ).eval()
            self.open_id = int(self.tok.convert_tokens_to_ids("<think>"))
            self.close_id = int(self.tok.convert_tokens_to_ids("</think>"))
            eos_cfg = self.model.generation_config.eos_token_id
            self.eos = set(eos_cfg if isinstance(eos_cfg, list) else [eos_cfg])
            self.pad_id = int(self.tok.pad_token_id if self.tok.pad_token_id is not None else next(iter(self.eos)))
            self._lm = self.model.model
            self._attn_registry = QWEN_ATTN

    @property
    def device(self) -> torch.device:
        return self._lm.embed_tokens.weight.device

    def render_qwen(self, user_content: str) -> str:
        return self.tok.apply_chat_template(
            [{"role": "user", "content": user_content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )

    def encode_raw(self, text: str) -> list[int]:
        if self.is_magistral:
            return self.mp.encode(text)
        return list(self.tok.encode(text, add_special_tokens=False))

    def encode_chat(self, user_content: str) -> list[int]:
        if self.is_magistral:
            return self.mp.encode_chat(user_content)
        return list(self.tok.encode(self.render_qwen(user_content), add_special_tokens=False))

    def split_material(self, user_content: str, material: str) -> tuple[list[int], list[int], list[int]]:
        if self.is_magistral:
            return self.mp.split_user_material(user_content, material)
        rendered = self.render_qwen(user_content)
        begin = rendered.index(material)
        end = begin + len(material)
        enc = self.tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc.offset_mapping
        ids = list(enc.input_ids)
        start = next(i for i, (_, r) in enumerate(offsets) if r > begin)
        stop = next(i for i, (l, _) in enumerate(offsets) if l >= end)
        assert start < stop
        return ids[:start], ids[start:stop], ids[stop:]

    def row_positions_single(self, user_content: str, material: str) -> tuple[list[str], list[tuple[int, int]]]:
        """Exact (row_strings, full_prompt_token_spans) for a single-question 2Wiki prompt."""
        if self.is_magistral:
            return self.mp.row_positions_2wiki(user_content, {"material": material})
        rendered = self.render_qwen(user_content)
        matches = list(re.finditer(r"(?m)^The .+$", material))
        base = rendered.index(material)
        enc = self.tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc.offset_mapping
        start = stop = 0
        spans: list[tuple[int, int]] = []
        names: list[str] = []
        for match in matches:
            c0, c1 = base + match.start(), base + match.end()
            while offsets[start][1] <= c0:
                start += 1
            stop = max(start, stop)
            while stop < len(offsets) and offsets[stop][0] < c1:
                stop += 1
            spans.append((start, stop))
            names.append(re.split(r" \| (?:meta:|ref=)", match.group(), maxsplit=1)[0])
        assert spans and all(s < e for s, e in spans)
        return names, spans

    def decode(self, ids: list[int]) -> str:
        if self.is_magistral:
            return self.mp.decode(ids, skip_special_tokens=False)
        return self.tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def extract_think_span_and_text(self, generated: list[int]) -> tuple[int, int, str, str, bool]:
        """Return (begin_idx, end_idx, thinking_text, answer_text, closed) over `generated`."""
        if self.is_magistral:
            has_open = self.open_id in generated
            begin = generated.index(self.open_id) + 1 if has_open else 0
            closed = self.close_id in generated[begin:]
            end = generated.index(self.close_id, begin) if closed else len(generated)
            return begin, end, self.decode(generated[begin:end]), (self.decode(generated[end + 1 :]) if closed else ""), closed
        begin = 1 if (generated and generated[0] == self.open_id) else 0
        closed = self.close_id in generated[begin:]
        end = generated.index(self.close_id, begin) if closed else len(generated)
        return begin, end, self.decode(generated[begin:end]), (self.decode(generated[end + 1 :]) if closed else ""), closed

    def cut_thought_token(self, thought_tokens: list[int], thought_text: str, char_pos: int) -> int | None:
        """Exact token index inside `thought_tokens` whose end offset first exceeds `char_pos`."""
        if self.is_magistral:
            try:
                ids, offsets = self.mp.tekken_offsets(thought_text)
                if ids == thought_tokens:
                    return next((i for i, (_, b) in enumerate(offsets) if b > char_pos), None)
            except AssertionError:
                pass
        else:
            enc = self.tok(thought_text, add_special_tokens=False, return_offsets_mapping=True)
            if list(enc.input_ids) == thought_tokens:
                return next((i for i, (_, b) in enumerate(enc.offset_mapping) if b > char_pos), None)
        for i in range(1, len(thought_tokens)):
            if len(self.decode(thought_tokens[: i + 1])) > char_pos:
                return i
        return None

    def rotate_keys_fp32(self, k: torch.Tensor, delta: int) -> torch.Tensor:
        if delta == 0:
            return k
        rot = self._lm.rotary_emb
        inv_freq = rot.inv_freq.to(device=k.device, dtype=torch.float64)
        freqs = inv_freq * float(delta)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(torch.float32).view(1, 1, 1, -1)
        sin = emb.sin().to(torch.float32).view(1, 1, 1, -1)
        k_f = k.to(torch.float32)
        half = k_f.shape[-1] // 2
        rh = torch.cat((-k_f[..., half:], k_f[..., :half]), dim=-1)
        return (k_f * cos + rh * sin).to(k.dtype)


class UnifiedCapture:
    """Unified SDPA hook capturing post-RoPE Q/K logits on the 9 calibrated retrieval heads."""

    def __init__(self, policy: Policy4, selection: list[dict], table_span: tuple[int, int] | None = None):
        self.policy = policy
        self.registry = policy._attn_registry
        self.original = self.registry["sdpa"]
        self.heads: dict[int, list[int]] = defaultdict(list)
        for h in selection:
            self.heads[int(h["layer_zero_based"])].append(int(h["head_zero_based"]))
        self.query: dict[int, torch.Tensor] = {}
        self.key: dict[int, torch.Tensor] = {}
        self.scale: dict[int, float] = {}
        self.scores: dict[int, torch.Tensor] = {}
        self.table_span = table_span

    def __call__(self, module, query, key, value, attention_mask=None, scaling=None, **kwargs):
        selected = self.heads.get(module.layer_idx)
        if selected:
            assert query.shape[0] == query.shape[2] == 1, query.shape
            groups = [h // module.num_key_value_groups for h in selected]
            idx = module.layer_idx
            q = query[0, selected, 0]
            k = key[0, groups]
            self.scores[idx] = torch.einsum("hd,htd->ht", q.float(), k.float()) * scaling
            if self.table_span is not None:
                left, right = self.table_span
                self.query[idx] = q.detach().cpu()
                self.key[idx] = k[:, left:right].detach().cpu()
                self.scale[idx] = float(scaling)
                self.scores[idx] = self.scores[idx].detach().cpu()
        return self.original(module, query, key, value, attention_mask=attention_mask, scaling=scaling, **kwargs)

    @torch.inference_mode()
    def forward_one_token(self, token_id: int, cache: DynamicCache, pos: int):
        self.registry["sdpa"] = self
        try:
            t = torch.tensor([[token_id]], dtype=torch.long, device=self.policy.device)
            p = torch.tensor([[pos]], dtype=torch.long, device=self.policy.device)
            out = self.policy.model(input_ids=t, past_key_values=cache, position_ids=p, use_cache=True, logits_to_keep=1)
            return out, out.past_key_values
        finally:
            self.registry["sdpa"] = self.original

    def matrix(self) -> torch.Tensor:
        assert self.scores.keys() == self.heads.keys()
        return torch.cat([self.scores[i].to("cpu") for i in sorted(self.heads)], dim=0)


@torch.inference_mode()
def prefill_ids(
    policy: Policy4,
    ids: list[int],
    cache: DynamicCache | None = None,
    pos0: int = 0,
    chunk: int = 4096,
) -> tuple[Any, DynamicCache]:
    cache = cache if cache is not None else DynamicCache()
    device = policy.device
    t = torch.tensor([ids], dtype=torch.long, device=device)
    total = t.shape[1]
    out = None
    for offset in range(0, total, chunk):
        piece = t[:, offset : offset + chunk]
        pos = torch.arange(pos0 + offset, pos0 + offset + piece.shape[1], device=device, dtype=torch.long)[None]
        out = policy.model(input_ids=piece, past_key_values=cache, position_ids=pos, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
    return out, cache


@torch.inference_mode()
def prefill_to_cpu_pairs(policy: Policy4, ids: list[int], chunk: int = 4096) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Prefill sequence on GPU and move (K, V) pairs to CPU RAM so 32B never holds >1 GPU cache at once."""
    _, cache = prefill_ids(policy, ids, cache=None, pos0=0, chunk=chunk)
    pairs = [(k.detach().cpu(), v.detach().cpu()) for k, v in _layers(cache)]
    _clear_cache(cache)
    del cache
    torch.cuda.empty_cache()
    return pairs


def compute_attention_measures(
    scores_cpu: torch.Tensor,
    names: list[str],
    spans: list[tuple[int, int]],
    target_row_idx: int,
    table_span: tuple[int, int],
) -> dict[str, Any]:
    """Compute full-sequence & table-normalized attention, margin, and target-row rank on 9 retrieval heads."""
    normalizer = scores_cpu.logsumexp(-1)
    t_start, t_end = table_span
    table_norm = scores_cpu[:, t_start:t_end].logsumexp(-1)
    maxima = torch.stack([scores_cpu[:, a:b].amax(-1) for a, b in spans], dim=-1)  # [9, m]
    masses = torch.stack([(scores_cpu[:, a:b].logsumexp(-1) - normalizer).exp() for a, b in spans], dim=-1)
    tab_masses = torch.stack([(scores_cpu[:, a:b].logsumexp(-1) - table_norm).exp() for a, b in spans], dim=-1)

    comp = maxima.clone()
    comp[:, target_row_idx] = -torch.inf
    peak, arg = comp.max(-1)
    point = masses.gather(1, arg[:, None]).squeeze(1)

    # Rank of target_row among all m rows (1 = highest) per head and on 9-head mean row score
    tgt_scores = maxima[:, target_row_idx]  # [9]
    per_head_ranks = (1 + (maxima > tgt_scores[:, None]).sum(-1)).tolist()
    mean_row_scores = maxima.mean(0)  # [m]
    mean_head_rank = int(1 + (mean_row_scores > mean_row_scores[target_row_idx]).sum().item())
    mean_row_lse = torch.stack([scores_cpu[:, a:b].logsumexp(-1) for a, b in spans], dim=-1).mean(0)
    mean_lse_rank = int(1 + (mean_row_lse > mean_row_lse[target_row_idx]).sum().item())

    return dict(
        target_logit=tgt_scores.tolist(),
        peak_logit=peak.tolist(),
        margin=(tgt_scores - peak).tolist(),
        target_mass=masses[:, target_row_idx].tolist(),
        table_normalized_target_mass=tab_masses[:, target_row_idx].tolist(),
        peak_mass=point.tolist(),
        per_head_target_rank=per_head_ranks,
        min_head_target_rank=int(min(per_head_ranks)),
        mean_9head_max_rank=mean_head_rank,
        mean_9head_lse_rank=mean_lse_rank,
    )


def transplant_cpu_to_gpu_cache(
    static_cpu: list[tuple[torch.Tensor, torch.Tensor]],
    fresh_cpu: list[tuple[torch.Tensor, torch.Tensor]],
    spans: list[tuple[int, int]],
    layer_mode,
    device: torch.device,
) -> DynamicCache:
    """Build a single GPU DynamicCache by transplanting `spans` from `fresh_cpu` onto `static_cpu`."""
    cache = DynamicCache()
    for i, ((sk, sv), (fk, fv)) in enumerate(zip(static_cpu, fresh_cpu, strict=True)):
        kind = layer_mode(i) if layer_mode is not None else ""
        k_out = sk.to(device, copy=True)
        v_out = sv.to(device, copy=True)
        if "K" in kind and spans:
            fk_d = fk.to(device)
            for a, b in spans:
                k_out[:, :, a:b] = fk_d[:, :, a:b]
            del fk_d
        if "V" in kind and spans:
            fv_d = fv.to(device)
            for a, b in spans:
                v_out[:, :, a:b] = fv_d[:, :, a:b]
            del fv_d
        cache.update(k_out, v_out, i)
    return cache


@torch.inference_mode()
def build_fresh_cpu_pairs(
    policy: Policy4,
    static_cpu: list[tuple[torch.Tensor, torch.Tensor]],
    header_ids: list[int],
    lens_ids: list[int],
    context_ids: list[int],
    chunk: int = 4096,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Prefill [header, lens, context], FP32 RoPE-shift context keys by -|lens|, splice with static header on CPU."""
    s = len(header_ids)
    z = len(lens_ids)
    c = len(context_ids)
    _, vcache = prefill_ids(policy, header_ids + lens_ids + context_ids, cache=None, pos0=0, chunk=chunk)
    fresh_cpu: list[tuple[torch.Tensor, torch.Tensor]] = []
    for i, ((sk, sv), (kv, vv)) in enumerate(zip(static_cpu, _layers(vcache), strict=True)):
        kC = policy.rotate_keys_fp32(kv[:, :, s + z : s + z + c], -z).detach().cpu()
        vC = vv[:, :, s + z : s + z + c].detach().cpu()
        fresh_cpu.append((
            torch.cat([sk[:, :, :s], kC], dim=2),
            torch.cat([sv[:, :, :s], vC], dim=2),
        ))
    _clear_cache(vcache)
    del vcache
    torch.cuda.empty_cache()
    return fresh_cpu


@torch.inference_mode()
def reread_sparse_named_lowmem(
    policy: Policy4,
    static_base_cpu: list[tuple[torch.Tensor, torch.Tensor]],
    header_ids: list[int],
    lens_ids: list[int],
    context_ids: list[int],
    rest_ids: list[int],
    named_spans: list[tuple[int, int]] | None,
    chunk: int = 4096,
) -> tuple[DynamicCache, torch.Tensor]:
    """VRAM-safe online ReRead:
      - If `named_spans is None`: full-table ReRead (100% context tokens refreshed).
      - Otherwise: refreshes ONLY `named_spans` (~0.3%-0.5% of rows) onto `static_base_cpu`, keeping >99.4% of
        table rows bit-for-bit identical to untouched Read-Once static KV at every step!
    """
    s = len(header_ids)
    z = len(lens_ids)
    c = len(context_ids)
    device = policy.device

    _, vcache = prefill_ids(policy, header_ids + lens_ids + context_ids, cache=None, pos0=0, chunk=chunk)

    if hasattr(vcache, "layers"):
        for i, layer in enumerate(vcache.layers):
            sk, sv = static_base_cpu[i]
            if named_spans is None:
                kC = policy.rotate_keys_fp32(layer.keys[:, :, s + z : s + z + c], -z)
                vC = layer.values[:, :, s + z : s + z + c]
                layer.keys = torch.cat([sk[:, :, :s].to(device), kC], dim=2)
                layer.values = torch.cat([sv[:, :, :s].to(device), vC], dim=2)
            else:
                k_out = sk.to(device, copy=True)
                v_out = sv.to(device, copy=True)
                for a, b in named_spans:
                    # Position `a` in original prompt corresponds to `a + z` in [header, lens, context]
                    k_slice = policy.rotate_keys_fp32(layer.keys[:, :, a + z : b + z], -z)
                    k_out[:, :, a:b] = k_slice
                    v_out[:, :, a:b] = layer.values[:, :, a + z : b + z]
                layer.keys = k_out
                layer.values = v_out
    else:
        for i in range(len(vcache.key_cache)):
            sk, sv = static_base_cpu[i]
            if named_spans is None:
                kC = policy.rotate_keys_fp32(vcache.key_cache[i][:, :, s + z : s + z + c], -z)
                vC = vcache.value_cache[i][:, :, s + z : s + z + c]
                vcache.key_cache[i] = torch.cat([sk[:, :, :s].to(device), kC], dim=2)
                vcache.value_cache[i] = torch.cat([sv[:, :, :s].to(device), vC], dim=2)
            else:
                k_out = sk.to(device, copy=True)
                v_out = sv.to(device, copy=True)
                for a, b in named_spans:
                    k_slice = policy.rotate_keys_fp32(vcache.key_cache[i][:, :, a + z : b + z], -z)
                    k_out[:, :, a:b] = k_slice
                    v_out[:, :, a:b] = vcache.value_cache[i][:, :, a + z : b + z]
                vcache.key_cache[i] = k_out
                vcache.value_cache[i] = v_out

    out, vcache = prefill_ids(policy, rest_ids, cache=vcache, pos0=s + c, chunk=chunk)
    return vcache, out.logits[:, -1, :]


# ---------------------------------------------------------------------------
# Disjoint 66-Table Pool Loader & Batched Single-Question Vanilla Decoder
# ---------------------------------------------------------------------------

def load_66_disjoint_tables(tier: int, tables_dir: Path | None = None) -> list[dict]:
    if tier not in (1000, 2000):
        raise ValueError(f"Unsupported tier: {tier}")
    search_dirs = [Path(tables_dir)] if tables_dir is not None else [DEFAULT_TABLES_DIR, RD_ROOT / "data"]

    def _find(fname: str) -> Path:
        for base in search_dirs:
            cand = base / fname
            if cand.is_file():
                return cand
        searched = ", ".join(str(d) for d in search_dirs)
        raise FileNotFoundError(
            f"Missing 2Wiki tier-{tier} table JSONL '{fname}' under [{searched}]. "
            "Build the 2Wiki tables (see README.md / src/common/build_w2v2.py) and pass --tables-dir DIR (or set TABLES_DIR)."
        )

    hold = sorted(load_jsonl(_find(f"w2v2_hold_{tier}.jsonl")), key=lambda x: x["id"])
    exp1 = load_jsonl(_find(f"expansion_{tier}.jsonl"))
    exp2 = load_jsonl(_find(f"extra_{tier}.jsonl"))

    tables: list[dict] = []
    for cohort_name, group in (("hold", hold), ("expansion", exp1), ("extra", exp2)):
        for r in group:
            qs = r["questions"] if "questions" in r else [
                re.sub(r"^\d+\.\s*", "", ln).strip() for ln in r["question"].splitlines() if ln.strip()
            ]
            assert len(qs) == len(r["golds"]) == len(r["chains"]) == len(r["core"]) == len(r["src_ids"]) == 8
            tables.append(dict(
                id=r["id"],
                cohort=cohort_name,
                m=int(r["m"]),
                material=r["material"],
                questions=qs,
                golds=r["golds"],
                chains=r["chains"],
                core=r["core"],
                rows=r["rows"],
                src_ids=r["src_ids"],
            ))
    all_qids = [qid for t in tables for qid in t["src_ids"]]
    assert len(all_qids) == len(set(all_qids)) == len(tables) * 8
    return tables


def longest_common_prefix(seqs: list[list[int]]) -> int:
    lo = min(len(s) for s in seqs)
    for i in range(lo):
        v = seqs[0][i]
        if any(s[i] != v for s in seqs[1:]):
            return i
    return lo


@torch.inference_mode()
def decode_shared_greedy_batch(
    policy: Policy4,
    shared_cpu_pairs: list[tuple[torch.Tensor, torch.Tensor]],
    shared_len: int,
    suffix_list: list[list[int]],
    max_new_tokens: int = DEFAULT_BUDGET,
) -> list[list[int]]:
    """Exact greedy decoding for a batch of single questions sharing `shared_cpu_pairs`."""
    B = len(suffix_list)
    device = policy.device
    suf_lens = [len(s) for s in suffix_list]
    max_s = max(suf_lens)

    suf_tensor = torch.full((B, max_s), policy.pad_id, dtype=torch.long, device=device)
    attn_mask = torch.ones((B, shared_len + max_s), dtype=torch.long, device=device)
    pos_ids = torch.zeros((B, max_s), dtype=torch.long, device=device)
    for b, s in enumerate(suffix_list):
        sl = len(s)
        suf_tensor[b, :sl] = torch.tensor(s, dtype=torch.long, device=device)
        if sl < max_s:
            attn_mask[b, shared_len + sl : shared_len + max_s] = 0
        for j in range(max_s):
            pos_ids[b, j] = shared_len + min(j, sl - 1)

    batch_cache = clone_expand_cache(shared_cpu_pairs, B, device=device)
    cache_pos = torch.arange(shared_len, shared_len + max_s, device=device, dtype=torch.long)
    out = policy.model(
        input_ids=suf_tensor,
        past_key_values=batch_cache,
        attention_mask=attn_mask,
        position_ids=pos_ids,
        cache_position=cache_pos,
        use_cache=True,
    )
    batch_cache = out.past_key_values
    cur_logits = torch.stack([out.logits[b, suf_lens[b] - 1] for b in range(B)], dim=0)
    del out

    generated: list[list[int]] = [[] for _ in range(B)]
    active_orig = list(range(B))
    cur_pos = torch.tensor([shared_len + sl for sl in suf_lens], dtype=torch.long, device=device)

    for step in range(max_new_tokens):
        cur_B = len(active_orig)
        next_toks = []
        keep_local = []
        for j in range(cur_B):
            orig_b = active_orig[j]
            tok = int(cur_logits[j].argmax().item())
            if tok in policy.eos:
                continue
            generated[orig_b].append(tok)
            keep_local.append(j)
            next_toks.append(tok)

        if not keep_local or step + 1 >= max_new_tokens:
            break

        if len(keep_local) < cur_B:
            keep_t = torch.tensor(keep_local, dtype=torch.long, device=device)
            if hasattr(batch_cache, "layers"):
                for layer in batch_cache.layers:
                    layer.keys = layer.keys.index_select(0, keep_t)
                    layer.values = layer.values.index_select(0, keep_t)
            else:
                for i in range(len(batch_cache.key_cache)):
                    batch_cache.key_cache[i] = batch_cache.key_cache[i].index_select(0, keep_t)
                    batch_cache.value_cache[i] = batch_cache.value_cache[i].index_select(0, keep_t)
            attn_mask = attn_mask.index_select(0, keep_t)
            cur_pos = cur_pos.index_select(0, keep_t)
            active_orig = [active_orig[j] for j in keep_local]

        next_in = torch.tensor(next_toks, dtype=torch.long, device=device)[:, None]
        new_mask_col = torch.ones((len(next_toks), 1), dtype=torch.long, device=device)
        attn_mask = torch.cat([attn_mask, new_mask_col], dim=1)
        step_pos = cur_pos[:, None]
        step_cache_pos = torch.tensor([shared_len + max_s + step], dtype=torch.long, device=device)
        out = policy.model(
            input_ids=next_in,
            past_key_values=batch_cache,
            attention_mask=attn_mask,
            position_ids=step_pos,
            cache_position=step_cache_pos,
            use_cache=True,
            logits_to_keep=1,
        )
        batch_cache = out.past_key_values
        cur_logits = out.logits[:, -1, :]
        cur_pos = cur_pos + 1

    _clear_cache(batch_cache)
    del batch_cache
    torch.cuda.empty_cache()
    return generated


# ---------------------------------------------------------------------------
# P0b: Pure Single-Question Branch Extraction & 10-Arm Causal KV Surgery
# ---------------------------------------------------------------------------

def inspect_singleq_branch(policy: Policy4, table: dict, q_idx: int, generated: list[int]) -> tuple[dict | None, list[dict]]:
    """Inspect a single-question Vanilla trace for an eligible Hop-2+ pure entity-misread branch."""
    begin, end, th_text, _, _ = policy.extract_think_span_and_text(generated)
    thought_tokens = generated[begin:end]
    chain = table["chains"][q_idx]
    rows = table["rows"]
    q_text = table["questions"][q_idx]
    claims, _ = judge_single_clean(rows, chain, th_text, with_value_pos=True)

    funnel_entries: list[dict] = []
    chosen: dict | None = None
    for ev_idx, claim in enumerate(claims):
        if claim.get("kind") != "core" or claim["hop"] < 2 or not claim["err"]:
            continue
        hop = int(claim["hop"])
        subject, rel, value = chain[hop - 1]
        status = dict(
            table_id=table["id"],
            cohort=table["cohort"],
            q_idx=q_idx,
            question_id=table["src_ids"][q_idx],
            hop=hop,
            event=ev_idx,
            capped=bool(len(generated) >= DEFAULT_BUDGET),
            err_value=claim["value"],
            err_type=claim["etype"],
        )
        reason = None
        if EXTRA_META_BLOCK.match(claim["value"].strip()):
            reason = "meta_prose_filtered"
        elif chosen is not None:
            reason = "earlier_branch_same_question"
        else:
            point = policy.cut_thought_token(thought_tokens, th_text, int(claim["value_pos"]))
            if point is None or not (1 <= point < len(thought_tokens)) or (begin + point >= DEFAULT_BUDGET):
                reason = "invalid_cut"
            elif not all(
                any(
                    c.get("kind") == "core" and c["hop"] == preceding
                    and not c["err"] and c["pos"] < claim["pos"]
                    for c in claims
                )
                for preceding in range(1, hop)
            ):
                reason = "prior_read_unverified"
            else:
                visible = policy.decode(thought_tokens[:point])
                # STRICT SINGLE-QUESTION MENTIONS: ONLY THIS single question `q_text` + visible reasoning!
                mentions = q_text + "\n" + visible[-1500:]
                named = [j for j, (s, _, _) in enumerate(rows) if has_entity(mentions, s)]
                prior_claims, _ = judge_single_clean(rows, chain, visible, with_value_pos=True)
                target_pos = int(table["core"][q_idx][hop - 1])
                if target_pos not in named or not has_entity(visible, subject):
                    reason = "target_subject_not_named_in_visible_state"
                elif any(c.get("kind") == "core" and c["hop"] == hop and not c["err"] for c in prior_claims):
                    reason = "already_read_correctly"
                elif begin + point + 16 > DEFAULT_BUDGET:
                    reason = "insufficient_generation_budget"
                else:
                    hit = has_entity(visible, value)
                    status["target_in_prefix"] = hit
                    chosen = dict(
                        status,
                        table_obj=table,
                        question_text=q_text,
                        gold_answer=table["golds"][q_idx],
                        chain=chain,
                        visible=visible,
                        prefix_tokens=generated[: begin + point],
                        opening=begin,
                        target_in_prefix=hit,
                        named=named,
                        n_named=len(named),
                        named_fraction=len(named) / len(rows),
                        target=f"The {rel} of {subject} is {value}.",
                        target_row=target_pos,
                        target_subject=subject,
                        target_relation=rel,
                        target_value=value,
                    )
        status["reason"] = reason or "eligible"
        status["selected"] = (reason is None and chosen is not None and chosen["event"] == ev_idx)
        funnel_entries.append(status)
    return chosen, funnel_entries


def load_known_vanilla_hints(model_name: str) -> dict[tuple[str, int], bool]:
    """Return {(table_id, q_idx): has_any_h2p_err} from already-verified E2 single-Q logs to skip 100% clean tables."""
    hints: dict[tuple[str, int], bool] = {}
    cand_paths = {
        "Qwen3-8B": RD_ROOT / "src/scaling/stair_1000_Vanilla.jsonl",
        "Qwen3-14B": RD_ROOT / "src/scaling/Qwen3-14B.staircase_1000.Vanilla.jsonl",
        "Qwen3-32B": RD_ROOT / "src/scaling/Qwen3-32B.staircase_1000.Vanilla.jsonl",
        "Magistral-24B": RD_ROOT / "src/scaling/Magistral-24B.iso_2000.High.jsonl",
    }
    p = cand_paths[model_name]
    if not p.exists():
        return hints
    t_file = (
        RD_ROOT / "data/2wiki/tables_hold_2000.jsonl"
        if model_name == "Magistral-24B"
        else RD_ROOT / "data/2wiki/tables_24_1000.jsonl"
    )
    if not t_file.exists():
        return hints
    tmap = {t["id"]: t for t in load_jsonl(t_file)}
    for r in load_jsonl(p):
        tid, q = r["table_id"], int(r["q_idx"])
        tb = tmap.get(tid)
        if tb is None:
            continue
        claims, _ = judge_single_clean(tb["rows"], tb["chains"][q], r.get("thinking", ""), with_value_pos=False)
        has_err = any(c.get("kind") == "core" and c["hop"] >= 2 and c["err"] for c in claims)
        hints[(tid, q)] = has_err
    return hints


def verdict_singleq_continuation(policy: Policy4, branch: dict, cont_tokens: list[int]) -> dict[str, Any]:
    full_gen = branch["prefix_tokens"] + cont_tokens
    th_text = policy.decode(full_gen[branch["opening"] :])
    claims, _ = judge_single_clean(branch["table_obj"]["rows"], branch["chain"], th_text, with_value_pos=True)
    tagged = [
        c for c in claims
        if c.get("kind") == "core"
        and int(c["hop"]) == int(branch["hop"])
        and int(c["value_pos"]) >= len(branch["visible"])
    ]
    return dict(
        repaired=bool(tagged and not tagged[0]["err"]),
        first_claim=tagged[0] if tagged else None,
        generated=cont_tokens,
        decoded_continuation=policy.decode(cont_tokens),
    )


@torch.inference_mode()
def run_surgical_continuation(
    policy: Policy4,
    selection: list[dict],
    branch: dict,
    cache: DynamicCache | None,
    rest_ids: list[int],
    names: list[str],
    spans: list[tuple[int, int]],
    table_span: tuple[int, int],
    capture_vectors: bool,
) -> tuple[dict[str, Any], UnifiedCapture]:
    pos0 = cache.get_seq_length() if cache is not None else 0
    if len(rest_ids) > 1:
        _, cache = prefill_ids(policy, rest_ids[:-1], cache=cache, pos0=pos0, chunk=4096)
    obs = UnifiedCapture(policy, selection, table_span=table_span if capture_vectors else None)
    out, cache = obs.forward_one_token(rest_ids[-1], cache if cache is not None else DynamicCache(), pos0 + len(rest_ids) - 1)
    attn_score = compute_attention_measures(obs.matrix(), names, spans, int(branch["target_row"]), table_span)

    cont_tokens: list[int] = []
    limit = min(128, DEFAULT_BUDGET - len(branch["prefix_tokens"]))
    for step in range(limit):
        tok = int(out.logits[0, -1].argmax().item())
        if tok in policy.eos or tok == policy.close_id:
            break
        cont_tokens.append(tok)
        if step + 1 < limit:
            out, cache = prefill_ids(policy, [tok], cache=cache, pos0=pos0 + len(rest_ids) + step, chunk=1)

    _clear_cache(cache)
    del cache
    return verdict_singleq_continuation(policy, branch, cont_tokens) | {"attention": attn_score}, obs


def bilinear_coalignment_audit(
    obs_van: UnifiedCapture,
    obs_kv: UnifiedCapture,
    obs_uv_dkv: UnifiedCapture,
    obs_ukv_dv: UnifiedCapture,
    obs_ukv_dk: UnifiedCapture,
    obs_konly: UnifiedCapture,
    target_row: int,
    spans: list[tuple[int, int]],
    base: int,
    split_layer: int,
) -> dict[str, Any]:
    starts = [a - base for a, b in spans]
    stops = [b - base for a, b in spans]
    layers_sorted = sorted(obs_kv.query)
    assert split_layer == layers_sorted[0], (split_layer, layers_sorted)

    bilinear_errs: list[float] = []
    terms: dict[str, list[float]] = defaultdict(list)
    margin_by_cond: dict[str, list[float]] = defaultdict(list)
    tab_attn_by_cond: dict[str, list[float]] = defaultdict(list)
    q_split_diff = 0.0

    for layer in layers_sorted:
        K_van = obs_van.key[layer].float()
        K_kv = obs_kv.key[layer].float()
        K_uv_dkv = obs_uv_dkv.key[layer].float()
        K_ukv_dv = obs_ukv_dv.key[layer].float()
        K_ukv_dk = obs_ukv_dk.key[layer].float()
        K_konly = obs_konly.key[layer].float()

        assert torch.equal(obs_uv_dkv.key[layer], obs_kv.key[layer])
        assert torch.equal(obs_ukv_dv.key[layer], obs_van.key[layer])
        assert torch.equal(obs_ukv_dk.key[layer], obs_kv.key[layer])
        assert torch.equal(obs_konly.key[layer], obs_kv.key[layer])

        scale = obs_kv.scale[layer]
        q_van = obs_van.query[layer].float()
        q_kv = obs_kv.query[layer].float()
        q_uv_dkv = obs_uv_dkv.query[layer].float()
        q_ukv_dv = obs_ukv_dv.query[layer].float()
        q_ukv_dk = obs_ukv_dk.query[layer].float()
        q_konly = obs_konly.query[layer].float()

        if layer == split_layer:
            q_split_diff = float((q_uv_dkv - q_van).abs().max().item())

        dot = lambda q, k: torch.einsum("hd,htd->ht", q, k) * scale
        s_van = dot(q_van, K_van)
        s_kv = dot(q_kv, K_kv)
        s_qkv_kvan = dot(q_kv, K_van)
        s_qvan_kkv = dot(q_van, K_kv)

        dK = K_kv - K_van
        dq = q_kv - q_van
        t_pure_k = dot(q_van, dK)
        t_pure_q = dot(dq, K_van)
        t_syn = dot(dq, dK)
        diff_total = s_kv - s_van
        err = float((diff_total - (t_pure_k + t_pure_q + t_syn)).abs().max().item())
        bilinear_errs.append(err)
        assert err < 2e-3, f"Bilinear error at layer {layer}: {err}"

        a_tgt, b_tgt = starts[target_row], stops[target_row]
        tgt_pos = a_tgt + s_kv[:, a_tgt:b_tgt].argmax(-1)
        h_idx = torch.arange(s_kv.shape[0])
        terms["total_at_kv_arg"].extend(diff_total[h_idx, tgt_pos].tolist())
        terms["pure_K_at_kv_arg"].extend(t_pure_k[h_idx, tgt_pos].tolist())
        terms["pure_Q_at_kv_arg"].extend(t_pure_q[h_idx, tgt_pos].tolist())
        terms["synergy_at_kv_arg"].extend(t_syn[h_idx, tgt_pos].tolist())

        # Unfixed row-max 2x2 synergy check
        rm_van = s_van[:, a_tgt:b_tgt].amax(-1)
        rm_kv = s_kv[:, a_tgt:b_tgt].amax(-1)
        rm_qkv_kvan = s_qkv_kvan[:, a_tgt:b_tgt].amax(-1)
        rm_qvan_kkv = s_qvan_kkv[:, a_tgt:b_tgt].amax(-1)
        terms["rowmax_synergy"].extend((rm_kv - rm_qkv_kvan - rm_qvan_kkv + rm_van).tolist())

        for cname, tab_s in (
            ("Vanilla", s_van),
            ("K+V", s_kv),
            ("q_KV_x_K_Van", s_qkv_kvan),
            ("q_Van_x_K_KV", s_qvan_kkv),
            ("Up-Vanilla_Down-KV", dot(q_uv_dkv, K_uv_dkv)),
            ("Up-KV_Down-Vanilla", dot(q_ukv_dv, K_ukv_dv)),
            ("Up-KV_Down-K", dot(q_ukv_dk, K_ukv_dk)),
            ("K-only", dot(q_konly, K_konly)),
        ):
            levels = torch.stack([tab_s[:, a:b].amax(-1) for a, b in zip(starts, stops, strict=True)], dim=-1)
            comp = levels.clone()
            comp[:, target_row] = -torch.inf
            margin_by_cond[cname].extend((levels[:, target_row] - comp.amax(-1)).tolist())
            tab_attn_by_cond[cname].extend((tab_s[:, a_tgt:b_tgt].logsumexp(-1) - tab_s.logsumexp(-1)).exp().tolist())

    return dict(
        q_at_split_max_abs_diff=q_split_diff,
        bilinear_identity_max_abs_error=max(bilinear_errs),
        bilinear_target_token=dict(terms),
        margin=dict(margin_by_cond),
        table_normalized_attention=dict(tab_attn_by_cond),
    )


@torch.inference_mode()
def evaluate_one_branch(
    policy: Policy4,
    selection: list[dict],
    split: int,
    tier: int,
    branch: dict,
) -> tuple[dict | None, str | None]:
    """Run all 10 surgical arms + bilinear co-alignment audit on one candidate branch.
    Returns `(record, None)` if `batch=1` Vanilla reproduces the Hop-h failure, else `(None, 'b1_vanilla_self_repaired')`.
    """
    t0 = time.monotonic()
    table = branch["table_obj"]
    q_text = branch["question_text"]
    user_content = single_user_text(table["material"], q_text)
    names, spans = policy.row_positions_single(user_content, table["material"])
    header_ids, context_ids, suffix_ids = policy.split_material(user_content, table["material"])
    start, end = len(header_ids), len(header_ids) + len(context_ids)
    assert len(names) == len(spans) == len(table["rows"]) == tier
    assert names[branch["target_row"]] == branch["target"]
    named_spans = [spans[i] for i in branch["named"]]
    assert all(start <= a < b <= end for a, b in named_spans)

    static_cpu = prefill_to_cpu_pairs(policy, header_ids + context_ids, chunk=4096)
    rest_ids = suffix_ids + branch["prefix_tokens"]
    table_span = (start, end)

    arm_results: dict[str, Any] = {}
    observers: dict[str, UnifiedCapture] = {}

    # 1. Verify B=1 Vanilla reproduces the Hop-h failure BEFORE touching any intervention arm (zero survival bias!)
    c_van = cache_from_pairs(static_cpu, device=policy.device)
    arm_results["Vanilla"], observers["Vanilla"] = run_surgical_continuation(
        policy, selection, branch, c_van, rest_ids, names, spans, table_span, capture_vectors=True
    )
    if arm_results["Vanilla"]["repaired"]:
        del static_cpu, observers
        torch.cuda.empty_cache()
        return None, "b1_vanilla_tie_flip"

    # Pure single-question lens!
    lens_text = f"Question: {q_text}\nMy reasoning so far: {branch['visible'][-1500:]}\n\n"
    lens_ids = policy.encode_raw(lens_text)
    fresh_cpu = build_fresh_cpu_pairs(policy, static_cpu, header_ids, lens_ids, context_ids, chunk=4096)

    c_rr = cache_from_pairs(fresh_cpu, device=policy.device)
    arm_results["ReRead-Full"], _ = run_surgical_continuation(
        policy, selection, branch, c_rr, rest_ids, names, spans, table_span, capture_vectors=False
    )

    # 2. Trace-Before (lens left in context before table)
    tb_user = user_content.replace(table["material"], lens_text + table["material"], 1)
    tb_names, tb_spans = policy.row_positions_single(tb_user, table["material"])
    tb_header, tb_ctx, tb_suf = policy.split_material(tb_user, table["material"])
    tb_cache_cpu = prefill_to_cpu_pairs(policy, tb_header + tb_ctx, chunk=4096)
    c_tb = cache_from_pairs(tb_cache_cpu, device=policy.device)
    arm_results["Trace-Before"], _ = run_surgical_continuation(
        policy, selection, branch, c_tb, tb_suf + branch["prefix_tokens"],
        tb_names, tb_spans, (len(tb_header), len(tb_header) + len(tb_ctx)), capture_vectors=False
    )
    del tb_cache_cpu

    # 3. Sparse Named-Row Surgical Matrix (all coherent + hybrid + K-only / V-only)
    modes = [
        ("K+V", lambda i: "KV", True),
        ("Up-Vanilla_Down-KV", lambda i: "" if i < split else "KV", True),
        ("Up-KV_Down-Vanilla", lambda i: "KV" if i < split else "", True),
        ("Up-KV_Down-K", lambda i: "KV" if i < split else "K", True),
        ("K-only", lambda i: "K", True),
        ("V-only", lambda i: "V", False),
    ]
    for aname, mode_fn, cap in modes:
        c_arm = transplant_cpu_to_gpu_cache(static_cpu, fresh_cpu, named_spans, mode_fn, device=policy.device)
        res, obs = run_surgical_continuation(
            policy, selection, branch, c_arm, rest_ids, names, spans, table_span, capture_vectors=cap
        )
        arm_results[aname] = res
        if cap:
            observers[aname] = obs
        torch.cuda.empty_cache()

    # 4. Reverse Necessity Rollback (on ReRead-Full repaired branches)
    reverse_results: dict[str, Any] = {}
    if arm_results["ReRead-Full"]["repaired"]:
        c_rev = transplant_cpu_to_gpu_cache(fresh_cpu, static_cpu, named_spans, lambda i: "KV", device=policy.device)
        reverse_results["Named"], _ = run_surgical_continuation(
            policy, selection, branch, c_rev, rest_ids, names, spans, table_span, capture_vectors=False
        )
        quartile = lambda sp: min(3, 4 * ((sp[0] + sp[1]) // 2 - start) // len(context_ids))
        matching = Counter(quartile(sp) for sp in named_spans)
        for seed in SEEDS:
            rng = random.Random(seed)
            controls = []
            for q_bucket, n_need in sorted(matching.items()):
                pool = [sp for idx_r, sp in enumerate(spans) if idx_r not in set(branch["named"]) and quartile(sp) == q_bucket]
                controls.extend(rng.sample(pool, n_need))
            c_ctrl = transplant_cpu_to_gpu_cache(fresh_cpu, static_cpu, controls, lambda i: "KV", device=policy.device)
            reverse_results[f"Matched-{seed}"], _ = run_surgical_continuation(
                policy, selection, branch, c_ctrl, rest_ids, names, spans, table_span, capture_vectors=False
            )

    # 5. Exact 3-Term Bilinear Co-Alignment Audit
    coalign = bilinear_coalignment_audit(
        observers["Vanilla"],
        observers["K+V"],
        observers["Up-Vanilla_Down-KV"],
        observers["Up-KV_Down-Vanilla"],
        observers["Up-KV_Down-K"],
        observers["K-only"],
        int(branch["target_row"]),
        spans,
        start,
        split,
    )

    del static_cpu, fresh_cpu, observers
    torch.cuda.empty_cache()

    meta = {k: v for k, v in branch.items() if k not in ("table_obj", "prefix_tokens")}
    rec = meta | dict(
        model=policy.model_name,
        tier=tier,
        split_layer_zero_based=split,
        arms=arm_results,
        reverse=reverse_results,
        coalignment=coalign,
        seconds=round(time.monotonic() - t0, 2),
    )
    return rec, None


@torch.inference_mode()
def run_p0b_surgery(policy: Policy4, out_dir: Path, target_branches: int = 25, max_branches: int = 30) -> None:
    model_name = policy.model_name
    tier = MODEL_TIERS[model_name]
    batch = DEFAULT_BATCH[model_name]
    heads_data = json.loads(HEAD_PATHS[model_name].read_text(encoding="utf-8"))
    selection = heads_data["heads"]
    split = min(int(h["layer_zero_based"]) for h in selection)
    assert len(selection) == 9 and split > 0

    tables = load_66_disjoint_tables(tier)
    hints = load_known_vanilla_hints(model_name)

    pool_path = out_dir / f"{model_name}.p0b_singleq_vanilla_pool.jsonl"
    surg_path = out_dir / f"{model_name}.p0b_singleq_surgery.jsonl"
    funnel_path = out_dir / f"{model_name}.p0b_singleq_funnel.jsonl"

    cached_pool: dict[tuple[str, int], list[int]] = {}
    if pool_path.exists():
        for r in load_jsonl(pool_path):
            cached_pool[(r["table_id"], int(r["q_idx"]))] = r["generated"]

    existing_surg = load_jsonl(surg_path) if surg_path.exists() else []
    done_surg = {(r["table_id"], int(r["q_idx"]), int(r["event"])): r for r in existing_surg}
    n_completed = len(done_surg)

    print(
        f"[{model_name} P0b] tier={tier}, L_split={split}, tables={len(tables)}, "
        f"cached_traces={len(cached_pool)}, done_surgery={n_completed}, target={target_branches}",
        flush=True,
    )
    if n_completed >= target_branches:
        print(f"[{model_name} P0b] Already reached {n_completed} >= {target_branches} branches, skipping.", flush=True)
        return

    all_funnel: list[dict] = []

    for t_idx, table in enumerate(tables, 1):
        if n_completed >= target_branches:
            break

        qs_to_decode: list[int] = []
        for q in range(8):
            key = (table["id"], q)
            if key in cached_pool:
                continue
            if key in hints and not hints[key]:
                continue
            qs_to_decode.append(q)

        if qs_to_decode:
            t0 = time.monotonic()
            user_texts = [single_user_text(table["material"], table["questions"][q]) for q in range(8)]
            full_ids = [policy.encode_chat(u) for u in user_texts]
            lcp = longest_common_prefix(full_ids)
            shared_cpu = prefill_to_cpu_pairs(policy, full_ids[0][:lcp], chunk=4096)

            cur_bsz = max(1, batch)
            ptr = 0
            while ptr < len(qs_to_decode):
                sub_qs = qs_to_decode[ptr : ptr + cur_bsz]
                sub_sufs = [full_ids[q][lcp:] for q in sub_qs]
                try:
                    gens = decode_shared_greedy_batch(policy, shared_cpu, lcp, sub_sufs, max_new_tokens=DEFAULT_BUDGET)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    gc.collect()
                    if cur_bsz == 1:
                        raise
                    cur_bsz = max(1, cur_bsz // 2)
                    print(f"  [OOM fallback] batch -> {cur_bsz} on {table['id']}", flush=True)
                    continue
                new_pool_recs = []
                for q, gen in zip(sub_qs, gens, strict=True):
                    cached_pool[(table["id"], q)] = gen
                    new_pool_recs.append(dict(table_id=table["id"], cohort=table["cohort"], q_idx=q, generated=gen))
                append_jsonl(pool_path, new_pool_recs)
                ptr += len(sub_qs)

            del shared_cpu
            torch.cuda.empty_cache()
            print(
                f"  [{model_name} Accrual {t_idx:02d}/66] {table['id']} ({table['cohort']}): decoded {len(qs_to_decode)} Qs ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )

        for q in range(8):
            if n_completed >= target_branches or n_completed >= max_branches:
                break
            gen = cached_pool.get((table["id"], q))
            if gen is None:
                continue
            br, f_rows = inspect_singleq_branch(policy, table, q, gen)
            if br is None:
                all_funnel.extend(f_rows)
                continue
            bkey = (br["table_id"], int(br["q_idx"]), int(br["event"]))
            if bkey in done_surg:
                all_funnel.extend(f_rows)
                continue

            rec, reject_reason = evaluate_one_branch(policy, selection, split, tier, br)
            if reject_reason is not None:
                for fr in f_rows:
                    if fr["event"] == br["event"]:
                        fr["reason"] = reject_reason
                        fr["selected"] = False
                all_funnel.extend(f_rows)
                print(f"  [{model_name}] Skipped {br['table_id']} q={q}: {reject_reason}", flush=True)
                continue

            all_funnel.extend(f_rows)
            append_jsonl(surg_path, [rec])
            done_surg[bkey] = rec
            n_completed += 1
            arm_results = rec["arms"]
            print(
                f"[{model_name} P0b {n_completed:02d}/{target_branches}] {br['table_id']} q={br['q_idx']} h={br['hop']} "
                f"named={br['n_named']}/{tier} ({100*br['named_fraction']:.2f}%) | "
                f"Van={int(arm_results['Vanilla']['repaired'])} KV={int(arm_results['K+V']['repaired'])} "
                f"UpVan_DnKV={int(arm_results['Up-Vanilla_Down-KV']['repaired'])} "
                f"UpKV_DnVan={int(arm_results['Up-KV_Down-Vanilla']['repaired'])} "
                f"UpKV_DnK={int(arm_results['Up-KV_Down-K']['repaired'])} "
                f"rank9={arm_results['Vanilla']['attention']['mean_9head_max_rank']} ({rec['seconds']}s)",
                flush=True,
            )

    funnel_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_funnel), encoding="utf-8")
    final_rows = load_jsonl(surg_path) if surg_path.exists() else []
    print(
        f"[{model_name} P0b DONE] Total branches={len(final_rows)} across "
        f"{len({r['table_id'] for r in final_rows})} unique tables! Mean named: "
        f"{np.mean([r['n_named'] for r in final_rows]):.2f}/{tier} "
        f"({100*np.mean([r['named_fraction'] for r in final_rows]):.2f}%)",
        flush=True,
    )


# ---------------------------------------------------------------------------
# P0c: Zero-Oracle End-to-End Online Sparse (~0.4%) Named-Row KV Refresh
# ---------------------------------------------------------------------------

@torch.inference_mode()
def decode_online_reread_singleq(
    policy: Policy4,
    static_base_cpu: list[tuple[torch.Tensor, torch.Tensor]],
    header_ids: list[int],
    context_ids: list[int],
    suffix_ids: list[int],
    rows: list[list[str]],
    spans: list[tuple[int, int]],
    question: str,
    *,
    sparse_named_only: bool,
    step_trigger: bool,
    max_new_tokens: int = DEFAULT_BUDGET,
    min_gap: int = 24,
    max_gap: int = 64,
    max_events: int = 24,
) -> tuple[list[int], list[dict]]:
    """End-to-end single-question generation under either Online-Sparse-Named-KV (<0.5% rows) or Full Current-Table."""
    device = policy.device
    s = len(header_ids)
    c = len(context_ids)
    prompt_len = s + c + len(suffix_ids)

    cache = cache_from_pairs(static_base_cpu, device=device)
    out, cache = prefill_ids(policy, suffix_ids, cache=cache, pos0=s + c, chunk=4096)
    logits = out.logits[:, -1, :]

    generated: list[int] = []
    events: list[dict] = []
    ever_named: set[int] = set()
    last_rr = 0

    while len(generated) < max_new_tokens:
        tok = int(logits[0].argmax().item())
        if tok in policy.eos:
            break
        generated.append(tok)
        n = len(generated)
        if n >= max_new_tokens:
            break

        in_thinking = (policy.close_id not in generated)
        should_rr = False
        if in_thinking and len(events) < max_events:
            if step_trigger:
                gap = n - last_rr
                if gap >= max_gap:
                    should_rr = True
                elif gap >= min_gap:
                    tail = policy.decode(generated[-4:])
                    if tail.endswith(".\n") or tail.endswith("\n\n"):
                        should_rr = True
            else:
                if n % REREAD_INTERVAL == 0:
                    should_rr = True

        if should_rr:
            _, _, th_text, _, _ = policy.extract_think_span_and_text(generated)
            lens_text = f"Question: {question}\nMy reasoning so far: {th_text[-1500:]}\n\n"
            lens_ids = policy.encode_raw(lens_text)
            rest_ids = suffix_ids + generated

            _clear_cache(cache)
            del cache
            torch.cuda.empty_cache()

            if sparse_named_only:
                mentions = question + "\n" + th_text
                cur_named = [j for j, (subj, _, _) in enumerate(rows) if has_entity(mentions, subj)]
                ever_named.update(cur_named)
                named_sorted = sorted(ever_named)
                named_spans = [spans[j] for j in named_sorted]
            else:
                named_sorted = []
                named_spans = None

            cache, logits = reread_sparse_named_lowmem(
                policy,
                static_base_cpu,
                header_ids,
                lens_ids,
                context_ids,
                rest_ids,
                named_spans=named_spans,
                chunk=4096,
            )
            last_rr = n
            events.append(dict(
                after=n,
                lens_tokens=len(lens_ids),
                n_named_rows=len(named_sorted) if sparse_named_only else len(rows),
                named_fraction=(len(named_sorted) / len(rows)) if sparse_named_only else 1.0,
            ))
        else:
            out, cache = prefill_ids(policy, [tok], cache=cache, pos0=prompt_len + n - 1, chunk=1)
            logits = out.logits[:, -1, :]

    _clear_cache(cache)
    del cache
    torch.cuda.empty_cache()
    return generated, events


@torch.inference_mode()
def run_p0c_online(policy: Policy4, out_dir: Path, run_full_ct_too: bool = False) -> None:
    model_name = policy.model_name
    tier = MODEL_TIERS[model_name]
    tables = load_66_disjoint_tables(tier)[:12]  # Exact 12 holdout tables (96 Qs)
    step_trigger = policy.is_magistral

    arms_to_run = [("Online-Sparse-Named-KV", True)]
    if run_full_ct_too:
        arms_to_run.insert(0, ("Current-Table", False))

    for arm_label, is_sparse in arms_to_run:
        out_path = out_dir / f"{model_name}.p0c_hold_{tier}.{arm_label}.jsonl"
        done = {(r["table_id"], int(r["q_idx"])) for r in load_jsonl(out_path)} if out_path.exists() else set()
        print(
            f"[{model_name} P0c | {arm_label}] 12 holdout tables (96 Qs), already_done={len(done)}, step_trigger={step_trigger}",
            flush=True,
        )
        if len(done) >= 96:
            continue

        for t_idx, table in enumerate(tables, 1):
            pending_qs = [q for q in range(8) if (table["id"], q) not in done]
            if not pending_qs:
                continue
            t0 = time.monotonic()
            # Precompute header + context once per table (identical across all 8 questions!)
            u0 = single_user_text(table["material"], table["questions"][0])
            header_ids, context_ids, _ = policy.split_material(u0, table["material"])
            _, spans0 = policy.row_positions_single(u0, table["material"])
            assert len(spans0) == len(table["rows"]) == tier
            static_base_cpu = prefill_to_cpu_pairs(policy, header_ids + context_ids, chunk=4096)

            for q in pending_qs:
                qt0 = time.monotonic()
                u_q = single_user_text(table["material"], table["questions"][q])
                h_q, c_q, suf_q = policy.split_material(u_q, table["material"])
                assert h_q == header_ids and c_q == context_ids
                full_prompt_ids = h_q + c_q + suf_q
                gen, evs = decode_online_reread_singleq(
                    policy,
                    static_base_cpu,
                    header_ids,
                    context_ids,
                    suf_q,
                    table["rows"],
                    spans0,
                    table["questions"][q],
                    sparse_named_only=is_sparse,
                    step_trigger=step_trigger,
                    max_new_tokens=DEFAULT_BUDGET,
                )
                _, _, thinking, answer, closed = policy.extract_think_span_and_text(gen)
                th_tokens = gen.index(policy.close_id) if (policy.close_id in gen) else len(gen)
                if policy.is_magistral and policy.open_id in gen:
                    th_tokens -= (gen.index(policy.open_id) + 1)
                pred = extract_single_answer(answer) or extract_single_answer(thinking + "\n" + answer)
                correct = int(answer_ok(pred, table["golds"][q]))
                claims, meta = judge_single_clean(table["rows"], table["chains"][q], thinking, with_value_pos=False)
                cstats = summarize_claims(claims)
                dstats = doubt_stats(thinking, th_tokens)
                max_named = max((e["n_named_rows"] for e in evs), default=0)
                mean_named = float(np.mean([e["n_named_rows"] for e in evs])) if evs else 0.0

                rec = dict(
                    model=model_name,
                    table_id=table["id"],
                    cohort=table["cohort"],
                    tier=tier,
                    arm=arm_label,
                    q_idx=q,
                    src_id=table["src_ids"][q],
                    prompt_tokens=len(full_prompt_ids),
                    prompt_sha256=digest_ids(full_prompt_ids),
                    gen_tokens=len(gen),
                    thinking_tokens=th_tokens,
                    thought_closed=bool(closed),
                    truncated=bool(len(gen) >= DEFAULT_BUDGET),
                    prediction=pred,
                    gold=table["golds"][q],
                    correct=correct,
                    n_reread_events=len(evs),
                    max_named_rows=max_named,
                    mean_named_rows=round(mean_named, 2),
                    max_named_fraction=round(max_named / tier, 5),
                    reread_events=evs,
                    claims_summary=cstats,
                    doubt_summary=dstats,
                    copy_lines=meta.get("copy_lines", 0.0),
                    seconds=round(time.monotonic() - qt0, 2),
                    thinking=thinking,
                    answer=answer,
                )
                append_jsonl(out_path, [rec])
                done.add((table["id"], q))

            del static_base_cpu
            torch.cuda.empty_cache()

            t_recs = [r for r in load_jsonl(out_path) if r["table_id"] == table["id"]]
            acc = sum(r["correct"] for r in t_recs)
            caps = sum(int(r["truncated"]) for r in t_recs)
            mn_rows = float(np.mean([r["max_named_rows"] for r in t_recs]))
            print(
                f"[{model_name} P0c | {arm_label} | {t_idx:02d}/12] {table['id']}: "
                f"acc={acc}/{len(t_recs)} cap={caps}/{len(t_recs)} max_named={mn_rows:.1f}/{tier} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )


@torch.inference_mode()
def run_unit_test(policy: Policy4) -> None:
    """Verify exact equivalence of sparse-empty == Vanilla, sparse-all == full ReRead, and Capture hook."""
    tier = MODEL_TIERS[policy.model_name]
    t = load_66_disjoint_tables(tier)[0]
    u0 = single_user_text(t["material"], t["questions"][0])
    header_ids, context_ids, suffix_ids = policy.split_material(u0, t["material"])
    names, spans = policy.row_positions_single(u0, t["material"])
    s, c = len(header_ids), len(context_ids)
    assert len(names) == len(spans) == tier
    assert all(s <= a < b <= s + c for a, b in spans)

    static_cpu = prefill_to_cpu_pairs(policy, header_ids + context_ids, chunk=4096)
    lens_ids = policy.encode_raw(f"Question: {t['questions'][0]}\nMy reasoning so far: Let me check step 1.\n\n")
    rest_ids = suffix_ids

    # 1. Vanilla logits
    c_van = cache_from_pairs(static_cpu, device=policy.device)
    out_van, c_van = prefill_ids(policy, rest_ids, cache=c_van, pos0=s + c, chunk=4096)
    logits_van = out_van.logits[:, -1, :].float().cpu()
    _clear_cache(c_van)

    # 2. Sparse with 0 named spans MUST match Vanilla
    c_sp0, l_sp0 = reread_sparse_named_lowmem(policy, static_cpu, header_ids, lens_ids, context_ids, rest_ids, named_spans=[])
    diff_sp0 = float((l_sp0.float().cpu() - logits_van).abs().max().item())
    _clear_cache(c_sp0)
    print(f"[UNIT TEST {policy.model_name}] sparse([]) vs Vanilla max logit diff = {diff_sp0:.6f}", flush=True)
    assert diff_sp0 < 1e-4, f"sparse([]) diverged from Vanilla: {diff_sp0}"

    # 3. Sparse covering full context span MUST match Full ReRead (`named_spans=None`)
    c_full, l_full = reread_sparse_named_lowmem(policy, static_cpu, header_ids, lens_ids, context_ids, rest_ids, named_spans=None)
    _clear_cache(c_full)
    c_all, l_all = reread_sparse_named_lowmem(policy, static_cpu, header_ids, lens_ids, context_ids, rest_ids, named_spans=[(s, s + c)])
    _clear_cache(c_all)
    diff_all = float((l_full.float().cpu() - l_all.float().cpu()).abs().max().item())
    print(f"[UNIT TEST {policy.model_name}] sparse([(s, s+c)]) vs full ReRead max logit diff = {diff_all:.6f}", flush=True)
    assert diff_all < 1e-4, f"sparse(full) diverged from full ReRead: {diff_all}"

    # 4. Capture hook test on 9 calibrated heads
    heads_data = json.loads(HEAD_PATHS[policy.model_name].read_text(encoding="utf-8"))
    c_cap = cache_from_pairs(static_cpu, device=policy.device)
    if len(rest_ids) > 1:
        _, c_cap = prefill_ids(policy, rest_ids[:-1], cache=c_cap, pos0=s + c)
    obs = UnifiedCapture(policy, heads_data["heads"], table_span=(s, s + c))
    _, c_cap = obs.forward_one_token(rest_ids[-1], c_cap, s + c + len(rest_ids) - 1)
    mat = obs.matrix()
    assert mat.shape == (9, s + c + len(rest_ids)), mat.shape
    _clear_cache(c_cap)
    print(f"[UNIT TEST {policy.model_name}] UnifiedCapture 9-head matrix shape = {tuple(mat.shape)} PASS!", flush=True)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", choices=("Qwen3-8B", "Qwen3-14B", "Qwen3-32B", "Magistral-24B"), required=True)
    cli.add_argument("--mode", choices=("unit_test", "surgery", "online_sparse", "both"), required=True)
    cli.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    cli.add_argument("--tables-dir", type=Path, default=None, help="Directory containing 2Wiki table JSONLs (default: data/2wiki or $TABLES_DIR)")
    cli.add_argument("--target-branches", type=int, default=25)
    cli.add_argument("--max-branches", type=int, default=30)
    cli.add_argument("--run-full-ct-too", action="store_true")
    args = cli.parse_args()

    global DEFAULT_TABLES_DIR
    if args.tables_dir is not None:
        DEFAULT_TABLES_DIR = args.tables_dir
    args.out_dir.mkdir(parents=True, exist_ok=True)
    policy = Policy4(args.model)

    if args.mode == "unit_test":
        run_unit_test(policy)
        return
    if args.mode in ("surgery", "both"):
        run_unit_test(policy)
        run_p0b_surgery(policy, args.out_dir, target_branches=args.target_branches, max_branches=args.max_branches)
    if args.mode in ("online_sparse", "both"):
        run_p0c_online(policy, args.out_dir, run_full_ct_too=args.run_full_ct_too)


if __name__ == "__main__":
    main()
