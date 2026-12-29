"""Exp E2-Large: Shared-Table-Prefill Single-Question 2Wiki Runner for Qwen3-14B, Magistral-24B & Qwen3-32B.

Fixes [F2] & [F3] on large models on A100 80GB:
  1. Clean Dual Iso-Length Control (0-tok, 0-offset, 0-beacon, 0-wall):
     High / Inline-Metadata / Exact-Vocab on 12 hold tables (96 Qs) for Qwen3-14B (1k) & Magistral-24B (2k).
  2. Unbundled Single-Question 2Wiki Staircase (max_new_tokens=3072 per Q, shared table prefill):
     - Qwen3-14B: 60 / 500 / 1,000 rows (24 disjoint tables = 192 Qs), plus T=0.6 & NoWait at 1k (12 hold tables)
     - Qwen3-32B: 60 / 500 / 1,000 rows (24 disjoint tables = 192 Qs)
     - Magistral-24B: 60 / 500 / 1,000 (24 tables) & 2,000 (12 hold tables = 96 Qs), plus NoWait & ReRead at 2k

Uses exact longest-common-token-prefix shared table prefill + batched multi-question decoding
with built-in --unit-test verifying token-for-token exactness against fresh B=1 single-Q prefill.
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
from collections import defaultdict
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

RD_ROOT = Path(os.environ.get("RD_ROOT", str(Path(__file__).resolve().parents[2])))
POLISH_ROOT = RD_ROOT / "src"
MAG_ROOT = RD_ROOT / "src/common"
ACL_ROOT = RD_ROOT / "src/common"
TIER_ROOT = RD_ROOT / "src/theory"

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
    judge_single_clean,
    single_user_text,
    summarize_claims,
)

MODELS_DIR = Path(os.environ.get("MODELS_DIR", str(RD_ROOT / "models")))
MODEL_PATHS = {
    "Qwen3-14B": os.environ.get("QWEN3_14B_MODEL", "Qwen/Qwen3-14B"),
    "Qwen3-32B": os.environ.get("QWEN3_32B_MODEL", "Qwen/Qwen3-32B"),
    "Magistral-24B": os.environ.get(
        "MAGISTRAL_24B_MODEL",
        os.environ.get("MAGISTRAL_MODEL_DIR", "mistralai/Magistral-Small-2509"),
    ),
}

DEFAULT_BUDGET = 3072
REREAD_INTERVAL = 128

# Exact same NoWait ban vocabulary as e2_qwen8b/singleq_runner.py (Wang et al. 2025)
NOWAIT_WHOLE_WORDS = {
    "wait", "hmm", "hmmm", "hm", "alternatively", "alternative",
    "however", "but", "actually", "maybe", "oh", "ah",
    "verify", "recheck", "reread", "double-check", "re-read", "re-check",
}
NOWAIT_FOLLOWUPS = {
    "hold": {"on"},
    "double": {"check"},
    "re": {"read", "check", "-read", "-check"},
}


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


def norm_tok_piece(text: str) -> str:
    return text.strip(" \t\n\r.,!?;:-\u2014\u2013\"'()[]*").lower()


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


def clone_expand_cache(pairs: list[tuple[torch.Tensor, torch.Tensor]], batch_size: int) -> DynamicCache:
    cache = DynamicCache()
    for i, (k, v) in enumerate(pairs):
        if batch_size == 1:
            cache.update(k.clone(), v.clone(), i)
        else:
            cache.update(k.repeat(batch_size, 1, 1, 1), v.repeat(batch_size, 1, 1, 1), i)
    return cache


class UnifiedPolicy:
    """Unified interface for Qwen3-{14B,32B} and Magistral-Small-2509 on single A100 80GB."""

    def __init__(self, model_name: str, model_path: Path | None = None):
        self.model_name = model_name
        self.model_path = str(model_path) if model_path is not None else str(MODEL_PATHS[model_name])
        self.is_magistral = (model_name == "Magistral-24B")

        if self.is_magistral:
            from magistral_policy import MagistralPolicy, get_language_model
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
        else:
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

    @property
    def device(self) -> torch.device:
        return self._lm.embed_tokens.weight.device

    def encode_raw(self, text: str) -> list[int]:
        if self.is_magistral:
            return self.mp.encode(text)
        return list(self.tok.encode(text, add_special_tokens=False))

    def encode_chat(self, user_content: str) -> list[int]:
        if self.is_magistral:
            return self.mp.encode_chat(user_content)
        rendered = self.tok.apply_chat_template(
            [{"role": "user", "content": user_content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        return list(self.tok.encode(rendered, add_special_tokens=False))

    def split_material(self, user_content: str, material: str) -> tuple[list[int], list[int], list[int]]:
        if self.is_magistral:
            return self.mp.split_user_material(user_content, material)
        rendered = self.tok.apply_chat_template(
            [{"role": "user", "content": user_content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        begin = rendered.index(material)
        end = begin + len(material)
        enc = self.tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc.offset_mapping
        ids = list(enc.input_ids)
        start = next(i for i, (_, r) in enumerate(offsets) if r > begin)
        stop = next(i for i, (l, _) in enumerate(offsets) if l >= end)
        assert start < stop
        return ids[:start], ids[start:stop], ids[stop:]

    def decode(self, ids: list[int]) -> str:
        if self.is_magistral:
            return self.mp.decode(ids, skip_special_tokens=False)
        return self.tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def extract_think_answer(self, generated: list[int]) -> tuple[str, str, bool, int]:
        """Return (thinking_text, answer_text, closed, thinking_tokens)."""
        if self.is_magistral:
            closed = self.close_id in generated
            if self.open_id in generated:
                begin = generated.index(self.open_id) + 1
            else:
                begin = 0
            end = generated.index(self.close_id) if closed else len(generated)
            th_ids = generated[begin:end]
            ans_ids = generated[end + 1 :] if closed else []
            return self.decode(th_ids), self.decode(ans_ids), closed, len(th_ids)
        else:
            # Qwen3 chat template ends with "<think>\n", so generated starts inside thinking directly
            begin = 1 if (generated and generated[0] == self.open_id) else 0
            closed = self.close_id in generated
            end = generated.index(self.close_id) if closed else len(generated)
            th_ids = generated[begin:end]
            ans_ids = generated[end + 1 :] if closed else []
            return self.decode(th_ids), self.decode(ans_ids), closed, len(th_ids)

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

    def build_nowait_ban_sets(self) -> tuple[list[int], dict[int, list[int]], dict[str, Any]]:
        single_ban: list[int] = []
        single_samples: list[str] = []
        trigger_prev_ids: dict[str, list[int]] = defaultdict(list)
        followup_next_ids: dict[str, list[int]] = defaultdict(list)
        all_followup_targets = {w for s in NOWAIT_FOLLOWUPS.values() for w in s}

        if self.is_magistral:
            inner = self.mp.inner
            n_spec = inner.num_special_tokens
            vocab_size = inner.n_words
            for tid in range(n_spec, vocab_size):
                raw = inner.id_to_byte_piece(tid).decode("utf-8", errors="ignore")
                if not raw:
                    continue
                cleaned = norm_tok_piece(raw)
                if cleaned in NOWAIT_WHOLE_WORDS:
                    single_ban.append(tid)
                    if len(single_samples) < 30:
                        single_samples.append(raw)
                if cleaned in NOWAIT_FOLLOWUPS:
                    trigger_prev_ids[cleaned].append(tid)
                stripped_ws = raw.strip(" \t\n\r.,!?;:\"'()").lower()
                if stripped_ws in all_followup_targets or cleaned in all_followup_targets:
                    for target in all_followup_targets:
                        if stripped_ws == target or cleaned == target:
                            followup_next_ids[target].append(tid)
        else:
            vocab_size = len(self.tok)
            for tid in range(vocab_size):
                if tid in (self.open_id, self.close_id) or tid in self.eos:
                    continue
                raw = self.tok.decode([tid], clean_up_tokenization_spaces=False)
                if not raw or raw.startswith("<|") or raw in ("<think>", "</think>"):
                    continue
                cleaned = norm_tok_piece(raw)
                if cleaned in NOWAIT_WHOLE_WORDS:
                    single_ban.append(tid)
                    if len(single_samples) < 30:
                        single_samples.append(raw)
                if cleaned in NOWAIT_FOLLOWUPS:
                    trigger_prev_ids[cleaned].append(tid)
                stripped_ws = raw.strip(" \t\n\r.,!?;:\"'()").lower()
                if stripped_ws in all_followup_targets or cleaned in all_followup_targets:
                    for target in all_followup_targets:
                        if stripped_ws == target or cleaned == target:
                            followup_next_ids[target].append(tid)

        prev_to_ban: dict[int, list[int]] = {}
        for prev_word, next_words in NOWAIT_FOLLOWUPS.items():
            ban_list = sorted({tid for w in next_words for tid in followup_next_ids.get(w, [])})
            for pid in trigger_prev_ids.get(prev_word, []):
                prev_to_ban[pid] = ban_list

        meta = dict(
            n_single_ban=len(single_ban),
            n_prev_triggers=len(prev_to_ban),
            sample_banned=single_samples,
        )
        return sorted(set(single_ban)), prev_to_ban, meta


@torch.inference_mode()
def prefill_chunked(policy: UnifiedPolicy, ids: list[int], chunk: int = 4096) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Prefill a single sequence [1, L] in chunks and return raw (K, V) tensor list."""
    cache = DynamicCache()
    t = torch.tensor([ids], dtype=torch.long, device=policy.device)
    total = t.shape[1]
    for offset in range(0, total, chunk):
        piece = t[:, offset : offset + chunk]
        pos = torch.arange(offset, offset + piece.shape[1], device=policy.device, dtype=torch.long)[None]
        out = policy.model(
            input_ids=piece,
            past_key_values=cache,
            position_ids=pos,
            use_cache=True,
            logits_to_keep=1,
        )
        cache = out.past_key_values
    return [(k.detach(), v.detach()) for k, v in _layers(cache)]


def sample_next_token(
    logits_1d: torch.Tensor,
    *,
    do_sample: bool,
    temperature: float,
    top_p: float,
    top_k: int,
    generator: torch.Generator | None,
) -> int:
    if not do_sample:
        return int(logits_1d.argmax().item())
    x = logits_1d.float() / temperature
    if top_k > 0 and top_k < x.shape[-1]:
        top_vals, top_idx = torch.topk(x, top_k)
        probs = torch.softmax(top_vals, dim=-1)
        if top_p < 1.0:
            sorted_p, sorted_i = torch.sort(probs, descending=True)
            cum = torch.cumsum(sorted_p, dim=-1)
            mask = (cum - sorted_p) > top_p
            sorted_p = sorted_p.masked_fill(mask, 0.0)
            sorted_p = sorted_p / sorted_p.sum()
            pick = torch.multinomial(sorted_p, 1, generator=generator)
            return int(top_idx[sorted_i[pick]].item())
        pick = torch.multinomial(probs, 1, generator=generator)
        return int(top_idx[pick].item())
    probs = torch.softmax(x, dim=-1)
    return int(torch.multinomial(probs, 1, generator=generator).item())


@torch.inference_mode()
def decode_shared_batch(
    policy: UnifiedPolicy,
    shared_pairs: list[tuple[torch.Tensor, torch.Tensor]],
    shared_len: int,
    suffix_list: list[list[int]],
    *,
    max_new_tokens: int,
    arm: str,
    seeds: list[int] | None = None,
    ban_single_tensor: torch.Tensor | None = None,
    ban_prev_map: dict[int, list[int]] | None = None,
) -> tuple[list[list[int]], list[int]]:
    """Decode a sub-batch of questions sharing `shared_pairs` of length `shared_len`."""
    B = len(suffix_list)
    device = policy.device
    max_s = max(len(s) for s in suffix_list)
    suf_lens = [len(s) for s in suffix_list]

    # Build right-padded suffix tensor, attention mask, and exact contiguous position_ids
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

    batch_cache = clone_expand_cache(shared_pairs, B)
    cache_pos = torch.arange(shared_len, shared_len + max_s, device=device, dtype=torch.long)

    # Full logits on suffix (max_s <= ~80 tokens, tiny memory) so we can grab exact last real token per row
    out = policy.model(
        input_ids=suf_tensor,
        past_key_values=batch_cache,
        attention_mask=attn_mask,
        position_ids=pos_ids,
        cache_position=cache_pos,
        use_cache=True,
    )
    batch_cache = out.past_key_values
    # Extract logits at index (sl - 1) for each row b
    cur_logits = torch.stack([out.logits[b, suf_lens[b] - 1] for b in range(B)], dim=0)  # [B, V]
    del out

    do_sample = (arm == "T06")
    is_nowait = (arm == "NoWait")
    gens = None
    if do_sample:
        gens = []
        for sd in (seeds or [2027 + i for i in range(B)]):
            g = torch.Generator(device=device)
            g.manual_seed(int(sd))
            gens.append(g)

    generated: list[list[int]] = [[] for _ in range(B)]
    nowait_blocks = [0] * B
    active_orig = list(range(B))
    in_think = [True] * B  # Both Qwen3 (prompt ends <think>\n) and Magistral (first tok [THINK]) enter think immediately
    cur_pos = torch.tensor([shared_len + sl for sl in suf_lens], dtype=torch.long, device=device)

    for step in range(max_new_tokens):
        cur_B = len(active_orig)
        next_toks = []
        keep_local = []
        for j in range(cur_B):
            orig_b = active_orig[j]
            row_logits = cur_logits[j]
            if is_nowait and in_think[j] and ban_single_tensor is not None:
                row_logits = row_logits.clone()
                orig_top = int(row_logits.argmax().item())
                row_logits.index_fill_(0, ban_single_tensor, float("-inf"))
                if generated[orig_b] and ban_prev_map:
                    prev_ban = ban_prev_map.get(generated[orig_b][-1])
                    if prev_ban:
                        row_logits[prev_ban] = float("-inf")
                tok = int(row_logits.argmax().item())
                if tok != orig_top:
                    nowait_blocks[orig_b] += 1
            else:
                tok = sample_next_token(
                    row_logits,
                    do_sample=do_sample,
                    temperature=0.6,
                    top_p=0.95,
                    top_k=20,
                    generator=gens[j] if gens else None,
                )
            if tok in policy.eos:
                continue
            generated[orig_b].append(tok)
            if tok == policy.close_id:
                in_think[j] = False
            keep_local.append(j)
            next_toks.append(tok)

        if not keep_local or step + 1 >= max_new_tokens:
            break

        # Dynamically compact batch whenever any sequence finishes (huge speedup when 1/8 Qs runs long!)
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
            in_think = [in_think[j] for j in keep_local]
            if gens is not None:
                gens = [gens[j] for j in keep_local]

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
    return generated, nowait_blocks


@torch.inference_mode()
def reread_lowmem_unified(
    policy: UnifiedPolicy,
    cache: DynamicCache,
    header_ids: torch.Tensor,
    lens_ids: torch.Tensor,
    context_ids: torch.Tensor,
    rest_ids: torch.Tensor,
    chunk: int = 4096,
) -> tuple[DynamicCache, torch.Tensor]:
    """Memory-safe ReRead for both Qwen3 and Magistral (in-place vcache update, FP32 RoPE shift)."""
    s = header_ids.shape[1]
    z = lens_ids.shape[1]
    c = context_ids.shape[1]
    device = policy.device

    header_kv = [(k[:, :, :s].clone(), v[:, :, :s].clone()) for k, v in _layers(cache)]
    _clear_cache(cache)
    torch.cuda.empty_cache()

    virt = torch.cat([header_ids, lens_ids, context_ids], dim=1)
    vcache = DynamicCache()
    for offset in range(0, virt.shape[1], chunk):
        piece = virt[:, offset : offset + chunk]
        pos = torch.arange(offset, offset + piece.shape[1], device=device, dtype=torch.long)[None]
        out = policy.model(input_ids=piece, past_key_values=vcache, position_ids=pos, use_cache=True, logits_to_keep=1)
        vcache = out.past_key_values

    if hasattr(vcache, "layers"):
        for i, layer in enumerate(vcache.layers):
            kC = policy.rotate_keys_fp32(layer.keys[:, :, s + z : s + z + c], -z)
            vC = layer.values[:, :, s + z : s + z + c]
            kh, vh = header_kv[i]
            layer.keys = torch.cat([kh, kC], dim=2)
            layer.values = torch.cat([vh, vC], dim=2)
            header_kv[i] = None
    else:
        for i in range(len(vcache.key_cache)):
            kC = policy.rotate_keys_fp32(vcache.key_cache[i][:, :, s + z : s + z + c], -z)
            vC = vcache.value_cache[i][:, :, s + z : s + z + c]
            kh, vh = header_kv[i]
            vcache.key_cache[i] = torch.cat([kh, kC], dim=2)
            vcache.value_cache[i] = torch.cat([vh, vC], dim=2)
            header_kv[i] = None

    # Replay suffix + generated tokens
    out = None
    for offset in range(0, rest_ids.shape[1], chunk):
        piece = rest_ids[:, offset : offset + chunk]
        pos = torch.arange(s + c + offset, s + c + offset + piece.shape[1], device=device, dtype=torch.long)[None]
        out = policy.model(input_ids=piece, past_key_values=vcache, position_ids=pos, use_cache=True, logits_to_keep=1)
        vcache = out.past_key_values
    return vcache, out.logits[:, -1, :]


@torch.inference_mode()
def decode_single_reread(
    policy: UnifiedPolicy,
    shared_pairs: list[tuple[torch.Tensor, torch.Tensor]],
    shared_len: int,
    suffix_ids: list[int],
    user_content: str,
    material: str,
    question: str,
    max_new_tokens: int,
) -> tuple[list[int], list[dict]]:
    """Decode one question under Current-Table ReRead (every 128 tok inside thinking), starting from shared table prefill."""
    device = policy.device
    header, context, suffix_mat = policy.split_material(user_content, material)
    header_t = torch.tensor([header], dtype=torch.long, device=device)
    context_t = torch.tensor([context], dtype=torch.long, device=device)

    cache = clone_expand_cache(shared_pairs, 1)
    suf_t = torch.tensor([suffix_ids], dtype=torch.long, device=device)
    pos = torch.arange(shared_len, shared_len + len(suffix_ids), device=device, dtype=torch.long)[None]
    out = policy.model(input_ids=suf_t, past_key_values=cache, position_ids=pos, use_cache=True, logits_to_keep=1)
    cache = out.past_key_values
    logits = out.logits[:, -1, :]
    prompt_len = shared_len + len(suffix_ids)
    assert prompt_len == len(header) + len(context) + len(suffix_mat)

    generated: list[int] = []
    events: list[dict] = []
    while len(generated) < max_new_tokens:
        tok = int(logits[0].argmax().item())
        if tok in policy.eos:
            break
        generated.append(tok)
        n = len(generated)
        if n >= max_new_tokens:
            break
        if n % REREAD_INTERVAL == 0 and policy.close_id not in generated:
            th_text, _, _, _ = policy.extract_think_answer(generated)
            lens_text = f"Question: {question}\nMy reasoning so far: {th_text[-1500:]}\n\n"
            lens_ids = policy.encode_raw(lens_text)
            rest = suffix_mat + generated
            cache, logits = reread_lowmem_unified(
                policy,
                cache,
                header_t,
                torch.tensor([lens_ids], dtype=torch.long, device=device),
                context_t,
                torch.tensor([rest], dtype=torch.long, device=device),
            )
            events.append(dict(after=n, lens_tokens=len(lens_ids), replay_tokens=len(rest)))
        else:
            step_pos = torch.tensor([[prompt_len + n - 1]], dtype=torch.long, device=device)
            out = policy.model(
                input_ids=torch.tensor([[tok]], dtype=torch.long, device=device),
                past_key_values=cache,
                position_ids=step_pos,
                use_cache=True,
                logits_to_keep=1,
            )
            cache = out.past_key_values
            logits = out.logits[:, -1, :]

    _clear_cache(cache)
    del cache
    return generated, events


def score_record(
    policy: UnifiedPolicy,
    table_id: str,
    cohort: str,
    tier: int,
    arm_label: str,
    q_idx: int,
    src_id: str,
    question: str,
    gold: str,
    chain: list,
    rows: list,
    prompt_ids: list[int],
    generated: list[int],
    max_new_tokens: int,
    seconds: float,
    nowait_blocks: int = 0,
    reread_events: list[dict] | None = None,
) -> dict:
    thinking, answer, closed, th_tokens = policy.extract_think_answer(generated)
    pred = extract_single_answer(answer) or extract_single_answer(thinking + "\n" + answer)
    correct = int(answer_ok(pred, gold))
    claims, meta = judge_single_clean(rows, chain, thinking, with_value_pos=False)
    cstats = summarize_claims(claims)
    dstats = doubt_stats(thinking, th_tokens)
    return dict(
        model=policy.model_name,
        table_id=table_id,
        cohort=cohort,
        tier=tier,
        arm=arm_label,
        q_idx=q_idx,
        src_id=src_id,
        prompt_tokens=len(prompt_ids),
        prompt_sha256=digest_ids(prompt_ids),
        gen_tokens=len(generated),
        thinking_tokens=th_tokens,
        thought_closed=bool(closed),
        truncated=bool(len(generated) >= max_new_tokens),
        prediction=pred,
        gold=gold,
        correct=correct,
        nowait_blocks=nowait_blocks,
        n_reread_events=len(reread_events) if reread_events else 0,
        claims_summary=cstats,
        doubt_summary=dstats,
        copy_lines=meta.get("copy_lines", 0.0),
        seconds=round(seconds, 2),
        thinking=thinking,
        answer=answer,
    )


def load_tables_for_task(input_path: Path, iso_arm: str | None) -> list[dict]:
    """Load tables from either tables_24_{60,500,1000}.jsonl / tables_hold_2000.jsonl OR aligned_wiki_*_single.jsonl."""
    raw = load_jsonl(input_path)
    tables = []
    for r in raw:
        if iso_arm is not None:
            ex = r["arms"][iso_arm]
            tables.append(dict(
                id=r["id"],
                cohort="hold",
                m=ex["m"],
                material=ex["material"],
                questions=ex["questions"],
                golds=ex["golds"],
                chains=ex["chains"],
                rows=ex["rows"],
                src_ids=ex["src_ids"],
            ))
        else:
            qs = r["questions"] if "questions" in r else [
                ln.split(". ", 1)[1].strip() if ". " in ln else ln.strip()
                for ln in r["question"].splitlines() if ln.strip()
            ]
            tables.append(dict(
                id=r["id"],
                cohort=r.get("cohort", "hold"),
                m=r["m"],
                material=r["material"],
                questions=qs,
                golds=r["golds"],
                chains=r["chains"],
                rows=r["rows"],
                src_ids=r["src_ids"],
            ))
    return tables


def longest_common_prefix(seqs: list[list[int]]) -> int:
    lo = min(len(s) for s in seqs)
    for i in range(lo):
        v = seqs[0][i]
        if any(s[i] != v for s in seqs[1:]):
            return i
    return lo


@torch.inference_mode()
def run_unit_test(policy: UnifiedPolicy, input_path: Path, iso_arm: str | None):
    """Verify batched shared-prefill matches fresh B=1 single-Q prefill token-for-token at T=0."""
    tables = load_tables_for_task(input_path, iso_arm)
    t = tables[0]
    # Pick 2 questions with DIFFERENT suffix lengths!
    full_ids = [policy.encode_chat(single_user_text(t["material"], q)) for q in t["questions"]]
    lcp = longest_common_prefix(full_ids)
    suf_lens = [len(ids) - lcp for ids in full_ids]
    q0 = 0
    q1 = next((i for i in range(1, len(full_ids)) if suf_lens[i] != suf_lens[q0]), 1)
    print(f"[UNIT TEST {policy.model_name}] table={t['id']} lcp={lcp} q0={q0}(suf={suf_lens[q0]}) q1={q1}(suf={suf_lens[q1]})", flush=True)

    # 1. Fresh B=1 greedy decode (64 tokens) for q0 and q1
    ref_gens = {}
    for q in (q0, q1):
        ids = full_ids[q]
        pairs = prefill_chunked(policy, ids[:-1], chunk=4096)
        cache = clone_expand_cache(pairs, 1)
        out = policy.model(
            input_ids=torch.tensor([[ids[-1]]], dtype=torch.long, device=policy.device),
            past_key_values=cache,
            position_ids=torch.tensor([[len(ids) - 1]], dtype=torch.long, device=policy.device),
            use_cache=True,
            logits_to_keep=1,
        )
        cache = out.past_key_values
        logits = out.logits[:, -1, :]
        gen = []
        for step in range(64):
            tok = int(logits[0].argmax().item())
            if tok in policy.eos:
                break
            gen.append(tok)
            if step + 1 < 64:
                out = policy.model(
                    input_ids=torch.tensor([[tok]], dtype=torch.long, device=policy.device),
                    past_key_values=cache,
                    position_ids=torch.tensor([[len(ids) + step]], dtype=torch.long, device=policy.device),
                    use_cache=True,
                    logits_to_keep=1,
                )
                cache = out.past_key_values
                logits = out.logits[:, -1, :]
        ref_gens[q] = gen
        _clear_cache(cache)
        del pairs, cache

    # 2. Shared-prefill B=2 batched decode (64 tokens)
    shared_pairs = prefill_chunked(policy, full_ids[0][:lcp], chunk=4096)
    batched_gens, _ = decode_shared_batch(
        policy, shared_pairs, lcp, [full_ids[q0][lcp:], full_ids[q1][lcp:]],
        max_new_tokens=64, arm="Vanilla",
    )
    m0 = (batched_gens[0] == ref_gens[q0])
    m1 = (batched_gens[1] == ref_gens[q1])
    print(f"  q0 exact match (64 tok): {m0} (len {len(batched_gens[0])} vs {len(ref_gens[q0])})", flush=True)
    print(f"  q1 exact match (64 tok): {m1} (len {len(batched_gens[1])} vs {len(ref_gens[q1])})", flush=True)
    if not m0:
        first_diff = next(i for i, (a, b) in enumerate(zip(batched_gens[0], ref_gens[q0])) if a != b)
        print(f"  q0 first diff at step {first_diff}: batched={batched_gens[0][first_diff]} ref={ref_gens[q0][first_diff]}", flush=True)
    if not m1:
        first_diff = next(i for i, (a, b) in enumerate(zip(batched_gens[1], ref_gens[q1])) if a != b)
        print(f"  q1 first diff at step {first_diff}: batched={batched_gens[1][first_diff]} ref={ref_gens[q1][first_diff]}", flush=True)
    assert m0 and m1, "Batched shared-prefill did NOT match fresh B=1 prefill token-for-token!"

    # 3. NoWait test (32 tokens)
    ban_single, ban_prev, ban_meta = policy.build_nowait_ban_sets()
    ban_t = torch.tensor(ban_single, dtype=torch.long, device=policy.device)
    nw_gens, nw_blocks = decode_shared_batch(
        policy, shared_pairs, lcp, [full_ids[q0][lcp:]],
        max_new_tokens=32, arm="NoWait", ban_single_tensor=ban_t, ban_prev_map=ban_prev,
    )
    ban_set = set(ban_single)
    leaked = [tid for tid in nw_gens[0] if tid in ban_set]
    assert not leaked, f"NoWait leaked banned tokens: {leaked}"
    print(f"  NoWait test PASS (n_ban={ban_meta['n_single_ban']}, blocks={nw_blocks[0]}, leaked=0)", flush=True)

    # 4. ReRead smoke test (140 tokens -> triggers 1 ReRead at 128!)
    u0 = single_user_text(t["material"], t["questions"][q0])
    rr_gen, rr_ev = decode_single_reread(
        policy, shared_pairs, lcp, full_ids[q0][lcp:], u0, t["material"], t["questions"][q0], max_new_tokens=140
    )
    print(f"  ReRead smoke test PASS (gen_len={len(rr_gen)}, events={len(rr_ev)})", flush=True)
    del shared_pairs
    torch.cuda.empty_cache()
    print(f"[UNIT TEST {policy.model_name}] ALL CHECKS PASSED 100%!", flush=True)


def run_one_job(
    policy: UnifiedPolicy,
    input_path: Path,
    out_path: Path,
    arm: str,
    iso_arm: str | None,
    max_tables: int | None,
    batch: int,
    max_new_tokens: int,
    nowait_cache: dict[str, Any],
) -> None:
    tables = load_tables_for_task(input_path, iso_arm)
    if max_tables is not None:
        tables = tables[:max_tables]

    arm_label = iso_arm if iso_arm is not None else arm
    done_keys = set()
    if out_path.exists():
        for r in load_jsonl(out_path):
            done_keys.add((r["table_id"], r["q_idx"]))
    print(
        f"[{policy.model_name} | {arm_label} | {out_path.name}] tables={len(tables)} ({len(tables)*8} Qs), "
        f"already_done={len(done_keys)}, batch={batch}, budget={max_new_tokens}",
        flush=True,
    )
    if len(done_keys) >= len(tables) * 8:
        print(f"  -> Already complete ({len(done_keys)} records), skipping.", flush=True)
        return

    ban_t, ban_prev = None, None
    if arm == "NoWait":
        if "ban_t" not in nowait_cache:
            ban_single, ban_prev_m, ban_meta = policy.build_nowait_ban_sets()
            nowait_cache["ban_t"] = torch.tensor(ban_single, dtype=torch.long, device=policy.device)
            nowait_cache["ban_prev"] = ban_prev_m
            print(f"  NoWait ban sets built: {ban_meta['n_single_ban']} single IDs, {ban_meta['n_prev_triggers']} triggers", flush=True)
        ban_t = nowait_cache["ban_t"]
        ban_prev = nowait_cache["ban_prev"]

    for t_idx, table in enumerate(tables, 1):
        pending_qs = [q for q in range(len(table["questions"])) if (table["id"], q) not in done_keys]
        if not pending_qs:
            continue
        t0 = time.monotonic()
        user_texts = [single_user_text(table["material"], q) for q in table["questions"]]
        full_ids = [policy.encode_chat(u) for u in user_texts]
        lcp = longest_common_prefix(full_ids)
        shared_pairs = prefill_chunked(policy, full_ids[0][:lcp], chunk=4096)

        if arm == "Current-Table":
            for q in pending_qs:
                qt0 = time.monotonic()
                gen, evs = decode_single_reread(
                    policy,
                    shared_pairs,
                    lcp,
                    full_ids[q][lcp:],
                    user_texts[q],
                    table["material"],
                    table["questions"][q],
                    max_new_tokens=max_new_tokens,
                )
                rec = score_record(
                    policy, table["id"], table["cohort"], table["m"], arm_label, q,
                    table["src_ids"][q], table["questions"][q], table["golds"][q],
                    table["chains"][q], table["rows"], full_ids[q], gen,
                    max_new_tokens, time.monotonic() - qt0, reread_events=evs,
                )
                append_jsonl(out_path, [rec])
                done_keys.add((table["id"], q))
        else:
            cur_bsz = max(1, batch)
            pos_ptr = 0
            while pos_ptr < len(pending_qs):
                chunk_qs = pending_qs[pos_ptr : pos_ptr + cur_bsz]
                sub_sufs = [full_ids[q][lcp:] for q in chunk_qs]
                sub_seeds = [
                    int(hashlib.md5(f"{table['id']}:{q}:T06".encode()).hexdigest()[:8], 16)
                    for q in chunk_qs
                ]
                bt0 = time.monotonic()
                try:
                    gens, nw_blocks = decode_shared_batch(
                        policy, shared_pairs, lcp, sub_sufs,
                        max_new_tokens=max_new_tokens,
                        arm=arm,
                        seeds=sub_seeds,
                        ban_single_tensor=ban_t,
                        ban_prev_map=ban_prev,
                    )
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    gc.collect()
                    if cur_bsz == 1:
                        raise
                    cur_bsz = max(1, cur_bsz // 2)
                    print(f"  [OOM fallback] Reducing batch size to {cur_bsz} on {table['id']}", flush=True)
                    continue
                b_elapsed = time.monotonic() - bt0
                recs = []
                for q, gen, nb in zip(chunk_qs, gens, nw_blocks, strict=True):
                    recs.append(score_record(
                        policy, table["id"], table["cohort"], table["m"], arm_label, q,
                        table["src_ids"][q], table["questions"][q], table["golds"][q],
                        table["chains"][q], table["rows"], full_ids[q], gen,
                        max_new_tokens, b_elapsed / len(chunk_qs), nowait_blocks=nb,
                    ))
                    done_keys.add((table["id"], q))
                append_jsonl(out_path, recs)
                pos_ptr += len(chunk_qs)

        del shared_pairs
        torch.cuda.empty_cache()

        t_recs = [r for r in load_jsonl(out_path) if r["table_id"] == table["id"]]
        acc = sum(r["correct"] for r in t_recs)
        caps = sum(r["truncated"] for r in t_recs)
        mean_th = sum(r["thinking_tokens"] for r in t_recs) / max(1, len(t_recs))
        print(
            f"[{policy.model_name} | {arm_label} | {t_idx:02d}/{len(tables)}] {table['id']} (m={table['m']}): "
            f"acc={acc}/{len(t_recs)} cap={caps}/{len(t_recs)} mean_th={mean_th:.0f} ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", choices=("Qwen3-14B", "Magistral-24B", "Qwen3-32B"), required=True)
    cli.add_argument("--input", type=Path, default=None)
    cli.add_argument("--out", type=Path, default=None)
    cli.add_argument("--arm", choices=("Vanilla", "T06", "NoWait", "Current-Table"), default="Vanilla")
    cli.add_argument("--iso-arm", choices=("High", "Inline-Metadata", "Exact-Vocab"), default=None)
    cli.add_argument("--max-tables", type=int, default=None)
    cli.add_argument("--batch", type=int, default=4)
    cli.add_argument("--max-new-tokens", type=int, default=DEFAULT_BUDGET)
    cli.add_argument("--unit-test", action="store_true")
    cli.add_argument("--jobs-json", type=Path, default=None, help="Run a list of jobs sequentially with ONE model load")
    args = cli.parse_args()

    policy = UnifiedPolicy(args.model)
    nowait_cache: dict[str, Any] = {}

    if args.unit_test:
        assert args.input is not None
        run_unit_test(policy, args.input, args.iso_arm)
        return

    def _resolve_path(p_str: str) -> Path:
        p = Path(p_str)
        return p if p.is_absolute() else (RD_ROOT / p)

    if args.jobs_json is not None:
        jobs = json.loads(args.jobs_json.read_text(encoding="utf-8"))
        for j_idx, job in enumerate(jobs, 1):
            print(f"\n=== [{args.model}] Job {j_idx}/{len(jobs)}: {job.get('name') or job.get('out', 'unit_test')} ===", flush=True)
            if job.get("unit_test"):
                run_unit_test(policy, _resolve_path(job["input"]), job.get("iso_arm"))
                continue
            run_one_job(
                policy,
                _resolve_path(job["input"]),
                _resolve_path(job["out"]),
                job.get("arm", "Vanilla"),
                job.get("iso_arm", None),
                job.get("max_tables", None),
                int(job.get("batch", 4)),
                int(job.get("max_new_tokens", DEFAULT_BUDGET)),
                nowait_cache,
            )
        return

    assert args.input is not None and args.out is not None
    run_one_job(
        policy, args.input, args.out, args.arm, args.iso_arm,
        args.max_tables, args.batch, args.max_new_tokens, nowait_cache,
    )


if __name__ == "__main__":
    main()
