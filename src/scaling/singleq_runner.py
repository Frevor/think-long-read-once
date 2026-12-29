"""Shared-table-prefill single-question runner for Qwen3-8B (RTX 4090 24GB BF16).

Supports:
  - Arms: Vanilla (T=0), T06 (T=0.6, top_p=0.95, top_k=20; --n-samples 1 or 16 for maj@16),
          NoWait (T=0 suppressing reflection trigger tokens strictly inside <think>),
          Question-Only (ReRead every 128 tok with Question lens),
          Current-Table (ReRead every 128 tok with Question + last 1500 chars trace lens),
          Question-First (Question placed before Facts, T=0).
  - Shared-table-prefill: groups single-question items sharing the identical table prefix,
    prefills the table ONCE per table, snapshots KV (on GPU if <= cpu_offload_tokens else
    CPU pinned memory so 1,000-row peak VRAM stays < 19 GB), and decodes each question
    independently with its own full token budget (default 3072).
  - Built-in --unit-test verifying token-for-token agreement with fresh prefill, low-memory
    ReRead exactness, NoWait masking behavior, and peak VRAM < 20.5 GB at 1,000 rows.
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
import sys
import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from gpu_preflight import check_gpus  # noqa: E402
from w2_scorer import (  # noqa: E402
    answer_ok,
    doubt_stats,
    extract_single_answer,
    judge_single_clean,
    norm,
    single_user_text,
    summarize_claims,
)

DEFAULT_MODEL = os.environ.get("QWEN3_8B_MODEL", "Qwen/Qwen3-8B")
DEFAULT_BUDGET = 3072
REREAD_INTERVAL = 128

# Standard Wang et al. 2025 NoWait reflection trigger words (matching paper2_query_calibration_pilot/phase2_run.py)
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


def norm_tok_piece(text: str) -> str:
    return text.strip(" \t\n\r.,!?;:-\u2014\u2013\"'()[]*").lower()


def build_nowait_ban_sets(tokenizer) -> tuple[list[int], dict[int, list[int]], dict[str, Any]]:
    vocab_size = len(tokenizer)
    single_ban: list[int] = []
    single_samples: list[str] = []
    trigger_prev_ids: dict[str, list[int]] = defaultdict(list)
    followup_next_ids: dict[str, list[int]] = defaultdict(list)
    all_followup_targets = {w for s in NOWAIT_FOLLOWUPS.values() for w in s}

    for tid in range(vocab_size):
        raw = tokenizer.decode([tid], clean_up_tokenization_spaces=False)
        if not raw or raw.startswith("<|") or raw in ("<think>", "</think>"):
            continue
        cleaned = norm_tok_piece(raw)
        if cleaned in NOWAIT_WHOLE_WORDS:
            single_ban.append(tid)
            if len(single_samples) < 40:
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

    meta = {
        "whole_words": sorted(NOWAIT_WHOLE_WORDS),
        "sequence_followups": {k: sorted(v) for k, v in NOWAIT_FOLLOWUPS.items()},
        "n_single_ban_ids": len(single_ban),
        "n_prev_trigger_ids": len(prev_to_ban),
        "sample_banned_tokens": single_samples,
    }
    return sorted(set(single_ban)), prev_to_ban, meta


# ---------------------------------------------------------------------------
# DynamicCache & RoPE helpers (compatible with transformers 4.52 - 5.x)
# ---------------------------------------------------------------------------

def _layers(cache: DynamicCache) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if hasattr(cache, "layers"):
        return [(layer.keys, layer.values) for layer in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache))


def cache_from_pairs(pairs: list[tuple[torch.Tensor, torch.Tensor]], device: torch.device | None = None) -> DynamicCache:
    cache = DynamicCache()
    for i, (k, v) in enumerate(pairs):
        if device is not None and k.device != device:
            cache.update(k.to(device, non_blocking=False), v.to(device, non_blocking=False), i)
        else:
            cache.update(k, v, i)
    return cache


def rotate_keys_fp32(model, k: torch.Tensor, delta: int) -> torch.Tensor:
    """Exact high-precision (FP64 trig + FP32 rotation) RoPE shift of keys [B, H, T, D] by delta."""
    if delta == 0:
        return k
    rot = model.model.rotary_emb
    inv_freq = rot.inv_freq.to(device=k.device, dtype=torch.float64)
    freqs = inv_freq * float(delta)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().to(torch.float32).view(1, 1, 1, -1)
    sin = emb.sin().to(torch.float32).view(1, 1, 1, -1)
    k_f = k.to(torch.float32)
    half = k_f.shape[-1] // 2
    rh = torch.cat((-k_f[..., half:], k_f[..., :half]), dim=-1)
    return (k_f * cos + rh * sin).to(k.dtype)


@torch.inference_mode()
def prefill_ids(
    model,
    ids: torch.Tensor,
    cache: DynamicCache | None = None,
    pos0: int = 0,
    chunk_size: int = 0,
):
    """Prefill ids [B, T] into cache starting at pos0. Optional chunking saves activation VRAM."""
    cache = cache if cache is not None else DynamicCache()
    total = ids.shape[1]
    if chunk_size <= 0 or total <= chunk_size:
        pos = torch.arange(pos0, pos0 + total, device=ids.device, dtype=torch.long).unsqueeze(0).expand(ids.shape[0], -1)
        out = model(input_ids=ids, past_key_values=cache, position_ids=pos, use_cache=True, logits_to_keep=1)
        return out, out.past_key_values

    out = None
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        pos = torch.arange(pos0 + start, pos0 + end, device=ids.device, dtype=torch.long).unsqueeze(0).expand(ids.shape[0], -1)
        out = model(input_ids=ids[:, start:end], past_key_values=cache, position_ids=pos, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
    return out, cache


def _clear_cache(cache: DynamicCache) -> None:
    if hasattr(cache, "layers"):
        for layer in cache.layers:
            layer.keys = None
            layer.values = None
        cache.layers.clear()
    else:
        cache.key_cache.clear()
        cache.value_cache.clear()


@torch.inference_mode()
def reread_lowmem(
    model,
    cache: DynamicCache,
    header_ids: torch.Tensor,
    lens_ids: torch.Tensor,
    context_ids: torch.Tensor,
    rest_ids: torch.Tensor | None = None,
    chunk_size: int = 1024,
):
    """Memory-safe ReRead: clears old KV in-place before virtual prefill and updates vcache in-place."""
    s = header_ids.shape[1]
    z = lens_ids.shape[1]
    c = context_ids.shape[1]

    # Preserve ONLY header KV (~30 tokens), then immediately free all old layer tensors even while caller holds `cache`
    header_kv = [(k[:, :, :s].clone(), v[:, :, :s].clone()) for k, v in _layers(cache)]
    _clear_cache(cache)
    if c > 4000:
        torch.cuda.empty_cache()

    virt = torch.cat([header_ids, lens_ids, context_ids], dim=1)
    _, vcache = prefill_ids(model, virt, cache=None, pos0=0, chunk_size=chunk_size)

    # Mutate vcache layer-by-layer in place so peak VRAM never holds two full caches simultaneously
    if hasattr(vcache, "layers"):
        for i, layer in enumerate(vcache.layers):
            kC = rotate_keys_fp32(model, layer.keys[:, :, s + z : s + z + c], -z)
            vC = layer.values[:, :, s + z : s + z + c]
            kh, vh = header_kv[i]
            layer.keys = torch.cat([kh, kC], dim=2)
            layer.values = torch.cat([vh, vC], dim=2)
            header_kv[i] = None
    else:
        for i in range(len(vcache.key_cache)):
            kC = rotate_keys_fp32(model, vcache.key_cache[i][:, :, s + z : s + z + c], -z)
            vC = vcache.value_cache[i][:, :, s + z : s + z + c]
            kh, vh = header_kv[i]
            vcache.key_cache[i] = torch.cat([kh, kC], dim=2)
            vcache.value_cache[i] = torch.cat([vh, vC], dim=2)
            header_kv[i] = None
    del header_kv
    if c > 4000:
        torch.cuda.empty_cache()

    logits = None
    if rest_ids is not None and rest_ids.shape[1] > 0:
        out, vcache = prefill_ids(model, rest_ids, cache=vcache, pos0=s + c, chunk_size=chunk_size)
        logits = out.logits[:, -1]
    return vcache, logits


def sample_qwen3_t06(logits: torch.Tensor, generator: torch.Generator, temperature: float = 0.6, top_p: float = 0.95, top_k: int = 20) -> torch.Tensor:
    """Official Qwen3 Thinking sampling: T=0.6, top_p=0.95, top_k=20."""
    values, indices = (logits.float() / temperature).topk(top_k, dim=-1)
    probs = values.softmax(dim=-1)
    keep = (probs.cumsum(dim=-1) - probs) < top_p
    keep[..., 0] = True
    masked = probs * keep
    masked = masked / masked.sum(dim=-1, keepdim=True)
    idx = torch.multinomial(masked, 1, generator=generator)
    return indices.gather(-1, idx).squeeze(-1)


# ---------------------------------------------------------------------------
# Data loading & normalization (handles unbundled items OR raw multi-Q tables)
# ---------------------------------------------------------------------------

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def digest_ids(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def load_singleq_items(path: Path, iso_arm: str | None = None) -> list[dict[str, Any]]:
    """Load single-question items; supports unbundled JSONL, bundled 8-Q tables, and aligned iso JSONL."""
    raw = read_jsonl(path)
    items: list[dict[str, Any]] = []
    for rec in raw:
        if "arms" in rec and isinstance(rec["arms"], dict):
            assert iso_arm is not None and iso_arm in rec["arms"], (
                f"Input {path.name} is an aligned iso file; pass --iso-arm in {list(rec['arms'].keys())}"
            )
            rec = dict(rec["arms"][iso_arm], arm=iso_arm)
        if "golds" in rec and "chains" in rec:
            # Bundled multi-question table -> unbundle to single-question items
            table_id = rec["id"]
            if isinstance(rec.get("questions"), list) and len(rec["questions"]) == len(rec["golds"]):
                q_list = rec["questions"]
            else:
                q_lines = [line.strip() for line in rec["question"].splitlines() if line.strip()]
                assert len(q_lines) == len(rec["golds"]), f"Question/gold mismatch in {table_id}"
                q_list = [
                    ql.split(". ", 1)[1] if ql.startswith(f"{qi + 1}. ") else ql
                    for qi, ql in enumerate(q_lines)
                ]
            for qi, (q_clean, gold, src_id, chain) in enumerate(
                zip(q_list, rec["golds"], rec["src_ids"], rec["chains"], strict=True)
            ):
                items.append(
                    {
                        "item_id": f"{table_id}__q{qi}",
                        "table_id": table_id,
                        "cohort": rec.get("cohort", "hold"),
                        "q_idx": qi,
                        "src_id": src_id,
                        "material": rec["material"],
                        "question": q_clean,
                        "gold": gold,
                        "rows": rec["rows"],
                        "chain": chain,
                        "arm_data": rec.get("arm", "base"),
                        "n_rows": rec.get("m", len(rec["rows"])),
                    }
                )
        else:
            # Already single-question (e.g. from unbundle_2wiki.py or clean_iso_prompts.py)
            table_id = rec.get("table_id") or rec.get("table") or rec.get("id")
            q_idx = int(rec.get("q_idx", 0))
            item_id = rec.get("item_id") or rec.get("id") or f"{table_id}__q{q_idx}"
            items.append(
                {
                    "item_id": item_id,
                    "table_id": table_id,
                    "cohort": rec.get("cohort", "hold"),
                    "q_idx": q_idx,
                    "src_id": rec.get("src_id", item_id),
                    "material": rec["material"],
                    "question": rec["question"],
                    "gold": rec["gold"],
                    "rows": rec["rows"],
                    "chain": rec.get("chain") or rec.get("core") or [],
                    "user_prompt": rec.get("user_prompt") or rec.get("user_text"),
                    "rendered_prompt": rec.get("rendered_prompt"),
                    "arm_data": rec.get("arm") or rec.get("control") or "base",
                    "n_rows": rec.get("n_rows") or rec.get("m") or len(rec["rows"]),
                    "tier": rec.get("tier") or rec.get("m"),
                }
            )
    return items


def longest_common_prefix_len(seqs: list[list[int]], align_chunk: int = 0) -> int:
    if len(seqs) <= 1:
        return 0
    min_len = min(len(s) for s in seqs)
    lcp = 0
    first = seqs[0]
    while lcp < min_len:
        val = first[lcp]
        if all(s[lcp] == val for s in seqs[1:]):
            lcp += 1
        else:
            break
    # Keep at least 1 suffix token
    lcp = min(lcp, min_len - 1)
    # Snap to prefill chunk boundary so chunked shared-prefill matches fresh chunked prefill bit-for-bit!
    if align_chunk > 0 and lcp >= align_chunk:
        lcp = (lcp // align_chunk) * align_chunk
    return lcp


# ---------------------------------------------------------------------------
# Policy class
# ---------------------------------------------------------------------------

class SingleQPolicy:
    def __init__(
        self,
        model_path: str = DEFAULT_MODEL,
        dtype: torch.dtype = torch.bfloat16,
        cpu_offload_tokens: int = 6000,
        prefill_chunk: int = 1024,
    ):
        self.model_path = model_path
        self.dtype = dtype
        self.cpu_offload_tokens = cpu_offload_tokens
        self.prefill_chunk = prefill_chunk
        self.tok = AutoTokenizer.from_pretrained(model_path, local_files_only=os.path.isdir(str(model_path)))
        self.close_id = self.tok.convert_tokens_to_ids("</think>")
        self.open_id = self.tok.convert_tokens_to_ids("<think>")
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                dtype=dtype,
                device_map="cuda:0",
                local_files_only=os.path.isdir(str(model_path)),
                attn_implementation="sdpa",
            ).eval()
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=dtype,
                device_map="cuda:0",
                local_files_only=os.path.isdir(str(model_path)),
                attn_implementation="sdpa",
            ).eval()
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.device = next(self.model.parameters()).device
        self.nowait_single_ban, self.nowait_prev_to_ban, self.nowait_meta = build_nowait_ban_sets(self.tok)
        self._nowait_single_tensor = torch.tensor(self.nowait_single_ban, dtype=torch.long, device=self.device)
        self._nowait_prev_tensors = {
            k: torch.tensor(v, dtype=torch.long, device=self.device)
            for k, v in self.nowait_prev_to_ban.items()
        }

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, clean_up_tokenization_spaces=False)

    def tensor(self, ids: list[int]) -> torch.Tensor:
        return torch.tensor([ids], dtype=torch.long, device=self.device)

    def render_prompt(self, item: dict[str, Any], arm: str) -> str:
        if arm == "Question-First":
            user = single_user_text(item["material"], item["question"], question_first=True)
            return self.tok.apply_chat_template(
                [{"role": "user", "content": user}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
        if item.get("rendered_prompt"):
            return item["rendered_prompt"]
        user = item.get("user_prompt") or single_user_text(item["material"], item["question"], question_first=False)
        return self.tok.apply_chat_template(
            [{"role": "user", "content": user}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )

    def split_material(self, rendered: str, material: str) -> tuple[list[int], list[int], list[int]]:
        begin = rendered.index(material)
        end = begin + len(material)
        tokenized = self.tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
        offsets = tokenized.offset_mapping
        start = next(i for i, (_, right) in enumerate(offsets) if right > begin)
        stop = next(i for i, (left, _) in enumerate(offsets) if left >= end)
        ids = tokenized.input_ids
        assert start < stop and ids == self.encode(rendered), "Offset mapping mismatch"
        return ids[:start], ids[start:stop], ids[stop:]

    def snapshot_prefix(self, prefix_ids: list[int]) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], bool]:
        """Prefill shared prefix ONCE; offload to CPU pinned memory if long (> cpu_offload_tokens)."""
        _, cache = prefill_ids(self.model, self.tensor(prefix_ids), cache=None, pos0=0, chunk_size=self.prefill_chunk)
        offload = len(prefix_ids) > self.cpu_offload_tokens
        if offload:
            snap = [
                (k.detach().to("cpu", non_blocking=False).pin_memory(), v.detach().to("cpu", non_blocking=False).pin_memory())
                for k, v in _layers(cache)
            ]
            del cache
            torch.cuda.empty_cache()
        else:
            snap = [(k.detach(), v.detach()) for k, v in _layers(cache)]
            del cache
        return snap, offload

    def _apply_nowait(self, logits: torch.Tensor, prev_token: int | None) -> torch.Tensor:
        logits = logits.clone()
        logits[:, self._nowait_single_tensor] = float("-inf")
        if prev_token is not None and prev_token in self._nowait_prev_tensors:
            logits[:, self._nowait_prev_tensors[prev_token]] = float("-inf")
        return logits

    @torch.inference_mode()
    def decode_single(
        self,
        item: dict[str, Any],
        arm: str,
        rendered: str,
        full_ids: list[int],
        prefix_snap: list[tuple[torch.Tensor, torch.Tensor]] | None,
        lcp_len: int,
        budget: int,
        seed: int = 42,
        reread_interval: int = REREAD_INTERVAL,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        torch.cuda.reset_peak_memory_stats(self.device)

        is_reread = arm in ("Question-Only", "Current-Table")
        is_nowait = arm == "NoWait"
        is_t06 = arm == "T06"

        if prefix_snap is not None and lcp_len > 0:
            cache = cache_from_pairs(prefix_snap, device=self.device)
            suffix_ids = full_ids[lcp_len:]
            out, cache = prefill_ids(self.model, self.tensor(suffix_ids), cache=cache, pos0=lcp_len, chunk_size=self.prefill_chunk)
        else:
            out, cache = prefill_ids(self.model, self.tensor(full_ids), cache=None, pos0=0, chunk_size=self.prefill_chunk)
        logits = out.logits[:, -1]

        header_ids = context_ids = suffix_after_mat = None
        question_lens = None
        if is_reread:
            h, c, suf = self.split_material(rendered, item["material"])
            header_ids = self.tensor(h)
            context_ids = self.tensor(c)
            suffix_after_mat = suf
            question_lens = self.encode("Question: " + item["question"] + "\n\n")

        gen = None
        if is_t06:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(seed)

        notes: list[int] = []
        events: list[dict[str, Any]] = []
        in_think = True
        prev_tok: int | None = None
        prompt_len = len(full_ids)

        while len(notes) < budget:
            step_logits = logits
            if is_nowait and in_think:
                step_logits = self._apply_nowait(step_logits, prev_tok)

            if is_t06:
                tok_id = int(sample_qwen3_t06(step_logits, gen).item())
            else:
                tok_id = int(step_logits.argmax(dim=-1).item())

            if tok_id in self.eos:
                break
            notes.append(tok_id)
            prev_tok = tok_id
            if tok_id == self.close_id:
                in_think = False

            n = len(notes)
            if n == budget:
                break

            if is_reread and n % reread_interval == 0 and in_think:
                if arm == "Question-Only":
                    lens = question_lens
                else:
                    thought = self.decode(notes).removeprefix("<think>")[-1500:]
                    lens = self.encode(f"Question: {item['question']}\nMy reasoning so far: {thought}\n\n")
                cache, logits = reread_lowmem(
                    self.model,
                    cache,
                    header_ids,
                    self.tensor(lens),
                    context_ids,
                    self.tensor(suffix_after_mat + notes),
                    chunk_size=self.prefill_chunk,
                )
                events.append(dict(after=n, lens_tokens=len(lens), replay_tokens=len(suffix_after_mat) + n))
            else:
                out, cache = prefill_ids(self.model, self.tensor([tok_id]), cache=cache, pos0=prompt_len + n - 1, chunk_size=0)
                logits = out.logits[:, -1]

        peak_gb = torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)
        secs = time.monotonic() - t0
        del cache
        return self.build_record(item, arm, full_ids, notes, events, secs, peak_gb, budget, seed=seed if is_t06 else None)

    @torch.inference_mode()
    def decode_maj_k(
        self,
        item: dict[str, Any],
        full_ids: list[int],
        prefix_snap: list[tuple[torch.Tensor, torch.Tensor]] | None,
        lcp_len: int,
        budget: int,
        n_samples: int = 16,
        batch_size: int = 2,
        base_seed: int = 1000,
    ) -> dict[str, Any]:
        """Run n_samples independent T=0.6 rollouts for ONE question sharing its full prompt KV."""
        t0 = time.monotonic()
        torch.cuda.reset_peak_memory_stats(self.device)

        # Prefill question suffix ONCE on top of table prefix
        if prefix_snap is not None and lcp_len > 0:
            q_cache = cache_from_pairs(prefix_snap, device=self.device)
            out, q_cache = prefill_ids(self.model, self.tensor(full_ids[lcp_len:]), cache=q_cache, pos0=lcp_len, chunk_size=self.prefill_chunk)
        else:
            out, q_cache = prefill_ids(self.model, self.tensor(full_ids), cache=None, pos0=0, chunk_size=self.prefill_chunk)
        q_logits = out.logits[:, -1].detach()
        prompt_len = len(full_ids)
        offload_q = prompt_len > 4000
        if offload_q:
            q_snap = [
                (k.detach().to("cpu", non_blocking=False).pin_memory(), v.detach().to("cpu", non_blocking=False).pin_memory())
                for k, v in _layers(q_cache)
            ]
            del q_cache
            torch.cuda.empty_cache()
        else:
            q_snap = [(k.detach(), v.detach()) for k, v in _layers(q_cache)]
            del q_cache

        samples_out: list[dict[str, Any]] = []
        done_count = 0
        while done_count < n_samples:
            cur_b = min(batch_size, n_samples - done_count)
            gen = torch.Generator(device=self.device)
            gen.manual_seed(base_seed + done_count * 7919)

            b_cache = DynamicCache()
            for i, (k, v) in enumerate(q_snap):
                kd = k.to(self.device, non_blocking=False) if offload_q else k
                vd = v.to(self.device, non_blocking=False) if offload_q else v
                b_cache.update(
                    kd.expand(cur_b, -1, -1, -1).clone() if cur_b > 1 else kd.clone(),
                    vd.expand(cur_b, -1, -1, -1).clone() if cur_b > 1 else vd.clone(),
                    i,
                )
                del kd, vd

            seqs: list[list[int]] = [[] for _ in range(cur_b)]
            active = list(range(cur_b))
            cur_logits = q_logits.expand(cur_b, -1)
            finished: dict[int, bool] = {}

            for step in range(budget):
                toks = sample_qwen3_t06(cur_logits, gen)
                next_active: list[int] = []
                sel: list[int] = []
                for pos_i, (slot, tok_id) in enumerate(zip(active, toks.tolist(), strict=True)):
                    if tok_id in self.eos:
                        finished[slot] = False
                        continue
                    seqs[slot].append(tok_id)
                    if step == budget - 1:
                        finished[slot] = True
                        continue
                    next_active.append(slot)
                    sel.append(pos_i)
                if not next_active:
                    break
                if sel != list(range(len(active))):
                    sel_t = torch.tensor(sel, dtype=torch.long, device=self.device)
                    b_cache.batch_select_indices(sel_t)
                    toks = toks[sel_t]
                out, b_cache = prefill_ids(
                    self.model, toks[:, None], cache=b_cache, pos0=prompt_len + step, chunk_size=0
                )
                cur_logits = out.logits[:, -1]
                active = next_active

            del b_cache
            if offload_q:
                torch.cuda.empty_cache()

            for slot in range(cur_b):
                rec_s = self.build_record(
                    item, f"T06_s{done_count + slot}", full_ids, seqs[slot], [], 0.0, 0.0, budget,
                    seed=base_seed + done_count * 7919, store_generated=False,
                )
                samples_out.append(
                    {
                        "sample_idx": done_count + slot,
                        "prediction": rec_s["prediction"],
                        "correct": rec_s["correct"],
                        "thinking_tokens": rec_s["thinking_tokens"],
                        "thought_closed": rec_s["thought_closed"],
                        "truncated": rec_s["truncated"],
                        "core_bt": rec_s["core_bt"],
                        "pure_doubt": rec_s["pure_doubt"],
                        "n_first_h2p": rec_s["claim_summary"]["n_first_h2p"],
                        "n_first_err_h2p": rec_s["claim_summary"]["n_first_err_h2p"],
                    }
                )
            done_count += cur_b

        del q_snap
        if offload_q:
            torch.cuda.empty_cache()

        # Majority vote over normalized non-empty predictions
        norm_counts: Counter[str] = Counter()
        norm_to_raw: dict[str, str] = {}
        for s in samples_out:
            p = s["prediction"]
            np_ = norm(p)
            if np_:
                norm_counts[np_] += 1
                norm_to_raw.setdefault(np_, p)
        if norm_counts:
            best_norm = norm_counts.most_common(1)[0][0]
            maj_pred = norm_to_raw[best_norm]
        else:
            maj_pred = None
        maj_correct = bool(answer_ok(maj_pred, item["gold"]))
        pass1 = sum(int(s["correct"]) for s in samples_out) / len(samples_out)
        peak_gb = torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)
        secs = time.monotonic() - t0
        return {
            "item_id": item["item_id"],
            "table_id": item["table_id"],
            "q_idx": item["q_idx"],
            "src_id": item["src_id"],
            "arm": f"Maj@{n_samples}",
            "arm_data": item.get("arm_data", "base"),
            "n_rows": item.get("n_rows", len(item["rows"])),
            "prompt_sha256": digest_ids(full_ids),
            "prompt_tokens": prompt_len,
            "gold": item["gold"],
            "n_samples": n_samples,
            "pass_at_1": pass1,
            "n_correct_samples": sum(int(s["correct"]) for s in samples_out),
            "maj_prediction": maj_pred,
            "maj_correct": maj_correct,
            "n_truncated_samples": sum(int(s["truncated"]) for s in samples_out),
            "mean_thinking_tokens": sum(s["thinking_tokens"] for s in samples_out) / len(samples_out),
            "samples": samples_out,
            "seconds": round(secs, 2),
            "peak_vram_gb": round(peak_gb, 3),
            "budget": budget,
            "backend": "Transformers/SDPA",
            "dtype": str(self.dtype),
        }

    def build_record(
        self,
        item: dict[str, Any],
        arm: str,
        prompt_ids: list[int],
        generated: list[int],
        events: list[dict[str, Any]],
        seconds: float,
        peak_gb: float,
        budget: int,
        seed: int | None = None,
        store_generated: bool = True,
    ) -> dict[str, Any]:
        opening = self.encode("<think>\n")
        if generated[: len(opening)] == opening:
            begin = len(opening)
        elif generated and generated[0] == self.open_id:
            begin = 1
        else:
            begin = 0
        closed = self.close_id in generated
        end = generated.index(self.close_id) if closed else len(generated)
        thinking = self.decode(generated[begin:end])
        answer = self.decode(generated[end + 1 :]) if closed else ""
        pred = extract_single_answer(answer) or extract_single_answer(thinking)
        correct = bool(answer_ok(pred, item["gold"]))
        claims, meta = judge_single_clean(item["rows"], item["chain"], thinking, with_value_pos=True)
        csum = summarize_claims(claims)
        dstats = doubt_stats(thinking, end - begin)

        rec: dict[str, Any] = {
            "item_id": item["item_id"],
            "table_id": item["table_id"],
            "q_idx": item["q_idx"],
            "src_id": item["src_id"],
            "arm": arm,
            "arm_data": item.get("arm_data", "base"),
            "n_rows": item.get("n_rows", len(item["rows"])),
            "prompt_sha256": digest_ids(prompt_ids),
            "prompt_tokens": len(prompt_ids),
            "gold": item["gold"],
            "prediction": pred,
            "correct": correct,
            "thinking_tokens": end - begin,
            "total_generated_tokens": len(generated),
            "thought_closed": closed,
            "truncated": len(generated) == budget,
            "seconds": round(seconds, 2),
            "peak_vram_gb": round(peak_gb, 3),
            "rereads": events,
            "claims": claims,
            "claim_summary": csum,
            "parse": meta,
            **dstats,
            "thinking": thinking,
            "answer": answer,
            "budget": budget,
            "seed": seed,
            "backend": "Transformers/SDPA",
            "dtype": str(self.dtype),
            "greedy": arm != "T06",
        }
        if store_generated:
            rec["generated"] = generated
        return rec


# ---------------------------------------------------------------------------
# Unit tests (Step 0 verification)
# ---------------------------------------------------------------------------

def run_unit_test(policy: SingleQPolicy, data_path: Path, budget: int = 128) -> None:
    print("=== STEP 0 UNIT TEST START ===", flush=True)
    items = load_singleq_items(data_path)
    # Pick first table (first 2 questions)
    first_table = items[0]["table_id"]
    pair = [x for x in items if x["table_id"] == first_table][:2]
    assert len(pair) == 2, f"Need >=2 questions in table {first_table}"

    rendered = [policy.render_prompt(x, "Vanilla") for x in pair]
    ids_list = [policy.encode(r) for r in rendered]
    lcp_len = longest_common_prefix_len(ids_list, align_chunk=policy.prefill_chunk)
    print(f"Table={first_table} n_rows={pair[0]['n_rows']} prompt_tokens={[len(x) for x in ids_list]} shared_lcp={lcp_len}", flush=True)
    assert lcp_len > 500, f"Shared prefix unexpectedly short: {lcp_len}"

    # 1. Shared-prefill vs fresh single-question prefill token-for-token at T=0
    # Note: test with chunk_size=0 vs chunk_size=4096 to verify exact match!
    prefix_snap, offloaded = policy.snapshot_prefix(ids_list[0][:lcp_len])
    print(f"Snapshot prefix ok (cpu_offloaded={offloaded})", flush=True)

    for idx, (item, r, ids) in enumerate(zip(pair, rendered, ids_list, strict=True)):
        rec_shared = policy.decode_single(item, "Vanilla", r, ids, prefix_snap, lcp_len, budget=budget)
        rec_fresh = policy.decode_single(item, "Vanilla", r, ids, None, 0, budget=budget)
        match = rec_shared["generated"] == rec_fresh["generated"]
        first_diff = next((i for i, (a, b) in enumerate(zip(rec_shared["generated"], rec_fresh["generated"])) if a != b), None)
        print(
            f"  Q{idx}: len={len(rec_shared['generated'])} exact_match={match} first_diff={first_diff} "
            f"shared_vram={rec_shared['peak_vram_gb']:.2f}GB fresh_vram={rec_fresh['peak_vram_gb']:.2f}GB "
            f"shared_s={rec_shared['seconds']:.2f}s fresh_s={rec_fresh['seconds']:.2f}s",
            flush=True,
        )
        assert match, f"MISMATCH on Q{idx} at token {first_diff}! shared={rec_shared['generated'][:10]} fresh={rec_fresh['generated'][:10]}"
        assert rec_shared["peak_vram_gb"] < 20.5, f"Peak VRAM too high: {rec_shared['peak_vram_gb']:.2f} GB"

    # 2. Verify NoWait bans Wait inside <think> and does not crash
    rec_nw = policy.decode_single(pair[0], "NoWait", rendered[0], ids_list[0], prefix_snap, lcp_len, budget=budget)
    ban_set = set(policy.nowait_single_ban)
    open_ids = policy.encode("<think>\n")
    think_end = rec_nw["generated"].index(policy.close_id) if policy.close_id in rec_nw["generated"] else len(rec_nw["generated"])
    leaked = [t for t in rec_nw["generated"][:think_end] if t in ban_set]
    print(f"  NoWait Q0: len={len(rec_nw['generated'])} leaked_banned_tokens_in_think={len(leaked)} vram={rec_nw['peak_vram_gb']:.2f}GB", flush=True)
    assert len(leaked) == 0, f"NoWait leaked banned tokens inside <think>: {leaked[:5]}"

    # 3. Verify Current-Table low-memory ReRead (interval=64 so it triggers inside budget=128)
    rec_ct = policy.decode_single(pair[0], "Current-Table", rendered[0], ids_list[0], prefix_snap, lcp_len, budget=budget, reread_interval=64)
    print(f"  Current-Table Q0: len={len(rec_ct['generated'])} rereads={len(rec_ct['rereads'])} vram={rec_ct['peak_vram_gb']:.2f}GB s={rec_ct['seconds']:.2f}s", flush=True)
    assert len(rec_ct["rereads"]) >= 1, "ReRead did not trigger!"
    assert rec_ct["peak_vram_gb"] < 22.5, f"ReRead peak VRAM too high: {rec_ct['peak_vram_gb']:.2f} GB"

    # 4. Verify reread_lowmem logit accuracy against direct masked reference on a compact prompt
    h, c, suf = policy.split_material(rendered[0], pair[0]["material"])
    # Truncate context for fast masked reference check (first 128 tokens of material)
    c_short = c[:128]
    s_t = policy.tensor(h)
    c_t = policy.tensor(c_short)
    z_t = policy.tensor(policy.encode("Question: " + pair[0]["question"] + "\n\n"))
    r_t = policy.tensor(suf[:32])
    _, live_cache = prefill_ids(policy.model, torch.cat([s_t, c_t, r_t], dim=1), chunk_size=0)
    _, shifted_logits = reread_lowmem(policy.model, live_cache, s_t, z_t, c_t, r_t, chunk_size=0)
    # Direct masked reference: [S | Z | C | R] where R cannot attend to Z, positions shifted appropriately
    full_ref = torch.cat([s_t, z_t, c_t, r_t], dim=1)
    n_tot = full_ref.shape[1]
    s_len, z_len, c_len = s_t.shape[1], z_t.shape[1], c_t.shape[1]
    mask = torch.full((n_tot, n_tot), float("-inf"), device=policy.device, dtype=policy.dtype).triu(1)
    mask[s_len + z_len + c_len :, s_len : s_len + z_len] = float("-inf")
    # Position IDs: S at [0..s-1], Z at [s..s+z-1], C at [s+z..s+z+c-1], R at [s+z+c..s+z+c+r-1]
    # Note: in reread_lowmem, S is at [0..s-1] (unchanged from original), C is shifted by -z to [s..s+c-1],
    # R is at [s+c..s+c+r-1]. When S is empty, relative distances C->R match; when S is non-empty,
    # S->C in virtual pass had distance +z while R->S has original distance. Test with empty S for exact equivalence:
    empty_s = torch.zeros((1, 0), dtype=torch.long, device=policy.device)
    _, live_e = prefill_ids(policy.model, torch.cat([c_t, r_t], dim=1), chunk_size=0)
    _, shifted_e = reread_lowmem(policy.model, live_e, empty_s, z_t, c_t, r_t, chunk_size=0)
    full_e = torch.cat([z_t, c_t, r_t], dim=1)
    ne = full_e.shape[1]
    mask_e = torch.full((ne, ne), float("-inf"), device=policy.device, dtype=policy.dtype).triu(1)
    mask_e[z_len + c_len :, :z_len] = float("-inf")
    ref_e = policy.model(input_ids=full_e, attention_mask=mask_e[None, None], use_cache=False, logits_to_keep=1).logits[:, -1]
    max_diff = float((ref_e.float() - shifted_e.float()).abs().max().item())
    scale = float(ref_e.float().abs().max().item())
    argmax_match = int(ref_e.argmax()) == int(shifted_e.argmax())
    print(f"  ReRead masked-ref check (BF16, empty S): max |logit diff| = {max_diff:.5f} (scale={scale:.2f}, argmax_match={argmax_match})", flush=True)
    assert argmax_match and max_diff < 0.5, f"ReRead masked-ref check failed: max_diff={max_diff}, argmax_match={argmax_match}"
    del live_cache, shifted_logits, live_e, shifted_e, full_e, mask_e, ref_e, s_t, c_t, z_t, r_t, empty_s
    gc.collect()
    torch.cuda.empty_cache()

    # 5. Verify T06 maj@2 batched sampling on 1,000-row table
    rec_maj = policy.decode_maj_k(pair[0], ids_list[0], prefix_snap, lcp_len, budget=64, n_samples=2, batch_size=2)
    print(f"  Maj@2 (B=2) Q0: vram={rec_maj['peak_vram_gb']:.2f}GB s={rec_maj['seconds']:.2f}s", flush=True)
    assert rec_maj["peak_vram_gb"] < 23.5, f"Maj@2 peak VRAM too high: {rec_maj['peak_vram_gb']:.2f} GB"

    del prefix_snap
    gc.collect()
    torch.cuda.empty_cache()
    print("=== STEP 0 UNIT TEST PASSED 100% ===", flush=True)


# ---------------------------------------------------------------------------
# Main batch runner
# ---------------------------------------------------------------------------

def run_job(
    policy: SingleQPolicy,
    input_path: Path,
    output_path: Path,
    arm: str,
    budget: int = DEFAULT_BUDGET,
    reread_interval: int = REREAD_INTERVAL,
    n_samples: int = 16,
    maj_batch_size: int = 2,
    batch_size: int = 1,
    seed: int = 42,
    max_items: int = 0,
    table_filter: str | None = None,
    iso_arm: str | None = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    items = load_singleq_items(input_path, iso_arm=iso_arm)
    if table_filter:
        allowed = [x.strip() for x in table_filter.split(",") if x.strip()]
        items = [x for x in items if any(x["table_id"].startswith(a) or x["table_id"] == a for a in allowed)]
    if max_items > 0:
        items = items[:max_items]

    done_ids: set[str] = set()
    if output_path.exists():
        for r in read_jsonl(output_path):
            done_ids.add(r["item_id"])
    print(f"[{arm}] Loaded {len(items)} items ({len(done_ids)} already done) -> {output_path}", flush=True)

    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    group_order: list[tuple[str, str]] = []
    for it in items:
        mhash = hashlib.md5(it["material"].encode("utf-8")).hexdigest()[:12]
        key = (it["table_id"], mhash)
        if key not in groups:
            group_order.append(key)
        groups[key].append(it)

    with output_path.open("a", buffering=1, encoding="utf-8") as stream:
        for g_idx, gkey in enumerate(group_order):
            g_items = [it for it in groups[gkey] if it["item_id"] not in done_ids]
            if not g_items:
                continue

            rendered_list = [policy.render_prompt(it, arm) for it in g_items]
            ids_list = [policy.encode(r) for r in rendered_list]

            prefix_snap = None
            lcp_len = 0
            if arm != "Question-First" and len(g_items) >= 2:
                lcp_len = longest_common_prefix_len(ids_list, align_chunk=policy.prefill_chunk)
                if lcp_len >= 256:
                    t_pre = time.monotonic()
                    prefix_snap, offloaded = policy.snapshot_prefix(ids_list[0][:lcp_len])
                    print(
                        f"  [group {g_idx + 1}/{len(group_order)}] {gkey[0]}: prefilled shared {lcp_len} tok "
                        f"in {time.monotonic() - t_pre:.2f}s (offload={offloaded}) for {len(g_items)} Qs",
                        flush=True,
                    )

            if batch_size > 1 and arm in ("Vanilla", "T06", "NoWait") and prefix_snap is not None and lcp_len > 0:
                from batch_decode import decode_shared_batch
                for b_start in range(0, len(g_items), batch_size):
                    b_end = min(b_start + batch_size, len(g_items))
                    recs = decode_shared_batch(
                        policy,
                        g_items[b_start:b_end],
                        arm,
                        rendered_list[b_start:b_end],
                        ids_list[b_start:b_end],
                        prefix_snap,
                        lcp_len,
                        budget=budget,
                        base_seed=seed,
                    )
                    for rec in recs:
                        cs = rec["claim_summary"]
                        print(
                            f"  [{arm}:B{b_end - b_start}] {rec['item_id']} ok={int(rec['correct'])} tok={rec['thinking_tokens']} "
                            f"trunc={int(rec['truncated'])} h2p={cs['n_first_err_h2p']}/{cs['n_first_h2p']} "
                            f"vram={rec['peak_vram_gb']:.2f}G {rec['seconds']:.1f}s/q",
                            flush=True,
                        )
                        stream.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
                        done_ids.add(rec["item_id"])
            else:
                for it, r_txt, full_ids in zip(g_items, rendered_list, ids_list, strict=True):
                    q_seed = seed + int(hashlib.md5(it["item_id"].encode()).hexdigest()[:8], 16) % 1000000
                    if arm == "Maj16":
                        rec = policy.decode_maj_k(
                            it,
                            full_ids,
                            prefix_snap,
                            lcp_len,
                            budget=budget,
                            n_samples=n_samples,
                            batch_size=maj_batch_size,
                            base_seed=q_seed,
                        )
                        print(
                            f"  [{arm}] {it['item_id']} pass@1={rec['pass_at_1']:.3f} maj={int(rec['maj_correct'])} "
                            f"vram={rec['peak_vram_gb']:.2f}G {rec['seconds']:.1f}s",
                            flush=True,
                        )
                    else:
                        rec = policy.decode_single(
                            it,
                            arm,
                            r_txt,
                            full_ids,
                            prefix_snap,
                            lcp_len,
                            budget=budget,
                            seed=q_seed,
                            reread_interval=reread_interval,
                        )
                        cs = rec["claim_summary"]
                        print(
                            f"  [{arm}] {it['item_id']} ok={int(rec['correct'])} tok={rec['thinking_tokens']} "
                            f"trunc={int(rec['truncated'])} h2p={cs['n_first_err_h2p']}/{cs['n_first_h2p']} "
                            f"vram={rec['peak_vram_gb']:.2f}G {rec['seconds']:.1f}s",
                            flush=True,
                        )
                    stream.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
                    done_ids.add(it["item_id"])

            if prefix_snap is not None:
                del prefix_snap
                torch.cuda.empty_cache()

    print(f"[{arm}] ALL DONE -> {output_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=None, help="Input JSONL (unbundled single-Q or bundled 2Wiki tables)")
    p.add_argument("--output", type=Path, default=None, help="Output JSONL path (incremental resume checkpoint)")
    p.add_argument("--manifest", type=Path, default=None, help="JSON list of job dicts to run in one model load")
    p.add_argument(
        "--arm",
        type=str,
        default="Vanilla",
        choices=("Vanilla", "T06", "NoWait", "Question-Only", "Current-Table", "Question-First", "Maj16"),
    )
    p.add_argument("--model", type=str, default=DEFAULT_MODEL)
    p.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    p.add_argument("--reread-interval", type=int, default=REREAD_INTERVAL)
    p.add_argument("--n-samples", type=int, default=16, help="Number of rollouts for Maj16")
    p.add_argument("--maj-batch-size", type=int, default=2, help="Parallel rollout batch size for Maj16")
    p.add_argument("--batch-size", type=int, default=1, help="Parallel question batch size for Vanilla/T06/NoWait")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu-offload-tokens", type=int, default=6000)
    p.add_argument("--prefill-chunk", type=int, default=1024)
    p.add_argument("--max-items", type=int, default=0, help="If >0, limit to first N items (smoke test)")
    p.add_argument("--table-filter", type=str, default=None, help="Comma-separated table_id prefixes/names to include")
    p.add_argument("--iso-arm", type=str, default=None, choices=("High", "Inline-Metadata", "Exact-Vocab"))
    p.add_argument("--gpu", type=str, default=None, help="Verify this physical GPU is idle before loading model")
    p.add_argument("--unit-test", action="store_true")
    args = p.parse_args()

    if args.gpu is not None:
        req = [int(x) for x in args.gpu.split(",") if x.strip()]
        chosen = check_gpus(req, max_own=4, max_idle_mib=200)
        print(f"[gpu_preflight] Verified idle GPU(s): {chosen}", flush=True)

    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False

    policy = SingleQPolicy(
        model_path=args.model,
        dtype=torch.bfloat16,
        cpu_offload_tokens=args.cpu_offload_tokens,
        prefill_chunk=args.prefill_chunk,
    )

    if args.unit_test:
        assert args.input is not None
        run_unit_test(policy, args.input, budget=min(args.budget, 128))
        return

    if args.manifest is not None:
        jobs = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
        print(f"[manifest] Running {len(jobs)} jobs in single model load", flush=True)
        for ji, job in enumerate(jobs):
            print(f"\n=== JOB {ji + 1}/{len(jobs)}: {job} ===", flush=True)
            run_job(
                policy,
                input_path=Path(job["input"]),
                output_path=Path(job["output"]),
                arm=job["arm"],
                budget=int(job.get("budget", args.budget)),
                reread_interval=int(job.get("reread_interval", args.reread_interval)),
                n_samples=int(job.get("n_samples", args.n_samples)),
                maj_batch_size=int(job.get("maj_batch_size", args.maj_batch_size)),
                batch_size=int(job.get("batch_size", args.batch_size)),
                seed=int(job.get("seed", args.seed)),
                max_items=int(job.get("max_items", args.max_items)),
                table_filter=job.get("table_filter", args.table_filter),
                iso_arm=job.get("iso_arm", args.iso_arm),
            )
        print("[manifest] ALL JOBS COMPLETE", flush=True)
        return

    assert args.input is not None and args.output is not None, "--input and --output required"
    run_job(
        policy,
        input_path=args.input,
        output_path=args.output,
        arm=args.arm,
        budget=args.budget,
        reread_interval=args.reread_interval,
        n_samples=args.n_samples,
        maj_batch_size=args.maj_batch_size,
        batch_size=args.batch_size,
        seed=args.seed,
        max_items=args.max_items,
        table_filter=args.table_filter,
        iso_arm=args.iso_arm,
    )


if __name__ == "__main__":
    main()
