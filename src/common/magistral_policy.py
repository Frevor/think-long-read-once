"""Core policy, tokenizer/offset alignment, RoPE shift, and attention hooks for Magistral-Small-2509.

Designed strictly for mistralai/Magistral-Small-2509 (Mistral3ForConditionalGeneration,
40-layer dense Mistral text decoder, 32 Q heads / 8 KV heads, Tekken tokenizer with
[THINK]=34 and [/THINK]=35 special tokens, official SYSTEM_PROMPT.txt).
"""

# Ensure sibling `src/*` modules resolve cleanly when invoked from repository root
from pathlib import Path as _SrcPath
import sys as _src_sys
_SRC_ROOT = _SrcPath(__file__).resolve().parents[1]
for _sub in ("common", "theory", "scaling", "kv_surgery", "prose_and_shortkv"):
    _cand = _SRC_ROOT / _sub
    if _cand.is_dir() and str(_cand) not in _src_sys.path:
        _src_sys.path.insert(0, str(_cand))

from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import torch
from transformers import AutoTokenizer, DynamicCache, Mistral3ForConditionalGeneration
from transformers.models.mistral.modeling_mistral import ALL_ATTENTION_FUNCTIONS
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from mistral_common.protocol.instruct.messages import SystemMessage, TextChunk, ThinkChunk, UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ACL = REPO / "src/common"
TIER = REPO / "src/theory"
for p in (ACL, TIER, REPO / "add/wiki2_1120", REPO / "add/scale32_1125"):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from w2_parse_clean import judge_clean
from w2v2_common import answer_ok, preds, user_text as wiki_user_text

DEFAULT_MODEL_DIR = os.environ.get("MAGISTRAL_MODEL_DIR", "mistralai/Magistral-Small-2509")
BUDGET = 8192
OPEN_THINK_STR = "[THINK]"
CLOSE_THINK_STR = "[/THINK]"


def digest(ids) -> str:
    return hashlib.sha256(json.dumps(list(ids), separators=(",", ":")).encode()).hexdigest()


def load_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def append_jsonl(path: Path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", buffering=1) as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def extract_think_block(text: str):
    """Extract (thinking, answer, closed) from raw decoded text containing [THINK]...[/THINK]."""
    if OPEN_THINK_STR in text:
        after = text.split(OPEN_THINK_STR, 1)[1]
        if CLOSE_THINK_STR in after:
            th, ans = after.split(CLOSE_THINK_STR, 1)
            return th, ans, True
        return after, "", False
    if CLOSE_THINK_STR in text:
        th, ans = text.split(CLOSE_THINK_STR, 1)
        return th, ans, True
    return text, "", False


def judge_magistral(ex, thinking_or_raw: str, *, already_extracted: bool = True, with_value_pos: bool = False):
    """Clean 2Wiki lookup parser adapted for Magistral [THINK]...[/THINK] traces."""
    text = thinking_or_raw if already_extracted else extract_think_block(thinking_or_raw)[0]
    return judge_clean(ex, text, with_value_pos=with_value_pos)


def _layers(cache):
    """Return list of (keys, values) tensors per layer across DynamicCache APIs."""
    if hasattr(cache, "layers"):
        return [(layer.keys, layer.values) for layer in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache))


def cache_for(layers):
    cache = DynamicCache()
    for i, (key, value) in enumerate(layers):
        cache.update(key, value, i)
    return cache


def get_language_model(model):
    """Return the internal MistralModel text decoder of Mistral3ForConditionalGeneration."""
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    if hasattr(model, "language_model"):
        lm = model.language_model
        return lm.model if hasattr(lm, "model") else lm
    raise AttributeError(f"Cannot locate language_model on {type(model)}")


def rotate_keys(model, k: torch.Tensor, delta: int) -> torch.Tensor:
    """Rotate post-RoPE keys k [B, H, T, D] by `delta` positions using language_model.rotary_emb."""
    rot = get_language_model(model).rotary_emb
    pos = torch.full((1, k.shape[2]), int(delta), device=k.device, dtype=torch.long)
    cos, sin = rot(k, pos)  # [1, T, D]
    cos = cos.unsqueeze(1).to(k.dtype)
    sin = sin.unsqueeze(1).to(k.dtype)
    half = k.shape[-1] // 2
    rh = torch.cat((-k[..., half:], k[..., :half]), dim=-1)
    return k * cos + rh * sin


@torch.no_grad()
def prefill(model, ids: torch.Tensor, cache=None, pos0: int = 0, chunk: int = 4096):
    """Prefill (optionally chunked along sequence dim to bound activation VRAM)."""
    cache = cache if cache is not None else DynamicCache()
    total = ids.shape[1]
    assert total > 0, "prefill requires non-empty ids"
    out = None
    for offset in range(0, total, chunk):
        piece = ids[:, offset:offset + chunk]
        pos = torch.arange(pos0 + offset, pos0 + offset + piece.shape[1], device=ids.device)[None]
        out = model(
            input_ids=piece,
            past_key_values=cache,
            position_ids=pos,
            use_cache=True,
            logits_to_keep=1,
        )
        cache = out.past_key_values
    return out, cache


@torch.no_grad()
def reread(model, cache, S_ids: torch.Tensor, Z_ids: torch.Tensor, C_ids: torch.Tensor, rest_ids=None):
    """Re-encode context C conditioned on lens Z, RoPE-rotate C back by -|Z|, splice into cache."""
    s, z, c = S_ids.shape[1], Z_ids.shape[1], C_ids.shape[1]
    _, vcache = prefill(model, torch.cat([S_ids, Z_ids, C_ids], dim=1))
    new = DynamicCache()
    live = _layers(cache)
    for i, (kv, vv) in enumerate(_layers(vcache)):
        kC = rotate_keys(model, kv[:, :, s + z:s + z + c], -z)
        vC = vv[:, :, s + z:s + z + c]
        k_live, v_live = live[i]
        k = torch.cat([k_live[:, :, :s], kC], dim=2)
        v = torch.cat([v_live[:, :, :s], vC], dim=2)
        new.update(k, v, i)
    logits = None
    if rest_ids is not None and rest_ids.shape[1] > 0:
        out, new = prefill(model, rest_ids, new, pos0=s + c)
        logits = out.logits[:, -1]
    return new, logits


def load_official_system_prompt(model_dir: Path):
    """Build both HF-dict and mistral_common official SYSTEM_PROMPT with real [THINK]/[/THINK] chunks."""
    raw = (model_dir / "SYSTEM_PROMPT.txt").read_text(encoding="utf-8")
    i0 = raw.find(OPEN_THINK_STR)
    i1 = raw.find(CLOSE_THINK_STR)
    assert 0 <= i0 < i1, "Official SYSTEM_PROMPT.txt must contain [THINK]...[/THINK]"
    pre = raw[:i0]
    mid = raw[i0 + len(OPEN_THINK_STR):i1]
    post = raw[i1 + len(CLOSE_THINK_STR):]
    hf_dict = {
        "role": "system",
        "content": [
            {"type": "text", "text": pre},
            {"type": "thinking", "thinking": mid, "closed": True},
            {"type": "text", "text": post},
        ],
    }
    mc_msg = SystemMessage(content=[
        TextChunk(text=pre),
        ThinkChunk(thinking=mid, closed=True),
        TextChunk(text=post),
    ])
    return hf_dict, mc_msg, raw


class MagistralPolicy:
    def __init__(
        self,
        dtype=torch.bfloat16,
        model_path: Path = DEFAULT_MODEL_DIR,
        *,
        tokenizer_only: bool = False,
        device_map="cuda:0",
        offload_vision_to_cpu: bool = True,
    ):
        model_ref = str(model_path)
        if not Path(model_ref).is_dir():
            from huggingface_hub import snapshot_download
            model_ref = snapshot_download(repo_id=model_ref)
        self.model_path = Path(model_ref)
        self.dtype = dtype
        self.tok = AutoTokenizer.from_pretrained(
            self.model_path, tokenizer_type="mistral", local_files_only=True
        )
        self.mc_tok = MistralTokenizer.from_file(str(self.model_path / "tekken.json"))
        self.inner = self.mc_tok.instruct_tokenizer.tokenizer
        self.open = int(self.tok.convert_tokens_to_ids(OPEN_THINK_STR))
        self.close = int(self.tok.convert_tokens_to_ids(CLOSE_THINK_STR))
        self.inst = int(self.inner.get_special_token("[INST]"))
        self.end_inst = int(self.inner.get_special_token("[/INST]"))
        self.bos = int(self.inner.get_special_token("<s>"))
        self.eos_id = int(self.inner.get_special_token("</s>"))
        self.pad_id = int(self.inner.get_special_token("<pad>"))
        self.eos = {self.eos_id}

        # Verify single special tokens and official system prompt encoding
        assert self.open == int(self.inner.get_special_token(OPEN_THINK_STR)) == 34, self.open
        assert self.close == int(self.inner.get_special_token(CLOSE_THINK_STR)) == 35, self.close
        assert self.open < self.inner.num_special_tokens and self.close < self.inner.num_special_tokens

        self.sys_dict, self.sys_mc, self.sys_raw = load_official_system_prompt(self.model_path)
        # Precompute exact prompt prefix [<s>, [SYSTEM_PROMPT], ..., [/SYSTEM_PROMPT], [INST]]
        probe_text = "PROBE_USER_TEXT_123"
        tf_ids = self.tok.apply_chat_template(
            [self.sys_dict, {"role": "user", "content": probe_text}], return_dict=True
        )["input_ids"]
        mc_ids = self.mc_tok.encode_chat_completion(
            ChatCompletionRequest(messages=[self.sys_mc, UserMessage(content=probe_text)])
        ).tokens
        assert tf_ids == mc_ids, "Transformers MistralCommonBackend != mistral_common tokens!"
        probe_enc = self.encode(probe_text)
        idx_inst = tf_ids.index(self.inst)
        self.prompt_prefix_ids = list(tf_ids[:idx_inst + 1])
        assert tf_ids[idx_inst + 1:-1] == probe_enc and tf_ids[-1] == self.end_inst
        assert self.prompt_prefix_ids.count(self.open) == 1
        assert self.prompt_prefix_ids.count(self.close) == 1

        self.model = None
        if tokenizer_only:
            return

        self.model = Mistral3ForConditionalGeneration.from_pretrained(
            self.model_path,
            dtype=dtype,
            device_map=device_map,
            attn_implementation="sdpa",
            local_files_only=True,
        ).eval()
        # Keep vision tower off GPU for pure text workloads to save ~0.85 GB VRAM
        if offload_vision_to_cpu and device_map != "cpu":
            if hasattr(self.model, "model"):
                if hasattr(self.model.model, "vision_tower"):
                    self.model.model.vision_tower.to("cpu")
                if hasattr(self.model.model, "multi_modal_projector"):
                    self.model.model.multi_modal_projector.to("cpu")
            torch.cuda.empty_cache()

        # Ensure greedy generation config has no conflicting sampling defaults
        if hasattr(self.model, "generation_config") and self.model.generation_config is not None:
            self.model.generation_config.do_sample = False
            self.model.generation_config.temperature = None
            self.model.generation_config.top_p = None
        eos_cfg = self.model.generation_config.eos_token_id
        if eos_cfg is not None:
            self.eos = set(eos_cfg if isinstance(eos_cfg, list) else [eos_cfg])

    @property
    def device(self):
        return get_language_model(self.model).embed_tokens.weight.device

    def encode(self, text: str) -> list[int]:
        return list(self.inner.encode(text, bos=False, eos=False))

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        return self.tok.decode(ids, skip_special_tokens=skip_special_tokens, clean_up_tokenization_spaces=False)

    def tensor(self, ids: list[int]) -> torch.Tensor:
        return torch.tensor([ids], dtype=torch.long, device=self.device)

    def tekken_offsets(self, text: str):
        """Byte-exact token IDs and (char_start, char_end) offset mapping for Tekkenizer."""
        ids = self.encode(text)
        raw = text.encode("utf-8")
        byte_to_char = [0] * (len(raw) + 1)
        bpos = 0
        for ci, ch in enumerate(text):
            nb = len(ch.encode("utf-8"))
            for k in range(nb):
                byte_to_char[bpos + k] = ci
            bpos += nb
        byte_to_char[len(raw)] = len(text)
        offsets = []
        cur = 0
        rebuilt = bytearray()
        for tid in ids:
            bp = self.inner.id_to_byte_piece(tid)
            rebuilt.extend(bp)
            start_c = byte_to_char[cur]
            cur += len(bp)
            end_c = byte_to_char[cur]
            if end_c == start_c and cur < len(raw):
                end_c = start_c + 1
            offsets.append((start_c, end_c))
        assert bytes(rebuilt) == raw, f"Tekken roundtrip mismatch: {len(rebuilt)} vs {len(raw)}"
        return ids, offsets

    def prompt_ids_and_user_offsets(self, user_content: str):
        """Return (full_prompt_ids, user_tok_start, user_offsets) verified against chat template."""
        user_ids, user_offsets = self.tekken_offsets(user_content)
        full_ids = self.prompt_prefix_ids + user_ids + [self.end_inst]
        return full_ids, len(self.prompt_prefix_ids), user_offsets

    def encode_chat(self, user_content: str) -> list[int]:
        ids, _, _ = self.prompt_ids_and_user_offsets(user_content)
        return ids

    def split_user_material(self, user_content: str, material: str):
        """Split full prompt token IDs into (header, material, suffix) with exact token alignment."""
        full_ids, u0, offsets = self.prompt_ids_and_user_offsets(user_content)
        begin = user_content.index(material)
        end = begin + len(material)
        t0 = next(i for i, (_, r) in enumerate(offsets) if r > begin)
        t1 = next((i for i, (l, _) in enumerate(offsets) if l >= end), len(offsets))
        start, stop = u0 + t0, u0 + t1
        assert start < stop
        return full_ids[:start], full_ids[start:stop], full_ids[stop:]

    def row_positions_2wiki(self, user_content: str, ex: dict):
        """Return (row_names, token_spans) inside full_prompt_ids for a 2Wiki example."""
        _, u0, offsets = self.prompt_ids_and_user_offsets(user_content)
        base = user_content.index(ex["material"])
        matches = list(re.finditer(r"(?m)^The .+$", ex["material"]))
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
            names.append(match.group().split(" | meta:", 1)[0])
        assert spans and all(a < b for a, b in spans)
        return names, spans

    def extract_thinking_answer(self, generated: list[int]):
        """Split generated token IDs by special [THINK]=34 and [/THINK]=35."""
        has_open = self.open in generated
        begin = generated.index(self.open) + 1 if has_open else 0
        closed = self.close in generated[begin:]
        end = generated.index(self.close, begin) if closed else len(generated)
        thinking = self.decode(generated[begin:end], skip_special_tokens=False)
        answer = self.decode(generated[end + 1:], skip_special_tokens=False) if closed else ""
        return dict(
            begin=begin,
            end=end,
            has_open=has_open,
            closed=closed,
            thinking=thinking,
            answer=answer,
            thinking_tokens=end - begin,
        )

    def record_2wiki(self, ex: dict, arm: str, prompt_ids: list[int], generated: list[int], seconds: float):
        parsed = self.extract_thinking_answer(generated)
        claims, meta = judge_magistral(ex, parsed["thinking"], already_extracted=True, with_value_pos=True)
        prediction, _ = preds(parsed["thinking"] + "\n" + parsed["answer"], len(ex["golds"]))
        questions = [
            dict(id=key, correct=bool(answer_ok(p, gold)), prediction=p)
            for key, p, gold in zip(ex["src_ids"], prediction, ex["golds"], strict=True)
        ]
        return dict(
            table=ex["id"],
            id=ex["id"],
            arm=arm,
            prompt_sha256=digest(prompt_ids),
            prompt_tokens=len(prompt_ids),
            generated=generated,
            thinking=parsed["thinking"],
            answer=parsed["answer"],
            thinking_span=[parsed["begin"], parsed["end"]],
            thinking_tokens=parsed["thinking_tokens"],
            thought_opened=parsed["has_open"],
            thought_closed=parsed["closed"],
            truncated=len(generated) == BUDGET,
            seconds=seconds,
            questions=questions,
            claims=claims,
            parse=meta,
            backend="Transformers",
            dtype=str(self.dtype),
            greedy=True,
            budget=BUDGET,
        )


def greedy_single(policy: MagistralPolicy, ids: list[int], budget: int = BUDGET) -> list[int]:
    """Chunked-prefill single-sequence greedy decode (zero padding overhead)."""
    output, cache = prefill(policy.model, policy.tensor(ids))
    generated = []
    for i in range(budget):
        token = int(output.logits[0, -1].argmax())
        if token in policy.eos:
            break
        generated.append(token)
        if len(generated) % 512 == 0:
            print(f"  [greedy] {len(generated)} tokens...", flush=True)
        if i + 1 < budget:
            output, cache = prefill(policy.model, policy.tensor([token]), cache, len(ids) + i)
    return generated


def greedy_batch(policy: MagistralPolicy, sequences: list[list[int]], budget: int = BUDGET) -> list[list[int]]:
    if len(sequences) == 1:
        return [greedy_single(policy, sequences[0], budget=budget)]
    width = max(map(len, sequences))
    pad = policy.pad_id
    dev = policy.device
    inputs = torch.tensor([[pad] * (width - len(ids)) + ids for ids in sequences], dtype=torch.long, device=dev)
    mask = torch.tensor([[0] * (width - len(ids)) + [1] * len(ids) for ids in sequences], dtype=torch.long, device=dev)
    out = policy.model.generate(
        input_ids=inputs,
        attention_mask=mask,
        max_new_tokens=budget,
        do_sample=False,
        use_cache=True,
        pad_token_id=pad,
        eos_token_id=list(policy.eos),
    )
    results = []
    for row in out[:, width:].tolist():
        cut_i = next((i for i, t in enumerate(row) if t in policy.eos), len(row))
        results.append(row[:cut_i])
    return results


def decode_retry(policy: MagistralPolicy, sequences: list[list[int]], budget: int = BUDGET):
    """Run greedy_batch with automatic OOM halving down to single-sequence decode."""
    try:
        return [(seq, len(sequences)) for seq in greedy_batch(policy, sequences, budget=budget)]
    except torch.cuda.OutOfMemoryError:
        if len(sequences) == 1:
            raise
        torch.cuda.empty_cache()
        mid = len(sequences) // 2
        return decode_retry(policy, sequences[:mid], budget=budget) + decode_retry(policy, sequences[mid:], budget=budget)


class Capture:
    """Capture post-RoPE Q/K attention logits on selected retrieval heads via Mistral SDPA registry."""

    def __init__(self, selection, table_span=None):
        self.original = ALL_ATTENTION_FUNCTIONS["sdpa"]
        self.heads = defaultdict(list)
        for h in selection:
            self.heads[h["layer_zero_based"]].append(h["head_zero_based"])
        self.query, self.key, self.scale, self.scores = {}, {}, {}, {}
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
                self.query[idx] = q.clone()
                self.key[idx] = k[:, left:right].clone()
                self.scale[idx] = scaling
        return self.original(module, query, key, value, attention_mask, scaling=scaling, **kwargs)

    def forward(self, policy: MagistralPolicy, token: int, cache, pos: int):
        ALL_ATTENTION_FUNCTIONS["sdpa"] = self
        try:
            result = prefill(policy.model, policy.tensor([token]), cache, pos)
        finally:
            ALL_ATTENTION_FUNCTIONS["sdpa"] = self.original
        return result

    def matrix(self) -> torch.Tensor:
        assert self.scores.keys() == self.heads.keys()
        return torch.cat([self.scores[i] for i in sorted(self.heads)])
