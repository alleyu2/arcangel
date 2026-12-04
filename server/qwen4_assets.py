"""Qwen4 serving assets from the model's own GGUF metadata: tokenizer.json (byte-level BPE, the "qwen4" pre-tokenizer)
and chat_template.jinja (tokenizer.chat_template).

    python3 qwen4_assets.py MODEL-00001-of-00002.gguf OUT_DIR
"""
import json
import struct
import sys
from pathlib import Path

# llama.cpp's "qwen4" pre-tokenizer: the Qwen3.5 split, whole-word vocabulary hits before merges (ignore_merges)
SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+"
         r"|\s+(?!\S)|\s+")

_T = {0: ('B', 1), 1: ('b', 1), 2: ('H', 2), 3: ('h', 2), 4: ('I', 4), 5: ('i', 4), 6: ('f', 4), 7: ('?', 1),
      10: ('Q', 8), 11: ('q', 8), 12: ('d', 8)}


def read_meta(path, want):
    out = {}
    with open(path, 'rb') as f:
        def rd(fmt, n):
            return struct.unpack('<' + fmt, f.read(n))[0]

        def rstr():
            return f.read(rd('Q', 8)).decode('utf-8', 'surrogatepass')

        def rval(t):
            if t == 8:
                return rstr()
            if t == 9:
                at, n = rd('I', 4), rd('Q', 8)
                return [rval(at) for _ in range(n)]
            fmt, n = _T[t]
            return rd(fmt, n)

        if f.read(4) != b'GGUF':
            raise ValueError(f"{path}: not a GGUF file")
        rd('I', 4)
        rd('Q', 8)
        nkv = rd('Q', 8)
        for _ in range(nkv):
            k = rstr()
            v = rval(rd('I', 4))
            if k in want:
                out[k] = v
    return out


def build(gguf, out_dir):
    meta = read_meta(gguf, {"general.architecture", "tokenizer.ggml.model", "tokenizer.ggml.pre", "tokenizer.ggml.tokens",
                            "tokenizer.ggml.token_type", "tokenizer.ggml.merges", "tokenizer.chat_template"})
    if meta.get("tokenizer.ggml.model") != "gpt2" or meta.get("tokenizer.ggml.pre") != "qwen4":
        raise ValueError("expected a gpt2 / qwen4 tokenizer in the GGUF")
    toks, types, merges = meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.token_type"], meta["tokenizer.ggml.merges"]
    vocab = {t: i for i, t in enumerate(toks)}
    added = [{"id": i, "content": t, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False,
              "special": True} for i, (t, ty) in enumerate(zip(toks, types)) if ty in (3, 4)]
    tj = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": SPLIT}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}]},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "",
                  "end_of_word_suffix": "", "fuse_unk": False, "byte_fallback": False, "ignore_merges": True,
                  "vocab": vocab, "merges": [m.split(" ", 1) for m in merges]},
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tokenizer.json").write_text(json.dumps(tj, ensure_ascii=False), encoding="utf-8")
    (out / "chat_template.jinja").write_text(meta["tokenizer.chat_template"], encoding="utf-8")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    print(build(sys.argv[1], sys.argv[2]))
