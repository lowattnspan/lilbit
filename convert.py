#!/usr/bin/env python3
"""convert.py: turn a LittleBit checkpoint (Hugging Face folder, safetensors) into one .lbit file for lilbit.c.

    python convert.py MODEL_DIR OUT.lbit [--lm-head bf16|q8] [--embed bf16|q8]

The packed sign bits are copied as they are (row-major 32-bit words, lsb first, bit 1 = -1, the layout of
SamsungLabs/LittleBit's binary_packer). The scale vectors are widened to float32, and v1 * u2 is multiplied once here
so the runtime does one scale between the two binary matmuls. Embeddings and lm_head stay bfloat16 by default;
--lm-head q8 stores lm_head as int8 rows with one float scale per row (half the bytes, the biggest single read per
token). The tokenizer goes to OUT.lbit.tok: every token's raw bytes, and the BPE merges as id triples in rank order.

Only Qwen3 (and Qwen2-shaped) decoder checkpoints are handled. Exit 0 written, 2 bad input.
"""
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

MAGIC = 0x5442494C  # "LBIT"
VERSION = 1
ALIGN = 64
PROJ = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def bf16_to_f32(a):
    a = np.ascontiguousarray(a)
    if a.dtype == np.float32:
        return a
    return (a.view(np.uint16).astype(np.uint32) << 16).view(np.float32)


def tok_id(v):
    """A config's bos/eos id: an int, a list (the first is used), or missing (-1). Id 0 is a real id."""
    if isinstance(v, list):
        v = v[0] if v else None
    return -1 if v is None else int(v)


class Writer:
    def __init__(self, path):
        self.f = open(path, "wb")
        self.pos = 0

    def raw(self, b):
        self.f.write(b)
        self.pos += len(b)

    def align(self):
        pad = (-self.pos) % ALIGN
        if pad:
            self.raw(b"\0" * pad)

    def arr(self, a):
        self.align()
        self.raw(np.ascontiguousarray(a).tobytes())

    def i32(self, *v):
        self.raw(struct.pack("<" + "i" * len(v), *v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out")
    ap.add_argument("--lm-head", choices=["bf16", "q8"], default="bf16")
    ap.add_argument("--embed", choices=["bf16", "q8"], default="bf16")
    a = ap.parse_args()
    md = Path(a.model_dir)
    cfg = json.loads((md / "config.json").read_text())
    if cfg.get("model_type") not in ("qwen3", "qwen2"):
        print(f"convert: model_type {cfg.get('model_type')!r} is not supported (qwen3, qwen2)", file=sys.stderr)
        return 2
    files = sorted(md.glob("*.safetensors"))
    if not files:
        print("convert: no .safetensors in " + str(md), file=sys.stderr)
        return 2
    import torch
    handles = [safe_open(str(p), framework="pt") for p in files]
    where = {k: h for h in handles for k in h.keys()}

    def T(name):
        """The tensor as numpy; bfloat16 comes back as its raw uint16 bits (numpy has no bfloat16)."""
        t = where[name].get_tensor(name)
        if t.dtype == torch.bfloat16:
            return t.view(torch.int16).numpy().view(np.uint16)
        return t.numpy()

    def f32(name):
        t = T(name)
        if t.dtype == np.uint16:
            return bf16_to_f32(t).reshape(-1)
        return t.astype(np.float32).reshape(-1)

    dim, hidden = cfg["hidden_size"], cfg["intermediate_size"]
    nl, nh, nkv = cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
    hd = cfg.get("head_dim") or dim // nh
    vocab = cfg["vocab_size"]
    qk_norm = 1 if f"model.layers.0.self_attn.q_norm.weight" in where else 0
    w = Writer(a.out)
    hdr = struct.pack("<IIiiiiiiiiffiiiiii", MAGIC, VERSION, dim, hidden, nl, nh, nkv, hd, vocab,
                      cfg.get("max_position_embeddings", 32768), float(cfg.get("rope_theta", 10000.0)),
                      float(cfg.get("rms_norm_eps", 1e-6)), 1 if a.lm_head == "q8" else 0,
                      1 if a.embed == "q8" else 0, qk_norm, tok_id(cfg.get("bos_token_id")),
                      tok_id(cfg.get("eos_token_id")), 1 if cfg.get("tie_word_embeddings") else 0)
    w.raw(hdr + b"\0" * (256 - len(hdr)))

    total_bits = 0
    total_w = 0
    for L in range(nl):
        p = f"model.layers.{L}."
        w.arr(f32(p + "input_layernorm.weight"))
        w.arr(f32(p + "post_attention_layernorm.weight"))
        if qk_norm:
            w.arr(f32(p + "self_attn.q_norm.weight"))
            w.arr(f32(p + "self_attn.k_norm.weight"))
        for proj in PROJ:
            q = p + proj + "."
            Ushape = [int(x) for x in T(q + "U_shape")]
            Vshape = [int(x) for x in T(q + "V_shape")]
            out_f, r = Ushape
            r2, in_f = Vshape
            assert r == r2, (q, Ushape, Vshape)
            pairs = [""] + (["_R"] if (q + "U_R_packed") in where else [])
            w.align()
            w.i32(in_f, out_f, r, len(pairs))
            for sfx in pairs:
                v2 = f32(q + "v2" + sfx)
                s = f32(q + "v1" + sfx) * f32(q + "u2" + sfx)
                u1 = f32(q + "u1" + sfx)
                Vp = T(q + "V" + sfx + "_packed").astype(np.int32).view(np.uint32)
                Up = T(q + "U" + sfx + "_packed").astype(np.int32).view(np.uint32)
                assert Vp.shape == (r, (in_f + 31) // 32), (q, Vp.shape)
                assert Up.shape == (out_f, (r + 31) // 32), (q, Up.shape)
                assert v2.size == in_f and s.size == r and u1.size == out_f
                if (q + "bias") in where:
                    raise SystemExit("convert: biased LittleBit layers are not supported yet: " + q)
                w.arr(v2)
                w.arr(s)
                w.arr(u1)
                w.arr(Vp)
                w.arr(Up)
                total_bits += Vp.size * 32 + Up.size * 32 + 32 * (in_f + r + out_f)
            total_w += in_f * out_f
        print(f"\rconvert: layer {L + 1}/{nl}", end="", file=sys.stderr)
    print(file=sys.stderr)
    w.arr(f32("model.norm.weight"))

    def write_matrix(name, kind):
        t = T(name)
        if kind == "bf16":
            assert t.dtype == np.uint16, name
            w.arr(t)
            return
        x = bf16_to_f32(t).reshape(vocab, dim)
        scale = np.abs(x).max(axis=1) / 127.0
        scale[scale == 0] = 1.0
        qx = np.clip(np.rint(x / scale[:, None]), -127, 127).astype(np.int8)
        w.arr(scale.astype(np.float32))
        w.arr(qx)

    write_matrix("model.embed_tokens.weight", a.embed)
    if not cfg.get("tie_word_embeddings"):
        write_matrix("lm_head.weight", a.lm_head)
    w.f.close()
    print(f"convert: {a.out}: {w.pos / 1e9:.3f} GB; linear layers at {total_bits / total_w:.3f} bits per weight "
          f"(packed signs plus float32 scales)", file=sys.stderr)

    # tokenizer: raw bytes per id, merges as (left id, right id, result id) in rank order
    tj = json.loads((md / "tokenizer.json").read_text())
    model = tj["model"]
    vocab_map = dict(model["vocab"])
    for t in tj.get("added_tokens", []):
        vocab_map[t["content"]] = t["id"]
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    u2b = {chr(c): b for b, c in zip(bs, cs)}
    special = {t["content"] for t in tj.get("added_tokens", [])}
    ntok = max(vocab, max(vocab_map.values()) + 1)
    toks = [b""] * ntok
    is_special = [0] * ntok
    for s, i in vocab_map.items():
        if s in special:
            toks[i] = s.encode()
            is_special[i] = 1
        else:
            toks[i] = bytes(u2b[ch] for ch in s)
    merges = model["merges"]
    triples = []
    for m in merges:
        l, rr = (m.split(" ", 1) if isinstance(m, str) else m)
        triples.append((vocab_map[l], vocab_map[rr], vocab_map[l + rr]))
    byte_id = [vocab_map["".join(chr(c) for c in [cs[bs.index(b)]])] for b in range(256)]
    with open(a.out + ".tok", "wb") as f:
        f.write(struct.pack("<IIii", 0x4B4F544C, 1, ntok, len(triples)))
        f.write(struct.pack("<256i", *byte_id))
        for i in range(ntok):
            f.write(struct.pack("<iB", len(toks[i]), is_special[i]))
            f.write(toks[i])
        for t in triples:
            f.write(struct.pack("<iii", *t))
    print(f"convert: {a.out}.tok: {ntok} tokens, {len(triples)} merges, {sum(is_special)} special", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
