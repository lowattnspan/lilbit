#!/usr/bin/env python3
"""check.py: is lilbit right? Two checks against the reference implementations, written to a JSON report.

    python check.py MODEL_DIR MODEL.lbit --littlebit-src PATH_TO_SamsungLabs_LittleBit [--out check.json]

1. Tokenizer: lilbit's C encoder against Hugging Face `tokenizers` on a set of strings (exact id match).
2. Logits: the same token ids through lilbit (--dump-logits) and through SamsungLabs/LittleBit's own loader
   (load_quantized_model, fold=False, float32, CPU), which runs every LittleBit layer as
   ((((x * v2) @ sign(V)^T) * (v1 * u2)) @ sign(U)^T) * u1 inside Hugging Face's Qwen3 model. Reports the largest
   logit difference, the correlation, and whether the top token agrees at every position.

Exit 0 all agree, 3 a check failed, 2 bad input.
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

STRINGS = [
    "The capital of France is",
    "Hello, world! It's 2026.",
    "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n",
    "Samsung found a way to store each weight in a tenth of a bit.",
    "  leading spaces,\ttabs\n\nand blank lines  ",
    "I'm sure they'll say we've done it; you'd agree?",
    "3.14159 + 2,718 = 5.85959 (approximately) #math @home 100%",
    "<|im_start|>user\nWhat is 0.1 bits per weight?<|im_end|>\n<|im_start|>assistant\n",
    "naïve café résumé — “quotes” and emoji 🐸",
    "WORDS in CAPS and MiXeD case, URLs like https://github.com/SamsungLabs/LittleBit",
]


def lilbit_ids(binary, lbit, text):
    out = subprocess.run([binary, lbit, "-p", text, "--print-ids", "--quiet"], capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(out.stderr)
    return [int(x) for x in out.stdout.split()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("lbit")
    ap.add_argument("--littlebit-src", required=True)
    ap.add_argument("--binary", default=str(Path(__file__).with_name("lilbit")))
    ap.add_argument("--prompt", default="The capital of France is Paris. LittleBit stores each weight in")
    ap.add_argument("--out", default="check.json")
    a = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(Path(a.model_dir) / "tokenizer.json"))
    tok_rows = []
    for s in STRINGS:
        ref = tok.encode(s, add_special_tokens=False).ids
        got = lilbit_ids(a.binary, a.lbit, s)
        same_text = tok.decode(got, skip_special_tokens=False) == tok.decode(ref, skip_special_tokens=False)
        tok_rows.append({"text": s, "match": ref == got, "same_text_when_decoded": same_text,
                         "ref": ref, "lilbit": got})
    n_tok_ok = sum(r["match"] for r in tok_rows)
    print(f"tokenizer: {n_tok_ok}/{len(tok_rows)} strings give the exact same ids", file=sys.stderr)
    for r in tok_rows:
        if not r["match"]:
            print(f"  differs: {r['text']!r} (decodes to the same text: {r['same_text_when_decoded']})", file=sys.stderr)

    ids = tok.encode(a.prompt, add_special_tokens=False).ids
    runs = {}
    for mode, extra in (("float16", []), ("exact", ["--exact"])):
        with tempfile.TemporaryDirectory() as td:
            dump = Path(td) / "logits.f32"
            t = time.time()
            r = subprocess.run([a.binary, a.lbit, "-i", "tokens: " + " ".join(map(str, ids)), "-n", "0", "--quiet",
                                "--dump-logits", str(dump)] + extra, capture_output=True, text=True)
            if r.returncode:
                print(r.stderr, file=sys.stderr)
                return 3
            runs[mode] = (np.fromfile(dump, dtype=np.float32).reshape(len(ids), -1), time.time() - t)

    sys.path.insert(0, a.littlebit_src)
    import torch
    from quantization.utils.quant_util import load_quantized_model
    lb = json.loads((Path(a.model_dir) / "littlebit_config.json").read_text())
    qa = SimpleNamespace(**lb, model_id=a.model_dir)
    t = time.time()
    model = load_quantized_model(a.model_dir, qa, torch_dtype=torch.float32, device="cpu", fold=False)
    model.eval()
    with torch.no_grad():
        ref = model(torch.tensor([ids])).logits[0].float().numpy()
    t_ref = time.time() - t

    def compare(mine):
        diff = np.abs(ref - mine)
        top_ref, top_mine = ref.argmax(-1), mine.argmax(-1)
        corr = [float(np.corrcoef(ref[i], mine[i])[0, 1]) for i in range(len(ids))]
        return {
            "positions": len(ids),
            "max_abs_diff": float(diff.max()),
            "mean_abs_diff": float(diff.mean()),
            "logit_range_ref": [float(ref.min()), float(ref.max())],
            "min_correlation": min(corr),
            "top1_agree": int((top_ref == top_mine).sum()),
            "top1_ref": [tok.decode([int(i)]) for i in top_ref],
            "top1_lilbit": [tok.decode([int(i)]) for i in top_mine],
        }

    report = {
        "prompt": a.prompt, "ids": ids,
        "tokenizer": {"exact": n_tok_ok, "total": len(tok_rows), "rows": tok_rows},
        "logits": {mode: compare(m) for mode, (m, _) in runs.items()},
        "seconds": {**{"lilbit_" + mode: round(t, 2) for mode, (_, t) in runs.items()},
                    "reference_load_and_run": round(t_ref, 2)},
    }
    Path(a.out).write_text(json.dumps(report, indent=1, ensure_ascii=False))
    ok = n_tok_ok == len(tok_rows)
    for mode, L in report["logits"].items():
        print(f"logits ({mode}): {L['positions']} positions, top token agrees at {L['top1_agree']}, max |diff| "
              f"{L['max_abs_diff']:.4f} (mean {L['mean_abs_diff']:.5f}) on logits spanning {L['logit_range_ref'][0]:.1f} "
              f"to {L['logit_range_ref'][1]:.1f}, lowest correlation {L['min_correlation']:.6f}", file=sys.stderr)
        ok = ok and L["top1_agree"] == L["positions"] and L["min_correlation"] > 0.999
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
