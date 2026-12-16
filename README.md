# lilbit

A small CPU runtime for sub-1-bit LittleBit language models, in one C file.

Samsung's LittleBit ([NeurIPS 2025](https://arxiv.org/abs/2506.13771)) and LittleBit-2
([ICML 2026](https://arxiv.org/abs/2603.00042)) store each weight matrix of a language model as two thin matrices of
+1 and -1 plus three small vectors of scales, which gets a model down to between 1 and 0.1 bits per weight. The
[official code](https://github.com/SamsungLabs/LittleBit) trains and evaluates these models, but to run one it unpacks
the signs back into ordinary dense matrices, so the memory saving disappears the moment the model loads. lilbit runs
the packed bits directly. It is the small, readable version: one C file of about 900 lines with no dependencies, which
you can read in an evening. If you want speed on a GPU, the projects under "Related work" are faster.

```
$ make
$ ./lilbit qwen3-8b-0.55-q8ends.lbit -p "The capital of France is" -n 16
lilbit: 36 layers, dim 4096, 1.74 GB file, 18 threads, float16 kernel, prompt 5 tokens: 785 6722 315 9625 374
The capital of France is Paris, and the city is the capital of the French Republic. The capital of
lilbit: load 0.02 s | prompt 5 tok in 0.13 s (39.8 tok/s) | generated 16 tok in 0.75 s (21.3 tok/s) | peak memory 1.14 GB
```

That is Qwen3-8B, an 8-billion-parameter model that takes about 16 GB in its original bfloat16 form, running from a
1.74 GB file in 1.15 GB of memory on a laptop CPU.

## What it does

Every LittleBit layer computes

```
y = sum over the main pair and the residual pair of   u1 * ( U ( s * ( V ( v2 * x ) ) ) )
```

where `U` and `V` are the sign matrices (stored 32 signs to a word, exactly as the checkpoint has them), `v2`, `s` and
`u1` are scale vectors, and `*` is elementwise. lilbit never multiplies by a sign: each packed bit flips the sign bit of
its input with an xor, and the flipped inputs are added up. On ARM the default kernel does this in half precision,
eight inputs per instruction, with the sums moved to float32 every 16 inputs and the inputs rescaled by a power of two
first so nothing overflows; `--exact` keeps everything in float32.

The rest is a plain Qwen3 decoder (RMSNorm, grouped-query attention with per-head q/k norms and RoPE, SwiGLU), a
byte-level BPE tokenizer written in C, greedy or top-p sampling, a thread pool that keeps its workers spinning between
the roughly thousand small parallel steps of each token, and a model file that is memory-mapped, so loading takes
milliseconds.

The checkpoint keeps the input embedding table and the output layer in bfloat16, and those two tables are 2.49 GB of
the 2.98 GB file; all 36 transformer layers together are 0.49 GB. Like the llama.cpp patches below, lilbit can shrink
them: `convert.py --embed q8 --lm-head q8` stores both tables as 8-bit rows with one scale per row, which brings the
whole model to 1.74 GB and still picks the same top token as the reference at every checked position.

## Is it right?

`check.py` runs the same tokens through lilbit and through SamsungLabs/LittleBit's own loader (float32, CPU, the
unfolded LittleBit layers inside Hugging Face's Qwen3), and checks lilbit's tokenizer against Hugging Face
`tokenizers`. Results on `LittleBitLLM/littlebit-qwen3-8b-0.55bpw`, the 13 token positions of one prompt ("The capital of France is
Paris. LittleBit stores each weight in"), every one of the 151,936 vocabulary scores at each position, scores spanning
-14.5 to 22.5. The correlation is across the whole vocabulary at a position; the top-token and largest-difference
columns are the ones that matter for what gets generated:

| lilbit file | kernel | top token agrees | largest logit difference | mean difference | lowest correlation |
|---|---|---|---|---|---|
| bfloat16 ends, 2.98 GB | float16 | 13 of 13 | 0.0109 | 0.0014 | 1.000000 |
| bfloat16 ends, 2.98 GB | float32 (`--exact`) | 13 of 13 | 0.0001 | 0.00001 | 1.000000 |
| 8-bit ends, 1.74 GB | float16 | 13 of 13 | 0.346 | 0.028 | 0.999818 |
| 8-bit ends, 1.74 GB | float32 (`--exact`) | 13 of 13 | 0.349 | 0.028 | 0.999818 |

The tokenizer gave exactly the same ids as Hugging Face on all 10 test strings, including code, contractions, numbers,
chat-template tokens, accented words, curly quotes and an emoji. The full reports are in `results/`.

## Speed

One run per row (not a careful benchmark), Apple M5 Max (18 CPU cores), 64 generated tokens, measured 2026-12-16 while the machine was also running a backup and
other jobs (load average around 50), so an idle machine should do better. Short generations are faster, because
attention over the cache grows with every token: the 16-token example above ran at 21.3 tokens per second.

| file | kernel | generated tokens per second | peak memory |
|---|---|---|---|
| bfloat16 ends, 2.98 GB | float16 | 13.7 | 1.77 GB |
| bfloat16 ends, 2.98 GB | float32 | 6.5 | 1.77 GB |
| 8-bit ends, 1.74 GB | float16 | 12.3 | 1.15 GB |
| 8-bit ends, 1.74 GB | float32 | 7.6 | 1.15 GB |

`results/bench-m5max-2026-12-16.txt` has the raw output. `bench/` has the kernel microbenchmarks that picked the
design: a first version that looked up precomputed sums of 8 signed inputs in a 256-entry table was capped by the
M5 Max's shared L2 cache and did not get faster with more cores (`bench/lilbit.c.v1-lut` is that version).

## About the model

The only public sub-1-bit LittleBit weights I could find are
[`LittleBitLLM/littlebit-qwen3-8b-0.55bpw`](https://huggingface.co/LittleBitLLM/littlebit-qwen3-8b-0.55bpw), an
independent community checkpoint (not from Samsung) trained for half an epoch, where the paper trains for five. Its
own model card reports WikiText-2 perplexity 24.5 against 9.7 for the original Qwen3-8B, and ARC-Challenge at chance.
It shows. It knows the capital of France, and it will also tell you that the largest planet in our solar system is
the Sun. lilbit only computes what the checkpoint says, so a better-trained checkpoint should give better text through the
same runtime; so far it has been checked against the reference on this one checkpoint.

## Use it

```
git clone https://github.com/lowattnspan/lilbit && cd lilbit && make
pip install -r requirements.txt
huggingface-cli download LittleBitLLM/littlebit-qwen3-8b-0.55bpw --local-dir models/littlebit-qwen3-8b-0.55bpw
python convert.py models/littlebit-qwen3-8b-0.55bpw models/qwen3-8b-0.55-q8ends.lbit --embed q8 --lm-head q8
./lilbit models/qwen3-8b-0.55-q8ends.lbit -p "The capital of France is" -n 64
./lilbit models/qwen3-8b-0.55-q8ends.lbit --chat -p "Write a haiku about a frog." -t 0.7
```

To check a conversion yourself: clone SamsungLabs/LittleBit next to it and run
`python check.py models/littlebit-qwen3-8b-0.55bpw models/qwen3-8b-0.55-q8ends.lbit --littlebit-src ../LittleBit`.

Options: `-n` tokens to generate, `-t` temperature (0 is greedy), `--top-p`, `--seed`, `--chat` (Qwen3 chat template,
thinking off), `--threads`, `--ctx`, `--exact`, `--print-ids`, `--dump-logits FILE`.

The C file builds on macOS and Linux. The fast kernels are for ARM (NEON, and half precision where the CPU has it,
which is every Apple Silicon Mac and recent phone); other CPUs get a plain C fallback that is correct but slow.

## Related work

Better Stack's short on LittleBit (November 2026) ended by saying the method needed a proper runtime. Since then:

- [luben93/littlebit-llamacpp](https://github.com/luben93/littlebit-llamacpp), [GeniusDevam/littlebit-gguf](https://github.com/GeniusDevam/littlebit-gguf),
  [ScarionWorkspace/littlebit-gguf](https://github.com/ScarionWorkspace/littlebit-gguf) and
  [Cybertiron/llama.cpp-littlebit](https://github.com/Cybertiron/llama.cpp-littlebit) run LittleBit models in llama.cpp
  (and Ollama) through its existing 1-bit `Q1_0` type, on CPU and GPU.
- [mlx-littlebit](https://pypi.org/project/mlx-littlebit/) runs them on Apple GPUs through MLX with a Metal kernel.
- [GopherLLM](https://github.com/SimonWaldherr/GopherLLM/blob/main/docs/littlebit.md) runs them in Go.

lilbit is not faster than those. Its point is size: the whole runtime, tokenizer included, is one file you can read.

## What is not done

Prompts run one token at a time, there is no Metal or CUDA kernel, the KV cache is float32, only Qwen3 and Qwen2-shaped
models convert, and biased LittleBit layers are refused. The pre-tokenizer treats every non-ASCII byte as a letter;
that matched Hugging Face on every test string here, but it is an approximation of the real pattern.

## Credit and licence

The method is Banseok Lee, Dongkyu Kim, Youngcheon You and Youngmin Kim's LittleBit and Banseok Lee and Youngmin Kim's
LittleBit-2 (Samsung Research). lilbit is an independent implementation and contains none of their code; `check.py`
imports their loader at run time only to compare against it. lilbit itself is MIT licensed. The LittleBit code and the
checkpoints made with it are CC BY-NC 4.0 (non-commercial), and the base model's licence also applies to its weights.
