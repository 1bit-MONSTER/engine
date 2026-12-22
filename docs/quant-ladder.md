<!--
Copyright 2026 bong-water-water-bong
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->
# The quantisation ladder: what a k-quant costs, and what 4 bits buy

Two ladders were built and measured on 2026-12-01, on one instrument, and both overturned the plan
they were built to test. On the dense qwen35 27B, **a plain `Q4_K_M` beats every NVFP4 rung on
quality, on bytes and on both speeds**: 0.020742 mean KLD against the best NVFP4 rung's 0.033189,
15.66 GiB against 27.57 GiB for that rung, and 12.54 tok/s decode against 5.48. On Inkling-2-Mini the
opposite shape appears: **8-bit experts are free, and the 4-bit attention and head cost 4.7x the KLD
for no measurable speed**. Ladder 3 was added on 2026-12-11 for a dense 4B served on both our routes,
to place 4 bits against the 95 % same-top-1 bar: **no arm below 6.58 bpw clears it**, so the GPU sweet
spot is `Q6_K`, not 4-bit.

The pages this extends are [nvfp4-recipe.md](nvfp4-recipe.md) (the recipe, the rotation data and the
general.file_type repair) and [models.md](models.md) (the rows the engine is checked against). Every
number below is a measurement on `strixhalo`, not an estimate; the commands are in the sections that
produced them, and the files behind the rows are kept in `/data/dev/cl-loom/ladder27/keep/`.

## The instrument

Both ladders were read the same way, because two ladders compared through different instruments are
two anecdotes.

**Quality — `llama-perplexity` KL divergence against the BF16 base logits.** One reference capture per
source file, then every candidate is scored against it in the same binary with the same flags:

    # once, from the BF16 source of the ladder
    llama-perplexity -m Qwen3.8-27B-BF16-merged.gguf -f wiki.test.raw -c 512 -b 2048 -ub 512 \
        -t 16 -ngl 0 --chunks 16 --kl-divergence-base base-bf16.kld

    # every rung, identical flags, CPU only
    llama-perplexity -m RUNG.gguf -f wiki.test.raw -c 512 -b 2048 -ub 512 -t 16 -ngl 0 \
        --chunks 16 --kl-divergence-base base-bf16.kld --kl-divergence

16 chunks of 512 tokens score **4,080 positions** — the base file holds 4,080 × 248,320 logits, i.e. the
whole vocabulary at every scored position; the corpus is `wiki.test.raw` (1,292,013 bytes). The
reference is `/data/dev/cl-loom/q27out/base-bf16.kld`,
captured from `/data/dev/cl-loom/q27bf16/Qwen3.8-27B-BF16-merged.gguf` (54,657,735,488 bytes,
`general.name = Qwen3.8-27B`). Every row ran on the `w536` build, `0.8.0-dev (build 2, commit
8a263c4fa)`, with `-ngl 0` so the number is the file's, not a kernel's.

**What the KLD cannot see.** `llama-perplexity` runs the base forward pass, and the MTP block
(`blk.64.*`) is not in it — the loader says so on every run: `model has unused tensor
blk.64.attn_q.weight ... ignoring`. A KLD row is therefore blind to the MTP block's precision, and a
change confined to `blk.64` must reproduce the parent row's KLD exactly. It does, and that identity is
used below as the check that the override touched nothing else.

**Speed — HRX, one job at a time.** `llama-bench -p 512 -n 8 -r 3 -ngl 99 -t 16` for prefill and a
short decode, and decode proper from `llama-server -ngl 99 -c 4096 -np 1 -fa on`: a fixed 461-token
prompt, 128 greedy tokens, 5 reps, **max of reps** reported (the box is shared, and load only ever
lowers a sample). The MTP arm is the same server with `--spec-type draft-mtp --spec-draft-n-max 3`,
and its acceptance is the server's own `draft acceptance = accepted / generated`. Each arm took the
box's GPU lock under `box-hold gpu`; the box is shared regardless, and a `1bit serve` lane came up
beside one run, which is why decode is quoted as max-of-reps and why **a decode difference under ~20 %
between two runs is not read as a property of the file**. KLD and acceptance are deterministic on this
harness (the same file reproduces both to the digit); the tok/s columns are the ones that move.

## Ladder 1 — Qwen3.8-27B (qwen35, dense, hybrid attention)

Built from the merged BF16 source with `llama-quantize`'s per-tensor overrides on the same quantizer
the recipe invokes, unrotated (rotation is a measured loss for NVFP4 on this model —
[nvfp4-recipe.md](nvfp4-recipe.md#what-rotation-does-per-format)). "attention" is the whole
attention side of a hybrid block, full attention and the GDN projections both:
`blk\.[0-9]+\.(attn|ssm)[a-z_0-9]*\.weight`.

| rung | mean KLD | top-1 | bytes | decode | +MTP | MTP acceptance |
| --- | --- | --- | --- | --- | --- | --- |
| all-NVFP4 (plain arm) | 0.050482 | 89.853 % | 14.63 GiB | 7.87 | 13.26 | 57.6 % (80/139) |
| +0.6 % island at F16 (`ssm_alpha/beta`, `attn_k`, `nextn.eh_proj`) | 0.050510 | 89.730 % | 14.86 GiB | ~same | — | — |
| head F16 | 0.049918 | 90.098 % | 16.03 GiB | 7.62 | 11.26 | 58.8 % (80/136) |
| embd F16 | 0.049740 | 90.098 % | 16.34 GiB | 7.92 | — | 53.8 % (78/145) |
| head+embd F16 | 0.049129 | 90.270 % | 17.74 GiB | — | — | — |
| attn F16 + head NVFP4 | 0.047086 | **88.922 %** (top-1 falls) | 24.16 GiB | 6.19 | 9.34 | 57.1 % (80/140) |
| attn F16, head Q6_K | 0.033971 | 91.005 % | 24.47 GiB | 6.38 | 13.23 | 76.5 % (88/115) |
| ZAYA-C5 shape (attn+head+embd F16) | 0.033189 | 91.789 % | 27.57 GiB | 5.48 | 9.54 | 71.1 % (86/121) |
| RCO `IQ3_S-mtp`, as shipped | 0.056881 | 89.461 % | 11.29 GiB | — | — | — |
| **`Q4_K_M` control (`llama-quantize`)** | **0.020742** | **93.627 %** | **15.66 GiB** | **12.54** | **19.83** | 37.9 % (67/177) |
| `Q4_K_M` + MTP `Q6_K` (candidate) | 0.020742 | 93.627 % | 15.73 GiB | 12.51 | 18.93 | 37.9 % (335/885) |
| `Q4_K_M` + MTP F16 (probe) | (blind to `blk.64`) | — | 16.20 GiB | — | 18.13 | 37.9 % (335/885) |
| `Q4_K_M` + head F16 + MTP `Q6_K` | 0.020352 | 93.554 % | 17.13 GiB | — | 16.81 | 48.7 % (375/770) |
| NVFP4 + loud-layer attn F16 (L0/1/2/59/60/63) | 0.046782 | 90.123 % | 15.54 GiB | 7.70 | 13.58 | 65.6 % (84/128) |

The `+MTP` columns were measured with an explicit `--spec-type draft-mtp --spec-draft-n-max 3`; that
explicit flag is unchanged by the v2026.52 own-MTP opt-in default (without `ONEBIT_DEFAULT_DRAFT=1` or
`--mtp`, `1bit serve` does not draft from a model's own head).

**Same-top-1 bar: 95 % against full precision** (owner, 2026-11-29: an advertised quant below it carries a warning).
Every rung in this table is below it, the shipping candidate `Q4_K_M` + MTP `Q6_K` included (93.627 %). The smallest
measured quant that clears it is Unsloth's `UD-Q4_K_M` (95.980 %, 15.43 GiB, smaller than the shipping file), on the
Unsloth Dynamic ladder of
[1bit-MONSTER/Qwen3.8-27B-Q4_K_M-MTP-Q6K-GGUF](https://huggingface.co/1bit-MONSTER/Qwen3.8-27B-Q4_K_M-MTP-Q6K-GGUF)'s
README; on the plain k-quant ladder it takes `Q5_K_M` + MTP `Q6_K` (95.833 %, 18.23 GiB).

### What the rows say

- **The precision ladder inside NVFP4 is flat where it matters and expensive where it works.** The
  0.6 % F16 island — the smallest change anyone would try — moves KLD by +0.000028, which is noise
  (the mean has a ±0.0007 standard error): it buys nothing. F16 head and embedding together cost 3.1 GiB
  and buy 0.0014. The only lever that moves the number is attention at F16, and it costs 9.83 GiB.
- **Attention at F16 makes top-1 worse before it makes KLD better.** With the head left at NVFP4
  (0.047086 / 88.922 %) the mean KLD improves while the top-1 agreement *falls* below the plain arm's
  89.853 %. A row picked on mean KLD alone would have shipped a model that agrees with the reference
  less often. Both columns have to be read.
- **`Q4_K_M` wins all three columns at once.** Better KLD than the most expensive NVFP4 rung
  (0.020742 against 0.033189), better top-1 (93.627 against 91.789), 15.66 GiB against 27.57 GiB, and
  faster on both arms — 12.54 tok/s decode against 5.48, 19.83 with MTP against 9.54. There is no
  trade to weigh here; the k-quant is ahead on every axis measured.

### The shipping candidate: `Q4_K_M` with the MTP block at `Q6_K`

The control had one known defect: `llama-quantize`'s `Q4_K_M` rule reaches `blk.64` (the nextn block,
one full attention+FFN layer) and leaves it at `Q4_K`, while the RCO allocation keeps `nextn.eh_proj`
at `Q6_K`. Its MTP acceptance, 37.9 %, sat well below the NVFP4 arms' ~58 %. The candidate pins every
quantizable tensor of that block to `Q6_K` — eight of them, since the seven norms in `blk.64` are F32
and never quantized:

    llama-quantize --tensor-type-file mtp-q6k.tensors \
        Qwen3.8-27B-BF16-merged.gguf q4km-mtp-q6k.gguf Q4_K_M 24

with one `name=q6_K` line per tensor: `blk.64.nextn.eh_proj`, `blk.64.attn_q`, `blk.64.attn_k`,
`blk.64.attn_v`, `blk.64.attn_output`, `blk.64.ffn_gate`, `blk.64.ffn_up`, `blk.64.ffn_down`. A
`--dry-run` first prints the eight `applying manual override: q4_K -> q6_K` lines and nothing else; the
written file's tensor table confirms eight `Q6_K` and seven `F32` in `blk.64`, and `quant size` moves
16,021.46 MiB → 16,102.67 MiB, **+81 MiB**.

**The quality half is exact.** KLD, median KLD and top-1 come back identical to the control's, digit
for digit — 0.020742 ± 0.000743, median 0.009345, 93.627 ± 0.382 % — because the MTP block is not in
the base forward pass. That is not a rounding coincidence: it is the instrument confirming the override
touched `blk.64` and only `blk.64`.

**The acceptance half did not come back.** The candidate drafts 67 of 177, 37.85 %, exactly the
control's count in every one of five reps. Two further probes were built to find out whether that is
the block's precision at all:

| `blk.64` type | decode +MTP | acceptance, 5 reps |
| --- | --- | --- |
| `Q4_K` (control) | 19.83 | 335/885 = 37.85 % |
| `Q6_K` (candidate) | 18.93 | 335/885 = 37.85 % |
| `F16` (probe, +0.47 GiB) | 18.13 | 335/885 = 37.85 % |

Three precisions spanning 4 to 16 bits, **not one of 885 draft tokens flips**, and the decode max moves
by less than the box's own spread. The MTP block's weight precision is not what set the control's
38 %, so the defect the candidate was built to fix does not exist in the form it was described. What
does move acceptance is the **head**, which the drafter shares: `Q4_K_M` with
`--output-tensor-type f16` and the same `Q6_K` MTP block reaches 48.7 % (375/770) and a different draft
count, for +1.4 GiB and KLD 0.020352 — a real lever, and still not worth 1.4 GiB to lose 2 tok/s.

The `Q4_K_M` control's 19.83 against the candidate's 18.93 is the box, not the file: identical drafts and
an identical accepted count (335/885) leave the same work per token, so that 4.5 % is co-tenant load —
which is why decode is quoted as a max and not read below ~20 %.

The honest reading of the acceptance column is therefore narrower than the ladder first assumed:
**acceptance tracks the (body, head) greedy trajectory pair, not the drafter's own block**, and rows
measured on different bodies cannot be compared on it. The NVFP4 arms' ~58 % and 76.5 % are facts
about those bodies' trajectories; they are not evidence that a better drafter block exists.

### The loud-layer rung

The atlas says weight SQNR does not rank per-layer KLD (Spearman −0.15) and that the ends of the stack
are loud while L9–L15 are quiet. So the attention-F16 rung was rebuilt with F16 on **six layers only**,
L0/L1/L2/L59/L60/L63 — 28 tensors, 0.91 GiB above the plain NVFP4 arm instead of r2d's 9.83 GiB:

    llama-quantize --tensor-type 'blk\.(0|1|2|59|60|63)\.(attn|ssm)[a-z_0-9]*\.weight=f16' \
        Qwen3.8-27B-BF16-merged.gguf r6-loudattnF16.gguf NVFP4 24

**The ends are louder per byte, and it still does not pay.** Six F16 layers buy 0.050482 → 0.046782
(22 % of what r2d's all-layer F16 bought) for 0.91 GiB (9 % of r2d's 9.83 GiB) — 2.4x the KLD
reduction per GiB that uniform attention-F16 gets, so the atlas's ranking holds: the ends carry more of
the error than the middle. But the absolute number is the one that ships, and at **15.54 GiB the r6 rung
is 2.26x worse than `Q4_K_M` at 15.66 GiB** (0.046782 against 0.020742), with a worse top-1 and no
speed advantage worth the trip (7.70 decode against 12.51). The quiet layers were not the problem; the
4-bit format was. Stopped here, as the brief allowed.

### The Loom card

The family's Loom card is
[1bit-MONSTER/Qwen3.8-27B-GGUF-loom](https://huggingface.co/1bit-MONSTER/Qwen3.8-27B-GGUF-loom) @ `4e402206`
(engine#3730), a `loom-card/3` package whose `model.json.lock` pins `unsloth/Qwen3.8-27B-GGUF` @ `4af51b35`,
`Qwen3.8-27B-UD-Q4_K_XL.gguf` (sha256 `2a5f3565f39c…`): the same model as this ladder, in another quant. It is
what the publishing gate's Loom box points at for the 27B GGUFs, in place of the `no-loom-yet: qwen35`
declaration they carried until 2026-12-05.

- **Gates, measured on the device** (strixhalo, Strix Halo, 2026-12-05 00:51–01:06Z): loom-benchmark `gates.sh`
  LEVEL=quick on the published package (programs sha256 `8c88fa5e…`, unchanged), loom-serve 0.3.0
  (hrx-system `e2c41a7`), llama.cpp ROCm b1395 as the reference. `spec`, `golden`, `compare`,
  `consistency`, `agent`, `agent_think_off`, `sampling`: **7/7 pass**. Context admission: 262,066 of
  262,144 tokens admitted. The card's `info.json` carries them per gate (source `machine-2`).
- **Speed** (the card's session, 2026-12-03, Loom vs llama.cpp on the same GGUF): decode 26.2 / 26.1 / 22.5
  tok/s at short / 2k / 32k (llama.cpp 21.7 / 21.3 / 20.1), prefill 1k 519 / 8k 542 / 32k 460 (287 / 294 /
  252), 4-stream 46.4 (39.5).
- **The footer it changes:** `1bit-MONSTER/Qwen3.8-27B-Q4_K_M-MTP-Q6K-GGUF` @ `820e1b4a` names the card in its
  gate line; `tools/hf_release_check.py` on that repo: licence, base_model, gguf, loom (nearest card
  `Qwen3.8-27B-GGUF-loom`), measured, sweet_spot all **pass**.

## Ladder 2 — Inkling-2-Mini (MXFP8 experts, looped blocks)

Same instrument, same reference-capture method, and the same 4,080 positions. Rungs differ only in
which component carries which format; the experts are MXFP8 throughout except where stated.

| rung | mean KLD | top-1 | x the knee |
| --- | --- | --- | --- |
| MXFP8 experts + F16 attention + F16 head | **0.004535** | **97.99 %** | 1.00 — the knee (reference card: 0.004571) |
| + MXFP8 attention | 0.006008 | — | 1.32x |
| + NVFP4 head, on top of that | 0.008317 | — | 1.83x |
| + NVFP4 attention | 0.018990 | — | 4.19x |
| shipped: MXFP8 + NVFP4 + NVFP4 | 0.021246 | — | 4.69x |

### What the rows say

- **The knee is at 8-bit experts with an F16 attention and head, and it is indistinguishable from the
  reference card** (0.004535 against 0.004571) — the ladder is anchored to a known-good number rather
  than to itself.
- **8-bit experts are free.** That is the rung the shipping card should sit on; nothing above it
  improves.
- **Every 4-bit component costs quality and buys no speed.** Each step multiplies the error — MXFP8
  attention 1.32x, the NVFP4 head a further 1.38x, NVFP4 attention a further 2.28x — and the shipped
  MXFP8+NVFP4+NVFP4 card reads 4.69x the knee. Decode is flat across all five rungs, because the
  harness arms are the same F16 layout, and the native byte difference between rungs is ≤ 9 %: what the
  4-bit components buy is nothing measurable, and what they cost is the KLD.

## Ladder 3 — Qwen3-4B (dense): where 4 bits sits against the 95 % bar

The same instrument, on a dense 4B model that is served on both the HRX and NPU routes; this one was
built to answer "is 3 / 3.5 bpw better than 4, and where is the GPU sweet spot" rather than to test a
format. Reference: `unsloth/Qwen3-4B-GGUF@22c9fc8a` `Qwen3-4B-BF16.gguf`, CPU `llama-perplexity
-c 512 -b 2048 -ub 512 -t 16 -ngl 0 --chunks 64 --kl-divergence-base` on
`/data/dev/cl-hf/zaya/wiki.test.raw` (1,290,590 B — the file the hw-gate base is made from), base
**PPL 13.9492**, 16,320 scored positions (not the 4,080 of Ladders 1–2). Note that with
`--kl-divergence-base` the reader uses the base file's chunk count (64) and ignores `--chunks`, so every
arm is scored on the same set. Arms are Unsloth's published files except `IQ3_S`, quantized here from
that BF16 with the repo's `imatrix_unsloth.dat`.

| arm | bpw | size GiB | mean KLD | same top-1 | PPL | pp512 t/s | tg128 t/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `UD-IQ2_M` | 3.05 | 1.43 | 0.571018 | 70.37 % | 18.11 | 51.2 | 44.3 |
| `UD-IQ3_XXS` | 3.33 | 1.56 | 0.350985 | 77.32 % | 15.84 | 306.1 | 36.0 |
| `IQ3_S` | 3.78 | 1.77 | 0.171203 | 83.78 % | 14.60 | 104.8 | 16.6 |
| `Q3_K_M` | 4.13 | 1.93 | 0.155402 | 84.75 % | 15.76 | 1001.7 | 58.2 |
| `IQ4_XS` | 4.52 | 2.11 | 0.065458 | 90.22 % | 14.94 | 1628.1 | 58.7 |
| `Q4_K_M` | 4.97 | 2.33 | 0.048628 | 91.19 % | 14.41 | 1952.0 | **69.8** |
| `Q5_K_M` | 5.75 | 2.69 | 0.017583 | 94.49 % | 14.05 | 1652.4 | 54.9 |
| `Q6_K` | 6.58 | 3.08 | 0.010423 | **95.91 %** | 14.05 | 1895.0 | 52.6 |
| `Q8_0` | 8.51 | 3.99 | 0.001664 | 98.32 % | 13.98 | 921.4 | 45.8 |

The crossing is the **`Q6_K` row at 6.58 bpw (95.91 %)**; `Q5_K_M` at 5.75 bpw is the last arm under
it (94.49 %), so the bar is bracketed by two measured arms, not inferred between 5.75 and 8.51.

`pp512`/`tg128` are `llama-bench -ngl 99 -p 512 -n 128 -r 3` on HRX, one box-hold ticket after a
warm-up pass. bpw is file bytes × 8 / 4,022,282,854; the large Qwen3 vocabulary pulls every rung above
its nominal format (and `UD` is Unsloth's dynamic mix, so the two lowest are 3.05/3.33, not 2.7/3.06).
**Do not read the two speed columns as a quant-format verdict.** Their spread between arms that differ
only in type is HRX kernel coverage, not bits: `Q3_K_M` 1,002 vs `IQ3_S` 105 pp512 (the IQ3 prefill
matcher is missing), and `Q6_K` 52.6 vs `Q4_K_M` 69.8 tg128 at 1.3x the bytes. On a shared box that
drifts (engine#4109), a decode gap under ~20 % is not a file property; only the same-session pairs here
are read.

### What the rows say

- **The 95 % same-top-1 bar is crossed only at `Q6_K`, 6.58 bpw (95.91 %).** `Q5_K_M` is 94.49 ± 0.18,
  `Q4_K_M` 91.19, `IQ4_XS` 90.22 — all below it. The Q8_0 ceiling is 98.32 %, so the bar is reachable;
  it is the 4-bit rungs that are not. On this dense 4B the page's bar (owner, 2026-11-29) is not a
  4-bit property: 4-bit lands 4–5 points under it.
- **The speed winner is not the quality winner.** `Q4_K_M` decodes fastest (69.8 tok/s) and is the
  best 4-bit row, but it misses the bar by 3.8 points; if the bar were 90 %, `Q4_K_M` would be the
  answer. `Q6_K` is the fastest arm that clears 95 % (52.6 tg / 1,895 pp), so it is the GPU sweet spot
  on this model and corpus.
- **Sub-4 bits is not close.** `IQ3_S` (3.78) 83.8 %, `UD-IQ3_XXS` (3.33) 77.3 %, `UD-IQ2_M` (3.05)
  70.4 % — each step down costs 6–13 points of top-1, not a point or two.
- **Speed here is kernel coverage, not bits.** `Q4_K_M`/`Q5_K_M`/`Q6_K`/`IQ4_XS`/`Q3_K_M` have full
  HRX prefill kernels (1,000–1,950 pp), while `IQ3_S` (105 pp) and `UD-IQ2_M` (51 pp) do not, and
  `IQ3_S` decodes at 16.6 tok/s. A smaller file is not automatically a faster arm on this route.
- **The NPU does not reverse it.** The 4-bit Q4NX `Qwen3-4B` pack decodes at 12.30 tok/s (3.29 GB →
  40.5 GB/s effective); a true 3.0/3.5 bpw pack would project to ~26.9/~23.0 tok/s at that bandwidth,
  but its quality is the 3.0–3.8 rows above (70–84 % top-1), far under 95 %. The bandwidth win is real
  and unusable at the same gate.

```sh
# one arm, same flags as the rows above (quality), then HRX speed
llama-perplexity -m ARM.gguf -f wiki.test.raw -c 512 -b 2048 -ub 512 -t 16 -ngl 0 \
    --chunks 64 --kl-divergence-base base-bf16-64x512.kld --kl-divergence
llama-bench -m ARM.gguf -ngl 99 -p 512 -n 128 -r 3 -t 16
```

Files kept: base `.kld` and per-arm logs on `strixhalo` under `/data/dev/st-bpw/` (the arms themselves
were deleted after measuring).

## Decisions

1. **The 27B ships as `Q4_K_M`, MTP block at `Q6_K`**: 0.020742 mean KLD, 93.627 % top-1, 15.73 GiB,
   12.51 tok/s plain and 18.93 with MTP (the identical-acceptance control run read 19.83 — same work
   per token, so the two are the same speed within the box's spread). It beats every NVFP4 rung on
   quality, bytes and both speeds, and the `Q6_K` MTP block is free of any measurable effect in either
   direction (KLD identical by construction, acceptance identical by measurement) — it is kept because
   it is the artifact that was measured end to end and it matches the RCO allocation's `nextn` type, not
   because it buys speed.
2. **NVFP4's value on this model family is on the native Loom kernels, not in ggml.** In ggml, on this
   family, a k-quant is strictly ahead. The NVFP4 ladder's real result is negative and stays written
   down: no per-component F16 island recovers the format's quality gap at a price that a k-quant does
   not beat.
3. **Inkling-2-Mini's shipping card comes off 4-bit attention and head**: 8-bit experts + F16
   attention + F16 head, 0.004535 / 97.99 % — the knee, and the rung the card should sit on instead of
   the shipped MXFP8+NVFP4+NVFP4 mixture at 4.69x its KLD.
4. **Acceptance is not a drafter-block metric.** Read it against the body and head it was measured
   with; do not carry a percentage between arms.
5. **Qwen3-4B: the 95 % sweet spot is `Q6_K`, not 4-bit.** `Q6_K` (6.58 bpw) is the fastest arm that
   clears 95 % same-top-1 (95.91 %, 52.6 tg); `Q4_K_M` is the fastest decode (69.8 tg) but 91.19 %.
   Nothing at 3–4 bpw is competitive (70–85 %), so the same gate that rejects the 27B's 4-bit rungs
   rejects 3/3.5 bpw on the NPU before its bandwidth advantage can be spent.

## What the recipe tool could not express

Every rung here had to be built by calling `llama-quantize` directly, with raw per-tensor overrides,
because `tools/nvfp4_recipe.py` cannot describe a mixed-precision file:

- **No per-tensor type passthrough.** `qargs` (tools/nvfp4_recipe.py:412-416) only ever gains
  `--pure`; there is no `--tensor-type`, `--tensor-type-file`, `--output-tensor-type` or
  `--token-embedding-type` on its command line, and `FORMATS[fmt]["quantize"]` is the only type it can
  print. `--pure` (tools/nvfp4_recipe.py:354-356) is the only control over the mix, and it forces one
  type everywhere — the opposite of what a ladder needs.
- **`post_check()` refuses any mixed file by construction.** It walks every foldable tensor and raises
  unless its type is the format's single type (tools/nvfp4_recipe.py:331-336), and it requires
  `general.file_type` to be that format's one ftype (tools/nvfp4_recipe.py:316-318). A file with 24
  layers at F16 and a head at `Q6_K` can never pass, so the tool would reject every rung in this page.
- **Provenance has no field for an override list.** The stamp records `quantize.flags` as one joined
  string, `tensors.quantized` as a count of target-format tensors, and `names_rotated`
  (tools/nvfp4_recipe.py:433-441). There is no per-tensor type map, so a mixed file's provenance could
  not say which tensor was pinned where — the one thing a mixed build needs to be reproducible.

What a mixed-precision recipe would need, in the order the ladder hit them: (a) a repeatable
`--tensor-type PATTERN=TYPE` and a `--tensor-type-file`, forwarded into `qargs`; (b) `post_check()`
taking an expected `{name: type}` map (or an explicit allow-list for tensors that are meant to differ)
instead of one type, and verifying each override actually landed — the quantizer already prints
`applying manual override: X -> Y` per tensor, which is a parseable check that the pattern matched what
the caller thought it did; (c) provenance carrying `quantize.tensor_types: [{pattern, type, matched}]`
plus a `tensors.types` histogram, with `general.file_type` documented as the *base* type that the
overrides sit on.
