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
# Image packs and generation

AMD publishes text-to-image models as Ryzen AI NPU packs (`*-amdnpu`, `*_m1.0_npu`). This page covers
what those repositories contain, what `1bit image-info` reports, and the state of image generation in
the engine.

## What a pack contains

They are diffusers trees. The **text encoder is readable** — `text_encoder/model.safetensors` and/or
`text_encoder/text_encoder.onnx`. The **UNet, VAE and (for FLUX/SD3) transformer are not**: their
weights sit inside the vendor's compiled programs, `dd/*.fconst` + `.ctrlpkt` + `.super` + `.state`
(`-amdnpu`), or `.xar` + `.meta` (`_m1.0_npu`). Those programs run on AMD's VitisAI/RyzenAI execution
provider, which is Windows-only; the engine does not load them and will not.

Upscaler packs (`realesrgan-*`, `sesr-m7-*`) are the exception: their `onnx-models/*.onnx` is the whole
model and is readable.

So a pack contributes its tokenizer, scheduler and text encoder. The image model itself has to come from
the same model's upstream diffusers repository (`stabilityai/sd-turbo`, `stable-diffusion-v1-5/...`,
`stabilityai/stable-diffusion-xl-base-1.0`, ...), whose `unet/` and `vae/` (or `transformer/` and
`vae_decoder/`) are ordinary safetensors. Pointing at the upstream directory is the supported route;
the vendor `dd/` files are never executed. Some upstream repositories are gated on the Hub; accept
their licence before fetching.

## `1bit image-info`

```console
$ 1bit image-info sd-turbo-amdnpu
1bit image-info: sd-turbo-amdnpu
  family: SD 2.1 / SD-Turbo  (unet.cross_attention_dim=1024, text hidden 1024)
  prompt-to-image: yes
  can generate from this directory: no  (readable weights needed for: unet/transformer vae_decoder)
  components:
    text_encoder      readable  2 readable, 0 dd  2.72 GB / 0.00 GB
    unet              dd-only  0 readable, 7 dd  0.00 GB / 1.04 GB
    vae_decoder       dd-only  0 readable, 7 dd  0.00 GB / 0.09 GB
  readable tensor tables:
    text_encoder/model.safetensors: 372 tensors, 1361551360 bytes, F32=372
  vendor-compiled: 1.13 GB the image model is inside dd/ programs, not in a form this engine opens
  fetch: stabilityai/sd-turbo (its unet/, vae/ or transformer/, vae_decoder/)
  the pack's own text encoder, tokenizer/ and scheduler/ are readable and are what a pack can contribute
```

The command is structure + `config.json` + safetensors headers only: no device, no tensor decoded, no
network, no weights fetched. When the directory name does not identify the model it says so instead of
guessing; the family and geometry still come from the configs. It exits 0 for an image pack (including one that still needs upstream
weights), 1 for a directory that is not an image model, and 2 for a usage error. It recognises the flat
diffusers layout, the SD3.5 `common/` + `normal/` layout, FLUX's `text_encoder_3_gptq_v2/` /
`text_encoder_3_int4/`, the `dd/` and `.xar`+`.meta` vendor shapes, and an `onnx-models/` upscaler.

## Generation

`1bit image` generates one image in-process from readable weights. The compute is
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) (MIT, ggml), built into `onebit`
by `-DONEBIT_SD=ON` (the default when `third_party/stable-diffusion.cpp` is checked out recursively);
`serve`'s `POST /v1/images/generations` is the next slice.

**Build note (`ONEBIT_SD=ON` + `ONEBIT_LLAMA_INPROC=ON`):** stable-diffusion.cpp compiles its own
target with `-DGGML_MAX_NAME=160` (`third_party/stable-diffusion.cpp/CMakeLists.txt:385`), while the
fork's ggml headers default `GGML_MAX_NAME` to `64` on pins before fork PR
[#733](https://github.com/1bit-MONSTER/llama.cpp/pull/733). Because the image and in-process llama
routes share one `struct ggml_tensor`, both sides must use the same value; the build now sets
`GGML_MAX_NAME=160` for the whole tree when both options are on, so a source build works out of the box.
Without a matching value SD generation aborts in `ggml binary-ops` at
`GGML_ASSERT(nb0 == sizeof(dst_t))` (engine#3864).

```console
$ 1bit image stabilityai/sd-turbo -p "a lovely cat" --steps 1 --cfg 1.0 --seed 42 -o cat.png
1bit image: stabilityai/sd-turbo 512x512, 1 step, seed 42 -> cat.png (635010 B)
1bit image: ctx create 0.2 ms, generate 29970.0 ms (in-process, CPU)
```

`<model>` is a full upstream diffusers directory (`unet/`, `vae_decoder/`, `text_encoder/`) or one
`.safetensors`/`.ckpt` checkpoint whose weights are readable. A vendor pack whose UNet/VAE are `dd/`
programs is refused before the library sees it, with the upstream repository and the missing
components named — `1bit image-info <dir>` is the command that explains a pack.

`--pack <vendor dir>` assembles the pack and the upstream model in one run: the pack's readable text
encoder is used with `<model>`'s UNet/VAE, which is exactly what a pack can contribute. The CLIP
tokenizer is built into the library (the pack's vocabulary is the same), so no Python and no external
tokenizer are involved.

```console
$ 1bit image sd-turbo-upstream --pack sd-turbo-amdnpu -p "a lovely cat" \
    --steps 1 --cfg 1.0 --seed 42 -o pack-cat.png
```

If the pack's text encoder is ONNX-only, `--pack` refuses by name rather than silently using the
upstream text encoder. `--size` (64..4096; use multiples of 8 so the latent grid is not rounded), `--steps`, `--seed`,
`--cfg` (finite, in (0, 100]), `--method`, `--scheduler`, `--backend` and `--threads` are passed
through; the same seed produces byte-identical pixels.

### The OpenAI route

The same model is served by the same `1bit serve` command when `-m` is an image directory; `serve`
recognises it before the LLM route and answers `/health`, `/v1/models` and
`POST /v1/images/generations` in this process. `--pack` works here too.

```console
$ 1bit serve -m sd-turbo-upstream --pack sd-turbo-amdnpu --port 8000
1bit image-serve: sd-turbo-upstream on http://127.0.0.1:8000 (in-process, images only)

$ curl -s localhost:8000/v1/images/generations -H 'content-type: application/json' \
    -d '{"prompt":"a lovely cat","size":"512x512","steps":1,"seed":42,"cfg_scale":1.0}' \
  | python3 -c 'import json,sys,base64; open("cat.png","wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

The body takes `prompt` (required), `n` (only 1), `size` (`WxH`), `steps` (default 1), `seed`
(default 42), `cfg_scale` (default 1.0) and `response_format` (only `b64_json`; there is no URL
store). One generation runs at a time behind a mutex, the model is fixed at startup, and a request
without an image lane in the build is a JSON 500 with that reason. `model` in the body is
informational, as `serve` holds one model.

Measured through the route on this box, CPU only: the real pack text encoder + upstream UNet/VAE,
1 step, 512x512, seed 42 -> **42.1 s** round trip, 635,233 B PNG, decoded RGB sha256
`78ce32c9…7a5b` — identical to the in-process `1bit image` run of the same assembly.

Without the submodule the command is still there and says `this build has no image lane
(ONEBIT_SD=OFF)`, so a tree that never initialised it builds and tests exactly as before.

Measured on this box, CPU only (no GPU/NPU, so no device hold): SD-Turbo, 1 step, 512x512, 32 threads —
**29.97 s** (text encode 3.96 s, Euler-a step 9.24 s, VAE decode 12.22 s), then 33.62 s on a second run;
both runs produced the same 635,010 B PNG. The vendor `dd/` programs are not part of this path.

### The GPU

`-DONEBIT_SD_HIP=ON` builds stable-diffusion.cpp's ggml-hip as well, so the same command runs on the
GPU with the build's auto-selected backend (`--backend cpu` or `--backend ROCm0` overrides it). It is
off by default; a CPU build and CI do not need ROCm. On this box the HIP build needs the TheRock
toolchain explicitly:

```console
$ cmake -B build-hip -DONEBIT_SD_HIP=ON \
    -DCMAKE_HIP_COMPILER=/opt/rocm-therock/bin/amdclang++ \
    -Dhip_DIR=<therock>/.../_rocm_sdk_devel/lib/cmake/hip \
    -DAMDDeviceLibs_DIR=<therock>/.../_rocm_sdk_devel/lib/cmake/AMDDeviceLibs \
    -DCMAKE_PREFIX_PATH="<therock>/.../_rocm_sdk_devel/lib/cmake;/opt/rocm-therock" \
    -DGPU_TARGETS=gfx1151
```

Measured with `box-hold gpu`, same pack assembly, 1 step, 512x512, seed 42: **generate 1.97 s / 2.80 s**
in-process on two runs (Euler-a step 318 ms, VAE decode 0.99 s) against **11.9 s on an idle box to 43.7 s at load ~60**
for the same assembly on CPU. The
GPU image is not byte-identical (different kernels and attention path), so the gate is the issue's
PSNR/correlation against the CPU reference: **PSNR 48.16 dB, corr 0.999625**, mean |Δ| 0.51/255.

Existing image **input** for vision models is a different feature: `serve --mmproj`, see
[serve.md](serve.md#images---mmproj).
