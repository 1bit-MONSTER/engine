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

Image generation is in scope ([engine#3864](https://github.com/1bit-MONSTER/engine/issues/3864)) but the
pipeline is not in this tree yet. The planned surface is `1bit image` plus
`POST /v1/images/generations` on `serve`, loading the readable diffusers components in-process (no
Python at load, no container). The vendor `dd/` programs are not part of that path.

Existing image **input** for vision models is a different feature: `serve --mmproj`, see
[serve.md](serve.md#images---mmproj).
