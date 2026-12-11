// Copyright 2026 bong-water-water-bong
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// The PNG encoder `1bit image` writes with (engine#3864). stable-diffusion.cpp builds its copy with
// STB_IMAGE_WRITE_STATIC, so its symbols are TU-local; this is the engine's one exported instantiation
// of the same public-domain header (stb_image_write v1.16, nothings/stb, shipped by that submodule).
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
