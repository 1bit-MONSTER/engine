#!/usr/bin/env bash
# Copyright 2026 bong-water-water-bong
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# package-linux.sh <build> <out-dir> <version>
#
# Packs a build into <out-dir>/1bit-<version>-linux-x86_64.tar.zst: 1bit, and every backend the
# build has, at the same paths relative to 1bit as in the build tree, which is where 1bit looks
# once the build tree is gone (app/built_path.h). Each program and library finds its libraries
# beside itself ($ORIGIN). The NPU lane has no separate runtime library to ship: its runtime is
# compiled into 1bit (scripts/weekly.sh checks the package's runtime dependencies), and it carries
# the GGUF-on-NPU helper scripts (scripts/, tools/): public
# Apache-2.0 source, the one exception package_checks makes to the tarball's no-source rule.
# HRX still needs TheRock (/opt/rocm-therock) on the
# machine, as it does when built there. The engine's GPU route on AMD is HRX with HIP kernels: no ROCm
# backend, Metal, ZINC or CUDA. A build with ONEBIT_LLAMA_VULKAN_DL (the release's, engine#4980) also carries the
# ggml-vulkan module beside 1bit, for the Intel Arc route; it NEEDs the distribution's libvulkan.so.1 and the
# package never carries a Vulkan loader or driver. This tarball is not published on its own: weekly.sh
# unpacks it into the Lemonade + onebit package as 1bit/ (docs/releases.md).
set -euo pipefail

# usage(): the header comment as prose, anchored on the comment block rather than a line range -- two of these ranges had
# drifted past the end of their header and printed code to whoever asked for help (engine#2129).
usage() { awk 'NR>1 && /^#/ {sub(/^# ?/,""); print; next} NR>1 {exit}' "$0"; }

[ $# -ge 3 ] || { usage; exit 2; }
build=$(cd "$1" && pwd) out=$2 ver=$3
src=$(cd "$(dirname "$0")/.." && pwd)
name=1bit-$ver-linux-x86_64
stage=$(mktemp -d)/$name
trap 'rm -rf "$(dirname "$stage")"' EXIT
mkdir -p "$stage" "$out"

# shellcheck source=scripts/pack-elf.sh
. "$src/scripts/pack-elf.sh"

# <rel dir> <program ...>: the programs, and every shared library in that directory
put() {
    local rel=$1; shift
    [ -d "$build/$rel" ] || return 0
    mkdir -p "$stage/$rel"
    local f
    for f in "$@"; do [ -f "$build/$rel/$f" ] && cp -a "$build/$rel/$f" "$stage/$rel/"; done
    find "$build/$rel" -maxdepth 1 \( -name '*.so' -o -name '*.so.*' \) -exec cp -a {} "$stage/$rel/" \;
    echo "  $rel: $(ls "$stage/$rel" | wc -l) files"
}

cp -a "$build/1bit" "$stage/"
# engine#4452: `1bit serve` starts hrx-keepalive from beside itself for every HRX route (app/serve.cpp start_hrx_keepalive)
[ -f "$build/hrx-keepalive" ] && cp -a "$build/hrx-keepalive" "$stage/"
# P2 (owner 12-12 07:50): with GGML_BACKEND_DL -- the default now -- the binary carries NO backend, CPU included: every
# backend is a module it loads from beside itself. The build places them in <build>/ (copied there by CMakeLists.txt,
# libggml-hrx.so included: copy_ggml_modules runs after cmake/hrx.cmake so TARGET llama_hrx is known) and this is the step that puts them in the tarball
# at the same path relative to 1bit, which is where app/built_path.h and ggml's loader look once the build tree is gone.
# Omitting them would ship a binary that starts with "no backends are loaded" -- and pack-check.sh would still pass,
# because it checks the ELF's own dependencies, not the modules. Every name of the chain is copied (libggml-base.so ->
# .so.0 -> .so.0.28.0): a *.so-only glob staged a dangling symlink (measured 12-17, DL=ON stage).
for so in "$build"/libggml-*.so*; do
    [ -f "$so" ] || continue
    cp -a "$so" "$stage/"
done
put hrx/llama/bin llama-server llama-bench llama-perplexity
# pyxrt for 1bit OS (docs/npu-iron-air.md): AMD's mlir-aie / IRON and mlir-air Python host code on the NPU runtime,
# python/pyxrt.<abi>.so, when the build made it (ONEBIT_NPU with the runtime's sources and pybind11)
put python

# the sealed NPU kernel sets (scripts/weekly.sh, WEEKLY_NPU_KERNELS): encrypted artifacts, packed
# beside 1bit in npu/kernels, where it looks for them
# Only the artifact surface is shipped: the set's signed manifest, layout.json when the scheme has one, and its
# kernels (<set>/layer1_*/layer1.elf sealed, or <set>/<id>/layer1.elf with a signed manifest). The set directory also holds layer1.work/ (plaintext MLIR, object files,
# intermediate ELFs) because that is where it was built; copying the tree would ship the kernel
# method and feed those static ELFs to patchelf. package_checks asserts this allowlist on the
# tarball.
# The manifest (engine #574) is what makes a set provably ours: manifest.json lists every file the
# set ships with the sha256 of its ciphertext, manifest.sig is Ed25519 over those bytes by the
# release signing key (tools/seal_manifest.py write, on the release machine). A set without one is
# not packed at all - shipping it would put kernels in the tarball that nothing can tell from a set
# somebody else re-sealed.
if [ -d "$build/npu/kernels" ]; then
    mkdir -p "$stage/npu/kernels"
    # Two schemes ship (tools/npu_set_scheme.py owns the difference): the older sealed one, whose kernels are
    # 1BPKCRYP ciphertext at <set>/layer1_*/layer1.elf with a format-1 manifest.json, and the newer one, plain ELFs at
    # <set>/<id>/layer1.elf carrying a signed manifest (`manifest`, first line npumanifest 2, plus manifest.sig). Both
    # are staged by the tool, which copies exactly what the scheme ships and nothing else -- the set directory also
    # holds build products, and shipping those would carry the kernel method.
    for set in "$build"/npu/kernels/*/; do
        setname=$(basename "$set")   # not $name: that is the package name tar uses below
        # A set is recognised by its signed manifest, not by layout.json: the signed-manifest scheme ships no
        # layout.json, and gating on it here shipped a package with zero kernel sets while reporting success.
        if [ ! -f "$set/manifest" ] && [ ! -f "$set/manifest.json" ] && [ ! -f "$set/layout.json" ]; then continue; fi
        python3 "$src/tools/npu_set_scheme.py" stage "$set" "$stage/npu/kernels/$setname" || {
            echo "set $setname: no signed manifest (or no readable scheme), so it cannot be packed"; exit 1; }
    done
    # the manifest has to describe the bytes that were just staged, not the ones in the build tree:
    # check the staged copy, which is what the tarball carries. With the release public key in
    # ONEBIT_SEAL_PUB the signature is verified too; without it the digests are all a package can say.
    command -v python3 >/dev/null 2>&1 || { echo "no python3: the sealed sets' manifests cannot be verified (tools/seal_manifest.py)"; exit 1; }
    # The staged copy is what the tarball carries, so that is what is checked. A sealed set is verified through
    # tools/seal_manifest.py (signature included, when the release public key is here); a npumanifest 2 set is checked
    # for its digests AND its signature against the pinned release key (config/npu-release-key.config).
    for set in "$stage"/npu/kernels/*/; do
        scheme=$(python3 "$src/tools/npu_set_scheme.py" detect "$set")
        if [ "$scheme" = sealed1 ] && [ -n "${ONEBIT_SEAL_PUB:-}" ]; then
            python3 "$src/tools/seal_manifest.py" verify "$set" --pub "$ONEBIT_SEAL_PUB" || exit 1
        elif [ "$scheme" = sealed1 ]; then
            python3 "$src/tools/seal_manifest.py" check "$set" || exit 1
        elif [ "${ONEBIT_NPU_SETS_ANY_KEY:-0}" = 1 ]; then
            # a dev package with locally built or old-key sets: digests only, and it says so
            echo "  WARNING: ONEBIT_NPU_SETS_ANY_KEY=1 - $(basename "$set") is NOT checked against the release key (not a release)"
            python3 "$src/tools/npu_set_scheme.py" check "$set" || exit 1
        else
            # the release key pinned in config/npu-release-key.config (release-v3 since 2026-12-06; npu-v2 is retired):
            # the signature the engine verifies at load is verified here, so a set signed by any other key fails the
            # package rather than a user's first load
            python3 "$src/tools/npu_set_scheme.py" check "$set" --release-key || exit 1
        fi
    done
    # engine#3863: the payload must carry every Q4NX shape the release set list names. This runs on the
    # staged copy (what the tarball carries), so a payload assembled from an older/local build cannot
    # silently omit a set the release builds (the v2026.50 1.7B loss).
    python3 "$src/tools/q4nx_coverage.py" --kernels "$stage/npu/kernels" \
        --release-sets "$src/config/npu-release-sets.config" || {
        echo "npu/kernels: the staged payload is missing a release Q4NX set from config/npu-release-sets.config"; exit 1; }
    echo "  npu/kernels: $(ls "$stage/npu/kernels" | wc -l) sets, $(find "$stage/npu/kernels" -name layer1.elf | wc -l) kernels, $(find "$stage/npu/kernels" -name manifest.json -o -name manifest -type f | wc -l) signed manifests"
fi

# The NPU lane's GGUF path runs public helper scripts (the repack, its declared-scale guard and the
# lane packer). 1bit looks for them beside itself (app/built_path.h, packaged_path), so they ship at
# the same relative path a build tree has them. They are Apache-2.0 and already published in this
# repository -- the tarball still carries no source of a private component.
if [ -d "$build/npu" ]; then
    mkdir -p "$stage/scripts" "$stage/tools"
    cp "$src/scripts/repack_gguf.py" "$src/scripts/check_repack_config.py" "$stage/scripts/"
    cp "$src/tools/gguf_to_q4nx.py" "$stage/tools/"
    echo "  scripts, tools: the GGUF-on-NPU helpers ($(ls "$stage/scripts" "$stage/tools" | wc -l) files)"
fi

# Everything staged has to come from the build being packaged. This compares bytes with the same path under the
# build, so it runs before pack_localize: localization rewrites every RUNPATH (and adds libomp.so, which the build
# does not have), after which nothing would match.
provenance_bad=$(pack_require_provenance "$stage" "$build" || true)
[ -z "$provenance_bad" ] || { echo "files that did not come from this build:"; echo "$provenance_bad"; exit 1; }

# Every program and library finds its libraries beside itself (scripts/pack-elf.sh): a library it
# loads from elsewhere in the build tree (HRX's libhrx, libloomc) or LLVM's OpenMP runtime
# (libomp.so, which ggml's CPU code links when TheRock's amdclang builds llama.cpp) is copied beside
# it; every RUNPATH becomes $ORIGIN alone (engine#3287: the SDK entries named build-host-only dirs).
pack_localize "$stage" "$build"
# pack_localize gives every program and library $ORIGIN. A non-DL 1bit links no build library, so its rpath is dropped
# as before; a DL one (GGML_BACKEND_DL=ON) NEEDs the fork's shared libllama.so.0 / libggml.so.0 / libggml-base.so.0,
# which pack_localize copied beside it from <build>/bin, so it keeps $ORIGIN.
if grep -q '^GGML_BACKEND_DL:BOOL=ON' "$build/CMakeCache.txt" 2>/dev/null; then
    patchelf --set-rpath '$ORIGIN' "$stage/1bit"
else
    patchelf --remove-rpath "$stage/1bit"
fi

# every program the release promises has to load from the package; one that does not is a build problem, not
# something to drop silently (the 2026-10-23 rc shipped llama-perplexity without its implementation library)
tools_bad=""
tools_bad+=$(pack_require_tools "$stage" hrx/llama/bin llama-server llama-bench llama-perplexity || true)
# DwarfStar's ds4 tools are gone with the backend (owner 2026-11-01, removed 2026-11-02): the release ships the
# HRX llama-server and the NPU runtime only, so there is nothing conditional left to require here.
[ -z "$tools_bad" ] || { echo "shipped tools that cannot load:"; echo "$tools_bad"; exit 1; }

# anything else that cannot load leaves the package rather than shipping broken
pack_prune_unloadable "$stage"

# engine#4980: a build configured for the ggml-vulkan module must ship it beside 1bit -- the Intel Arc route #4991 earned
# is otherwise a route no install can take, and nothing else would notice (1bit starts fine without it). Asserted after
# the prune, which would have dropped it silently had its NEEDED not resolved. The module talks to the distribution's
# Vulkan loader, so the package must carry NO loader or ICD of its own: a bundled libvulkan would not find the system's
# Mesa drivers, and a bundled driver would shadow them.
vk_bad=$(pack_vulkan_module "$stage" "$build" || true)
[ -z "$vk_bad" ] || { echo "the ggml-vulkan module:"; echo "$vk_bad"; exit 1; }
[ -f "$stage/libggml-vulkan.so" ] && echo "  ggml-vulkan: module beside 1bit, NEEDs the system libvulkan.so.1 only"

# symbol tables and debug info out of every program and library: the release ships compiled code
# only (docs/releases.md, "Private components"); the dynamic symbols they link by stay
pack_strip "$stage"

# nothing may still point into the build machine's home, carry the compiler's identification, or load
# through an absolute RUNPATH
bad=$(pack_build_rpaths "$stage" "$build")
[ -z "$bad" ] || { echo "RPATH into the build machine left:"; echo "$bad"; exit 1; }
hygiene=$(pack_artifact_hygiene "$stage")
[ -z "$hygiene" ] || { echo "artifact hygiene:"; echo "$hygiene"; exit 1; }

# engine #1411: the HSA runtime set ships beside the backend, because the backend opens it BY NAME at run
# time (ggml-hrx-dmabuf.cpp:29, dlopen("libhsa-runtime64.so.1")) and the runtime opens the aqlprofile agent
# the same way - so ldd sees none of it and a payload without the set resolves it from wherever the machine
# happens to have one. That is what the c22 install does: 64 files mapped out of a builder's /work-c22
# toolchain, which nobody would keep. The set is TheRock's, taken from the toolchain THIS build used, and
# staged last so it lands as built (scripts/pack-elf.sh has already localized and stripped ours by now, and
# NOTICE-BINARY promises these unmodified).
# Staging it here rather than in mk-plugin-package.sh is what makes both payloads self-contained: the engine
# package does its own overlay, and the Lemonade + onebit package carries this tarball as 1bit/.
if [ -f "$stage/hrx/llama/bin/llama-server" ]; then
    tc=$(sed -n 's/^ONEBIT_HRX_TOOLCHAIN[^=]*=//p' "$build/CMakeCache.txt" 2>/dev/null | head -1)
    [ -n "$tc" ] || { echo "no ONEBIT_HRX_TOOLCHAIN in $build/CMakeCache.txt: the HSA runtime set cannot be staged beside the backend (engine #1411)" >&2; exit 1; }
    core=$(ls -d "$tc"/lib/python3*/site-packages/_rocm_sdk_core/lib 2>/dev/null | head -1)
    [ -n "$core" ] || { echo "no _rocm_sdk_core/lib under $tc (ONEBIT_HRX_TOOLCHAIN): the HSA runtime set cannot be staged (engine #1411)" >&2; exit 1; }
    # The set is the transitive NEEDED closure of the three roots, not every file in rocm_sysdeps/lib: the
    # runtime links what it needs (elf, drm, drm_amdgpu, numa, z, zstd, bz2, liblzma, the profiling shim),
    # and the toolchain's directory also holds libraries nothing here opens. Copying the closure keeps the
    # payload to the set the owner named and keeps it self-maintaining - the same rule mk-plugin-package.sh
    # applies to the engine package, and ldd is the arbiter in both.
    rt=0
    search=$core:$core/rocm_sysdeps/lib
    for root in libhsa-runtime64.so.1 libhsa-amd-aqlprofile64.so.1 librocprofiler-register.so.0; do
        f=$(ls "$core"/$root 2>/dev/null | head -1)
        [ -n "$f" ] || { echo "the toolchain at $tc has no $root: the HRX backend opens it by name at run time, so the payload would resolve one from outside the install (engine #1411)" >&2; exit 1; }
        install -m 0644 "$f" "$stage/hrx/llama/bin/$root"
        rt=$((rt + 1))
        while IFS= read -r so; do
            case "$so" in /lib/*|/lib64/*|/usr/lib/*|/usr/lib64/*) continue ;; esac  # the distro's own
            [ -f "$stage/hrx/llama/bin/$(basename "$so")" ] && continue
            install -m 0644 "$so" "$stage/hrx/llama/bin/$(basename "$so")"
            rt=$((rt + 1))
        done < <(LD_LIBRARY_PATH=$search ldd "$f" 2>/dev/null | awk '/=> \// {print $3}' | sort -u)
    done
    # TheRock links the set with RPATHs into its own pip tree ($ORIGIN/../../_rocm_sdk_core/lib/llvm/lib, ...), which
    # the payload does not have, and the release check's payload-runpath row refuses anything but $ORIGIN (engine#3287: a
    # cut packaged from the pinned toolchain failed it on all 11 files of the set). The set sits flat in this one directory
    # beside the backend, which pack_localize already gave $ORIGIN, so this changes only the set's dynamic sections.
    # Measured 2026-11-22: the result is byte-for-byte what the tested c35 payload shipped (libhsa-runtime64.so.1 sha256
    # f5462dc3..., from the pin's 21a66824...), every one of the 11 files.
    n_origin=$(pack_origin_rpath "$stage/hrx/llama/bin") || exit 1
    missing_set=$(LD_LIBRARY_PATH=$stage/hrx/llama/bin ldd "$stage/hrx/llama/bin/libhsa-runtime64.so.1" 2>/dev/null | awk '/not found/ {print $1}' | tr '\n' ' ')
    [ -z "${missing_set// /}" ] || { echo "the staged HSA runtime still needs $missing_set beside it (engine #1411)" >&2; exit 1; }
    echo "  hrx/llama/bin: + the HSA runtime set ($rt files: the runtime, its aqlprofile agent, the profiling shim and rocm_sysdeps; $n_origin RUNPATH(s) set to \$ORIGIN)"
fi

# The Loom tools beside 1bit (owner 2026-12-06: "we should have all the loom tools for it to work installed along side"):
# loom/loom-serve (+ its two libraries) from the hrx-loom wheel config/loom.config pins, and loom/loom-fetch, hrx-loom's
# fetcher on the system python3 with its `hf` extra from the wheels config/loom-tools.config pins (loom/python/, no system
# Python package used). Without them every route in config/loom-routes.json took the llama.cpp route on a packaged
# install (route smoke, 6 Dec). Staged after the ELF passes above: these are the wheels' files, byte for byte, as the
# pins name them (loom-serve is checked against loom_serve_sha256), and stage-loom-tools.sh fails the package unless
# `env -i loom-serve --version` and `env -i loom-fetch --version` run. ONEBIT_LOOM_WHEELS=<dir> supplies the wheels
# without a download.
sh "$src/scripts/stage-loom-tools.sh" "$stage/loom" || { echo "the Loom tools could not be staged (scripts/stage-loom-tools.sh)" >&2; exit 1; }
for t in loom-serve loom-fetch; do [ -x "$stage/loom/$t" ] || { echo "no loom/$t in the package" >&2; exit 1; }; done
echo "  loom: loom-serve + loom-fetch ($(find "$stage/loom" -type f | wc -l) files, $(du -sh "$stage/loom" | cut -f1))"

cp "$src/LICENSE" "$src/NOTICE" "$src/LICENSE-BINARY" "$src/NOTICE-BINARY" "$stage/"
# the Loom route table the binary compiles in (CMakeLists.txt reads the same file), so the release check can test every
# route on the image: its card is there, and its model plans loom-serve (engine#3618)
mkdir -p "$stage/config" && cp "$src/config/loom-routes.json" "$stage/config/"
# the stock Lemonade PPA's lemond (Ubuntu 26.04) runs our HRX llama-server through lemonade-hrx
# (docs/lemonade.md, "Ubuntu 26.04: the PPA's lemond"); install-lemonade-ppa.sh wires its drop-in
if [ -x "$stage/hrx/llama/bin/llama-server" ]; then
    cp "$src/scripts/lemonade-hrx" "$src/scripts/install-lemonade-ppa.sh" "$stage/"
    mkdir -p "$stage/lemonade"
    cp "$src/config/lemonade/1bit-hrx.conf" "$stage/lemonade/"
fi
cat > "$stage/README.txt" <<EOF
1bit engine $ver for Linux x86_64 (Strix Halo / Ryzen AI): https://1bit.gg/

  ./1bit serve -m model.gguf --port 8000      (--device auto: HRX0, an Intel Arc GPU through the Vulkan
                                               module (needs libvulkan1 + Mesa), else the CPU; a model with a Loom route
                                               runs on loom/loom-serve, its card fetched on first use by
                                               loom/loom-fetch, which needs python3 >= 3.12)
$( [ -d "$stage/npu/kernels" ] && printf '  ./1bit serve -m <Qwen3 NPU model dir> --port 8000   (the 1bit NPU engine, XDNA 2 NPU)\n  ./1bit serve -m model.gguf --device npu --port 8000  (a GGUF repacked for the NPU: needs python3\n                                                       with numpy and gguf, and the Q4NX converter\n                                                       in ONEBIT_Q4NX_CONVERTER or ~/np-model-generic)\n' )

Ubuntu 26.04 with the Lemonade PPA's lemond: sudo ./install-lemonade-ppa.sh
  (installs to /opt/1bit; lemond's HRX recipe then runs this llama-server)

Keep the directory layout: 1bit finds its backends beside itself.
HRX needs TheRock in /opt/rocm-therock; the NPU needs the amdxdna
kernel driver. Docs: https://1bit.gg/  Code: https://github.com/1bit-MONSTER/engine
EOF
# A file mode in a release artifact is the packer's decision (engine#1352).  This runs LAST, after every staging line
# above, because the licence/notice files and the Lemonade drop-in are staged just before it -- normalising earlier
# would leave the check green while the next copy slipped an 0664 back in.  Asserted rather than assumed: a file that
# is still group- or other-writable here fails the package instead of shipping.
pack_normalise_modes "$stage"
modes_bad=$(pack_writable_files "$stage")
[ -z "$modes_bad" ] || { echo "files still group/ or other-writable after normalising:"; echo "$modes_bad"; exit 1; }

tar -C "$(dirname "$stage")" -cf - "$name" | zstd -q -T4 -19 -o "$out/$name.tar.zst"
ls -la "$out/$name.tar.zst"
