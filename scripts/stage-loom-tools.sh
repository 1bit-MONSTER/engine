#!/bin/sh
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
# stage-loom-tools.sh <loom dir> [--wheel FILE] [--wheels DIR] [--no-smoke]
#
# The Loom tools a 1bit package ships beside `1bit` (owner 2026-12-06: "we should have all the loom tools for it to work
# installed along side"), into <loom dir> (the package's or the 1bit OS payload's loom/):
#
#   loom-serve, libiree.so, libloomc.so   from the hrx-loom wheel config/loom.config pins (wheel=, wheel_sha256=), the
#                                         binary checked against loom_serve_sha256= (what `1bit serve` launches)
#   loom-fetch                            a launcher for hrx-loom's own fetcher (loom.model.fetch_main) that runs the
#                                         system python3 (>= 3.12) with -I -S -B, so NO system Python package is used
#                                         and no bytecode is written:
#                                         it imports only <loom dir>/python/
#   python/                               hrx-loom's Python package and its `hf` extra, unpacked from the wheels
#                                         config/loom-tools.config pins (sha256 + size each; nothing else is installed)
#   LICENSE                               hrx-loom's licence (Apache-2.0 WITH LLVM-exception)
#   licenses/<dist>/...                   every bundled wheel's own licence files; licenses/WHEELS = the pinned set
#
# Every wheel comes from --wheels DIR (or ONEBIT_LOOM_WHEELS) when it is there, else from PyPI, and is refused unless it
# is the pinned file. --wheel FILE names the hrx-loom wheel itself. Nothing is fetched at run time.
# --no-smoke skips the final `env -i loom-serve --version` / `env -i loom-fetch --version` (a build host without the
# target's python3 or glibc); without it a tool that does not run fails the staging.
# ONEBIT_LOOM_PIN=<file>, ONEBIT_LOOM_TOOLS_LOCK=<file> read other pin files (the tests).
# Exit: 0 staged, 1 usage, 2 refused (download failed, a wheel or binary not its pin, a tool that does not run).
set -eu
umask 022
prog=$(basename "$0")
here=$(cd "$(dirname "$0")" && pwd)
pin=${ONEBIT_LOOM_PIN:-$here/../config/loom.config}
lock=${ONEBIT_LOOM_TOOLS_LOCK:-$here/../config/loom-tools.config}
die() { echo "$prog: REFUSED: $*" >&2; exit 2; }
[ -f "$pin" ] || die "no Loom pin file at $pin"
[ -f "$lock" ] || die "no Loom tools lock at $lock"

dest= wheel= wheels=${ONEBIT_LOOM_WHEELS:-} smoke=1
while [ $# -gt 0 ]; do
    case $1 in
        --wheel) wheel=${2:-}; shift 2 || { echo "$prog: --wheel needs a file" >&2; exit 1; } ;;
        --wheels) wheels=${2:-}; shift 2 || { echo "$prog: --wheels needs a directory" >&2; exit 1; } ;;
        --no-smoke) smoke=0; shift ;;
        -h|--help) sed -n '/^# stage-loom-tools.sh/,/^# Exit:/p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        -*) echo "$prog: unknown option $1" >&2; exit 1 ;;
        *) [ -z "$dest" ] || { echo "$prog: one loom dir only" >&2; exit 1; }; dest=$1; shift ;;
    esac
done
[ -n "$dest" ] || { echo "usage: $prog <loom dir> [--wheel FILE] [--wheels DIR] [--no-smoke]" >&2; exit 1; }
command -v python3 > /dev/null || die "needs python3 to unpack the wheels"

val() { sed -n "s/^$1=//p" "$pin" | head -1; }
wname=$(val wheel) wsha=$(val wheel_sha256) ssha=$(val loom_serve_sha256)
[ -n "$wname" ] && [ -n "$wsha" ] && [ -n "$ssha" ] || die "$pin has no wheel / wheel_sha256 / loom_serve_sha256"
# the lock and loom.config must name the same hrx-loom wheel: one pin, two readers
grep -q "^wheel $wsha [0-9]* $wname " "$lock" || die "$lock does not pin $wname at $wsha (config/loom.config's wheel)"

work=$(mktemp -d)
trap 'rm -rf "${work:?}"' EXIT
mkdir -p "$work/w"
got=0
while read -r kind sha size file lic; do
    [ "$kind" = wheel ] || continue
    f=
    if [ "$file" = "$wname" ] && [ -n "$wheel" ]; then f=$wheel
    elif [ -n "$wheels" ] && [ -f "$wheels/$file" ]; then f=$wheels/$file
    else
        # https://files.pythonhosted.org/packages/<python tag>/<first letter>/<name>/<file>, the name and tag as the
        # file name spells them
        name=${file%%-*}; rest=${file#*-}; rest=${rest#*-}; tag=${rest%%-*}
        f=$work/dl-$file
        curl -fsSL --retry 3 --connect-timeout 20 -o "$f" \
            "https://files.pythonhosted.org/packages/$tag/$(printf %s "$name" | cut -c1)/$name/$file" ||
            die "could not download $file"
    fi
    [ "$(stat -c %s "$f")" = "$size" ] && [ "$(sha256sum "$f" | cut -c1-64)" = "$sha" ] ||
        die "${f##*/} is not the pinned wheel $file (sha256 $sha, $size bytes)"
    ln -sf "$(cd "$(dirname "$f")" && pwd)/$(basename "$f")" "$work/w/$file"
    got=$((got + 1))
done < "$lock"
[ "$got" -gt 0 ] || die "$lock pins no wheel"

rm -rf "$dest"; mkdir -p "$dest/python" "$dest/licenses"
python3 -I - "$work/w" "$dest" "$wname" << 'PY' || die "a wheel could not be unpacked (see above)"
import os, sys, zipfile
wdir, dest, hrx = sys.argv[1:]
serve = {"loom-serve", "libiree.so", "libloomc.so"}
seen = set()
for name in sorted(os.listdir(wdir)):
    z = zipfile.ZipFile(os.path.join(wdir, name))
    dist = name.split("-")[0]
    for n in z.namelist():
        if n.endswith("/"):
            continue
        top, base = n.split("/", 1)[0], n.rsplit("/", 1)[-1]
        if ".." in n.split("/") or n.startswith("/"):
            sys.exit(f"{name}: unsafe path {n}")
        if top.endswith(".data"):
            # only hrx-loom's server and its two libraries; no other wheel's scripts or data are installed
            if name == hrx and "/scripts/" in n and base in serve:
                open(os.path.join(dest, base), "wb").write(z.read(n)); seen.add(base)
            continue
        out = os.path.join(dest, "python", n)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        open(out, "wb").write(z.read(n))
        if top.endswith(".dist-info") and "/licenses/" in n:
            lo = os.path.join(dest, "licenses", dist, n.split("/licenses/", 1)[1])
            os.makedirs(os.path.dirname(lo), exist_ok=True)
            open(lo, "wb").write(z.read(n))
            if name == hrx and base == "LICENSE":
                open(os.path.join(dest, "LICENSE"), "wb").write(z.read(n)); seen.add("LICENSE")
missing = (serve | {"LICENSE"}) - seen
if missing:
    sys.exit(f"{hrx} does not hold {', '.join(sorted(missing))}")
if not os.path.isfile(os.path.join(dest, "python", "loom", "model", "fetch_main.py")):
    sys.exit(f"{hrx} does not hold loom/model/fetch_main.py (loom-fetch)")
PY
chmod 755 "$dest/loom-serve" "$dest/libiree.so" "$dest/libloomc.so"
[ "$(sha256sum "$dest/loom-serve" | cut -c1-64)" = "$ssha" ] || die "the wheel's loom-serve is not loom_serve_sha256 $ssha"
grep '^wheel ' "$lock" > "$dest/licenses/WHEELS"

cat > "$dest/loom-fetch" << 'SH'
#!/bin/sh
# loom-fetch, as 1bit ships it (scripts/stage-loom-tools.sh): hrx-loom's own fetcher (loom.model.fetch_main) from the
# pinned wheels in python/ beside this file, on the system python3 (>= 3.12; ONEBIT_LOOM_PYTHON names another) with
# -I -S -B: no system or user site package, no PYTHONPATH, and no __pycache__ written into the installed tree (-I
# ignores PYTHONDONTWRITEBYTECODE, so -B says it). `--version` checks that the whole stack imports.
here=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
py=${ONEBIT_LOOM_PYTHON:-}
if [ -z "$py" ]; then
    for c in python3 python3.14 python3.13 python3.12 /usr/bin/python3; do
        if command -v "$c" > /dev/null 2>&1; then py=$c; break; fi
    done
fi
[ -n "$py" ] || { echo "loom-fetch: needs python3 (>= 3.12) on this machine (or ONEBIT_LOOM_PYTHON)" >&2; exit 127; }
# -I -S -B cover this interpreter only. hrx-loom's transfer workers (loom/model/fetch_transfer.py) are children
# started as [sys.executable, "-m", ...] with this environment plus its own PYTHONPATH (this sys.path), so the
# environment must say the same: no bytecode, no user site, and none of the caller's interpreter settings
# (engine#3906 review: one fetch without these wrote 189 .pyc into loom/ and ran a planted usercustomize).
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP PYTHONUSERBASE PYTHONINSPECT
PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE PYTHONNOUSERSITE
exec "$py" -I -S -B -c '
import sys
if sys.version_info < (3, 12):
    sys.exit("loom-fetch: needs Python >= 3.12, %s is %s" % (sys.executable, sys.version.split()[0]))
sys.path.insert(0, sys.argv.pop(1))
sys.argv[0] = "loom-fetch"
if sys.argv[1:] == ["--version"]:
    import importlib.metadata as md
    import huggingface_hub, httpx2, hf_xet, yaml, tqdm, loom.model.fetch_main, loom.model.fetch_hf  # the whole stack
    print("loom-fetch (hrx-loom %s, huggingface_hub %s, Python %s; bundled by 1bit)"
          % (md.version("hrx-loom"), md.version("huggingface_hub"), sys.version.split()[0]))
    sys.exit(0)
from loom.model.fetch_main import main
sys.exit(main())
' "$here/python" "$@"
SH
chmod 755 "$dest/loom-fetch"
find "$dest" -type d -exec chmod 755 {} +
find "$dest/python" "$dest/licenses" "$dest/LICENSE" -type f ! -name '*.so' -exec chmod 644 {} +
find "$dest/python" -type f -name '*.so' -exec chmod 755 {} +

if [ "$smoke" = 1 ]; then
    v=$(env -i "$dest/loom-serve" --version 2>&1) || die "loom-serve does not run: $v"
    f=$(env -i PATH=/usr/bin:/bin "$dest/loom-fetch" --version 2>&1) || die "loom-fetch does not run: $f"
    # the launcher runs -B, so the smoke writes no bytecode; any that appears anyway is removed, then refused
    find "$dest" -name __pycache__ -type d -prune -exec rm -rf {} +
    [ -z "$(find "$dest" \( -name '*.pyc' -o -name __pycache__ \) -print -quit)" ] || die "bytecode left in $dest"
    echo "$prog: $v; $f" >&2
fi
echo "$prog: loom-serve + loom-fetch ($(val version), ${wsha%"${wsha#????????????}"}, $got wheels) staged into $dest" >&2
exit 0
