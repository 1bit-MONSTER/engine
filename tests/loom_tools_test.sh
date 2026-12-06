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
# loom_tools_test.sh - scripts/stage-loom-tools.sh, the Loom tools every package ships as loom/ (owner 2026-12-06: "we
# should have all the loom tools for it to work installed along side"), on miniature wheels: no network, no GPU.
#   - the pinned wheels stage loom-serve + its libraries + loom-fetch + loom/python/ + every wheel's licence files
#   - loom-fetch runs with an EMPTY environment and ignores PYTHONPATH and the user's site packages (-I -S)
#   - an offline fetch smoke: the staged loom-fetch runs the wheel's fetcher with serve's argv and passes its rc through
#   - a wheel that is not its pin, and a lock that does not pin config/loom.config's wheel, are refused (exit 2)
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
stage=$here/scripts/stage-loom-tools.sh
command -v python3 > /dev/null || { echo "loom_tools_test: skip (no python3)"; exit 77; }
python3 -c 'import sys; sys.exit(sys.version_info < (3, 12))' || { echo "loom_tools_test: skip (python3 < 3.12)"; exit 77; }
t=$(mktemp -d) || exit 1
trap 'rm -rf "${t:?}"' EXIT
bad=0
check() { if [ "$1" = 0 ]; then echo "ok   $2"; else echo "FAIL $2"; bad=$((bad + 1)); fi; }

# miniature wheels: hrx-loom (loom-serve, two libraries, the fetcher, a licence, a script that must stay out) and one
# dependency per module the fetcher's --version imports
mkdir -p "$t/w"
python3 -I - "$t/w" << 'PY'
import os, sys, zipfile
d = sys.argv[1]
def wheel(file, files):
    z = zipfile.ZipFile(os.path.join(d, file), "w")
    for n, body in files.items():
        z.writestr(n, body)
    z.close()
fetch = '''import json, os, subprocess, sys
def main():
    a = sys.argv[1:]
    # a transfer worker started the way hrx-loom's fetch_transfer.py starts one: [sys.executable, "-m", ...] with this
    # environment plus PYTHONPATH = this sys.path. It imports a module from loom/python (bytecode would be written)
    child = {}
    if os.environ.get("FAKE_FETCH_CHILD", "1") == "1":
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
        child = json.loads(subprocess.run([sys.executable, "-m", "loom.model.child"], env=env, check=True,
                                          capture_output=True, text=True).stdout)
    out = next(x.split("=", 1)[1] for x in a if x.startswith("--output="))
    os.makedirs(out, exist_ok=True)
    f = sys.flags
    json.dump({"argv": a, "path0": sys.path[0], "isolated": f.isolated, "no_site": f.no_site,
               "no_bytecode": f.dont_write_bytecode, "site": "site" in sys.modules,
               "poison": [m for m in ("usercustomize", "sitecustomize", "poisonmod") if m in sys.modules], "child": child},
              open(os.path.join(out, "model.json"), "w"))
    return int(os.environ.get("FAKE_FETCH_RC", "0"))
'''
wheel("hrx_loom-9.9.9-py3-none-manylinux_2_39_x86_64.whl", {
    "hrx_loom-9.9.9.data/scripts/loom-serve": "#!/bin/sh\necho 'loom-serve 9.9.9 (fake)'\n",
    "hrx_loom-9.9.9.data/scripts/libiree.so": "iree", "hrx_loom-9.9.9.data/scripts/libloomc.so": "loomc",
    "hrx_loom-9.9.9.data/scripts/loom-compile": "not shipped",
    "hrx_loom-9.9.9.dist-info/METADATA": "Metadata-Version: 2.1\nName: hrx-loom\nVersion: 9.9.9\n",
    "hrx_loom-9.9.9.dist-info/licenses/LICENSE": "Apache-2.0 WITH LLVM-exception\n",
    "loom/__init__.py": "", "loom/model/__init__.py": "", "loom/model/fetch_hf.py": "",
    "loom/model/fetch_main.py": fetch,
    "loom/model/childdep.py": "X = 1\n",
    "loom/model/child.py": "import json, site, sys\nimport loom.model.childdep\n"
        "print(json.dumps({'no_bytecode': sys.flags.dont_write_bytecode, 'user_site': bool(site.ENABLE_USER_SITE),"
        " 'poison': [m for m in ('usercustomize', 'poisonmod') if m in sys.modules]}))\n"})
wheel("huggingface_hub-1.0.0-py3-none-any.whl", {
    "huggingface_hub/__init__.py": "", "huggingface_hub-1.0.0.dist-info/METADATA": "Metadata-Version: 2.1\nName: huggingface_hub\nVersion: 1.0.0\n",
    "huggingface_hub-1.0.0.dist-info/licenses/LICENSE": "Apache-2.0\n"})
wheel("deps-1.0.0-py3-none-any.whl", {
    "httpx2/__init__.py": "", "hf_xet/__init__.py": "", "yaml/__init__.py": "", "tqdm/__init__.py": "", "tqdm/auto.py": "",
    "deps-1.0.0.dist-info/licenses/LICENCE": "MPL-2.0 AND MIT\n"})
PY
python3 -I -c 'import zipfile,hashlib,sys; print(hashlib.sha256(zipfile.ZipFile(sys.argv[1]).read("hrx_loom-9.9.9.data/scripts/loom-serve")).hexdigest())' \
    "$t/w/hrx_loom-9.9.9-py3-none-manylinux_2_39_x86_64.whl" > "$t/ssha"
H=hrx_loom-9.9.9-py3-none-manylinux_2_39_x86_64.whl
printf 'version=9.9.9\nwheel=%s\nwheel_sha256=%s\nloom_serve_sha256=%s\n' "$H" "$(sha256sum "$t/w/$H" | cut -c1-64)" "$(cat "$t/ssha")" > "$t/loom.config"
for f in "$t"/w/*.whl; do echo "wheel $(sha256sum "$f" | cut -c1-64) $(stat -c %s "$f") ${f##*/} MIT"; done > "$t/lock"
export ONEBIT_LOOM_PIN="$t/loom.config" ONEBIT_LOOM_TOOLS_LOCK="$t/lock"

L=$t/pkg/loom
sh "$stage" "$L" --wheels "$t/w" 2> "$t/err"
check $? "stage-loom-tools stages the pinned wheels (exit 0)"
[ -x "$L/loom-serve" ] && [ -f "$L/libiree.so" ] && [ -f "$L/libloomc.so" ] && [ -x "$L/loom-fetch" ] && [ -f "$L/LICENSE" ] &&
    [ -f "$L/python/loom/model/fetch_main.py" ] && [ ! -e "$L/loom-compile" ] && [ -z "$(find "$L" -name loom-compile)" ]
check $? "loom/ holds loom-serve, its libraries, loom-fetch, the LICENSE and python/, and not the wheel's other scripts"
[ -f "$L/licenses/hrx_loom/LICENSE" ] && [ -f "$L/licenses/huggingface_hub/LICENSE" ] && [ -f "$L/licenses/deps/LICENCE" ] &&
    [ "$(wc -l < "$L/licenses/WHEELS")" = 3 ]
check $? "every wheel's own licence files ship in loom/licenses/<name>/, the pinned set in licenses/WHEELS"
[ -z "$(find "$L" -type l)" ] && [ -z "$(find "$L" \( -perm -0020 -o -perm -0002 \) ! -type l)" ]
check $? "loom/ holds no link and nothing group/other-writable"
v=$(env -i "$L/loom-serve" --version) && [ "$v" = "loom-serve 9.9.9 (fake)" ]
check $? "env -i loom-serve --version ($v)"
v=$(env -i PATH=/usr/bin:/bin "$L/loom-fetch" --version 2>&1)
check $? "env -i loom-fetch --version imports the whole stack from loom/python/ ($v)"
case $v in "loom-fetch (hrx-loom 9.9.9, huggingface_hub 1.0.0, Python "*) r=0 ;; *) r=1 ;; esac
check $r "and reports the bundled versions"

# no system Python package and no PYTHONPATH: modules loom/python does NOT carry, planted where Python would run them
# without -I -S - a usercustomize.py in the REAL user site of this interpreter ($HOME/.local/lib/python3.X/site-packages)
# and a sitecustomize.py on PYTHONPATH - each leave a marker file if imported, and the fetcher reports its flags
usite=$(env -i HOME="$t/home" python3 -c 'import site; print(site.getusersitepackages())')
case $usite in "$t/home/"*) ;; *) echo "FAIL user site $usite is not under the test HOME"; bad=$((bad + 1)) ;; esac
mkdir -p "$usite" "$t/poison"
printf 'open("%s/marker-usercustomize", "w").close()\n' "$t" > "$usite/usercustomize.py"
printf 'open("%s/marker-sitecustomize", "w").close()\n' "$t" > "$t/poison/sitecustomize.py"
printf 'import poisonmod\n' > "$usite/poison.pth"; printf 'open("%s/marker-poisonmod", "w").close()\n' "$t" > "$usite/poisonmod.py"
# the control: the same interpreter WITHOUT -I -S does run them (so the check below can fail)
env -i HOME="$t/home" PYTHONPATH="$t/poison" python3 -c 'pass'
[ -e "$t/marker-usercustomize" ] && [ -e "$t/marker-sitecustomize" ] && [ -e "$t/marker-poisonmod" ]
check $? "control: plain python3 imports the planted usercustomize, sitecustomize and .pth module"
rm -f "$t"/marker-*
# offline fetch smoke: serve's own argv shape (loom::community_fetch_argv), relative to a symlinked launcher (/usr/bin)
mkdir -p "$t/bin" && ln -s "$L/loom-fetch" "$t/bin/loom-fetch"
env -i PATH=/usr/bin:/bin HOME="$t/home" PYTHONPATH="$t/poison" HF_HUB_OFFLINE=1 \
    "$t/bin/loom-fetch" huggingface:own/Card-loom:chat@abc --output="$t/card" --origin=checkpoint="$t/origin" \
    --materialize=auto --no-input --quiet 2> "$t/err"
check $? "the staged loom-fetch runs the wheel's fetcher from a symlink, with an empty environment"
python3 -I - "$t/card/model.json" "$L/python" << 'PY'
import json, os, sys
m = json.load(open(sys.argv[1]))
ok = (m["argv"] == ["huggingface:own/Card-loom:chat@abc", m["argv"][1], m["argv"][2], "--materialize=auto", "--no-input", "--quiet"]
      and m["argv"][1].startswith("--output=") and m["argv"][2].startswith("--origin=checkpoint=")
      and os.path.realpath(m["path0"]) == os.path.realpath(sys.argv[2]))
c = m["child"]
iso = (m["isolated"] == 1 and m["no_site"] == 1 and m["no_bytecode"] == 1 and not m["site"] and not m["poison"]
       and c.get("no_bytecode") == 1 and c.get("user_site") is False and c.get("poison") == [])
print(f"     flags: isolated={m['isolated']} no_site={m['no_site']} dont_write_bytecode={m['no_bytecode']} site={m['site']} poison={m['poison']}; transfer child: {c}")
sys.exit(0 if ok and iso else 1)
PY
check $? "it got serve's argv unchanged and ran isolated (-I -S -B), and so did its transfer child (no bytecode, no user site, no planted module)"
[ -z "$(ls "$t"/marker-* 2> /dev/null)" ]; check $? "no planted usercustomize / sitecustomize / .pth module ran"
[ -z "$(find "$L" \( -name '*.pyc' -o -name __pycache__ \) -print -quit)" ]
check $? "no bytecode written into loom/ by staging, --version or a fetch"
FAKE_FETCH_RC=3 "$L/loom-fetch" huggingface:x --output="$t/card2" 2> /dev/null
[ $? = 3 ]; check $? "the fetcher's exit code reaches serve (rc 3)"
ONEBIT_LOOM_PYTHON=/nonexistent/python3 "$L/loom-fetch" --version > /dev/null 2>&1
[ $? != 0 ]; check $? "ONEBIT_LOOM_PYTHON names the interpreter (a missing one fails)"
# the >= 3.12 floor: an interpreter that reports 3.11 (the real one, with sys.version_info set before the launcher's
# code runs) is refused with the reason, before anything is imported
cat > "$t/py311" << PYSH
#!$(command -v python3) -I
import sys
a = sys.argv[1:]
code = a[a.index("-c") + 1]; rest = a[a.index("-c") + 2:]
sys.version_info = (3, 11, 9, "final", 0); sys.version = "3.11.9 (test)"
sys.argv = ["-c"] + rest
exec(compile(code, "<launcher>", "exec"), {"__name__": "__main__"})
PYSH
chmod +x "$t/py311"
v=$(ONEBIT_LOOM_PYTHON=$t/py311 "$L/loom-fetch" --version 2>&1); rc=$?
[ $rc != 0 ] && case $v in *"needs Python >= 3.12"*"3.11.9"*) true ;; *) false ;; esac
check $? "a Python older than 3.12 is refused with the reason (rc $rc: $v)"

# refusals
printf 'x' >> "$t/w/deps-1.0.0-py3-none-any.whl"
sh "$stage" "$t/p2/loom" --wheels "$t/w" 2> "$t/err"
[ $? = 2 ] && grep -q "is not the pinned wheel deps-1.0.0-py3-none-any.whl" "$t/err"; check $? "a wheel that is not its pin is refused (exit 2)"
grep -v hrx_loom "$t/lock" > "$t/lock2"
ONEBIT_LOOM_TOOLS_LOCK=$t/lock2 sh "$stage" "$t/p3/loom" --wheels "$t/w" 2> "$t/err"
[ $? = 2 ] && grep -q "does not pin $H" "$t/err"; check $? "a lock that does not pin config/loom.config's wheel is refused (exit 2)"

# the real pins agree: config/loom-tools.config pins config/loom.config's wheel, and every row has a licence
unset ONEBIT_LOOM_PIN ONEBIT_LOOM_TOOLS_LOCK
w=$(sed -n 's/^wheel=//p' "$here/config/loom.config"); s=$(sed -n 's/^wheel_sha256=//p' "$here/config/loom.config")
grep -q "^wheel $s [0-9]* $w Apache-2.0 WITH LLVM-exception\$" "$here/config/loom-tools.config"
check $? "config/loom-tools.config pins config/loom.config's hrx-loom wheel ($w)"
[ -z "$(awk '$1 == "wheel" && (NF < 5 || length($2) != 64)' "$here/config/loom-tools.config")" ]
check $? "every pinned wheel has a sha256, a size and a licence"

[ "$bad" = 0 ] && echo "loom_tools_test: all passed" || echo "loom_tools_test: $bad FAILED"
exit $((bad > 0))
