#!/usr/bin/env python3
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
"""engine#1070: every test that starts a server holds the `route_ports` lock.

`ctest -j` runs the suite concurrently. A route test picks its loopback port by binding :0,
closing the socket and then letting the child bind that number; between the close and the child's
bind another route test can be handed the same port. That is how pm_route failed with EADDRINUSE on
PR #1065 and passed on a re-run of the same commit (#1070). CMakeLists.txt serialises those tests
with `RESOURCE_LOCK route_ports`.

This test keeps that list from drifting away from the tests it protects: it reads the configured
test list and its properties (`ctest -N --show-only=json-v1`), finds every test whose command runs
a tests/*.sh that binds a loopback port, and requires the lock on it. A new route test that forgets
the lock fails here by name, instead of flaking a later PR.

usage: tests/route_port_lock_test.py path/to/ctest build-dir
"""
import json
import os
import re
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS_DIR = os.path.join(ROOT, "tests")

def _args():
    """`ctest` and a build dir, as two positionals (CMakeLists.txt:2203) or as flags. A custom build dir passed as
    `--build-dir` used to be read as the ctest path, so the run left `BUILD_DIR` at `<tree>/build` and censused the
    wrong tree -- or, with only one argument, errored out of `ctest` before reading a single test."""
    positionals, flags = [], {}
    argv = sys.argv[1:]
    for i, arg in enumerate(argv):
        if arg in ("--ctest", "--build-dir") and i + 1 < len(argv):
            flags[arg] = argv[i + 1]
        elif not arg.startswith("-") and not (i and argv[i - 1] in ("--ctest", "--build-dir")):
            positionals.append(arg)
    ctest = flags.get("--ctest") or (positionals[0] if positionals else "ctest")
    build = flags.get("--build-dir") or (positionals[1] if len(positionals) > 1 else None)
    return ctest, build or os.path.join(ROOT, "build")


CTEST, BUILD_DIR = _args()

# The shapes a route script binds a loopback port in: the freeport helper, the :0 bind it makes,
# and the fixed 43xxx literals print_backend/lemonade_hrx/template_pin start their servers on.
# The shapes a route script binds a loopback port in: the freeport helper, the :0 bind it makes, and a FIXED literal
# port. engine#2826 landed `PORT=${VAR:-8247}` first (embed_serve sat unlocked while this census reported OK); a bare
# `--port 8247` was still invisible, because only the 43xxx literals the neighbouring rows happen to use were matched.
# A fixed literal is the hazard whatever the number, and `--port 0` / `--port "$VAR"` stay out: those pick a port and
# read it back (engine#1485). Four digits is the floor for the same reason the PORT= arm on main has one -- a two-digit
# default like `PORT=${X:-80}` is a shell-idiom coincidence, not a port this suite allocates.
BIND_RE = re.compile(r'freeport|free_port|bind\(\s*\("127\.0\.0\.1",\s*0\)\s*\)'
                     r'|--port[ =]+"?[1-9]\d{3,4}\b'
                     r'|[A-Z_]*PORT=[^:\n]*:-[1-9]\d{3,4}\b')


def configured_tests(ctest, build_dir):
    try:
        out = subprocess.run([ctest, "--test-dir", build_dir, "-N", "--show-only=json-v1"],
                             capture_output=True, text=True, check=True).stdout
    except subprocess.CalledProcessError as e:
        # Not a census result: say which tree was read, instead of a traceback out of ctest. A build dir that was
        # never configured is the common case (a lane builds in `build/review`, the default stays `<tree>/build`).
        detail = (e.stderr or e.stdout or "").strip().splitlines()
        raise SystemExit(f"route_port_lock: `{ctest} --test-dir {build_dir}` failed ({e.returncode}): "
                         f"{detail[-1] if detail else 'no output'} -- pass the configured dir (--build-dir DIR)")
    except FileNotFoundError:
        raise SystemExit(f"route_port_lock: {ctest!r} is not runnable -- pass ctest's path (--ctest PATH)")
    tests = json.loads(out).get("tests", [])
    if not tests:
        raise SystemExit(f"route_port_lock: `{ctest} --test-dir {build_dir}` listed no tests -- that dir is not a "
                         f"configured build of this tree; pass the configured dir (--build-dir DIR)")
    return tests


def route_script(test):
    """The tests/*.sh a configured test runs, or None for a test that is not a script."""
    for arg in test.get("command", []):
        if not isinstance(arg, str) or not arg.endswith(".sh"):
            continue
        configured = os.path.abspath(arg)
        if os.path.dirname(configured) == TESTS_DIR:
            return arg
        # A build dir configured from a different checkout (a worktree lane: `build/` configured from the main tree,
        # the census running here) names that tree's script. Read this tree's copy of the same name -- the census is
        # about the sources here -- and stay silent if there is none, which is the previous answer.
        local = os.path.join(TESTS_DIR, os.path.basename(configured))
        if os.path.exists(local):
            return local
    return None


def binds_a_port(script):
    with open(script, encoding="utf-8", errors="replace") as f:
        return bool(BIND_RE.search(f.read()))


# A `tests/*.cpp` that starts a loopback server: the shape `route_script` cannot see, because such a
# test's COMMAND is an executable rather than a .sh (engine#2504: `http_guard` gained an httplib::Server
# and took no lock, and this census reported nothing about it).
EXE_BIND_RE = re.compile(r'bind_to_any_port|httplib::Server')


def route_source(test):
    """The tests/*.cpp an executable test is built from, if that source binds a loopback port."""
    return route_resolution(test)[0]


def route_resolution(test):
    """(source or None, how) for an executable test: (path, "target-name") when the source was found by guessing
    `tests/<executable's basename>.cpp`, (None, "none") when it was not.

    The guess is right for every row on main, and being right is not the same as being visible: a row whose target is
    spelled otherwise (`foo_test` built from `tests/foo.cpp`) is skipped in silence, because the census has no way to
    say "I found this by name" versus "I read this from the command". It is counted now (the stderr line in
    `test_the_census_finds_the_route_tests`, and `--list`), so the coverage is a number a reader can see instead of an
    inference they have to trust.
    """
    for arg in test.get("command", []):
        if not isinstance(arg, str):
            continue
        src = os.path.join(TESTS_DIR, os.path.basename(arg) + ".cpp")
        if os.path.exists(src):
            with open(src, encoding="utf-8", errors="replace") as f:
                if EXE_BIND_RE.search(f.read()):
                    return src, "target-name"
    return None, "none"


def lock_of(test):
    for prop in test.get("properties", []):
        if prop.get("name") == "RESOURCE_LOCK":
            value = prop.get("value")
            return value[0] if isinstance(value, list) and value else value
    return None


# Rows the widened literal-port test finds that are NOT a route-vs-route hazard. Exemptions live here rather than in
# the regex, so each one is visible with its reason and the census fails if the reason stops applying.
NOT_A_ROUTE_ROW = {
    "install_coder_llm_ticketed": "binds 8090, the port the coder-llm unit uses; route rows allocate a free port or a "
                                  "43xxx literal, so there is no window where two of them pick 8090",
}


def route_rows(tests):
    """Every configured test that starts a loopback server, by name."""
    return {name: path for name, (path, _how) in route_rows_and_how(tests).items()}


def route_rows_and_how(tests):
    """The same rows, with how each was found: "script" for a configured tests/*.sh, "target-name" for a C++ row whose
    source was guessed from the executable's name."""
    found = {}
    for test in tests:
        script = route_script(test)
        if script and binds_a_port(script):
            found[test["name"]] = (script, "script")
            continue
        src, how = route_resolution(test)  # engine#2504: a C++ route test is the same hazard
        if src:
            found[test["name"]] = (src, how)
    return found


def unbuilt_rows(tests):
    """Configured tests ctest could not produce a command for: the target is not built yet.

    `ctest -N --show-only=json-v1` prints `Could not find executable ...` and emits the test with **no `command`**,
    so a reader that only looks at commands cannot tell "this row starts no server" from "this row is not built".
    That is how this census reported `http_guard` missing on a tree where it was configured but never compiled, and
    blamed the reader for it. Name them instead of counting them as absent.
    """
    return sorted(test["name"] for test in tests if not test.get("command"))


class RoutePortLockTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tests = configured_tests(CTEST, BUILD_DIR)

    def census(self):
        return route_rows(self.tests)

    def unbuilt(self):
        return unbuilt_rows(self.tests)

    def test_the_census_finds_the_route_tests(self):
        # A regex that stopped matching would pass the lock check vacuously; name what must be found.
        found = self.census()
        # recipes_route is no longer here on purpose: it runs `serve --port 0` since engine #1485, so it picks nothing
        # and releases nothing and the lock protects it from nothing. The names below are the ones that still choose
        # their port before launching.
        # engine#2826 follow-up: embed_serve bound a fixed 8247, which matches none of BIND_RE's shapes, so the census
        # was blind to it and it carried no lock. Named here so a revert to a fixed port fails by name instead of
        # shrinking the census below its floor.
        for name, (_path, how) in sorted(route_rows_and_how(self.tests).items()):
            if how == "target-name":
                self.assertNotIn(name, self.unbuilt())
        guessed = [name for name, (_p, how) in sorted(route_rows_and_how(self.tests).items()) if how == "target-name"]
        if guessed:
            # the reviewer's ask on engine#4255: a row found by guessing its source's name is coverage that is inferred,
            # so it is a number here rather than a silence a reader has to trust
            print(f"route_port_lock: {len(guessed)} of {len(found)} route row(s) resolved by target name "
                  f"(tests/<exe>.cpp, a spelling guess, not a configured path): {', '.join(guessed)}", file=sys.stderr)
        _unbuilt = self.unbuilt()
        for name in ("pm_route", "print_backend", "smoke_serve", "embed_serve"):
            self.assertIn(name, found,
                          f"{name} starts a server; the census must find it"
                          + (" -- configured but NOT BUILT, so ctest emits no command for it"
                             if name in _unbuilt else ""))
        # engine#2826: a port written as a shell default -- `PORT=${EMBED_SERVE_PORT:-8247}` -- matched none of the
        # three shapes above, so a fixed-port server test sat unlocked while this census reported OK (embed_serve,
        # until its port became a freeport). This pins the SHAPE rather than that one script: the next row that writes
        # a fixed default is caught here instead of by a flake.
        self.assertTrue(BIND_RE.search("PORT=${EMBED_SERVE_PORT:-8247}"),
                        "a shell-default fixed port is a fixed port; the census must recognise the shape")
        self.assertFalse(BIND_RE.search("PORT=${X:-80}"),
                         "...but a two-digit default is not one (keeps the pattern from matching every shell var)")
        # 5 in a build with no model passed; a model-enabled build configures more (hybrid_e2e,
        # laya_route_e2e, laya_models_e2e, pm_laya_route, hrx_cpu_weight_parity and serve_e2e_<dev>), so the floor is
        # the number the CI build has, not the number a developer's build may have. It counted 15 before engine #1485
        # moved fifteen scripts to `serve --port 0`; the rest of the old
        # list was `bench_selftest` (binds through tools/bench.py, pinned by its own case below).
        # engine#2504: the census read .sh only, so a C++ route test was invisible here. Named for the same
        # reason the three above are: a reader that stops seeing this shape must fail by name, not report a
        # smaller census that still clears the floor.
        self.assertIn("http_guard", found,
                      "http_guard starts an httplib::Server from C++; the census must see it (engine#2504)")
        self.assertGreaterEqual(len(found), 5,
                                "fewer route tests found than the suite has: " + ", ".join(sorted(found)))

    def test_every_configured_route_row_is_declared_in_the_one_place(self):
        """The set of hand-registered route rows lives in ONE file (tests/route_port_lock_keep.txt).

        engine#1070's review: the set used to live in three places -- this census's comment, the conditional
        `add_test`/`set_tests_properties` calls, and `_onebit_route_tests` -- so a new row's omission had three chances to be
        missed. CMake reads the file now, and the helper writes the rows it registers into
        `onebit_route_rows.txt`, so "declared" is the union of two machine-readable lists and a row that is in neither
        fails here by name.
        """
        keep = os.path.join(TESTS_DIR, "route_port_lock_keep.txt")
        self.assertTrue(os.path.isfile(keep), f"{keep} is the one place the route-row set lives")
        # `with` on both reads: the repo's own code-quality gate failed the first version of this arm with
        # "File is not always closed" (two threads on #4398), and it was right -- a generator inside a set literal keeps
        # the handle open until the comprehension is collected.
        with open(keep, encoding="utf-8") as f:
            declared = {line.strip() for line in f
                        if line.strip() and not line.strip().startswith("#")}
        generated = os.path.join(BUILD_DIR, "onebit_route_rows.txt")
        if os.path.isfile(generated):
            with open(generated, encoding="utf-8") as f:
                declared |= {line.strip() for line in f if line.strip()}
        else:
            # A build directory from before this change has no generated list; say so rather than pass quietly.
            print(f"note: {generated} is absent, so only {keep} was checked", file=sys.stderr)
        configured = {test["name"] for test in self.tests}
        found = set(self.census()) - set(NOT_A_ROUTE_ROW)   # an exemption is a claim it is not a route row at all
        undeclared = sorted(found - declared)
        self.assertEqual(undeclared, [],
                         f"these route rows hold the lock but are in neither {os.path.basename(keep)} nor the helper's "
                         f"generated list: {undeclared} -- add them to the one file")
        # Declared but not configured is legitimate (a row behind an option); declared and configured must hold the lock.
        by_name = {test["name"]: test for test in self.tests}
        for name in sorted(declared & configured):
            self.assertEqual(lock_of(by_name[name]), "route_ports",
                             f"{name} is declared as a route row in {os.path.basename(keep)} but CMake did not give it "
                             f"RESOURCE_LOCK route_ports")
        absent = sorted(declared - configured)
        if absent:
            print(f"note: {len(absent)} declared row(s) are not configured in this build: {', '.join(absent)}",
                  file=sys.stderr)

    def test_the_not_a_route_row_list_does_not_rot(self):
        # An exemption is a claim that the row cannot collide with another route row; it has to keep being true or
        # the exemption is just a hole. A name here that the census no longer finds means the reason changed.
        found = self.census()
        for name, why in sorted(NOT_A_ROUTE_ROW.items()):
            self.assertIn(name, found, f"{name} is exempt ({why}) but the census no longer finds it: drop the entry")
            self.assertTrue(why.strip(), f"{name} is exempt with no reason")

    def test_indirect_server_tests_hold_the_lock_too(self):
        # tools/bench.py starts its servers with its own free_port under this test's name, so the
        # script text has no bind for the census to find; #1070 still requires the lock, and this is
        # where that is pinned rather than left to the list's comment.
        by_name = {test["name"]: test for test in self.tests}
        self.assertIn("bench_selftest", by_name, "bench_selftest is a test in every configuration")
        self.assertEqual(lock_of(by_name["bench_selftest"]), "route_ports")
        # engine #1485: the same shape one hop away, found by counting files rather than trusting the
        # list's comment. tests/hybrid_kvshare_e2e.sh runs tests/kvshare_fd_handoff.py, whose
        # free_port() binds :0, reads the number and closes before the server binds it - a pick and a
        # release, in the driver rather than in the script the census reads. Configured only when the
        # kvshare driver's inputs exist, so it is asserted only then.
        if "hybrid_kvshare_e2e" in by_name:
            self.assertEqual(lock_of(by_name["hybrid_kvshare_e2e"]), "route_ports",
                             "hybrid_kvshare_e2e picks its port in kvshare_fd_handoff.py; it needs the route lock")

    def test_every_route_test_holds_the_route_port_lock(self):
        missing = []
        for name, script in sorted(self.census().items()):
            if name in NOT_A_ROUTE_ROW:
                continue
            test = next(t for t in self.tests if t["name"] == name)
            if lock_of(test) != "route_ports":
                missing.append(f"{name} ({os.path.basename(script)})")
        self.assertEqual(missing, [],
                         "these tests start a loopback server without RESOURCE_LOCK route_ports: "
                         + ", ".join(missing))


    def test_a_row_that_is_not_built_is_named_not_silently_missing(self):
        # engine#2504's http_guard, on a tree where it was configured but never compiled: `ctest -N` prints
        # "Could not find executable" and emits the test with no `command`, the census saw nothing, and the failure
        # blamed the reader. Both halves are pinned here without needing a build: a built script row is still found
        # beside a command-less sibling, and a command-less row is never read as "starts no server".
        script = os.path.join(TESTS_DIR, "smoke_serve.sh")
        self.assertTrue(os.path.exists(script), f"{script} is the fixture route script")
        synthetic = [
            {"name": "built_route", "command": [script], "properties": []},
            {"name": "unbuilt_route", "properties": []},
        ]
        self.assertIn("built_route", route_rows(synthetic),
                      "one command-less row must not hide a sibling that does bind a port")
        self.assertEqual(unbuilt_rows(synthetic), ["unbuilt_route"])
        self.assertEqual(route_rows([{"name": "u", "properties": []}]), {},
                         "a row ctest could not resolve is not evidence that it starts no server")
        # engine#4255 review nit (b): a C++ row's source is found by guessing `tests/<exe>.cpp`, so the census has to
        # say which rows rest on that guess rather than leave it inferred from the row's shape.
        cpp = os.path.join(TESTS_DIR, "http_guard_test.cpp")
        self.assertTrue(os.path.exists(cpp), f"{cpp} is the fixture C++ route test")
        how = route_rows_and_how([{"name": "http_guard", "command": [os.path.join(BUILD_DIR, "http_guard_test")],
                                   "properties": []},
                                  {"name": "built_route", "command": [script], "properties": []}])
        self.assertEqual(how.get("http_guard"), (cpp, "target-name"),
                         "a C++ row is reported as found by target name: %r" % (how.get("http_guard"),))
        self.assertEqual(how.get("built_route", (None, None))[1], "script",
                         "a script row is reported as found from its configured command")
        # On the real tree: an unbuilt row that this census is RESPONSIBLE for (named in the must-find list or the
        # exemption list) must fail by name -- that is engine#2504 coming back. Every other unbuilt row is a lane's
        # partial build, not a census result: name the count once and carry on, because failing on all of them would
        # make the signal unreadable and the real case would hide again.
        watched = {"pm_route", "print_backend", "smoke_serve", "embed_serve", "http_guard"} | set(NOT_A_ROUTE_ROW)
        hiding = [name for name in self.unbuilt() if name in watched]
        self.assertEqual(hiding, [],
                         "configured but not built, so this census cannot tell whether they bind a port "
                         "(cmake --build <dir> --target <name>_test builds them): " + ", ".join(hiding))
        rest = [name for name in self.unbuilt() if name not in watched]
        if rest:
            print(f"route_port_lock: {len(rest)} configured test(s) are not built, so their command is unreadable "
                  f"here (cannot tell, not clean): {', '.join(rest[:12])}"
                  + (" ..." if len(rest) > 12 else ""), file=sys.stderr)


if __name__ == "__main__":
    if "--list" in sys.argv[1:]:
        # The counter as a command, for a reader who wants to see the census rather than a verdict about it.
        for name, (path, how) in sorted(route_rows_and_how(configured_tests(CTEST, BUILD_DIR)).items()):
            print(f"{name}\t{how}\t{path}")
        sys.exit(0)
    unittest.main(argv=[sys.argv[0]])
