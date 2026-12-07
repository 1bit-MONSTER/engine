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
# engine#3939: the private-mount-namespace guard the two end-to-end loop tests re-enter through.
#
# The tests used to ask the ENVIRONMENT whether they had already re-entered: `if [ -z "${ONEBIT_E2E_NS:-}" ]`. Any
# launcher that already had ONEBIT_E2E_NS=1 exported - a wrapper script, a CI step, a shell profile, a previous test in
# the same job - made the test skip the unshare and run its whole destructive body (loop devices, mounts over /data,
# /proc/cmdline, /var/log) in the host's mount namespace, and still report `ok`: the guard was disarmed by inheritance,
# silently, and the thing it is there to protect is the running machine.
#
# So the question is asked of the kernel instead: which mount namespace is this process in, and is it the same one the
# process that started us is in? Before the re-entry they are the same (a child inherits its parent's namespace); after
# `exec unshare -m` they are not - and that holds whether this script was started by a plain shell, by `unshare`, or by
# a test above it that is itself already private. Nothing about the environment can answer it, which is the point.
#
# usage:  . "$here/tests/e2e_ns.sh"
#         e2e_require_private_mntns "$@"
e2e_require_private_mntns() {
    _e2e_self=$(readlink /proc/self/ns/mnt 2> /dev/null) || _e2e_self=
    _e2e_parent=
    if [ -n "${PPID:-}" ] && [ -r "/proc/$PPID/ns/mnt" ]; then
        _e2e_parent=$(readlink "/proc/$PPID/ns/mnt" 2> /dev/null) || _e2e_parent=
    fi
    # Our own namespace, one our parent is not in: nothing to do.
    if [ -n "$_e2e_self" ] && [ "$_e2e_self" != "$_e2e_parent" ]; then
        return 0
    fi
    # No /proc/self/ns/mnt to ask (a kernel without namespace symlinks, an unmounted /proc): re-enter once, keyed on the
    # marker this guard set itself, so a broken /proc cannot turn the re-entry into a fork bomb. An inherited marker can
    # only matter here, where the kernel cannot be asked at all - and nothing below can mount either.
    if [ -z "$_e2e_self" ] && [ -n "${ONEBIT_E2E_NS:-}" ]; then
        return 0
    fi
    # Set for the re-entered process only, so a child can tell it was re-entered; never read back as the guard.
    ONEBIT_E2E_NS=1 exec unshare -m --propagation private sh "$0" "$@"
}
