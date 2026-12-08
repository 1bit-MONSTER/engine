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
# models_plan_check <plan> <staged models dir> <data_mb>
# engine#3868: the model plan the console's picker writes (/data/1bit/model-plan.txt - one '# ' header, then a
# registry id and its MB per line) is the choice a person made on the machine the stick is for. This checks it against
# what the build ACTUALLY staged and against the data partition, before anything is packed: a plan naming a model this
# build does not carry, or one that does not fit, is refused by name and by bytes rather than quietly producing a stick
# that cannot honour the choice. On success prints "<n> model(s), <mb> MB of <data_mb> MB" on stdout.
# Sourced by mkimage.sh and by tests/model_picker_test.sh, so there is exactly one implementation of the check.
models_plan_check() {
    _mpc_plan=$1 _mpc_dir=$2 _mpc_cap=$3
    [ -s "$_mpc_plan" ] || { echo "MODELS_PLAN=$_mpc_plan is missing or empty" >&2; return 1; }
    _mpc_mb=0 _mpc_n=0
    while IFS=$(printf '\t') read -r _mpc_name _mpc_size; do
        case $_mpc_name in ''|'#'*) continue ;; esac
        # engine#3868 part 2: a plan line is a registry id (`org/name`), and a build stages what its operator put in
        # MODELS - a flat name.gguf or a directory. The whole id or its last component has to be there, so a plan the
        # console wrote still checks out against a tree staged by name.
        _mpc_tail=${_mpc_name##*/}
        [ -e "$_mpc_dir/$_mpc_name" ] || [ -e "$_mpc_dir/$_mpc_name.gguf" ] ||
            [ -e "$_mpc_dir/$_mpc_tail" ] || [ -e "$_mpc_dir/$_mpc_tail.gguf" ] || {
            echo "the model plan names $_mpc_name, which MODELS did not carry" >&2; return 1; }
        case $_mpc_size in ''|*[!0-9]*) echo "the model plan's line for $_mpc_name carries no MB" >&2; return 1 ;; esac
        _mpc_mb=$((_mpc_mb + _mpc_size)); _mpc_n=$((_mpc_n + 1))
    done < "$_mpc_plan"
    [ "$_mpc_n" -gt 0 ] || { echo "the model plan names no model" >&2; return 1; }
    [ "$_mpc_mb" -le "$_mpc_cap" ] || {
        echo "the model plan needs ${_mpc_mb} MB and the data partition is ${_mpc_cap} MB (short by $((_mpc_mb - _mpc_cap)) MB; raise data-mb)" >&2
        return 1; }
    echo "$_mpc_n model(s), ${_mpc_mb} MB of ${_mpc_cap} MB"
    return 0
}
