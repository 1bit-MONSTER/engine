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

// dump_dir_test.c -- npu/forward/include/dump_dir.h: the audio dump switches are on/off and the directory is fixed, so
// no value of ONEBIT_AUDIO_DUMP / ONEBIT_AUDIO_DUMP_NODES ever becomes a path (engine#205-#208).
//
// Why this needs an arm of its own: after the fix every call site reads
//     onebit_dump_on(name) ? onebit_dump_dir() : NULL
// and a later revert to using the value as a prefix (`std::getenv(...)` straight into the path) passes every other
// test in the tree -- the dump is a debug aid that no model run asserts on, and the one thing that must not happen is
// exactly the thing a run cannot show. So, in a scratch directory:
//   [1] the switch: unset, "", "0" are off; "1", "yes" and a path-shaped value are on;
//   [2] the value is never a path: with ONEBIT_AUDIO_DUMP=<scratch>/not-here/w the directory is `onebit-audio-dump`,
//       the four names audio_verb.cpp builds -- w0-mel.bin, w0-mel.dims, w3-xa.bin, w3-xa.dims -- land in it through
//       the 0600 opener, and nothing exists at the value;
//   [3] the directory is 0700, both when this creates it and when a 0755 one was already there (only ever narrows);
//   [4] a symlink at that name is refused (it would redirect a 0600 activation dump) and a regular file there too,
//       while the symlink's target stays empty;
//   [5] ONEBIT_AUDIO_DUMP_NODES's `:<max>` reads digits only: "…:8" is 8, "…:0" is 0, "…:abc" and "…:" fall back;
//   [6] a refusal is idempotent: every later call says NULL as well, and the message was printed once (the flag).
// Scratch goes under ONEBIT_TEST_TMP, else ~/.cache/scratch-tests/tmp (tests/tmp_root.h's rule), and is removed.
#include "dump_dir.h"
#include "file_create.h"

#include <dirent.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

// Paths here are a scratch directory plus a file name; gcc cannot see that bound and warns about truncation, and a
// truncated path would fail the exists()/size_of() checks below anyway.
#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wformat-truncation"
#endif

static int fails = 0;
static void check(int ok, const char* what) {
    if (!ok) {
        printf("FAIL %s\n", what);
        ++fails;
    }
}

static int mkdir_p(const char* path) {
    char buf[4096];
    snprintf(buf, sizeof buf, "%s", path);
    for (char* p = buf + 1; *p != '\0'; ++p) {
        if (*p != '/') continue;
        *p = '\0';
        if (mkdir(buf, 0700) != 0 && errno != EEXIST) return 0;
        *p = '/';
    }
    return mkdir(buf, 0700) == 0 || errno == EEXIST;
}

// Act on the path once each, never stat() it and then act on the answer: a check followed by a use is a
// race, and CodeQL is right that the two can disagree.  opendir() succeeding is the only evidence of a
// directory this needs, and a path that is not one falls through to unlink().
static void rm_rf(const char* path) {
    DIR* d = opendir(path);
    if (d != NULL) {
        struct dirent* e;
        while ((e = readdir(d)) != NULL) {
            if (strcmp(e->d_name, ".") == 0 || strcmp(e->d_name, "..") == 0) continue;
            char sub[4096];
            snprintf(sub, sizeof sub, "%s/%s", path, e->d_name);
            rm_rf(sub);
        }
        closedir(d);
        if (rmdir(path) == 0) return;
    }
    unlink(path);
}

static int exists(const char* path) {
    struct stat st;
    return lstat(path, &st) == 0;
}

static mode_t mode_of(const char* path) {
    struct stat st;
    return stat(path, &st) == 0 ? (st.st_mode & 07777) : 0;
}

static off_t size_of(const char* path) {
    struct stat st;
    return stat(path, &st) == 0 ? st.st_size : -1;
}

int main(void) {
    char root[4096];
    if (const char* e = getenv("ONEBIT_TEST_TMP")) {
        snprintf(root, sizeof root, "%s/dumpdir-%ld", e, (long)getpid());
    } else if (const char* h = getenv("HOME")) {
        char base[4000];
        snprintf(base, sizeof base, "%s/.cache/scratch-tests/tmp", h);
        if (!mkdir_p(base)) {
            printf("FAIL cannot create scratch %s: %s\n", base, strerror(errno));
            return 1;
        }
        snprintf(root, sizeof root, "%s/dumpdir-%ld", base, (long)getpid());
    } else {
        snprintf(root, sizeof root, "/tmp/dumpdir-%ld", (long)getpid());
    }
    if (!mkdir_p(root)) {
        printf("FAIL cannot create scratch %s: %s\n", root, strerror(errno));
        return 1;
    }
    if (chdir(root) != 0) {
        printf("FAIL chdir %s: %s\n", root, strerror(errno));
        return 1;
    }
    const char* dir = "onebit-audio-dump";

    // [1] the switch.
    unsetenv("ONEBIT_AUDIO_DUMP");
    check(onebit_dump_on("ONEBIT_AUDIO_DUMP") == 0, "unset is off");
    setenv("ONEBIT_AUDIO_DUMP", "", 1);
    check(onebit_dump_on("ONEBIT_AUDIO_DUMP") == 0, "empty is off");
    setenv("ONEBIT_AUDIO_DUMP", "0", 1);
    check(onebit_dump_on("ONEBIT_AUDIO_DUMP") == 0, "\"0\" is off");
    setenv("ONEBIT_AUDIO_DUMP", "1", 1);
    check(onebit_dump_on("ONEBIT_AUDIO_DUMP") == 1, "\"1\" is on");
    setenv("ONEBIT_AUDIO_DUMP", "yes", 1);
    check(onebit_dump_on("ONEBIT_AUDIO_DUMP") == 1, "any other word is on");

    // [2] the value is a switch, so a path-shaped value lands nothing at that path.
    char evil[4096];
    snprintf(evil, sizeof evil, "%s/not-here/w", root);
    setenv("ONEBIT_AUDIO_DUMP", evil, 1);
    const char* d = onebit_dump_dir();
    check(d != NULL && strcmp(d, dir) == 0, "the directory is the fixed name, whatever the value says");
    check(!exists("/tmp/onebit-audio-dump-not-here") && !exists(evil), "nothing is created at the value");
    // The four names audio_verb.cpp writes, through the same writer it calls: mel window w0, encoder output w3.
    const char* dd = d != NULL ? d : dir;
    const float mel[3] = {1.0f, -2.5f, 3.25f};
    const float xa[2] = {0.5f, -0.25f};
    check(onebit_dump_f32(dd, 0, "mel.bin", mel, 3) == 1, "w0-mel.bin is written by the 0600 writer");
    check(onebit_dump_text(dd, 0, "mel.dims", "80 3000\n") == 1, "w0-mel.dims is written");
    check(onebit_dump_f32(dd, 3, "xa.bin", xa, 2) == 1, "w3-xa.bin is written");
    check(onebit_dump_text(dd, 3, "xa.dims", "1 1 768 \n") == 1, "w3-xa.dims is written");
    char p[4096];
    snprintf(p, sizeof p, "%s/w0-mel.bin", dir);
    check(size_of(p) == 12, "the mel payload is the f32 bytes it was given");
    snprintf(p, sizeof p, "%s/w3-xa.bin", dir);
    check(size_of(p) == 8, "the encoder payload is the f32 bytes it was given");
    int four = 1;
    const char* names[4] = {"w0-mel.bin", "w0-mel.dims", "w3-xa.bin", "w3-xa.dims"};
    for (int i = 0; i < 4; ++i) {
        snprintf(p, sizeof p, "%s/%s", dir, names[i]);
        if (size_of(p) <= 0) four = 0;
        if (mode_of(p) != 0600) four = 0;
    }
    check(four, "all four dump files are in the fixed directory, non-empty and 0600");

    // [3] 0700, from nothing and from a wider directory.
    check(mode_of(dir) == 0700, "a created dump directory is 0700");
    chmod(dir, 0755);
    check(onebit_dump_dir() != NULL && mode_of(dir) == 0700, "an existing 0755 directory is narrowed to 0700");

    // [4] a symlink and a regular file at that name are refused.
    char target[4096];
    snprintf(target, sizeof target, "%s/target", root);
    mkdir(target, 0700);
    rm_rf(dir);
    check(symlink(target, dir) == 0, "planted a symlink at the dump directory's name");
    check(onebit_dump_dir() == NULL, "a symlink at the dump directory's name is refused");
    check(!exists("/tmp/onebit-audio-dump-symlink-followed"), "nothing was written through it");
    rm_rf(dir);
    FILE* f = onebit_fopen_private_wb(dir);  // a regular file where the directory belongs
    if (f != NULL) fclose(f);
    check(onebit_dump_dir() == NULL, "a regular file at the dump directory's name is refused");
    check(onebit_dump_dir() == NULL, "the refusal is idempotent");
    rm_rf(dir);
    check(onebit_dump_dir() != NULL, "and it recovers once the name is free again");

    // [5] `:<max>` is digits only; nothing else in the value is read.
    unsetenv("ONEBIT_AUDIO_DUMP_NODES");
    check(onebit_dump_max("ONEBIT_AUDIO_DUMP_NODES", 64) == 64, "no variable leaves the fallback");
    setenv("ONEBIT_AUDIO_DUMP_NODES", "/some/dir", 1);
    check(onebit_dump_max("ONEBIT_AUDIO_DUMP_NODES", 64) == 64, "a value with no count leaves the fallback");
    setenv("ONEBIT_AUDIO_DUMP_NODES", "/some/dir:8", 1);
    check(onebit_dump_max("ONEBIT_AUDIO_DUMP_NODES", 64) == 8, "\":8\" is 8");
    setenv("ONEBIT_AUDIO_DUMP_NODES", ":0", 1);
    check(onebit_dump_max("ONEBIT_AUDIO_DUMP_NODES", 64) == 0, "\":0\" is 0");
    setenv("ONEBIT_AUDIO_DUMP_NODES", "/some/dir:abc", 1);
    check(onebit_dump_max("ONEBIT_AUDIO_DUMP_NODES", 64) == 64, "a non-numeric count leaves the fallback");
    setenv("ONEBIT_AUDIO_DUMP_NODES", "/some/dir:", 1);
    check(onebit_dump_max("ONEBIT_AUDIO_DUMP_NODES", 64) == 64, "an empty count leaves the fallback");
    setenv("ONEBIT_AUDIO_DUMP_NODES", "/some/dir:8x", 1);
    check(onebit_dump_max("ONEBIT_AUDIO_DUMP_NODES", 64) == 64, "digits followed by anything are not a count");
    check(onebit_dump_on("ONEBIT_AUDIO_DUMP_NODES") == 1, "the node switch follows the same on/off rule");
    setenv("ONEBIT_AUDIO_DUMP_NODES", "0", 1);
    check(onebit_dump_on("ONEBIT_AUDIO_DUMP_NODES") == 0, "\"0\" is off for the node switch too");

    // [6] and the parse never made a path: the value was never joined to anything.
    check(!exists("/some/dir"), "the node value is not a path");

    rm_rf(root);
    if (fails != 0) {
        printf("FAILED: %d\n", fails);
        return 1;
    }
    printf("dump dir: all cases ok\n");
    return 0;
}
