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

/* npuctx.c -- what the amdxdna driver thinks each hardware context holds (engine#3759).
 *
 * Every claim about spatial partitioning on this part so far has been inferred from "two servers started". The driver
 * already knows the answer per context: start_col/num_col/pasid, plus migrations and preemptions, which distinguish a
 * partition bound to one context (spatial) from one time-shared between several. This asks it directly through
 * DRM_IOCTL_AMDXDNA_GET_ARRAY / DRM_AMDXDNA_HW_CONTEXT_ALL.
 *
 * build: the `npuctx` target (CMakeLists.txt, when <drm/amdxdna_accel.h> exists), or gcc -O2 -o npuctx npuctx.c
 * run:   sudo ./npuctx [/dev/accel/accel0]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <stdint.h>
#include <sys/ioctl.h>
#include <drm/amdxdna_accel.h>

#define MAX_CTX 32

int main(int argc, char **argv)
{
    const char *dev = argc > 1 ? argv[1] : "/dev/accel/accel0";
    struct amdxdna_drm_hwctx_entry *e = calloc(MAX_CTX, sizeof(*e));
    if (!e) { perror("calloc"); return 1; }

    int fd = open(dev, O_RDWR);
    if (fd < 0) { fprintf(stderr, "open %s: %s\n", dev, strerror(errno)); free(e); return 1; }

    struct amdxdna_drm_get_array a;
    memset(&a, 0, sizeof(a));
    a.param        = DRM_AMDXDNA_HW_CONTEXT_ALL;
    a.element_size = sizeof(*e);
    a.num_element  = MAX_CTX;
    a.buffer       = (uint64_t)(uintptr_t)e;

    if (ioctl(fd, DRM_IOCTL_AMDXDNA_GET_ARRAY, &a) != 0) {
        fprintf(stderr, "GET_ARRAY(HW_CONTEXT_ALL): %s (errno %d)\n", strerror(errno), errno);
        close(fd); free(e);
        return 2;
    }

    printf("%-4s %-7s %-8s %-9s %-6s %-9s %-10s %s\n",
           "ctx", "pid", "start", "num_col", "pasid", "migrate", "preempt", "state");
    unsigned cols_used = 0;
    for (unsigned i = 0; i < a.num_element; i++) {
        printf("%-4u %-7lld %-8u %-9u %-6u %-9llu %-10llu %u\n",
               e[i].context_id, (long long)e[i].pid, e[i].start_col, e[i].num_col, e[i].pasid,
               (unsigned long long)e[i].migrations, (unsigned long long)e[i].preemptions, e[i].state);
        cols_used += e[i].num_col;
    }
    printf("\n%u context(s), %u column(s) claimed of 8\n", a.num_element, cols_used);   /* 8 = this part's columns */

    close(fd);
    free(e);
    return 0;
}
