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
//
// q4nx_write.h -- the one way a Q4NX container's files are created.
//
// `std::ofstream` asks for 0666 and follows a symlink; the container is a file the user asked 1bit to
// write, so it is 0600 and never through a link (tools/ci/file_create_check.py, the same rule
// npu/forward/src/q4nx_forward.cpp follows). One opener, so the next writer cannot pick the weaker one.
#pragma once

#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <string>

namespace onebit::npu {

// A FILE* on a freshly created (or truncated) 0600 file, or nullptr with `errno` set -- ELOOP when the
// name is a symlink, which is the case this refuses on purpose.
inline std::FILE* open_write_0600(const std::string & path) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) {
        return nullptr;
    }
    std::FILE* f = ::fdopen(fd, "wb");
    if (f == nullptr) {
        ::close(fd);
    }
    return f;
}

}  // namespace onebit::npu
