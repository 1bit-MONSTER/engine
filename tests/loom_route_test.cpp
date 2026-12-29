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

// The Loom GPU route's pure parts (app/loom_route.h, docs/loom-route.md): the route table and its match, what
// loom-serve's /v1/status means for readiness, and the request/reply normalisation between a llama-server
// client and loom-serve. Header only: no server, no model, no device. tests/loom_route.sh runs `1bit serve`.
#include "loom_route.h"
#include "loom_community.h"
#include "loom_community_default.h"  // generated from registry/loom-community.json
#include "loom_routes_default.h"  // generated from config/loom-routes.json (the table serve ships)

#include <fcntl.h>
#include <sys/stat.h>
#if defined(__APPLE__)
#include <sys/mount.h>
#elif !defined(_WIN32)
#include <sys/vfs.h>
#endif
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <unistd.h>

#if defined(_WIN32)
// engine#3883 Windows: this test drives the Loom route's POSIX side (symlinked cards, the sha256 cache's inode/ctime
// identity and 0700/0600 modes, utimensat). Loom is a Linux route and that cache is off on Windows (app/loom_route.h
// file_identity), so a Windows build skips the whole test; its platform rule (vulkan_earned_for_device with
// Platform::Windows) is checked on Linux, where it is a pure function.
int main() {
    std::puts("SKIP loom_route_test: a Linux route (engine#3883)");
    return 77;
}
#else
namespace {
int failures = 0;
void check(const std::string& what, bool ok) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) failures++;
}
using nlohmann::json;
namespace loom = onebit::loom;
namespace fs = std::filesystem;
}  // namespace

int main() {
    using onebit::loom::StreamShape;
    using onebit::loom::loom_stream_shape;
    {   // engine#3254 review: the shape decides whether the client gets a stream or a status, so a partial line must
        // not be guessed. `"da"` is a prefix of `data:` and used to be classified as "not a stream" -- which handed the
        // client an SSE body under `application/json`, the exact symptom the status pass exists to remove.
        check("a SSE data line is a stream", loom_stream_shape("data: {\"x\":1}\n\n") == StreamShape::Sse);
        check("a half-read marker asks for more bytes", loom_stream_shape("da") == StreamShape::NeedMore);
        check("...and a complete marker with no payload is still a stream",
              loom_stream_shape("data:") == StreamShape::Sse);
        check("event:/id:/comment lines before data: are a stream",
              loom_stream_shape("event: m\nid: 7\n: keepalive\ndata: {}\n\n") == StreamShape::Sse);
        check("a partial event line asks for more bytes", loom_stream_shape("eve") == StreamShape::NeedMore);
        check("a JSON refusal is not a stream", loom_stream_shape("{\"error\":{\"message\":\"no\"}}") == StreamShape::NotSse);
        check("...even when it is split after one brace", loom_stream_shape("{") == StreamShape::NotSse);
        check("an HTML error page is not a stream", loom_stream_shape("<html><body>502</body></html>") == StreamShape::NotSse);
        check("whitespace only says nothing yet", loom_stream_shape("\r\n") == StreamShape::NeedMore);
        check("an empty body says nothing yet", loom_stream_shape("") == StreamShape::NeedMore);
    }

    // sha256 over a stream: the FIPS 180-2 vectors, and one fed in odd-sized pieces across block boundaries
    {
        loom::Sha256 a;
        check("sha256 of \"\"", a.hex() == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        loom::Sha256 b;
        const std::string abc = "abc";
        b.update(reinterpret_cast<const uint8_t*>(abc.data()), abc.size());
        check("sha256 of \"abc\"", b.hex() == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        const std::string m = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        loom::Sha256 c;
        for (size_t i = 0; i < m.size(); i += 7)
            c.update(reinterpret_cast<const uint8_t*>(m.data() + i), std::min<size_t>(7, m.size() - i));
        check("sha256 of the 448-bit vector, fed 7 bytes at a time",
              c.hex() == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    }

    // the shipped table is empty and parses; malformed entries are refused with the reason
    {
        loom::LoomRoutes t;
        std::string err;
        check("an empty table parses", t.parse(R"({"about":"x","routes":[]})", err) && t.routes.empty());
        check("a table without routes is refused", !t.parse(R"({"about":"x"})", err) && err.find("routes") != std::string::npos);
        check("an entry without gate is refused",
              !t.parse(R"({"routes":[{"id":"a","card":"c","match":{"model":["m"]}}]})", err) && err.find("gate") != std::string::npos);
        check("an entry without preset is refused (a card with several presets will not start without one)",
              !t.parse(R"({"routes":[{"id":"a","card":"c","gate":"g","match":{"model":["m"]}}]})", err) && err.find("preset") != std::string::npos);
        check("an entry without match is refused",
              !t.parse(R"({"routes":[{"id":"a","card":"c","gate":"g","preset":"chat"}]})", err) && err.find("match") != std::string::npos);
        check("an unknown key is refused (a typo would silently match everything)",
              !t.parse(R"({"routes":[{"id":"a","card":"c","gate":"g","preset":"chat","match":{"modle":["m"]}}]})", err) &&
                  err.find("modle") != std::string::npos);
        check("a sha256 without its size is refused",
              !t.parse(R"({"routes":[{"id":"a","card":"c","gate":"g","preset":"chat","match":{"gguf_sha256":")" + std::string(64, 'a') +
                       R"("}}]})", err) && err.find("gguf_size") != std::string::npos);
        check("a bad sha256 is refused",
              !t.parse(R"({"routes":[{"id":"a","card":"c","gate":"g","preset":"chat","match":{"gguf_sha256":"xyz","gguf_size":3}}]})", err));
        check("a full entry parses",
              t.parse(R"({"routes":[{"id":"a","card":"c","gate":"g","preset":"chat","device":"amdgpu://",
                          "args":["--memory_bytes=1"],"env":{"K":"V"},
                          "match":{"model":["m"],"gguf_sha256":")" + std::string(64, 'A') + R"(","gguf_size":3}}]})", err) &&
                  t.routes.size() == 1 && t.routes[0].sha256 == std::string(64, 'a') && t.routes[0].env[0] == "K=V" &&
                  t.routes[0].args[0] == "--memory_bytes=1");
    }

    // the match: names, then size, then sha256; the hash is computed only for a file whose size matches
    {
        const fs::path dir = fs::temp_directory_path() / ("loom_route_test_" + std::to_string(::getpid()));
        fs::create_directories(dir);
        const std::string file = (dir / "tiny.gguf").string();
        std::ofstream(file, std::ios::binary) << "abc";
        const std::string abc_sha = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        int hashed = 0;
        auto sha = [&](const std::string& p) { ++hashed; return loom::sha256_of_file(p); };
        loom::LoomRoutes t;
        std::string err;
        t.parse(R"({"routes":[
            {"id":"other-size","card":"c","gate":"g","preset":"chat","match":{"gguf_sha256":")" + abc_sha + R"(","gguf_size":4}},
            {"id":"by-name","card":"c","gate":"g","preset":"chat","match":{"model":["named"]}},
            {"id":"by-sha","card":"c","gate":"g","preset":"chat","match":{"gguf_sha256":")" + abc_sha + R"(","gguf_size":3}}]})", err);
        const loom::LoomRoute* r = loom::match_loom_route(t, file, {"", "tiny", "tiny.gguf"}, sha);
        check("the checkpoint's sha256 + size selects its entry", r && r->id == "by-sha");
        check("and the file was hashed once", hashed == 1);
        hashed = 0;
        r = loom::match_loom_route(t, file, {"named", "tiny", "tiny.gguf"}, sha);
        check("a model name selects its entry (first match wins)", r && r->id == "by-name" && hashed == 0);
        // engine#3905: a gated checkpoint under another file name (no --alias) misses a route that names its models; serve
        // names that route in one line rather than falling back in silence
        {
            loom::LoomRoutes named;
            named.parse(R"({"routes":[{"id":"ink","card":"c","gate":"g","preset":"chat","match":{"gguf_sha256":")" + abc_sha +
                            R"(","gguf_size":3,"model":["Inkling-2-Mini-UD-Q4_K_XL"]}}]})", err);
            hashed = 0;
            check("a renamed checkpoint misses a route that names its models, without being hashed",
                  !loom::match_loom_route(named, file, {"", "tiny", "tiny.gguf"}, sha) && hashed == 0);
            const loom::LoomRoute* sk = loom::name_skipped_loom_route(named, file, {"", "tiny", "tiny.gguf"});
            check("...and name_skipped_loom_route names that route for serve's line", sk && sk->id == "ink");
            check("...but not when the alias names it (the route matches then)",
                  !loom::name_skipped_loom_route(named, file, {"Inkling-2-Mini-UD-Q4_K_XL", "tiny", "tiny.gguf"}));
            loom::LoomRoutes other;
            other.parse(R"({"routes":[{"id":"ink","card":"c","gate":"g","preset":"chat","match":{"gguf_sha256":")" + abc_sha +
                            R"(","gguf_size":4,"model":["Inkling-2-Mini-UD-Q4_K_XL"]}}]})", err);
            check("...and not for a file of another size", !loom::name_skipped_loom_route(other, file, {"", "tiny", "tiny.gguf"}));
        }
        loom::LoomRoutes none;
        none.parse(R"({"routes":[{"id":"x","card":"c","gate":"g","preset":"chat","match":{"gguf_sha256":")" + std::string(64, 'b') +
                       R"(","gguf_size":3}}]})", err);
        hashed = 0;
        check("another checkpoint of the same size is no match", !loom::match_loom_route(none, file, {"tiny"}, sha) && hashed == 1);
        loom::LoomRoutes empty;
        empty.parse(R"({"routes":[]})", err);
        hashed = 0;
        check("the empty table matches nothing and reads nothing", !loom::match_loom_route(empty, file, {"tiny"}, sha) && hashed == 0);
        check("sha256_of_file streams the file", loom::sha256_of_file(file) == abc_sha);

        // engine#3619: the verified sha256 is cached by (device, inode, size, mtime_ns)
        {
            const fs::path cache = dir / "sha-cache";
            const fs::path f = dir / "cached.gguf";
            std::ofstream(f, std::ios::binary) << "abc";
            int n = 0;
            auto h = [&](const std::string& p) { ++n; return loom::sha256_of_file(p); };
            loom::CachedSha c = loom::sha256_of_file_cached(f.string(), cache.string(), h);
            check("cache: first load hashes and writes the record", c.sha == abc_sha && !c.cached && n == 1 && c.note.empty());
            struct stat cst {};
            check("cache: its directory is created 0700", ::lstat(cache.c_str(), &cst) == 0 && (cst.st_mode & 0777) == 0700);
            c = loom::sha256_of_file_cached(f.string(), cache.string(), h);
            check("cache: an unchanged file is a hit (no hash)", c.sha == abc_sha && c.cached && n == 1 && c.verified > 0);
            const auto rec = loom::file_identity(f.string());
            const fs::path recf = cache / (std::to_string(rec->dev) + "-" + std::to_string(rec->ino));
            check("cache: the record is 0600", ::lstat(recf.c_str(), &cst) == 0 && (cst.st_mode & 0777) == 0600);

            // mtime: same bytes, same size, same inode, newer mtime -> hashed again
            struct timespec ts[2] = {{0, UTIME_OMIT}, {rec->mtime_ns / 1000000000 + 10, 123}};
            ::utimensat(AT_FDCWD, f.c_str(), ts, 0);
            c = loom::sha256_of_file_cached(f.string(), cache.string(), h);
            check("cache: a touched file (mtime) is hashed again", !c.cached && n == 2 && c.sha == abc_sha);
            c = loom::sha256_of_file_cached(f.string(), cache.string(), h);
            check("cache: and its new record is then a hit", c.cached && n == 2);

            // content: an in-place rewrite of the SAME size (same inode) with its mtime put back -> hashed again on
            // ctime (review of #3620: rsync -t --inplace, cp -p onto the file, touch -d). The digest is the new bytes'.
            {
                const auto was = loom::file_identity(f.string());
                { std::fstream w(f, std::ios::binary | std::ios::in | std::ios::out); w.seekp(0); w << "x"; }   // "abc" -> "xbc"
                struct timespec keep[2] = {{0, UTIME_OMIT}, {was->mtime_ns / 1000000000, was->mtime_ns % 1000000000}};
                ::utimensat(AT_FDCWD, f.c_str(), keep, 0);
                const auto now2 = loom::file_identity(f.string());
                c = loom::sha256_of_file_cached(f.string(), cache.string(), h);
                check("cache: a same-size in-place rewrite with mtime restored is hashed again (ctime)",
                      now2->ino == was->ino && now2->size == was->size && now2->mtime_ns == was->mtime_ns && !c.cached &&
                      n == 3 && c.sha == loom::sha256_of_file(f.string()) && c.sha != abc_sha);
                std::ofstream(f, std::ios::binary | std::ios::trunc) << "abc";   // back to "abc" for the arms below
                c = loom::sha256_of_file_cached(f.string(), cache.string(), h);
                check("cache: ... and the restored file is hashed once more", !c.cached && n == 4 && c.sha == abc_sha);
                n = 2;   // the arms below count from here
            }
            // a record of format 1 (no ctime) is a miss and is rewritten as format 2
            {
                const auto v = loom::file_identity(f.string());
                const fs::path r1 = cache / (std::to_string(v->dev) + "-" + std::to_string(v->ino));
                std::ofstream(r1, std::ios::binary | std::ios::trunc) << "1 " << v->size << " " << v->mtime_ns << " " << abc_sha << " 1\n";
                ::chmod(r1.c_str(), 0600);
                c = loom::sha256_of_file_cached(f.string(), cache.string(), h);
                std::ifstream back(r1);
                int ver = 0;
                back >> ver;
                check("cache: a format-1 record is a miss, rewritten as format 2", !c.cached && n == 3 && ver == 2);
                n = 2;
            }
            // size: an in-place write that keeps the inode and puts the mtime back -> hashed again on the size
            const auto before = loom::file_identity(f.string());
            std::ofstream(f, std::ios::binary | std::ios::app) << "d";
            struct timespec back[2] = {{0, UTIME_OMIT}, {before->mtime_ns / 1000000000, before->mtime_ns % 1000000000}};
            ::utimensat(AT_FDCWD, f.c_str(), back, 0);
            const auto grown = loom::file_identity(f.string());
            c = loom::sha256_of_file_cached(f.string(), cache.string(), h);
            check("cache: a size change (same inode + mtime) is hashed again",
                  grown->ino == before->ino && grown->mtime_ns == before->mtime_ns && !c.cached && n == 3 &&
                  c.sha == "88d4266fd4e6338d13b845fcf289579d209c897823b9217da3e161936f031589");

            // inode: another file renamed over it, same size and mtime as the record -> hashed again
            const auto cur = loom::file_identity(f.string());
            const fs::path g = dir / "other.gguf";
            std::ofstream(g, std::ios::binary) << "abce";
            struct timespec same[2] = {{0, UTIME_OMIT}, {cur->mtime_ns / 1000000000, cur->mtime_ns % 1000000000}};
            ::utimensat(AT_FDCWD, g.c_str(), same, 0);
            fs::rename(g, f);
            const auto swapped = loom::file_identity(f.string());
            c = loom::sha256_of_file_cached(f.string(), cache.string(), h);
            check("cache: a file renamed over it (new inode, same size + mtime) is hashed again",
                  swapped->ino != cur->ino && swapped->size == cur->size && swapped->mtime_ns == cur->mtime_ns && !c.cached &&
                  n == 4 && c.sha != "88d4266fd4e6338d13b845fcf289579d209c897823b9217da3e161936f031589");

            // a record someone else could have written is not trusted
            const auto now = loom::file_identity(f.string());
            const fs::path nrec = cache / (std::to_string(now->dev) + "-" + std::to_string(now->ino));
            ::chmod(nrec.c_str(), 0620);   // group-writable (world-writable is refused the same way: S_IWGRP | S_IWOTH)
            c = loom::sha256_of_file_cached(f.string(), cache.string(), h);
            check("cache: a group-writable record is ignored (hashed)", !c.cached && n == 5);
            ::chmod(nrec.c_str(), 0600);
            c = loom::sha256_of_file_cached(f.string(), cache.string(), h);
            check("cache: the rewritten record is a hit", c.cached && n == 5);
            ::chmod(cache.c_str(), 0720);
            c = loom::sha256_of_file_cached(f.string(), cache.string(), h);
            check("cache: a group-writable directory is ignored and not written",
                  !c.cached && n == 6 && !c.note.empty());
            ::chmod(cache.c_str(), 0700);
            // a forged digest in a trusted record is the owner's own doing; a malformed one is ignored
            std::ofstream(nrec, std::ios::binary | std::ios::trunc) << "2 " << now->size << " " << now->mtime_ns << " " << now->ctime_ns << " nothex 1\n";
            c = loom::sha256_of_file_cached(f.string(), cache.string(), h);
            check("cache: a malformed record is ignored (hashed, rewritten)", !c.cached && n == 7 && c.sha.size() == 64);
            fs::remove(nrec);
            const fs::path link = cache / "decoy";
            fs::create_symlink(dir / "cached.gguf", link);
            check("cache: a symlink is never a trusted record", !loom::sha_cache_entry_trusted(link.string(), false));
            check("cache: the test's own filesystem has fine timestamps (else the arms above test nothing)",
                  !loom::coarse_timestamps(f.string()));
            // no cache dir = plain hash; an unreadable file = "" and nothing written
            // a file written while it is hashed: the digest is returned but never cached
            {
                const fs::path w = dir / "written.gguf";
                std::ofstream(w, std::ios::binary) << "abc";
                const auto wid = loom::file_identity(w.string());
                const fs::path wrec = cache / (std::to_string(wid->dev) + "-" + std::to_string(wid->ino));
                // The inode of the file `other.gguf` renamed over `f` above is freed; the filesystem may hand
                // it to `w`, and that inode's stale record is still on disk. That is not this arm's record.
                fs::remove(wrec);
                auto racing = [&](const std::string& p) {
                    std::string d = loom::sha256_of_file(p);
                    std::ofstream(p, std::ios::binary | std::ios::app) << "x";   // a writer appends mid-hash
                    return d;
                };
                c = loom::sha256_of_file_cached(w.string(), cache.string(), racing);
                check("cache: a file changed during its hash is not cached", !c.cached && !c.note.empty() && !fs::exists(wrec));
            }
            c = loom::sha256_of_file_cached(f.string(), "", h);
            check("cache: no directory = hash every time", !c.cached && n == 8);
            c = loom::sha256_of_file_cached((dir / "missing.gguf").string(), cache.string(), h);
            check("cache: a missing file = \"\"", c.sha.empty() && !c.cached);
            check("cache dir: env > XDG_STATE_HOME > HOME; set-but-empty env = off",
                  loom::default_sha_cache_dir("/c", "/x", "/h") == "/c" && loom::default_sha_cache_dir("", "/x", "/h").empty() &&
                  loom::default_sha_cache_dir(nullptr, "/x", "/h") == "/x/1bit/loom-route-sha" &&
                  loom::default_sha_cache_dir(nullptr, nullptr, "/h") == "/h/.local/state/1bit/loom-route-sha" &&
                  loom::default_sha_cache_dir(nullptr, "", "").empty());
        }

        // the card: a directory means its model.json; model.id is the registered name
        fs::create_directories(dir / "card");
        std::ofstream(dir / "card" / "model.json") << R"({"model":{"id":"Org/Model-1"}})";
        loom::LoomRoute cr;
        cr.card = "card";
        const std::string card = loom::loom_card_path(cr, dir.string());
        std::string why;
        check("a relative card directory resolves to its model.json under the cards dir",
              card == (dir / "card" / "model.json").string());
        check("the card's model.id is read", loom::loom_card_model_id(card, why) == "Org/Model-1");
        loom::LoomRoute up;
        up.card = "../card";
        check("a relative card that climbs out of the cards dir is refused", loom::loom_card_path(up, (dir / "sub").string()).empty());
        std::ofstream(dir / "card" / "other.json") << "{}";
        loom::LoomRoute wrong;
        wrong.card = "card/other.json";
        check("a card file that is not model.json is refused", loom::loom_card_path(wrong, dir.string()).empty());
        loom::LoomRoute gone;
        gone.card = "nope";
        check("a card that does not exist is refused", loom::loom_card_path(gone, dir.string()).empty());
        check("a missing card says so", loom::loom_card_model_id((dir / "none.json").string(), why).empty() &&
                                            why.find("cannot read") != std::string::npos);
        std::ofstream(dir / "card" / "embed.json") << R"({"model":{"id":"Org/Embed-1"},)"
            R"("services":{"embed":{"kind":"embedding","version":1}},)"
            R"("presets":{"embedding":{"service":"embed"}}})";
        std::string embed_id, embed_preset, embed_why;
        check("an embedding card names its model and one preset",
              loom::loom_card_embedding((dir / "card" / "embed.json").string(), embed_id, embed_preset, embed_why) &&
                  embed_id == "Org/Embed-1" && embed_preset == "embedding");
        std::ofstream(dir / "card" / "chat.json") << R"({"model":{"id":"Org/Chat-1"},)"
            R"("services":{"chat":{"kind":"text"}},"presets":{"chat":{"service":"chat"}}})";
        check("a chat card is not an embedding card",
              !loom::loom_card_embedding((dir / "card" / "chat.json").string(), embed_id, embed_preset, embed_why) &&
                  embed_why.find("no embedding service") != std::string::npos);

        // engine#3350: a card's parameter/ links follow the model serve was given (whatever snapshot the pull made)
        fs::create_directories(dir / "lc" / "parameter");
        fs::create_directories(dir / "snap");
        std::ofstream(dir / "lc" / "model.json") << R"({"model":{"id":"M"},"variants":{"gguf":{"services":{"chat":{"parameters":{)"
            R"("model":{"files":[{"path":"parameter/m.gguf","origin":"@checkpoint/m.gguf"}]},)"
            R"("draft":{"files":[{"path":"parameter/d.gguf","origin":"@checkpoint/d.gguf"}]},)"
            R"("tok":{"files":[{"path":"tokenizer.json","origin":"tokenizer.json"}]},)"
            R"("bad":{"files":[{"path":"../escape.gguf","origin":"@checkpoint/x.gguf"}]},)"
            R"("abs":{"files":[{"path":")" + (dir / "victim-link").string() + R"(","origin":"@checkpoint/x.gguf"}]},)"
            R"("via":{"files":[{"path":"outdir/v.gguf","origin":"@checkpoint/x.gguf"}]}}}}}}})";
        // a symlink the machine owns, outside the card: an absolute card path must not delete and re-point it
        fs::create_directories(dir / "elsewhere");
        fs::create_symlink(dir / "elsewhere" / "real-target", dir / "victim-link");
        // a symlinked directory inside the card that leads out of it
        fs::create_directory_symlink(dir / "elsewhere", dir / "lc" / "outdir");
        std::ofstream(dir / "snap" / "m.gguf") << "m";
        std::ofstream(dir / "snap" / "d.gguf") << "d";
        std::ofstream(dir / "snap" / "x.gguf") << "x";
        fs::create_symlink(dir / "old-rev" / "m.gguf", dir / "lc" / "parameter" / "m.gguf");   // the lock's revision: dangling
        std::string lwhy;
        const int made = loom::loom_link_card_parameters((dir / "lc" / "model.json").string(), (dir / "snap" / "m.gguf").string(), lwhy);
        check("a dangling weight link and a missing one are pointed beside the served model", made == 2 && lwhy.empty() &&
              fs::read_symlink(dir / "lc" / "parameter" / "m.gguf") == dir / "snap" / "m.gguf" &&
              fs::read_symlink(dir / "lc" / "parameter" / "d.gguf") == dir / "snap" / "d.gguf");
        check("a path that climbs out of the card is not linked", !fs::exists(fs::symlink_status(dir / "escape.gguf")));
        check("an ABSOLUTE card path does not re-point a symlink outside the card (serve runs as root)",
              fs::read_symlink(dir / "victim-link") == dir / "elsewhere" / "real-target");
        check("a symlinked directory in the card does not lead a link out of it",
              !fs::exists(fs::symlink_status(dir / "elsewhere" / "v.gguf")));
        check("a second call changes nothing",
              loom::loom_link_card_parameters((dir / "lc" / "model.json").string(), (dir / "snap" / "m.gguf").string(), lwhy) == 0);
        fs::remove(dir / "lc" / "parameter" / "d.gguf");
        std::ofstream(dir / "lc" / "parameter" / "d.gguf") << "a real copy";                      // --materialize=copy
        loom::loom_link_card_parameters((dir / "lc" / "model.json").string(), (dir / "snap" / "m.gguf").string(), lwhy);
        check("a real file in parameter/ is never replaced", !fs::is_symlink(fs::symlink_status(dir / "lc" / "parameter" / "d.gguf")));

        // engine#3528: a RELATIVE -m (as the payload README's own `./1bit serve -m model.gguf`) is linked by its absolute
        // path - the link target used to be written relative to the cards directory, where it dangles
        fs::create_directories(dir / "lc_rel" / "parameter");
        std::ofstream(dir / "lc_rel" / "model.json") << R"({"model":{"id":"M2"},"variants":{"gguf":{"services":{"chat":{"parameters":{)"
            R"("model":{"files":[{"path":"parameter/m.gguf","origin":"@checkpoint/m.gguf"}]}}}}}}})";
        {
            const fs::path was = fs::current_path();
            fs::current_path(dir);
            std::string rwhy;
            const int rmade = loom::loom_link_card_parameters((dir / "lc_rel" / "model.json").string(), "snap/m.gguf", rwhy);
            const fs::path tgt = fs::read_symlink(dir / "lc_rel" / "parameter" / "m.gguf");
            fs::current_path(was);
            // /tmp is a symlink on this box, so the link target is the resolved absolute path while `dir` keeps the
            // spelling it was given: compare the file, not the string (the arm is about "absolute and the right file").
            check("a relative model path is linked by its ABSOLUTE path (engine#3528)",
                  rmade == 1 && tgt.is_absolute() && fs::equivalent(tgt, dir / "snap" / "m.gguf") &&
                      fs::exists(dir / "lc_rel" / "parameter" / "m.gguf"));
        }
        // engine#3528: the defaults when no flag and no environment says (a shell on the appliance has neither)
        check("cards: --loom-cards wins over everything", loom::default_cards_dir("/x", "/env", true, "/xdg", "/home/u") == "/x");
        check("cards: ONEBIT_LOOM_CARDS wins over the appliance dir", loom::default_cards_dir("", "/env", true, "/xdg", "/home/u") == "/env");
        check("cards: the appliance's /data/loom-cards when it exists", loom::default_cards_dir("", nullptr, true, "/xdg", "/home/u") == "/data/loom-cards");
        check("cards: an empty ONEBIT_LOOM_CARDS is ignored", loom::default_cards_dir("", "", true, nullptr, "/home/u") == "/data/loom-cards");
        check("cards: elsewhere, XDG then HOME as before",
              loom::default_cards_dir("", nullptr, false, "/xdg", "/home/u") == "/xdg/1bit/loom-cards" &&
              loom::default_cards_dir("", nullptr, false, nullptr, "/home/u") == "/home/u/.cache/1bit/loom-cards" &&
              loom::default_cards_dir("", nullptr, false, nullptr, nullptr).empty());
        check("loom-serve: flag > ONEBIT_LOOM_SERVE > the payload's beside the binary > PATH",
              loom::default_loom_serve_path("/f", "/e", "/b") == "/f" && loom::default_loom_serve_path("", "/e", "/b") == "/e" &&
              loom::default_loom_serve_path("", nullptr, "/opt/1bit-package/loom/loom-serve") == "/opt/1bit-package/loom/loom-serve" &&
              loom::default_loom_serve_path("", "", "") == "loom-serve");
        {
            // BACKLOG (pi-glmacc 12-13, `--device hrx` + a Loom card): the bare default was launched with no loom-serve
            // installed, the child exited 127 and serve never came up. Serve asks this first and keeps the llama.cpp route.
            const fs::path bin = dir / "lsbin";
            fs::create_directories(bin);
            std::ofstream(bin / "loom-serve") << "#!/bin/sh\n";
            fs::permissions(bin / "loom-serve", fs::perms::owner_all);
            std::ofstream(bin / "noexec") << "x";
            const std::string path_env = "/nonexistent-dir::" + bin.string();
            std::string lwhy;
            check("loom-serve: the bare name is found on PATH", loom::loom_serve_runnable("loom-serve", path_env.c_str(), lwhy));
            lwhy.clear();
            check("loom-serve: the bare name with no PATH entry holding it is not runnable, and says where it looked",
                  !loom::loom_serve_runnable("loom-serve", "/nonexistent-dir", lwhy) && lwhy.find("PATH") != std::string::npos);
            lwhy.clear();
            check("loom-serve: an unset PATH finds nothing", !loom::loom_serve_runnable("loom-serve", nullptr, lwhy));
            lwhy.clear();
            check("loom-serve: a path is used as given", loom::loom_serve_runnable((bin / "loom-serve").string(), "", lwhy));
            lwhy.clear();
            check("loom-serve: a missing path is named",
                  !loom::loom_serve_runnable((bin / "absent").string(), "", lwhy) && lwhy.find("absent") != std::string::npos);
            lwhy.clear();
            check("loom-serve: a file without execute permission is not runnable",
                  !loom::loom_serve_runnable((bin / "noexec").string(), "", lwhy));
            lwhy.clear();
            check("loom-serve: a directory is not runnable", !loom::loom_serve_runnable(bin.string(), "", lwhy));
        }
        // the card's lock names a size per weight file: a sibling of another size (the repo replaced the file under the
        // card's name, as unsloth/Inkling-2-Mini-GGUF is about to do with its DSpark drafter) is refused, not linked
        fs::remove(dir / "lc" / "parameter" / "d.gguf");
        fs::remove(dir / "lc" / "parameter" / "m.gguf");
        std::ofstream(dir / "lc" / "model.json.lock") << R"({"files":[{"origin":"@checkpoint/m.gguf","size":1},)"
            R"({"origin":"@checkpoint/d.gguf","size":99}]})";
        bool refused = false;
        std::string swhy;
        const int sm = loom::loom_link_card_parameters((dir / "lc" / "model.json").string(), (dir / "snap" / "m.gguf").string(),
                                                       swhy, &refused);
        // a link the card needs but cannot write (a read-only parameter/ dir: a non-root shell vs the appliance's root-owned
        // /data/loom-cards) refuses the card, so serve takes the llama.cpp route instead of starting Loom on a missing link
        {
            fs::create_directories(dir / "lc5" / "parameter");
            std::ofstream(dir / "lc5" / "model.json") << R"({"model":{"id":"M5"},"variants":{"gguf":{"services":{"chat":{"parameters":{)"
                R"("model":{"files":[{"path":"parameter/m.gguf","origin":"@checkpoint/m.gguf"}]}}}}}}})";
            fs::permissions(dir / "lc5" / "parameter", fs::perms::owner_read | fs::perms::owner_exec);
            bool r5 = false;
            std::string w5;
            const int n5 = loom::loom_link_card_parameters((dir / "lc5" / "model.json").string(), (dir / "snap" / "m.gguf").string(), w5, &r5);
            if (geteuid() == 0) {
                std::printf("skip (running as root, a read-only dir does not stop root): a link that cannot be written refuses the card\n");
            } else {
                check("a link that cannot be written refuses the card (and says why)",
                      n5 == 0 && r5 && w5.find("cannot link") != std::string::npos);
            }
            fs::permissions(dir / "lc5" / "parameter", fs::perms::owner_all);
            // review (cl-flm): a STALE link that cannot be replaced (another model's file, read-only dir) also refuses
            std::error_code rm_ec;   // as root the first arm did link m.gguf: start the stale case from a known link
            fs::remove(dir / "lc5" / "parameter" / "m.gguf", rm_ec);
            fs::create_symlink(dir / "snap" / "d.gguf", dir / "lc5" / "parameter" / "m.gguf");
            fs::permissions(dir / "lc5" / "parameter", fs::perms::owner_read | fs::perms::owner_exec);
            bool r6 = false;
            std::string w6;
            loom::loom_link_card_parameters((dir / "lc5" / "model.json").string(), (dir / "snap" / "m.gguf").string(), w6, &r6);
            if (geteuid() == 0) {
                std::printf("skip (running as root): a stale link that cannot be replaced refuses the card\n");
            } else {
                check("a stale link that cannot be replaced refuses the card (not served on the stale target)",
                      r6 && w6.find("cannot replace") != std::string::npos &&
                      w6.find("writable") != std::string::npos &&
                      fs::read_symlink(dir / "lc5" / "parameter" / "m.gguf") == dir / "snap" / "d.gguf");
            }
            fs::permissions(dir / "lc5" / "parameter", fs::perms::owner_all);
        }
        // review (cl-hf): the same refusal, ROOT-PROOF (CI's build container runs as root): `parameter` is a regular file,
        // so no link can be made under it whoever runs the test
        {
            fs::create_directories(dir / "lc6");
            std::ofstream(dir / "lc6" / "model.json") << R"({"model":{"id":"M6"},"variants":{"gguf":{"services":{"chat":{"parameters":{)"
                R"("model":{"files":[{"path":"parameter/m.gguf","origin":"@checkpoint/m.gguf"}]}}}}}}})";
            std::ofstream(dir / "lc6" / "parameter") << "not a directory";
            bool r7 = false;
            std::string w7;
            const int n7 = loom::loom_link_card_parameters((dir / "lc6" / "model.json").string(), (dir / "snap" / "m.gguf").string(), w7, &r7);
            check("a link whose directory cannot exist refuses the card, also as root (and says why)",
                  n7 == 0 && r7 && w7.find("cannot create") != std::string::npos);
        }
        // engine#3553 review: another named origin's weight (the native Inkling card's `@mxfp8/` experts, pulled from their
        // own repo) must be in place in the variant that serves this model, or the card is refused naming the repo to pull
        {
            fs::create_directories(dir / "lc7" / "parameter");
            std::ofstream(dir / "lc7" / "model.json") << R"({"model":{"id":"M7"},"origins":{"checkpoint":{"kind":"hf","repository":"u/ck"},)"
                R"("mxfp8":{"kind":"hf","repository":"org/mxfp8-experts"}},"variants":{)"
                R"("gguf":{"services":{"chat":{"parameters":{"model":{"files":[{"path":"parameter/m.gguf","origin":"@checkpoint/m.gguf"},)"
                R"({"path":"parameter/x.safetensors","origin":"@mxfp8/x.safetensors"}]}}}}},)"
                R"("other":{"services":{"chat":{"parameters":{"model":{"files":[{"path":"parameter/o.gguf","origin":"@checkpoint/o.gguf"},)"
                R"({"path":"parameter/y.safetensors","origin":"@mxfp8/y.safetensors"}]}}}}}}})";
            std::ofstream(dir / "lc7" / "model.json.lock") << R"({"files":[{"origin":"@checkpoint/m.gguf","size":1},)"
                R"({"origin":"@mxfp8/x.safetensors","size":3},{"origin":"@mxfp8/y.safetensors","size":3}]})";
            bool r8 = false;
            std::string w8;
            loom::loom_link_card_parameters((dir / "lc7" / "model.json").string(), (dir / "snap" / "m.gguf").string(), w8, &r8);
            check("a missing @mxfp8/ weight in the served variant refuses the card and names the origin, size and repo",
                  r8 && w8.find("@mxfp8/x.safetensors (3 B) is not linked") != std::string::npos &&
                  w8.find("org/mxfp8-experts") != std::string::npos &&
                  (w8.find("pull org/mxfp8-experts") != std::string::npos ||
                   w8.find("org/mxfp8-experts is fetched by this box") != std::string::npos) &&
                  w8.find("y.safetensors") == std::string::npos);
            std::ofstream(dir / "snap" / "x.safetensors") << "xyz";
            fs::create_symlink(dir / "snap" / "x.safetensors", dir / "lc7" / "parameter" / "x.safetensors");
            bool r9 = false;
            std::string w9;
            loom::loom_link_card_parameters((dir / "lc7" / "model.json").string(), (dir / "snap" / "m.gguf").string(), w9, &r9);
            check("...linked at the lock's size it is served (and the unused variant's absent @mxfp8/ file does not refuse)",
                  !r9 && w9.empty());
            fs::remove(dir / "lc7" / "parameter" / "x.safetensors");
            std::ofstream(dir / "snap" / "x2.safetensors") << "another size";
            fs::create_symlink(dir / "snap" / "x2.safetensors", dir / "lc7" / "parameter" / "x.safetensors");
            bool r10 = false;
            std::string w10;
            loom::loom_link_card_parameters((dir / "lc7" / "model.json").string(), (dir / "snap" / "m.gguf").string(), w10, &r10);
            check("...and one of another size than the lock refuses the card",
                  r10 && w10.find("@mxfp8/x.safetensors (3 B) has another size") != std::string::npos);
        }
        // engine#3553 review (cl-hf): the named origin's file is in the HF cache, but in the snapshot of the repo's head (a
        // pull by `main`), not the lock's revision boot linked: serve finds it there by the lock's size, sha256 breaking a tie
        {
            const fs::path hub = dir / "hub";
            const fs::path ckdir = hub / "models--u--ck" / "snapshots" / "r1";
            fs::create_directories(ckdir);
            std::ofstream(ckdir / "m.gguf") << "m";
            const fs::path mx = hub / "models--org--mxfp8-experts" / "snapshots";
            fs::create_directories(mx / "head1");
            fs::create_directories(mx / "head2");
            std::ofstream(mx / "head1" / "x.safetensors") << "abc";   // same size, other bytes: must lose on sha
            std::ofstream(mx / "head2" / "x.safetensors") << "xyz";
            fs::create_directories(dir / "lc8" / "parameter");
            std::ofstream(dir / "lc8" / "model.json") << R"({"model":{"id":"M8"},"origins":{"checkpoint":{"kind":"hf","repository":"u/ck"},)"
                R"("mxfp8":{"kind":"hf","repository":"org/mxfp8-experts"}},"variants":{)"
                R"("gguf":{"services":{"chat":{"parameters":{"model":{"files":[{"path":"parameter/m.gguf","origin":"@checkpoint/m.gguf"},)"
                R"({"path":"parameter/x.safetensors","origin":"@mxfp8/x.safetensors"}]}}}}}}})";
            std::ofstream(dir / "lc8" / "model.json.lock") << R"({"files":[{"origin":"@checkpoint/m.gguf","size":1},)"
                R"({"origin":"@mxfp8/x.safetensors","size":3,"sha256":")" + loom::sha256_of_file((mx / "head2" / "x.safetensors").string()) + R"("}]})";
            fs::create_symlink(mx / "lockrev" / "x.safetensors", dir / "lc8" / "parameter" / "x.safetensors");   // boot's link: dangling
            bool r11 = false;
            std::string w11;
            loom::loom_link_card_parameters((dir / "lc8" / "model.json").string(), (ckdir / "m.gguf").string(), w11, &r11);
            check("a named origin's file in another snapshot of its repo is found by the lock's size + sha256 and linked",
                  !r11 && w11.empty() && fs::canonical(dir / "lc8" / "parameter" / "x.safetensors") == fs::canonical(mx / "head2" / "x.safetensors"));
            // review (cl-release): ONE same-size file in another snapshot, but other bytes (a re-quantised companion): refused
            fs::remove_all(mx);
            fs::remove(dir / "lc8" / "parameter" / "x.safetensors");
            fs::create_directories(mx / "newhead");
            std::ofstream(mx / "newhead" / "x.safetensors") << "abc";
            bool r13 = false;
            std::string w13;
            loom::loom_link_card_parameters((dir / "lc8" / "model.json").string(), (ckdir / "m.gguf").string(), w13, &r13);
            check("a single same-size file of another revision with other bytes is not linked: the card is refused",
                  r13 && !fs::exists(dir / "lc8" / "parameter" / "x.safetensors"));
            // the lock's OWN revision snapshot is taken on its size (no hash: the common case costs nothing)
            std::ofstream(dir / "lc8" / "model.json.lock") << R"({"origins":{"mxfp8":{"requested":{"kind":"hf","repository":"org/mxfp8-experts","revision":"lockrev"},)"
                R"("resolved":{"revision":"lockrev"}}},"files":[{"origin":"@checkpoint/m.gguf","size":1},)"
                R"({"origin":"@mxfp8/x.safetensors","size":3,"sha256":"0000000000000000000000000000000000000000000000000000000000000000"}]})";
            fs::create_directories(mx / "lockrev");
            std::ofstream(mx / "lockrev" / "x.safetensors") << "qrs";
            bool r14 = false;
            std::string w14;
            loom::loom_link_card_parameters((dir / "lc8" / "model.json").string(), (ckdir / "m.gguf").string(), w14, &r14);
            check("the lock's own revision snapshot is linked on its size (not the newer head)",
                  !r14 && fs::canonical(dir / "lc8" / "parameter" / "x.safetensors") == fs::canonical(mx / "lockrev" / "x.safetensors"));
            // review of #3566 (cl-220): a lock revision that is not ONE path component never leaves the HF cache: a
            // same-size file reached by "../../escape" (outside the repo's snapshots) is not linked, the card is refused
            fs::remove(dir / "lc8" / "parameter" / "x.safetensors");
            fs::create_directories(hub / "escape");
            std::ofstream(hub / "escape" / "x.safetensors") << "qrs";   // same size as the lock's, reachable only via ".."
            std::ofstream(dir / "lc8" / "model.json.lock") << R"({"origins":{"mxfp8":{"requested":{"kind":"hf","repository":"org/mxfp8-experts","revision":"../../escape"},)"
                R"("resolved":{"revision":"../../escape"}}},"files":[{"origin":"@checkpoint/m.gguf","size":1},)"
                R"({"origin":"@mxfp8/x.safetensors","size":3,"sha256":"0000000000000000000000000000000000000000000000000000000000000000"}]})";
            fs::remove_all(mx / "lockrev");
            bool r15 = false;
            std::string w15;
            loom::loom_link_card_parameters((dir / "lc8" / "model.json").string(), (ckdir / "m.gguf").string(), w15, &r15);
            check("a lock revision with \"..\" does not link a same-size file outside the HF cache: the card is refused",
                  r15 && !fs::exists(dir / "lc8" / "parameter" / "x.safetensors"));
            fs::remove_all(hub / "escape");
            fs::remove_all(mx);
            fs::remove(dir / "lc8" / "parameter" / "x.safetensors");
            bool r12 = false;
            std::string w12;
            loom::loom_link_card_parameters((dir / "lc8" / "model.json").string(), (ckdir / "m.gguf").string(), w12, &r12);
            check("...and with no snapshot of that repo the card is refused, naming the repo to pull",
                  r12 && w12.find("org/mxfp8-experts") != std::string::npos &&
                      (w12.find("pull org/mxfp8-experts") != std::string::npos ||
                       w12.find("org/mxfp8-experts is fetched by this box") != std::string::npos));
        }
        // a file the card lists but nothing beside the model provides (an unused variant) does not refuse the card
        {
            fs::create_directories(dir / "lc2" / "parameter");
            std::ofstream(dir / "lc2" / "model.json") << R"({"model":{"id":"M2"},"variants":{"q4":{"services":{"chat":{"parameters":{)"
                R"("model":{"files":[{"path":"parameter/m.gguf","origin":"@checkpoint/m.gguf"}]}}}}},)"
                R"("q8":{"services":{"chat":{"parameters":{"model":{"files":[{"path":"parameter/q8.gguf","origin":"@checkpoint/q8.gguf"}]}}}}}}})";
            std::ofstream(dir / "lc2" / "model.json.lock") << R"({"files":[{"origin":"@checkpoint/m.gguf","size":1},)"
                R"({"origin":"@checkpoint/q8.gguf","size":7,"sha256":"0000000000000000000000000000000000000000000000000000000000000000"}]})";
            bool r4 = false;
            std::string w4;
            const int n4 = loom::loom_link_card_parameters((dir / "lc2" / "model.json").string(), (dir / "snap" / "m.gguf").string(), w4, &r4);
            check("an unused variant's absent file does not refuse the card (the used file is linked)",
                  n4 == 1 && !r4 && fs::read_symlink(dir / "lc2" / "parameter" / "m.gguf") == dir / "snap" / "m.gguf");
        }
        check("a weight whose size differs from the card's lock is not linked and the card is refused",
              sm == 1 && refused && fs::is_symlink(fs::symlink_status(dir / "lc" / "parameter" / "m.gguf")) &&
              !fs::exists(fs::symlink_status(dir / "lc" / "parameter" / "d.gguf")) &&
              swhy.find("size (99) and sha256 the card's lock gives for @checkpoint/d.gguf") != std::string::npos);
        // option (b): the lock's sha256 finds the right bytes under ANOTHER name (unsloth's dspark-..._Old.gguf), and
        // the file under the card's name (replaced, another size) is not used
        {
            std::ofstream(dir / "snap" / "d.gguf") << "a new layout";
            std::ofstream(dir / "snap" / "d_Old.gguf") << "dd";
            std::ofstream(dir / "snap" / "z_same_size.gguf") << "zz";   // same size, other bytes: must lose on sha
            std::ofstream(dir / "lc" / "model.json.lock") << R"({"files":[{"origin":"@checkpoint/m.gguf","size":1},)"
                R"({"origin":"@checkpoint/d.gguf","size":2,"sha256":")" + loom::sha256_of_file((dir / "snap" / "d_Old.gguf").string()) +
                R"("}]})";
            bool r2 = false;
            std::string w2;
            const int n2 = loom::loom_link_card_parameters((dir / "lc" / "model.json").string(),
                                                           (dir / "snap" / "m.gguf").string(), w2, &r2);
            check("a drafter replaced under the card's name is found by the lock's sha under its other name",
                  n2 == 1 && !r2 && w2.empty() &&
                  fs::read_symlink(dir / "lc" / "parameter" / "d.gguf") == dir / "snap" / "d_Old.gguf");
            std::string w3;
            check("a link that already resolves to a file of the lock's size is kept (no re-hash, no change)",
                  loom::loom_link_card_parameters((dir / "lc" / "model.json").string(), (dir / "snap" / "m.gguf").string(), w3) == 0 &&
                  fs::read_symlink(dir / "lc" / "parameter" / "d.gguf") == dir / "snap" / "d_Old.gguf");
        }
        fs::remove_all(dir);
    }

    // readiness from GET /v1/status: preparing waits, ready is ready, failed carries loom-serve's message
    {
        std::string why;
        auto status = [](const std::string& state) {
            return json{{"object", "list"},
                        {"data", json::array({{{"id", "Org/M"},
                                               {"loom", {{"registration", state}, {"error", {{"message", "PARSE/003: bad"}}}}}}})}}
                .dump();
        };
        check("an empty status waits", loom::loom_ready(R"({"object":"list","data":[]})", "Org/M", why) == loom::LoomReady::kWaiting);
        check("preparing waits", loom::loom_ready(status("preparing"), "Org/M", why) == loom::LoomReady::kWaiting);
        check("ready is ready", loom::loom_ready(status("ready"), "Org/M", why) == loom::LoomReady::kReady);
        check("another model's ready is not ours", loom::loom_ready(status("ready"), "Org/Other", why) == loom::LoomReady::kWaiting);
        why.clear();
        check("failed is failed, with the reason",
              loom::loom_ready(status("failed"), "Org/M", why) == loom::LoomReady::kFailed && why.find("PARSE/003") != std::string::npos);
        check("not JSON waits", loom::loom_ready("<html>", "Org/M", why) == loom::LoomReady::kWaiting);
    }

    // requests: llama-server's hints dropped, n_predict renamed, neutral defaults dropped, real unsupported fields refused
    {
        json b = {{"model", "served-id"}, {"messages", json::array()}, {"cache_prompt", true}, {"id_slot", 0},
                  {"speculative.n_max", 3}, {"n_predict", 32}, {"presence_penalty", 0}, {"n", 1}, {"stop", json::array()},
                  {"top_k", 1}, {"temperature", 0}};
        const loom::LoomRequest r = loom::loom_request(b, "Org/M");
        check("a llama-server request is accepted", r.ok);
        check("its serving hints are dropped", !b.contains("cache_prompt") && !b.contains("id_slot") && !b.contains("speculative.n_max"));
        check("n_predict becomes max_tokens", !b.contains("n_predict") && b["max_tokens"] == 32);
        check("neutral defaults are dropped", !b.contains("presence_penalty") && !b.contains("n") && !b.contains("stop"));
        check("loom-serve's own fields stay", b["top_k"] == 1 && b["temperature"] == 0);
        check("the model is the card's", b["model"] == "Org/M");
        check("not streamed", !r.stream && !b.contains("stream_options"));

        json m = {{"messages", json::array()}, {"max_tokens", 8}, {"n_predict", 99}};
        loom::loom_request(m, "Org/M");
        check("an explicit max_tokens wins over n_predict", m["max_tokens"] == 8);
        json neg = {{"messages", json::array()}, {"max_tokens", -1}};
        loom::loom_request(neg, "Org/M");
        check("a negative max_tokens (llama-server: until the context fills) leaves the deployment default", !neg.contains("max_tokens"));

        json s = {{"messages", json::array()}, {"stop", json::array({"\n"})}};
        const loom::LoomRequest rs = loom::loom_request(s, "Org/M");
        check("a real stop list is refused by name, not ignored", !rs.ok && rs.error.find("\"stop\"") != std::string::npos);
        json p = {{"messages", json::array()}, {"frequency_penalty", 0.5}};
        check("a real penalty is refused", !loom::loom_request(p, "Org/M").ok);

        json st = {{"messages", json::array()}, {"stream", true}};
        const loom::LoomRequest rst = loom::loom_request(st, "Org/M");
        check("a streamed request asks loom-serve for usage", rst.stream && !rst.client_usage &&
                                                               st["stream_options"]["include_usage"] == true);
        json stu = {{"messages", json::array()}, {"stream", true}, {"stream_options", {{"include_usage", true}}}};
        check("a client's own include_usage is remembered", loom::loom_request(stu, "Org/M").client_usage);

        // the reasoning budget is the llama.cpp route's sampler; loom-serve has none, so a real budget is refused
        // by name (never silently ignored) and -1/null dropped as neutral
        json rb = {{"messages", json::array()}, {"reasoning_budget_tokens", 8}};
        const loom::LoomRequest rrb = loom::loom_request(rb, "Org/M");
        check("a reasoning budget is refused on the Loom route", !rrb.ok && rrb.error.find("reasoning_budget_tokens") != std::string::npos &&
                                                                  rrb.error.find("--no-loom") != std::string::npos);
        json rbz = {{"messages", json::array()}, {"reasoning_budget_tokens", 0}};
        check("budget 0 is refused too (a real request)", !loom::loom_request(rbz, "Org/M").ok);
        json rba = {{"messages", json::array()}, {"thinking_budget_tokens", 5}};
        check("the thinking_budget_tokens alias is refused by name",
              loom::loom_request(rba, "Org/M").error.find("thinking_budget_tokens") != std::string::npos);
        json rbn = {{"messages", json::array()}, {"reasoning_budget_tokens", -1}};
        const loom::LoomRequest rrn = loom::loom_request(rbn, "Org/M");
        check("an unrestricted budget (-1) is neutral: dropped, not refused", rrn.ok && !rbn.contains("reasoning_budget_tokens"));
        json rbm = {{"messages", json::array()}, {"reasoning_budget_tokens", 8}, {"reasoning_budget_message", "now"}};
        check("a budget message is refused by name", !loom::loom_request(rbm, "Org/M").ok);
        json rbme = {{"messages", json::array()}, {"reasoning_budget_message", ""}};
        check("an empty budget message is neutral and dropped",
              loom::loom_request(rbme, "Org/M").ok && !rbme.contains("reasoning_budget_message"));
    }

    // a non-streamed reply: served id, timings from usage (counts only: no first-token time)
    {
        json out = {{"model", "Org/M"}, {"choices", json::array()},
                    {"usage", {{"prompt_tokens", 20}, {"completion_tokens", 5}, {"prompt_tokens_details", {{"cached_tokens", 4}}}}}};
        loom::loom_reply(out, "served-id");
        check("the reply names the served model", out["model"] == "served-id");
        check("timings carry the counts Lemonade reads",
              out["timings"]["prompt_n"] == 16 && out["timings"]["cache_n"] == 4 && out["timings"]["predicted_n"] == 5);
        check("and no invented times", !out["timings"].contains("prompt_ms") && out["timings"].contains("measured_by"));
        json err = {{"error", {{"message", "unsupported chat field 'x'"}, {"type", "loom_request_error"}}}};
        loom::loom_reply(err, "served-id");
        check("an error reply is left as loom-serve wrote it", !err.contains("timings") && !err.contains("model"));
    }

    // a streamed reply: model renamed, finish chunk held and merged with the usage serve asked for, timings added
    {
        double clock = 0;
        auto now = [&] { return clock; };
        loom::LoomSse sse("served-id", false, now);
        std::string out;
        auto chunk = [](const json& j) { return "data: " + j.dump() + "\n\n"; };
        clock = 5;
        const std::string c0 = chunk({{"model", "Org/M"}, {"choices", json::array({{{"index", 0}, {"delta", {{"role", "assistant"}}}}})}});
        out += sse.feed(c0.data(), c0.size());
        const std::string c1 = chunk({{"model", "Org/M"}, {"choices", json::array({{{"index", 0}, {"delta", {{"content", "Par"}}}}})}});
        clock = 100;   // first text at 100 ms
        // split across two reads, mid-event
        out += sse.feed(c1.data(), 10);
        out += sse.feed(c1.data() + 10, c1.size() - 10);
        clock = 300;
        const std::string fin = chunk({{"model", "Org/M"}, {"choices", json::array({{{"index", 0}, {"delta", json::object()},
                                                                                      {"finish_reason", "stop"}}})}});
        out += sse.feed(fin.data(), fin.size());
        check("the finish chunk is held until usage arrives", out.find("finish_reason") == std::string::npos);
        clock = 500;
        const std::string use = chunk({{"model", "Org/M"}, {"choices", json::array()},
                                       {"usage", {{"prompt_tokens", 10}, {"completion_tokens", 5}}}});
        out += sse.feed(use.data(), use.size());
        const std::string fin_done = "data: [DONE]\n\n";
        out += sse.feed(fin_done.data(), fin_done.size());
        out += sse.finish();
        check("every chunk names the served model", out.find("Org/M") == std::string::npos && out.find("served-id") != std::string::npos);
        // the events, parsed back
        std::vector<json> evs;
        bool done = false;
        for (size_t pos = 0; (pos = out.find("data: ", pos)) != std::string::npos;) {
            const size_t end = out.find("\n\n", pos);
            const std::string d = out.substr(pos + 6, end - pos - 6);
            if (d == "[DONE]") done = true;
            else evs.push_back(json::parse(d));
            pos = end;
        }
        check("[DONE] ends the stream", done && sse.saw_done());
        check("three chunks: role, text, final (the usage-only chunk folded in)", evs.size() == 3);
        const json& last = evs.back();
        check("the final chunk carries finish_reason, usage and timings",
              last["choices"][0]["finish_reason"] == "stop" && last["usage"]["completion_tokens"] == 5 && last.contains("timings"));
        check("prompt_ms = first text at serve's clock", last["timings"]["prompt_ms"] == 100.0);
        check("predicted_ms = first text to usage", last["timings"]["predicted_ms"] == 400.0);
        check("predicted_per_second counts the decode steps after the first token",
              last["timings"]["predicted_per_second"] == 4 * 1000.0 / 400.0);
    }
    {
        // the client asked for include_usage: OpenAI's separate usage chunk, timings added to it
        loom::LoomSse sse("served-id", true, [] { return 1.0; });
        const std::string in = "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"
                               "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":1}}\n\n"
                               "data: [DONE]\n\n";
        std::string out = sse.feed(in.data(), in.size());
        out += sse.finish();
        check("include_usage: the finish chunk is passed on at once", out.find("finish_reason") < out.find("\"usage\""));
        check("and the usage chunk keeps its own place, with timings",
              out.find("\"choices\":[]") != std::string::npos && out.find("timings") != std::string::npos);
    }
    {
        // loom-serve answered a streamed request with a plain JSON error (a rejected request): one SSE error + [DONE]
        loom::LoomSse sse("served-id", false, [] { return 0.0; });
        const std::string body = R"({"error":{"message":"unsupported chat field 'x'","type":"loom_request_error"}})";
        std::string out = sse.feed(body.data(), body.size());
        out += sse.finish();
        check("a plain JSON error becomes an SSE error event and [DONE]",
              out.rfind("data: {\"error\"", 0) == 0 && out.find("unsupported chat field") != std::string::npos &&
                  out.find("data: [DONE]") != std::string::npos);
    }

    // the SHIPPED table (config/loom-routes.json, compiled into serve): it parses, and every entry names the exact
    // checkpoint the gate measured (sha256 + size, so a different upload never takes the route) and its gate record
    {
        loom::LoomRoutes shipped;
        std::string err;
        const bool ok = shipped.parse(kDefaultLoomRoutesJson, err);
        check("the shipped table parses" + (ok ? std::string() : ": " + err), ok);
        bool pinned = true, gated = true;
        for (const loom::LoomRoute& r : shipped.routes) {
            pinned = pinned && r.sha256.size() == 64 && r.size > 0 && !r.card.empty() && !r.preset.empty();
            // the gate record is on #3158 (our cards), or on #3840 for a community card gated in a batch
            gated = gated && (r.gate.find("issues/3158") != std::string::npos ||
                              r.gate.find("issues/3840#issuecomment-") != std::string::npos);
        }
        check("every shipped entry pins a sha256 + size, a card and a preset", pinned);
        check("every shipped entry links its gate record (#3158, or a #3840 community batch comment)", gated);
        // #3874 review: a shipped route whose card is a registry package serves only the entry that passed for it:
        // gate-pass, the same checkpoint bytes, and the route's gate text carries that entry's gate.link
        loom::LoomCommunity reg;
        std::string rerr;
        const bool reg_ok = reg.parse(kDefaultLoomCommunityJson, rerr);
        check("the shipped registry parses for the route cross-check" + (reg_ok ? std::string() : ": " + rerr), reg_ok);
        bool community_ok = true;
        std::string bad;
        for (const loom::LoomRoute& r : shipped.routes) {
            const std::string card = fs::path(r.card).filename().string();
            bool named = false, passed = false;
            for (const loom::CommunityEntry& e : reg.entries) {
                if (e.id.substr(e.id.find('/') + 1) != card) continue;
                named = true;
                passed = passed || (e.gate == "gate-pass" && e.sha256 == r.sha256 && e.size == r.size &&
                                    !e.gate_link.empty() && r.gate.find(e.gate_link) != std::string::npos);
            }
            if (named && !passed) { community_ok = false; bad += " " + r.id; }
        }
        check("every shipped route to a community card names a gate-pass entry with its bytes and gate link" +
                  (bad.empty() ? std::string() : ":" + bad), community_ok);
        // engine#3881 review: a shipped route must fire for the names its checkpoint is really served under, with no
        // --alias the user has to know: `1bit serve -m <file>` (stem + file name of the file models/pins.json pins for
        // the route's sha256; a split GGUF by its first shard) and Lemonade (its catalogue name as the alias,
        // registry/lemonade-catalogue.json, for the same repo + file). Each name set is run through serve's own
        // loom_route_names + match_loom_route against a sparse file of the pinned size.
        {
            json pins, cat;
            std::ifstream pf(std::string(ONEBIT_SOURCE_DIR) + "/models/pins.json");
            std::ifstream cf(std::string(ONEBIT_SOURCE_DIR) + "/registry/lemonade-catalogue.json");
            bool read_ok = true;
            try { pf >> pins; cf >> cat; } catch (const std::exception&) { read_ok = false; }
            check("models/pins.json and registry/lemonade-catalogue.json read for the name match", read_ok);
            const fs::path tmp = fs::temp_directory_path() / ("loom_route_names_" + std::to_string(::getpid()));
            int cases = 0;
            std::string miss, unpinned;
            for (const loom::LoomRoute& r : shipped.routes) {
                std::vector<std::pair<std::string, std::string>> files;   // (repo, path in repo) pinned with r's sha256
                if (read_ok)
                    for (const auto& [repo, p] : pins["pins"].items())
                        for (const auto& [path, f] : p.value("files", json::object()).items())
                            if (f.value("oid", "") == r.sha256) files.emplace_back(repo, path);
                if (files.empty()) { unpinned += " " + r.id; continue; }
                for (const auto& [repo, path] : files) {
                    const fs::path dir = tmp / r.id;
                    fs::create_directories(dir);
                    const fs::path model = dir / fs::path(path).filename();
                    { std::ofstream(model.string()); }
                    fs::resize_file(model, r.size);   // sparse: only the size is read before the stubbed hash
                    const auto sha_of = [&](const std::string& p) { return p == model.string() ? r.sha256 : std::string(); };
                    std::vector<std::string> aliases = {""};   // plain `1bit serve -m <file>`
                    for (const auto& [name, e] : cat.value("entries", json::object()).items()) {
                        const std::string file = e.value("file", "");   // repo@rev:path
                        const auto at = file.find('@'), colon = file.find(':');
                        if (at != std::string::npos && colon != std::string::npos && file.substr(0, at) == repo &&
                            file.substr(colon + 1) == path)
                            aliases.push_back(name);
                    }
                    for (const std::string& alias : aliases) {
                        cases++;
                        const loom::LoomRoute* got =
                            loom::match_loom_route(shipped, model.string(), loom::loom_route_names(alias, model.string()), sha_of);
                        if (!got || got->id != r.id)
                            miss += " " + r.id + "(" + (alias.empty() ? fs::path(path).filename().string() : "alias " + alias) + ")";
                    }
                }
            }
            std::error_code ec;
            fs::remove_all(tmp, ec);
            check("every shipped route's checkpoint is a pinned file" + (unpinned.empty() ? std::string() : ":" + unpinned),
                  unpinned.empty());
            check("every shipped route fires for its pinned file name and Lemonade's catalogue name, no --alias (" +
                      std::to_string(cases) + " name sets)" + (miss.empty() ? std::string() : ":" + miss),
                  miss.empty() && cases > 0);
            // the split checkpoint case on its own: the first shard's stem, and Lemonade's name for it
            const loom::LoomRoute* q4 = nullptr;
            for (const loom::LoomRoute& r : shipped.routes) if (r.id == "loom-fun-qwen4-35b-a3b-ud-q4_k_xl") q4 = &r;
            if (q4) {
                const fs::path dir = tmp / "split";
                fs::create_directories(dir);
                const fs::path shard = dir / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
                { std::ofstream(shard.string()); }
                fs::resize_file(shard, q4->size);
                const auto sha_of = [&](const std::string&) { return q4->sha256; };
                const auto hit = [&](const std::string& alias) {
                    const loom::LoomRoute* g = loom::match_loom_route(shipped, shard.string(), loom::loom_route_names(alias, shard.string()), sha_of);
                    return g && g->id == q4->id;
                };
                check("a split GGUF served by its first shard takes its route with no alias", hit(""));
                check("...and under Lemonade's catalogue name (Qwen4-35B-A3B-GGUF)", hit("Qwen4-35B-A3B-GGUF"));
                fs::resize_file(shard, q4->size - 1);
                check("...but a file of another size never does", !hit("Qwen4-35B-A3B-GGUF"));
                fs::remove_all(tmp, ec);
            }
        }
    }

    {   // engine#3562 review: the fix a person is told about for a missing companion origin
        const std::string box = loom::companion_fix_hint("1bit-MONSTER/Inkling-2-Mini-MXFP8-experts", true);
        check("on 1bit OS (1bit-loom-companions present) the refusal names the box's own fetcher, not a pull",
              box.find("1bit-loom-companions --status") != std::string::npos && box.find("pull ") == std::string::npos);
        check("...and still names WHICH companion (the repository)",
              box.find("1bit-MONSTER/Inkling-2-Mini-MXFP8-experts") != std::string::npos);
        check("elsewhere it names the repository to pull",
              loom::companion_fix_hint("org/repo", false) == ": pull org/repo");
        check("with no repository it adds nothing, on the box or off it",
              loom::companion_fix_hint("", false).empty() && loom::companion_fix_hint("", true).empty());
    }

    {   // engine#3746: every Loom route's device gets a 600 s code-publication deadline unless its URI names one
        using onebit::loom::loom_device_uri;
        check("an empty device is amdgpu:// with the deadline",
              loom_device_uri("") == "amdgpu://?code_publication_timeout_ms=600000");
        check("the shipped table's amdgpu:// gets the deadline",
              loom_device_uri("amdgpu://") == "amdgpu://?code_publication_timeout_ms=600000");
        check("a device index keeps its path and gains the query",
              loom_device_uri("amdgpu://0") == "amdgpu://0?code_publication_timeout_ms=600000");
        check("other query parameters are kept, the deadline is appended",
              loom_device_uri("amdgpu://?queue_count=2") == "amdgpu://?queue_count=2&code_publication_timeout_ms=600000");
        check("a trailing ? or & is not doubled",
              loom_device_uri("amdgpu://?") == "amdgpu://?code_publication_timeout_ms=600000" &&
              loom_device_uri("amdgpu://?a=1&") == "amdgpu://?a=1&code_publication_timeout_ms=600000");
        check("a route's own deadline wins, first or later in the query",
              loom_device_uri("amdgpu://?code_publication_timeout_ms=5000") == "amdgpu://?code_publication_timeout_ms=5000" &&
              loom_device_uri("amdgpu://?a=1&code_publication_timeout_ms=5000") ==
                  "amdgpu://?a=1&code_publication_timeout_ms=5000");
        check("a parameter that merely ends in the name is not the deadline",
              loom_device_uri("amdgpu://?xcode_publication_timeout_ms=1") ==
                  "amdgpu://?xcode_publication_timeout_ms=1&code_publication_timeout_ms=600000");
        check("a non-amdgpu device is passed through untouched", loom_device_uri("local-task://") == "local-task://");

        // engine#3746 second half: with amdgpu.cwsr_enable=0 a cold publish after another process's GPU work never
        // retires at the default four compute queues (tv3746r: 0/6 images) and does at queue_count=1 (6/6)
        check("CWSR off: the device also gets queue_count=1",
              loom_device_uri("amdgpu://", 0) == "amdgpu://?code_publication_timeout_ms=600000&queue_count=1");
        check("CWSR off, empty device: deadline and queue_count",
              loom_device_uri("", 0) == "amdgpu://?code_publication_timeout_ms=600000&queue_count=1");
        check("CWSR off: other parameters are kept and both are appended",
              loom_device_uri("amdgpu://0?completion_spin_ns=4294967295", 0) ==
                  "amdgpu://0?completion_spin_ns=4294967295&code_publication_timeout_ms=600000&queue_count=1");
        check("CWSR off: a route's own queue_count wins, first or later in the query",
              loom_device_uri("amdgpu://?queue_count=4", 0) ==
                  "amdgpu://?queue_count=4&code_publication_timeout_ms=600000" &&
              loom_device_uri("amdgpu://?a=1&queue_count=2", 0) ==
                  "amdgpu://?a=1&queue_count=2&code_publication_timeout_ms=600000");
        check("CWSR off: a route's own deadline and queue_count both win",
              loom_device_uri("amdgpu://?code_publication_timeout_ms=5000&queue_count=4", 0) ==
                  "amdgpu://?code_publication_timeout_ms=5000&queue_count=4");
        check("CWSR off: a parameter that merely ends in queue_count is not it",
              loom_device_uri("amdgpu://?xqueue_count=4", 0) ==
                  "amdgpu://?xqueue_count=4&code_publication_timeout_ms=600000&queue_count=1");
        check("CWSR on: no queue_count is added",
              loom_device_uri("amdgpu://", 1) == "amdgpu://?code_publication_timeout_ms=600000");
        check("CWSR unknown (no amdgpu, file unreadable): no queue_count is added",
              loom_device_uri("amdgpu://", -1) == "amdgpu://?code_publication_timeout_ms=600000");
        check("CWSR off: a non-amdgpu device is still passed through untouched",
              loom_device_uri("local-task://", 0) == "local-task://");
    }

    {   // engine#3743: /props on the Loom route, from the card's preset
        namespace fs = std::filesystem;
        const fs::path dir = fs::temp_directory_path() / ("loom_props_test_" + std::to_string(::getpid()));
        fs::create_directories(dir);
        auto write = [&](const char* name, const std::string& text) {
            const fs::path p = dir / name;
            std::ofstream(p) << text;
            return p.string();
        };
        const std::string drafted = write("drafted.json",
            R"({"model":{"id":"Org/M"},"presets":{"chat":{"execution":{"rows":4,"draft_depth":3}},"chat-16gb":{"execution":{"rows":2}}}})");
        auto p = onebit::loom::loom_props(drafted, "chat", "Org/M", "/m.gguf");
        check("the preset's draft depth is the drafter depth",
              p["loom"]["draft_depth"] == 3 && p["speculative"]["type"] == "loom-draft" && p["speculative"]["n_max"] == 3);
        check("with the card, preset, model, model path and the whole execution block",
              p["loom"]["card"] == drafted && p["loom"]["preset"] == "chat" && p["loom"]["model"] == "Org/M" &&
              p["model_path"] == "/m.gguf" && p["loom"]["execution"]["rows"] == 4 && !p.contains("error"));
        p = onebit::loom::loom_props(drafted, "chat-16gb", "Org/M", "/m.gguf");
        check("a preset without draft_depth: no drafting, depth unknown (null)",
              p["loom"]["draft_depth"].is_null() && p["speculative"]["type"] == "none" && p["speculative"]["n_max"] == 0 &&
              !p.contains("error"));
        p = onebit::loom::loom_props(write("zero.json", R"({"presets":{"chat":{"execution":{"draft_depth":0}}}})"), "chat", "m", "");
        check("draft_depth 0 is no drafting", p["loom"]["draft_depth"] == 0 && p["speculative"]["type"] == "none");
        p = onebit::loom::loom_props(write("neg.json", R"({"presets":{"chat":{"execution":{"draft_depth":-1}}}})"), "chat", "m", "");
        check("a negative draft_depth is an error, unknown in both fields (no -1 beside n_max 0)",
              p["loom"]["draft_depth"].is_null() && p["speculative"]["n_max"] == 0 && p["speculative"]["type"] == "none" &&
              p.value("error", "").find("is negative (-1)") != std::string::npos);
        p = onebit::loom::loom_props(drafted, "missing", "Org/M", "");
        check("a preset the card does not have says so", p.value("error", "").find("presets.missing.execution") != std::string::npos);
        p = onebit::loom::loom_props(write("bad.json", "{not json"), "chat", "m", "");
        check("an unparsable card says so", p.value("error", "").find("is not JSON") != std::string::npos);
        p = onebit::loom::loom_props((dir / "gone.json").string(), "chat", "m", "");
        check("an unreadable card says so", p.value("error", "").find("cannot read") != std::string::npos);
        fs::remove_all(dir);
    }

    {   // engine#3840: untested community Loom cards behind the user's opt-in
        loom::LoomCommunity shipped;
        std::string err;
        check("the shipped registry/loom-community.json parses (" + err + ")", shipped.parse(kDefaultLoomCommunityJson, err));
        check("and has entries", shipped.entries.size() > 100);
        const fs::path dir = fs::temp_directory_path() / ("loom_community_test_" + std::to_string(::getpid()));
        fs::remove_all(dir);
        fs::create_directories(dir / "card" / "parameter");
        auto put = [&](const fs::path& p, const std::string& body) {
            std::ofstream(p, std::ios::binary) << body;
            return p.string();
        };
        const std::string model = put(dir / "m.gguf", "GGUF-model-bytes");
        const std::string msha = loom::sha256_of_file(model);
        const std::string tok = "tokenizer-bytes", drf = "drafter-bytes", prog = "llm-program-bytes";
        fs::create_directories(dir / "card" / "program");
        put(dir / "card" / "tokenizer.json", tok);
        put(dir / "card" / "parameter" / "d.gguf", drf);
        put(dir / "card" / "parameter" / "m.gguf", "GGUF-model-bytes");
        put(dir / "card" / "program" / "llm.loom", prog);
        put(dir / "card" / ".loom-fetch.lock", "");
        const std::string tsha = loom::sha256_of_file((dir / "card" / "tokenizer.json").string());
        const std::string dsha = loom::sha256_of_file((dir / "card" / "parameter" / "d.gguf").string());
        const std::string psha = loom::sha256_of_file((dir / "card" / "program" / "llm.loom").string());
        // the card as loom-fetch installs it: its own files through the "document" origin of this repo at this commit
        const std::string doc = "https://huggingface.co/own/M-loom/resolve/" + std::string(40, 'a') + "/";
        const std::string installed_mj = R"({"model": {"id": "Org/M"}, "origins": {"checkpoint": {"kind": "hf", "repository": "own/M-GGUF"}, "document": {"kind": "url", "url": ")" +
            doc + R"("}}, "programs": {"source": {"libraries": [{"path": "program/llm.loom", "origin": "@document/program/llm.loom"}]}},
              "presets": {"chat": {"execution": {"rows": 4, "temperature": 0.7}}},
              "variants": {"gguf": {"services": {"chat": {"tokenizers": {"text": {"path": "tokenizer.json", "origin": "@document/tokenizer.json"}},
              "parameters": {
              "model": {"files": [{"path": "parameter/m.gguf", "origin": "@checkpoint/m.gguf"}]},
              "draft": {"files": [{"path": "parameter/d.gguf", "origin": "@drafter/d.gguf"}]}}}}}}})";
        // ... and as the repo has it (what the importer pins: tools/loom_community.py installed_card_json)
        const json repo_mj = json::parse(R"({"model": {"id": "Org/M"}, "origins": {"checkpoint": {"kind": "hf", "repository": "own/M-GGUF"}}, "programs": {"source": {"libraries": ["program/llm.loom"]}},
              "presets": {"chat": {"execution": {"rows": 4, "temperature": 0.7}}},
              "variants": {"gguf": {"services": {"chat": {"tokenizers": {"text": "tokenizer.json"}, "parameters": {
              "model": {"files": [{"path": "parameter/m.gguf", "origin": "@checkpoint/m.gguf"}]},
              "draft": {"files": [{"path": "parameter/d.gguf", "origin": "@drafter/d.gguf"}]}}}}}}})");
        put(dir / "card" / "model.json", installed_mj);
        auto lock_doc = [&](bool installed, const std::string& d) {
            json files = json::array({{{"origin", "@checkpoint/m.gguf"}, {"sha256", msha}, {"size", fs::file_size(model)}},
                                      {{"origin", "@drafter/d.gguf"}, {"sha256", d}, {"size", drf.size()}},
                                      {{"origin", installed ? "@document/tokenizer.json" : "tokenizer.json"}, {"sha256", tsha},
                                       {"size", tok.size()}}});
            json l = {{"schema_version", 2}, {"files", files},
                      {"origins", {{"checkpoint", {{"requested", {{"kind", "hf"}, {"repository", "own/M-GGUF"}}}}}}}};
            if (installed) l["origins"]["document"] = {{"requested", {{"kind", "url"}, {"url", doc}}}};
            return l;
        };
        put(dir / "card" / "model.json.lock", lock_doc(true, dsha).dump(2));
        auto reg = [&](const std::string& gate, const std::string& lic, bool nc, const std::string& dsha_rec) {
            json e = {{"id", "own/M-loom"}, {"revision", std::string(40, 'a')}, {"preset", "chat"}, {"sdk", "0.2.0"},
                      {"gate", {{"status", gate}, {"link", nullptr}}},
                      {"checkpoint", {{"origin", "checkpoint"}, {"repo", "own/M-GGUF"}, {"revision", std::string(40, 'b')},
                                      {"file", "m.gguf"}, {"sha256", msha}, {"size", fs::file_size(model)}}},
                      {"lock", json::array({json::array({"@checkpoint/m.gguf", msha, fs::file_size(model)}),
                                            json::array({"@drafter/d.gguf", dsha_rec, drf.size()}),
                                            json::array({"tokenizer.json", tsha, tok.size()})})},
                      {"card_files", json::array({json::array({"program/llm.loom", psha, prog.size()}),
                                                  json::array({"tokenizer.json", tsha, tok.size()})})},
                      {"card_json", {{"model.json", loom::canonical_sha(repo_mj)},
                                     {"model.json.lock", loom::canonical_sha(lock_doc(false, dsha_rec))}}},
                      {"licence", {{"card", "mit"}, {"weights", lic.empty() ? json(nullptr) : json(lic)},
                                   {"link", "https://huggingface.co/own/M-GGUF/blob/b/README.md"}, {"noncommercial", nc}}}};
            if (lic != "apache-2.0") e["licence"]["flag"] = "weights licence not permissive";
            return json{{"sdk", "0.3.0"}, {"entries", json::array({e})}}.dump();
        };
        loom::LoomCommunity c;
        check("an entry parses", c.parse(reg("untested", "apache-2.0", false, dsha), err) && c.entries.size() == 1);
        {   // engine#3890: a routed card upstream republished keeps its gated commit; the newer one is named, untested
            json moved = json::parse(reg("gate-pass", "apache-2.0", false, dsha));
            moved["entries"][0]["current"] = {{"revision", std::string(40, 'e')}, {"gate", "untested"}};
            loom::LoomCommunity mc;
            check("a moved entry keeps its pinned revision and names the current one",
                  mc.parse(moved.dump(), err) && mc.entries[0].revision == std::string(40, 'a') &&
                      mc.entries[0].current_revision == std::string(40, 'e') && c.entries[0].current_revision.empty());
        }
        int hashed = 0;
        auto sha_of = [&](const std::string& p) { ++hashed; return loom::sha256_of_file(p); };
        const loom::CommunityEntry* e = loom::match_community(c, model, sha_of);
        check("the user's file matches the untested entry by size + sha256", e && e->id == "own/M-loom" && hashed == 1);
        const std::string other = put(dir / "other.gguf", "another model");
        hashed = 0;
        check("a file of another size is not hashed", !loom::match_community(c, other, sha_of) && hashed == 0);
        check("a same-size file is found as a hint without a hash", loom::community_size_candidates(c, model).size() == 1);
        loom::LoomCommunity passed;
        passed.parse(reg("gate-pass", "apache-2.0", false, dsha), err);
        check("a gate-pass entry is not an untested match (its route serves it)", !loom::match_community(passed, model, sha_of));
        loom::LoomCommunity failed;
        failed.parse(reg("gate-fail", "apache-2.0", false, dsha), err);
        check("a gate-fail entry never matches", !loom::match_community(failed, model, sha_of));
        {   // engine#3877: a shipped route resolves to the gated community entry recorded for it, and to no other
            json gp = json::parse(reg("gate-pass", "apache-2.0", false, dsha));
            gp["entries"][0]["gate"] = {{"status", "gate-pass"}, {"link", "https://example/g"}, {"route", "r1"}};
            loom::LoomCommunity g;
            g.parse(gp.dump(), err);
            loom::LoomRoute rt;
            rt.id = "r1";
            rt.card = "M-loom";
            rt.sha256 = msha;
            rt.size = fs::file_size(model);
            check("a route resolves to the gate-pass community entry recorded for it",
                  loom::gated_community_for_route(g, rt) == &g.entries[0] && g.entries[0].gate_route == "r1");
            loom::LoomRoute other = rt;
            other.id = "r2";
            check("not for another route id", !loom::gated_community_for_route(g, other));
            other = rt;
            other.card = "Other-loom";
            check("not for another card name", !loom::gated_community_for_route(g, other));
            other = rt;
            other.size += 1;
            check("not for other checkpoint bytes", !loom::gated_community_for_route(g, other));
            json ut = gp;  // everything matches but the status, so only the gate-pass check can refuse it
            ut["entries"][0]["gate"]["status"] = "untested";
            loom::LoomCommunity u;
            u.parse(ut.dump(), err);
            check("not for an untested entry, even one recorded for this route",
                  u.entries[0].gate_route == "r1" && !loom::gated_community_for_route(u, rt));
            json fl = gp;
            fl["entries"][0]["licence"]["flag"] = "weights licence x";
            loom::LoomCommunity f;
            f.parse(fl.dump(), err);
            check("never for a flagged licence", !loom::gated_community_for_route(f, rt));
            const json lab = loom::community_gated_route_json(g.entries[0], "https://example/g (t)");
            check("labelled gated, with its community card and revision",
                  lab["route"] == "gated" && lab["source"] == "community" && lab["card"] == "own/M-loom" &&
                      lab["revision"] == std::string(40, 'a'));
            const auto links = loom::community_origin_targets((dir / "o").string(), g.entries[0], model);
            check("the served checkpoint links to the user's file",
                  links.size() == 1 && links[0].second == fs::absolute(model).string() &&
                      links[0].first == ((dir / "o") / g.entries[0].ck_file).lexically_normal().string());
        }
        {   // a default HF cache this user cannot write to gets loom-fetch a writable HF_HOME under the cards dir
            const fs::path h = dir / "hfhome";
            const std::string cards = (dir / "cards").string(), fallback = cards + "/community/.hf-home";
            fs::create_directories(h / ".cache" / "huggingface" / "hub");
            check("a writable default cache: loom-fetch's environment is left alone",
                  loom::community_hf_home(nullptr, nullptr, h.c_str(), cards).empty());
            check("no cache yet, under a writable parent: left alone too",
                  loom::community_hf_home(nullptr, (h / "fresh").c_str(), h.c_str(), cards).empty());
            check("an HF_HOME the user set is always kept",
                  loom::community_hf_home("/nowhere", nullptr, h.c_str(), cards).empty());
            if (::geteuid() != 0) {  // root writes anywhere: the permission cases cannot be staged as root
                fs::permissions(h / ".cache" / "huggingface" / "hub", fs::perms::owner_read | fs::perms::owner_exec);
                check("a hub/ the user cannot write (left by a root run): HF_HOME under the cards dir",
                      loom::community_hf_home(nullptr, nullptr, h.c_str(), cards) == fallback);
                check("the same through XDG_CACHE_HOME",
                      loom::community_hf_home("", (h / ".cache").c_str(), "/elsewhere", cards) == fallback);
                // engine#3903 review: these hold only while the default is NOT writable, so they can fail
                check("an HF_HOME the user set is kept even when the default cache is not writable",
                      loom::community_hf_home("/mine", nullptr, h.c_str(), cards).empty() &&
                      loom::community_fetch_env("/mine", nullptr, nullptr, nullptr, h.c_str(), cards).empty());
                check("an HF_HUB_CACHE the user set is kept the same way",
                      loom::community_fetch_env(nullptr, "/mine/hub", nullptr, nullptr, h.c_str(), cards).empty());
                const auto plain = loom::community_fetch_env(nullptr, nullptr, nullptr, nullptr, h.c_str(), cards);
                check("no login token in the default: the fallback HF_HOME only",
                      plain == std::vector<std::string>{"HF_HOME=" + fallback});
                const std::string tok = (h / ".cache" / "huggingface" / "token").string();
                std::ofstream(tok) << "hf_test\n";
                const auto withtok = loom::community_fetch_env(nullptr, nullptr, nullptr, nullptr, h.c_str(), cards);
                check("the user's login token in the default: HF_TOKEN_PATH points at it (nothing copied)",
                      withtok == std::vector<std::string>{"HF_HOME=" + fallback, "HF_TOKEN_PATH=" + tok} &&
                      !fs::exists(fs::path(fallback) / "token"));
                check("an HF_TOKEN_PATH the user set is left to them",
                      loom::community_fetch_env(nullptr, nullptr, "/my/token", nullptr, h.c_str(), cards) ==
                          std::vector<std::string>{"HF_HOME=" + fallback});
                fs::remove(tok);
                fs::permissions(h / ".cache" / "huggingface" / "hub", fs::perms::owner_all);
                fs::permissions(h / ".cache", fs::perms::owner_read | fs::perms::owner_exec);
                check("no cache, under a parent the user cannot write: HF_HOME under the cards dir",
                      loom::community_hf_home(nullptr, (h / ".cache" / "sub").c_str(), nullptr, cards) == fallback);
                fs::permissions(h / ".cache", fs::perms::owner_all);
            }
        }
        loom::LoomCommunity bad;
        check("an entry without its lock is refused",
              !bad.parse(R"({"entries": [{"id": "a/b", "revision": "x", "preset": "chat", "gate": {}, "checkpoint": {"file": "f", "sha256": "0", "size": 1}, "lock": []}]})", err));

        loom::UntestedOptIn none, all, named, env_off;
        all.add("");
        named.add("x/y,own/M-loom");
        env_off.add("0");
        check("no opt-in by default", !none.any() && !none.allows(c.entries[0], {"m"}));
        check("--allow-untested allows every entry", all.allows(c.entries[0], {}));
        check("--allow-untested=ID allows the named entry", named.allows(c.entries[0], {}));
        loom::UntestedOptIn other_name;
        other_name.add("x/y");
        check("and not another", !other_name.allows(c.entries[0], {"m"}));
        loom::UntestedOptIn by_model;
        by_model.add("m");
        check("a served model name is a per-model setting", by_model.allows(c.entries[0], {"m"}));
        check("ONEBIT_LOOM_ALLOW_UNTESTED=0 opts in to nothing", !env_off.any());

        check("a permissive entry has nothing to accept", loom::licence_key(c.entries[0]).empty());
        loom::LoomCommunity nc;
        nc.parse(reg("untested", "cc-by-nc-4.0", true, dsha), err);
        check("a flagged licence is accepted under its name", loom::licence_key(nc.entries[0]) == "cc-by-nc-4.0");
        check("its label names it, links it and says non-commercial",
              loom::licence_label(nc.entries[0]) ==
                  "cc-by-nc-4.0 (https://huggingface.co/own/M-GGUF/blob/b/README.md); non-commercial use only");
        loom::LoomCommunity unstated;
        unstated.parse(reg("untested", "", false, dsha), err);
        check("an unstated licence reads 'licence not stated by the publisher'",
              loom::licence_label(unstated.entries[0]).rfind("licence not stated by the publisher", 0) == 0 &&
                  loom::licence_key(unstated.entries[0]) == "unstated:own/M-GGUF" &&
                  loom::licence_json(unstated.entries[0])["note"] == "licence not stated by the publisher");
        const std::string store = (dir / "cfg" / "accepted.json").string();
        check("nothing is accepted on a new machine", !loom::licence_accepted(store, "cc-by-nc-4.0"));
        std::string why;
        check("accept-licence records it", loom::accept_licence(store, "cc-by-nc-4.0", "x", why));
        check("once, for every card under it", loom::licence_accepted(store, "cc-by-nc-4.0") &&
                                                  !loom::licence_accepted(store, "unstated:own/M-GGUF"));
        check("the store path: env, then XDG, then HOME",
              loom::default_licence_store("/e", "/x", "/h") == "/e" &&
                  loom::default_licence_store(nullptr, "/x", "/h") == "/x/1bit/accepted-licences.json" &&
                  loom::default_licence_store(nullptr, nullptr, "/h") == "/h/.config/1bit/accepted-licences.json");

        check("the card directory is pinned by commit",
              loom::community_card_dir("/c", c.entries[0]) == "/c/community/own__M-loom@aaaaaaaaaaaa");
        loom::CommunityEntry evil = c.entries[0];
        evil.id = "../x";
        check("an id with a path trick has no card directory", loom::community_card_dir("/c", evil).empty());
        evil.id = "a/b/c";
        check("nor one with two slashes", loom::community_card_dir("/c", evil).empty());
        const auto argv = loom::community_fetch_argv("loom-fetch", c.entries[0], "/out", "/origin");
        check("loom-fetch gets the repo at its pinned commit and preset, the checkpoint from the user's file",
              argv.size() == 7 && argv[1] == "huggingface:own/M-loom:chat@" + std::string(40, 'a') &&
                  argv[2] == "--output=/out" && argv[3] == "--origin=checkpoint=/origin" && argv[5] == "--no-input");

        const std::string cd = (dir / "card").string();
        auto why_not = [&](const loom::CommunityEntry& en) { return loom::verify_community_card(cd, en, sha_of); };
        auto refused = [&](const loom::CommunityEntry& en, const std::string& reason) {
            const std::string w = why_not(en);
            if (w.find(reason) == std::string::npos) std::printf("     (got: %s)\n", w.c_str());
            return w.find(reason) != std::string::npos;
        };
        check("canonical JSON: sorted keys, compact, UTF-8, shortest floats (= tools/loom_community.py canonical_sha)",
              loom::canonical_sha(json::parse(R"({"b":[1,1.5,"\u00e9\n",0.1,1e-05,100000.0],"a":null,"c":{"z":1,"\u00e9":2}})")) ==
                  "bae1c983d1d98c03707f0481c93d3ad0af32a0c64859aae04a19d74e2f73be35");
        check("loom-fetch's document origins undone give the repo's model.json",
              [&] { json m = json::parse(installed_mj); m["origins"].erase("document"); return loom::undo_document_origins(m) == repo_mj; }());
        check("a card whose every file matches the registry's pin verifies (" + why_not(c.entries[0]) + ")",
              why_not(c.entries[0]).empty());
        loom::CommunityEntry unpinned = c.entries[0];
        unpinned.card_files.clear();
        check("an entry that pins no card files is refused", refused(unpinned, "pins none of this card's files"));
        loom::LoomCommunity wrong;
        wrong.parse(reg("untested", "apache-2.0", false, std::string(64, 'f')), err);
        check("a lock that is not the pinned one is refused", refused(wrong.entries[0], "model.json.lock is not the one"));
        put(dir / "card" / "parameter" / "d.gguf", "drafter-BYTES");
        check("a drafter with another sha256 is refused", refused(c.entries[0], "parameter/d.gguf: " + cd + "/parameter/d.gguf does not have the registry's sha256"));
        put(dir / "card" / "parameter" / "d.gguf", drf);
        put(dir / "card" / "tokenizer.json", tok + "x");
        check("a tokenizer of another size is refused", refused(c.entries[0], "is not " + std::to_string(tok.size()) + " bytes"));
        put(dir / "card" / "tokenizer.json", tok);
        put(dir / "card" / "program" / "llm.loom", "llm-program-BYTES");
        check("a program edited in place (same size) is refused", refused(c.entries[0], "program/llm.loom: "));
        put(dir / "card" / "program" / "llm.loom", prog);
        put(dir / "card" / "program" / "evil.loom", "x");
        check("an extra program is refused", refused(c.entries[0], "unexpected file program/evil.loom"));
        fs::remove(dir / "card" / "program" / "evil.loom");
        put(dir / "card" / "model.json", [&] { json m = json::parse(installed_mj); m["presets"]["chat"]["execution"]["rows"] = 64; return m.dump(); }());
        check("a model.json edited after install is refused (engine#3843 review)", refused(c.entries[0], "model.json is not the one"));
        put(dir / "card" / "model.json", [&] { json m = json::parse(installed_mj); m["origins"]["document"]["url"] = "https://example/x/"; return m.dump(); }());
        check("a model.json whose document origin is another repo is refused", refused(c.entries[0], "document origin is not " + doc));
        put(dir / "card" / "model.json", installed_mj);
        fs::create_directory_symlink(dir, dir / "card" / "linked");
        check("a link to a directory is refused", refused(c.entries[0], "linked is a link to a directory"));
        fs::remove(dir / "card" / "linked");
        put(dir / "card" / ".loom-fetch.lock", "x");
        check("a non-empty .loom-fetch.lock is refused", refused(c.entries[0], ".loom-fetch.lock is not"));
        put(dir / "card" / ".loom-fetch.lock", "");
        check("the card verifies again once restored", why_not(c.entries[0]).empty());
        fs::remove(dir / "card" / "parameter" / "m.gguf");
        check("a missing checkpoint is refused", refused(c.entries[0], "parameter/m.gguf: " + cd + "/parameter/m.gguf is missing"));
        put(dir / "card" / "parameter" / "m.gguf", "GGUF-model-bytes");
        fs::remove(dir / "card" / "tokenizer.json");
        check("a missing file is refused", refused(c.entries[0], "tokenizer.json: " + cd + "/tokenizer.json is missing"));

        check("plain relative paths only", loom::safe_rel_path("a.gguf") && loom::safe_rel_path("Q4/a.gguf") &&
                                               !loom::safe_rel_path("../a.gguf") && !loom::safe_rel_path("/a.gguf") &&
                                               !loom::safe_rel_path("a/../../b") && !loom::safe_rel_path("a//b") &&
                                               !loom::safe_rel_path("./a") && !loom::safe_rel_path("a\\b") &&
                                               !loom::safe_rel_path(""));
        loom::CommunityEntry esc = c.entries[0];
        check("the checkpoint link stays in the origin directory", loom::community_origin_link("/o/x", esc) == "/o/x/m.gguf");
        esc.ck_file = "../../escape.gguf";
        check("a checkpoint name with '..' gets no link (engine#3843 review)", loom::community_origin_link("/o/x", esc).empty());
        esc.ck_file = "/etc/passwd";
        check("nor an absolute one", loom::community_origin_link("/o/x", esc).empty());

        loom::CommunityEntry other_lic = nc.entries[0];
        other_lic.licence_weights = "other";
        check("a bare 'other' licence is accepted per checkpoint repo (engine#3843 review)",
              loom::licence_key(other_lic) == "other:own/M-GGUF");
        other_lic.licence_weights = "other:lfm1.0";
        check("a named 'other:' licence is one key for every card under it", loom::licence_key(other_lic) == "other:lfm1.0");
        const json label = loom::community_route_json(nc.entries[0]);
        check("the API label says untested, the card at its commit, and the licence",
              label["route"] == "untested" && label["card"] == "own/M-loom" && label["licence"]["noncommercial"] == true);
        fs::remove_all(dir);
    }

    // engine#3875: the cancel deadline after a client hangs up, and the probe that tells a free slot from a busy one
    check("no ONEBIT_LOOM_CANCEL_SECS: the 10 s default", loom::loom_cancel_secs(nullptr) == 10.0 && loom::loom_cancel_secs("") == 10.0);
    check("a plain number is the deadline; 0 turns the restart off",
          loom::loom_cancel_secs("2.5") == 2.5 && loom::loom_cancel_secs("0") == 0.0);
    check("junk, a negative, a unit suffix or over an hour keeps the default",
          loom::loom_cancel_secs("x") == 10.0 && loom::loom_cancel_secs("-1") == 10.0 &&
              loom::loom_cancel_secs("5s") == 10.0 && loom::loom_cancel_secs("7200") == 10.0);
    {
        const json p = loom::loom_cancel_probe("Org/M-Loom");
        bool fields_ok = true;
        for (const auto& [k, v] : p.items())
            fields_ok = fields_ok && (k == "model" || k == "messages" || k == "max_tokens" || k == "stream");
        check("the probe names the card's model, asks one token, not streamed, and only loom-serve's own fields",
              p["model"] == "Org/M-Loom" && p["max_tokens"] == 1 && p["stream"] == false && fields_ok);
    }

    // review of #3895: restart only when loom-serve is shown to be on the given-up request X (GET /v1/requests)
    {
        auto page = [](const std::string& data, const char* next = "null") {
            return json::parse("{\"object\":\"list\",\"data\":" + data + ",\"next_offset\":" + next + "}");
        };
        // X started 30.00 s ago; loom-serve stamped it 0.01 s later (age 29.99)
        check("X the one active request: kill",
              loom::loom_hold(page(R"([{"id":3,"phase":"active","age_seconds":29.99}])"), 30.0, {}).hold == loom::LoomHold::kOnIt);
        check("X active with lemond's follow-up queued behind it (2 s later): still kill (the 4.2 s recovery)",
              loom::loom_hold(page(R"([{"id":3,"phase":"active","age_seconds":29.99},{"id":4,"phase":"queued","age_seconds":27.9}])"),
                              30.0, {27.95}).hold == loom::LoomHold::kOnIt);
        check("X queued behind B: wait",
              loom::loom_hold(page(R"([{"id":2,"phase":"active","age_seconds":31},{"id":3,"phase":"queued","age_seconds":29.99}])"),
                              30.0, {31.0}).hold == loom::LoomHold::kWait);
        check("X active beside C (concurrent rows): wait, C is not killed",
              loom::loom_hold(page(R"([{"id":3,"phase":"active","age_seconds":29.99},{"id":5,"phase":"active","age_seconds":27.5}])"),
                              30.0, {27.5}).hold == loom::LoomHold::kWait);
        check("X gone, C active (the reviewer's later-served case): no kill",
              loom::loom_hold(page(R"([{"id":5,"phase":"active","age_seconds":27.5}])"), 30.0, {27.5}).hold == loom::LoomHold::kGone);
        check("nothing held: gone", loom::loom_hold(page("[]"), 30.0, {}).hold == loom::LoomHold::kGone);
        check("a stamp 2 s after X's start is not X",
              loom::loom_hold(page(R"([{"id":5,"phase":"active","age_seconds":28.0}])"), 30.0, {}).hold == loom::LoomHold::kGone);
        check("another request serve sent at nearly the same moment: unknown, no kill",
              loom::loom_hold(page(R"([{"id":3,"phase":"active","age_seconds":29.95}])"), 30.0, {29.96}).hold == loom::LoomHold::kUnknown);
        check("the probe sent 0.4 s after X takes its own entry; X is still found",
              loom::loom_hold(page(R"([{"id":3,"phase":"active","age_seconds":29.99},{"id":4,"phase":"queued","age_seconds":29.59}])"),
                              30.0, {29.6}).hold == loom::LoomHold::kOnIt);
        check("not a list (an old loom-serve, a 404 body): unknown",
              loom::loom_hold(json::parse(R"({"error":{"message":"unknown service endpoint"}})"), 30.0, {}).hold == loom::LoomHold::kUnknown);
        check("X not on a page that has more: unknown",
              loom::loom_hold(page("[]", "64"), 30.0, {}).hold == loom::LoomHold::kUnknown);
    }

    std::printf("%s\n", failures ? "FAIL" : "PASS");
    // the one binary's route order (app/loom_route.h, P1 "Loom first"): the order, what an order that cannot be
    // read refuses, and the skip reasons that make a fallback auditable.
    {
        std::vector<onebit::loom::RouteKind> order;
        std::string err;
        check("route order: the default order is the owner's, Loom first",
              onebit::loom::parse_route_order("", order, err) && order.size() == 6 &&
              order[0] == onebit::loom::RouteKind::Loom && order[1] == onebit::loom::RouteKind::Hip &&
              order[2] == onebit::loom::RouteKind::Vulkan && order[3] == onebit::loom::RouteKind::Cuda &&
              order[4] == onebit::loom::RouteKind::Metal && order[5] == onebit::loom::RouteKind::Cpu);
        // P4 (engine#3883 route 4): CUDA sits after Vulkan and before Metal whatever else changes.
        check("route order: cuda is named by the flag and ranks after vulkan",
              onebit::loom::parse_route_order("loom,hip,vulkan,cuda,cpu", order, err) &&
              order[3] == onebit::loom::RouteKind::Cuda);
        check("route order: 'auto' is the default order, so a wrapper can pass it unconditionally",
              onebit::loom::parse_route_order("auto", order, err) && order.size() == 6);
        check("route order: whitespace around commas is read as the order, not as a route name",
              onebit::loom::parse_route_order(" loom , cpu ", order, err) && order.size() == 2 &&
              order[0] == onebit::loom::RouteKind::Loom && order[1] == onebit::loom::RouteKind::Cpu);
        check("route order: an unknown route is refused by name",
              !onebit::loom::parse_route_order("loom,banana,cpu", order, err) && err.find("banana") != std::string::npos);
        check("route order: a repeated route is refused",
              !onebit::loom::parse_route_order("loom,cpu,cpu", order, err) && err.find("twice") != std::string::npos);
        check("route order: an order that can exhaust itself (no cpu) is refused",
              !onebit::loom::parse_route_order("loom,hip", order, err) && err.find("cannot fail") != std::string::npos);
        check("route order: an empty element is refused, not skipped",
              !onebit::loom::parse_route_order("loom,,cpu", order, err) && err.find("empty") != std::string::npos);

        onebit::loom::RouteFacts f;
        f.loom = true; f.hip = true; f.cpu = true; f.vulkan = false;
        auto d = onebit::loom::pick_route(onebit::loom::default_route_order(), f);
        check("route order: Loom wins when a route matches, and names nothing it skipped",
              d.kind == onebit::loom::RouteKind::Loom && d.why == "loom");
        f.loom = false;
        d = onebit::loom::pick_route(onebit::loom::default_route_order(), f);
        check("route order: no Loom route falls to HIP, saying Loom was skipped and why",
              d.kind == onebit::loom::RouteKind::Hip && d.why.find("loom: no usable Loom route") != std::string::npos);
        f.hip = false;
        f.vulkan = true;              // the module is beside the binary ...
        f.vulkan_earned = true;       // ... and the operator named the route (owner ruling 12-15 10:00)
        d = onebit::loom::pick_route(onebit::loom::default_route_order(), f);
        check("route order: Vulkan ranks below HIP and above the CPU when it is earned",
              d.kind == onebit::loom::RouteKind::Vulkan && d.why.find("hip:") != std::string::npos);
        // The half the ruling kept: runnable is not ranked. Without an explicit selection the default order must not
        // send traffic to a route that has no measured tok/s row yet, and the skip line has to say that rather than
        // claim the module is missing.
        f.vulkan_earned = false;
        d = onebit::loom::pick_route(onebit::loom::default_route_order(), f);
        check("route order: an unearned Vulkan route is skipped for the CPU, and the reason is the missing row",
              d.kind == onebit::loom::RouteKind::Cpu &&
              d.why.find("vulkan: the Vulkan route is not earned") != std::string::npos &&
              d.why.find("no ggml-vulkan module") == std::string::npos);
        // engine#4980: the measured row earns the route for Intel Arc by the device's own description, and for no
        // other vendor -- the Radeon on an AMD box (whose GPU route is Loom/HRX) must stay unearned.
        check("vulkan earned: the Arc B580 the row was measured on",
              onebit::loom::vulkan_earned_for_device("Intel(R) Arc(tm) B580 Graphics (BMG G21)"));
        check("vulkan earned: another Intel Arc (A770) is the same family",
              onebit::loom::vulkan_earned_for_device("Intel(R) Arc(tm) A770 Graphics (DG2)"));
        check("vulkan earned: a Radeon is not (its route is Loom/HRX, no Vulkan row)",
              !onebit::loom::vulkan_earned_for_device("AMD Radeon 8060S Graphics (RADV GFX1151)"));
        check("vulkan earned: an NVIDIA device is not",
              !onebit::loom::vulkan_earned_for_device("NVIDIA RTX PRO 6000 Blackwell"));
        check("vulkan earned: llvmpipe / no description is not",
              !onebit::loom::vulkan_earned_for_device("llvmpipe (LLVM 20.1.8, 256 bits)") &&
              !onebit::loom::vulkan_earned_for_device(""));
        // engine#3883 Windows: a row earns a route on the platform it was measured on. The Arc rows are Linux (Mesa
        // ANV); the same card on Windows runs Intel's own Vulkan driver, so until a Windows row lands an Arc there is
        // runnable (explicit --device vulkan) but not ranked, and `auto` keeps the CPU.
        check("vulkan earned: the B580 on Linux, the platform its row was measured on",
              onebit::loom::vulkan_earned_for_device("Intel(R) Arc(tm) B580 Graphics (BMG G21)",
                                                     onebit::loom::Platform::Linux));
        check("vulkan earned: not on Windows before a Windows row (the Arc rows are Linux / Mesa ANV)",
              !onebit::loom::vulkan_earned_for_device("Intel(R) Arc(tm) B580 Graphics (BMG G21)",
                                                      onebit::loom::Platform::Windows) &&
              !onebit::loom::vulkan_earned_for_device("Intel(R) Iris(R) Xe Graphics",
                                                      onebit::loom::Platform::Windows));
        check("vulkan earned: the host platform is what the one-argument form asks",
              onebit::loom::vulkan_earned_for_device("Intel(R) Arc(tm) B580 Graphics (BMG G21)") ==
              onebit::loom::vulkan_earned_for_device("Intel(R) Arc(tm) B580 Graphics (BMG G21)",
                                                     onebit::loom::host_platform()));
        {
            onebit::loom::RouteFacts fi;   // an Intel box: no Loom card, no HRX device, an earned Vulkan device
            fi.vulkan_module = true; fi.vulkan = true;
            fi.vulkan_earned = onebit::loom::vulkan_earned_for_device("Intel(R) Arc(tm) B580 Graphics (BMG G21)");
            const auto di = onebit::loom::pick_route(onebit::loom::default_route_order(), fi);
            check("route order: an Intel Arc box takes Vulkan in the DEFAULT order, ahead of the CPU",
                  di.kind == onebit::loom::RouteKind::Vulkan && di.why.find("hip:") != std::string::npos);
            fi.hip = true;
            check("route order: HIP still ranks above an earned Vulkan when it can run",
                  onebit::loom::pick_route(onebit::loom::default_route_order(), fi).kind ==
                      onebit::loom::RouteKind::Hip);
        }
        f.vulkan = false;
        d = onebit::loom::pick_route(onebit::loom::default_route_order(), f);
        check("route order: a CPU-only build ends on the CPU with all three skips on the line",
              d.kind == onebit::loom::RouteKind::Cpu && d.why.find("loom:") != std::string::npos &&
              d.why.find("hip:") != std::string::npos && d.why.find("vulkan:") != std::string::npos);
        // #4375 review: the module FILE being there and a DEVICE registering are two facts. With one bool the skip
        // line said "no ggml-vulkan module" while the refusal two lines away said "there but did not load" -- the
        // same wrong-reason failure #4369 fixed for HRX.
        f.vulkan_module = true; f.vulkan = false;
        d = onebit::loom::pick_route(onebit::loom::default_route_order(), f);
        check("route order: a module that registered no device says that, not \"no module\"",
              d.kind == onebit::loom::RouteKind::Cpu &&
              d.why.find("registered no device") != std::string::npos &&
              d.why.find("no ggml-vulkan module") == std::string::npos);
        f.vulkan_module = false;
        // P5 (engine#3883): Metal has a slot so a macOS build arrives ranked rather than unranked, and so the
        // skip line can say why it is not used. Nothing in this tree sets the fact, so the default order must
        // still end on the CPU and NAME metal among the skips -- an unnamed route is one nobody can audit,
        // which is the mistake the Vulkan slot was added to avoid.
        f.vulkan_module = false;
        // P4: the CUDA slot is the same shape -- a file is not a device, a device is not an earned route.
        f.cuda_module = true; f.cuda = false; f.cuda_earned = false;
        d = onebit::loom::pick_route(onebit::loom::default_route_order(), f);
        check("route order: a cuda module that registered no device is skipped with that reason",
              d.kind == onebit::loom::RouteKind::Cpu &&
              d.why.find("cuda: the ggml-cuda module is beside the binary but registered no device") != std::string::npos &&
              d.why.find("no ggml-cuda module") == std::string::npos);
        f.cuda = true;
        d = onebit::loom::pick_route(onebit::loom::default_route_order(), f);
        check("route order: a CUDA device without a measured row is not earned for default traffic",
              d.kind == onebit::loom::RouteKind::Cpu &&
              d.why.find("cuda: the CUDA route is not earned") != std::string::npos);
        f.cuda_earned = true;
        d = onebit::loom::pick_route(onebit::loom::default_route_order(), f);
        check("route order: an earned CUDA route ranks after Vulkan and before Metal",
              d.kind == onebit::loom::RouteKind::Cuda && d.why.find("vulkan:") != std::string::npos);
        f.cuda = false; f.cuda_earned = false;
        d = onebit::loom::pick_route(onebit::loom::default_route_order(), f);
        check("route order: the Metal slot is skipped on a box with no Metal, and says so",
              d.kind == onebit::loom::RouteKind::Cpu &&
              d.why.find("metal: no Metal backend on this box") != std::string::npos);
        // P5 (#4497): a module that is there but registered no device is a different sentence from no module.
        f.metal_module = true; f.metal = false;
        d = onebit::loom::pick_route(onebit::loom::default_route_order(), f);
        check("route order: a metal module that registered no device is skipped with that reason",
              d.kind == onebit::loom::RouteKind::Cpu &&
              d.why.find("metal: the ggml-metal module is beside the binary but registered no device") != std::string::npos &&
              d.why.find("no Metal backend on this box") == std::string::npos);
        f.metal_module = false;
        // P5: a registered Metal device is runnable, not ranked -- the default order skips it until it is earned
        // (the operator names it, or its measured row clears the bar), the rule Vulkan and CUDA follow.
        f.metal = true; f.metal_earned = false;
        d = onebit::loom::pick_route(onebit::loom::default_route_order(), f);
        check("route order: a Metal device without a measured row is not earned for default traffic",
              d.kind == onebit::loom::RouteKind::Cpu &&
              d.why.find("metal: the Metal route is not earned") != std::string::npos);
        // ... and an earned one outranks the CPU, sitting after Vulkan in the order.
        f.metal_earned = true;
        d = onebit::loom::pick_route(onebit::loom::default_route_order(), f);
        check("route order: an earned Metal device outranks the CPU and sits after Vulkan",
              d.kind == onebit::loom::RouteKind::Metal && d.why.find("vulkan:") != std::string::npos);
        f.metal = false; f.metal_earned = false;
        // Review on #4993: only an EXPLICIT order names a route. "", " " and "auto" are the built-in order, which
        // carries every route, so they must name none -- `--route-order " "` used to earn an unearned Metal device.
        {
            using onebit::loom::RouteKind;
            using onebit::loom::route_order_names;
            bool none = true;
            for (const char * spec : {"", " ", "  \t ", "auto", " auto "})
                for (RouteKind k : {RouteKind::Vulkan, RouteKind::Cuda, RouteKind::Metal})
                    none = none && !route_order_names(spec, k);
            check("route order: an empty, whitespace-only or auto --route-order names no route", none);
            check("route order: an explicit order names exactly its routes",
                  route_order_names("metal,cpu", RouteKind::Metal) && route_order_names(" metal , cpu ", RouteKind::Metal) &&
                  !route_order_names("metal,cpu", RouteKind::Cuda) && !route_order_names("metal,cpu", RouteKind::Vulkan) &&
                  route_order_names("cuda,vulkan,cpu", RouteKind::Cuda) && route_order_names("cuda,vulkan,cpu", RouteKind::Vulkan));
            check("route order: an order that does not parse names nothing",
                  !route_order_names("metal", RouteKind::Metal) && !route_order_names("metal,metal,cpu", RouteKind::Metal));
        }
        // P5 (12-29): the measured row earns Apple M-series by its device description, nothing else.
        check("route order: an Apple M-series Metal device is earned by its measured row",
              onebit::loom::metal_earned_for_device("Apple M4") &&
              onebit::loom::metal_earned_for_device("Apple M2 Pro"));
        // P4 (12-29): the measured row earns NVIDIA by its CUDA device description, nothing else.
        check("route order: an NVIDIA CUDA device is earned by its measured row",
              onebit::loom::cuda_earned_for_device("NVIDIA RTX PRO 6000 Blackwell Server Edition") &&
              onebit::loom::cuda_earned_for_device("NVIDIA GeForce RTX 4090"));
        check("route order: a non-NVIDIA CUDA description is not earned",
              !onebit::loom::cuda_earned_for_device("") &&
              !onebit::loom::cuda_earned_for_device("AMD Radeon 8060S Graphics (RADV GFX1151)") &&
              !onebit::loom::cuda_earned_for_device("Intel(R) Arc(tm) B580 Graphics (BMG G21)"));
        // engine#3883 Windows: the CUDA row (#5000) was measured on Linux; on Windows an NVIDIA card is runnable with an
        // explicit --device cuda (a ggml-cuda.dll beside 1bit.exe) but not ranked until a Windows row lands.
        check("cuda earned: NVIDIA on Linux, the platform its row was measured on",
              onebit::loom::cuda_earned_for_device("NVIDIA GeForce RTX 4090", onebit::loom::Platform::Linux));
        check("cuda earned: not on Windows before a Windows row",
              !onebit::loom::cuda_earned_for_device("NVIDIA GeForce RTX 4090", onebit::loom::Platform::Windows));
        check("cuda earned: the host platform is what the one-argument form asks",
              onebit::loom::cuda_earned_for_device("NVIDIA GeForce RTX 4090") ==
              onebit::loom::cuda_earned_for_device("NVIDIA GeForce RTX 4090", onebit::loom::host_platform()));
        {
            onebit::loom::RouteFacts fn;   // an NVIDIA box: no Loom card, no HRX device, an earned CUDA device
            fn.cuda_module = true; fn.cuda = true;
            fn.cuda_earned = onebit::loom::cuda_earned_for_device("NVIDIA RTX PRO 6000 Blackwell Server Edition");
            check("route order: an NVIDIA box takes CUDA in the DEFAULT order, ahead of the CPU",
                  onebit::loom::pick_route(onebit::loom::default_route_order(), fn).kind ==
                      onebit::loom::RouteKind::Cuda);
            fn.vulkan_module = true; fn.vulkan = true;   // the drop's Vulkan module also sees the NVIDIA card: unearned
            check("route order: an unearned Vulkan device on the NVIDIA box does not take it from CUDA",
                  onebit::loom::pick_route(onebit::loom::default_route_order(), fn).kind ==
                      onebit::loom::RouteKind::Cuda);
            fn.hip = true;
            check("route order: HIP still ranks above an earned CUDA when it can run",
                  onebit::loom::pick_route(onebit::loom::default_route_order(), fn).kind ==
                      onebit::loom::RouteKind::Hip);
        }
        check("route order: a non-Apple-M Metal description is not earned",
              !onebit::loom::metal_earned_for_device("") &&
              !onebit::loom::metal_earned_for_device("AMD Radeon Pro 5500M") &&
              !onebit::loom::metal_earned_for_device("Intel(R) Arc(tm) B580 Graphics (BMG G21)"));
        {
            // GET /v1/route: the decision as data, so a client does not parse the start-up sentence
            onebit::loom::RouteFacts f2;
            f2.loom = false; f2.hip = true; f2.vulkan = false; f2.cpu = true;
            std::vector<onebit::loom::RouteKind> ord;
            std::string e2;
            onebit::loom::parse_route_order("loom,hip,vulkan,cpu", ord, e2);
            const auto dec = onebit::loom::pick_route(ord, f2);
            const json j = onebit::loom::route_decision_json(ord, f2, dec, "loom,hip,vulkan,cpu");
            check("route json: the winner is the kind, and the order is the one asked for",
                  j["kind"] == "hip" && j["requested"] == "loom,hip,vulkan,cpu" && j["order"].size() == 4 &&
                  j["order"][0] == "loom" && j["order"][3] == "cpu");
            check("route json: the skipped route carries its own reason, not the sentence",
                  j["skipped"].size() == 1 && j["skipped"][0]["kind"] == "loom" &&
                  j["skipped"][0]["why"] == "no usable Loom route matches this model");
            check("route json: availability is what the box said, not what the order hoped",
                  j["available"]["loom"] == false && j["available"]["hip"] == true && j["available"]["cpu"] == true);
            {
                // runnable is not ranked (owner ruling 12-15, RFC #213): the two Vulkan facts stay separable
                onebit::loom::RouteFacts fv;
                fv.vulkan = true;
                fv.vulkan_earned = false;
                const json av = onebit::loom::available_json(fv);
                // ... and every slot the order carries has a key here, so a consumer never reads a known route
                // as an unknown one (review on #4414: metal was in `order` and `skipped` but missing here).
                // The rule stated above the map is "every route the ORDER can carry has a key here", so the arm
                // walks the order instead of naming routes: a hardcoded list tests today's slots and passes happily
                // the day a sixth kind is added to the order and forgotten in the map (review of #4424). If this
                // fails, the named route in `missing` is the one to add.
                std::string missing;
                for (onebit::loom::RouteKind k : onebit::loom::default_route_order())
                    if (!av.contains(onebit::loom::route_kind_name(k))) missing = onebit::loom::route_kind_name(k);
                check("route json: every route in the order has an availability key (missing: " +
                          (missing.empty() ? std::string("none") : missing) + ")",
                      missing.empty() && !onebit::loom::default_route_order().empty());
                check("route json: metal is reported as unavailable, not omitted", av["metal"] == false);
                check("route json: metal_earned is reported next to metal", av.contains("metal_earned") &&
                      av["metal_earned"] == false);
                check("route json: a runnable Vulkan is not reported as earned",
                      av["vulkan"] == true && av["vulkan_earned"] == false);
                fv.vulkan_earned = true;
                check("route json: an earned Vulkan says so, next to its runnability",
                      onebit::loom::available_json(fv)["vulkan_earned"] == true);
            }
            check("route json: the human line is still there for the log",
                  j["why"] == dec.why && std::string(j["why"]).find("hip") != std::string::npos);
            const json dflt = onebit::loom::route_decision_json(ord, f2, dec, "");
            check("route json: no --route-order reads as 'default', not as an empty string",
                  dflt["requested"] == "default");

            // unranked (#4365 review): one shape always, no invented order, no winner named, availability answered
            const json unranked = onebit::loom::route_unranked_json(&f2);
            check("route json unranked: requested is default and kind is null, not 'cpu'",
                  unranked["requested"] == "default" && unranked["kind"].is_null());
            check("route json unranked: no order was walked and nothing was skipped",
                  unranked["order"].is_array() && unranked["order"].empty() && unranked["skipped"].is_array() &&
                  unranked["skipped"].empty());
            check("route json unranked: available is the computed facts, not four guesses",
                  unranked["available"].is_object() && unranked["available"]["hip"] == true &&
                  unranked["available"]["loom"] == false);
            check("route json unranked: the note names --route-order, the switch that would rank it",
                  std::string(unranked["note"]).find("--route-order") != std::string::npos);
            check("route json unranked: without facts, available is null rather than a guess",
                  onebit::loom::route_unranked_json(nullptr)["available"].is_null());
        }

        check("route order: --route-order cpu,loom measures the CPU even where a Loom route exists",
              onebit::loom::parse_route_order("cpu,loom", order, err) &&
              onebit::loom::pick_route(order, onebit::loom::RouteFacts{true, true, true, true, true}).kind ==
                  onebit::loom::RouteKind::Cpu);

        // engine#3883 ledger 5.1: a route decision has a LAUNCH device, not only a name. route_device() in
        // app/serve.cpp had no Cuda case, so `--route-order cuda,cpu` printed `-> cuda` and launched `dev = "cpu"`.
        // The mapping is loom::route_device_name() so it is checked for every RouteKind in a CPU-only unit test:
        // an arm on the smoke script alone could only grep the `->` line (as arm 5b did).
        check("route device: CUDA launches the in-process cuda surface, not the CPU",
              std::string(onebit::loom::route_device_name(onebit::loom::RouteKind::Cuda)) == "cuda");
        check("route device: HIP launches hrx, Vulkan vulkan, the CPU cpu",
              std::string(onebit::loom::route_device_name(onebit::loom::RouteKind::Hip)) == "hrx" &&
              std::string(onebit::loom::route_device_name(onebit::loom::RouteKind::Vulkan)) == "vulkan" &&
              std::string(onebit::loom::route_device_name(onebit::loom::RouteKind::Cpu)) == "cpu");
        check("route device: Metal launches the in-process metal surface (P5) and Loom is not a llama device",
              std::string(onebit::loom::route_device_name(onebit::loom::RouteKind::Metal)) == "metal" &&
              std::string(onebit::loom::route_device_name(onebit::loom::RouteKind::Loom)).empty());
        check("route device: every route that is not Loom names a device (no silent CPU fall-through)",
              onebit::loom::route_device_name(onebit::loom::RouteKind::Metal)[0] != '\0' &&
              onebit::loom::route_device_name(onebit::loom::RouteKind::Cuda)[0] != '\0' &&
              onebit::loom::route_device_name(onebit::loom::RouteKind::Vulkan)[0] != '\0' &&
              onebit::loom::route_device_name(onebit::loom::RouteKind::Hip)[0] != '\0' &&
              onebit::loom::route_device_name(onebit::loom::RouteKind::Cpu)[0] != '\0');
    }

    return failures ? 1 : 0;
}
#endif  // !_WIN32
