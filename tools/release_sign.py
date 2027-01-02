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
"""Signed release checksums for the 1bit OS in-system updater (briefs OS-UPDATER item 3).

A release publishes its image and SHA256SUMS; checksums alone prove only that a download is the file the same server
listed, which is not enough for an OS that installs its own updates. So the release flow signs SHA256SUMS with the
release key and publishes SHA256SUMS.sig beside it, and the box verifies that signature with the public key baked
into its image (/etc/1bit/release-pub) BEFORE it trusts any digest in the file. The image is covered through its
sha256 line, so the signature is over a few hundred bytes, never over the 9 GB image (Ed25519 signs the whole message:
signing or verifying the image itself would read it into memory).

The signed message is a fixed domain prefix plus the exact bytes of SHA256SUMS:
    b"1bit-os release SHA256SUMS v1\\n" + <SHA256SUMS bytes>
The prefix keeps a release signature from ever being read as another document's (the NPU kernel manifests are signed
with the same kind of key and start "npumanifest 2"), so reusing a key across the two cannot turn one into the other.

A second document is signed with the same key and tool (engine#3914): the STICK's frugal set, `/1bit/SHA256SUMS` on the
release image's data partition - the set `1bit-update --target-data` writes into an install. It uses its own prefix
(`--domain stick-set`, b"1bit-os stick set v1\\n"), so a release signature can never be read as a set signature or the
reverse even though both sign a file called SHA256SUMS.

A third (engine#3868 part 2): the MODEL MANIFEST's digest, `/usr/share/1bit/models.json.sha256` - the one-line sha256 of
the manifest `1bit-model-get` trusts for every download. Its prefix is its own (`--domain models`,
b"1bit-os models manifest v1\\n"). The manifest itself is not signed: it is 3 MB of JSON, and this tool signs
SHA256SUMS-shaped documents (it refuses anything over 1 MiB), so the digest is signed and `verify-image` hashes the
manifest against the signed line - the same shape as a release image, one level down.

A fourth (engine#3868, owner decision 2026-12-10): the STICK RECORD's digest, `/data/models/models.json.sha256` - the
one-line sha256 of the per-stick record `mkimage.sh` writes at the cut, which is what says which models came on the
image rather than being fetched onto it afterwards. Prefix `--domain stick-record`, b"1bit-os stick record v1\n".
This is the only signature an APPLIANCE verifies: an appliance holds no release seed, so its record is signed at the
cut and never afterwards, and a fetch adds to an unsigned companion file (`models.json.added`) instead of touching it.
That separation is the whole point - a record anybody on the box could rewrite would say whatever its last writer
wanted about what shipped, which is exactly the claim a reader of an inventory cares about.

Python 3 standard library only, like tools/seal_manifest.py, whose RFC 8032 Ed25519 this uses: the box verifies with
the python3 that 1bit OS ships and nothing else.

  release_sign.py sign <SHA256SUMS> --key <seed> --key-id <id> [--out <SHA256SUMS.sig>] [--domain <name>]
      Signs. <seed> is the 32-byte Ed25519 seed, raw (as kmanifest's npu.sec) or one line of hex (seal_manifest's
      keygen). It is read in place and never printed or written anywhere; only the public key and the signature are.
  release_sign.py verify <SHA256SUMS> <SHA256SUMS.sig> --pub <pub> [--domain <name>]
      Exit 0 when the signature is the release key's over these exact bytes; 1 otherwise (a refusal says why).
  release_sign.py verify-image <image> <SHA256SUMS> <SHA256SUMS.sig> --pub <pub> [--domain <name>]
      verify, then the image's sha256 (streamed, 1 MiB at a time) must equal the SHA256SUMS line that names its file.
  release_sign.py pubkey <seed>
      The seed's public key in hex (tests and the one-time setup; the release public key is not secret).
  release_sign.py --self-test

--domain <name> picks the signed document: `release` (the default, the release's own SHA256SUMS), `stick-set`
(the release stick's /1bit set), `models` (the model manifest's digest, models.json.sha256) or `stick-record` (the
per-stick model record's digest, /data/models/models.json.sha256). The security-review domain covers private release review JSON.
An unknown name is refused: a free-form domain
could be made to collide.

The .sig file is four lines of text: `1bit-release-sig 1`, `key <id>`, `pub <hex>`, `sig <hex>`. The `pub` line is
informational: verify uses the key it is GIVEN, and refuses a file whose `pub` names another key, so a signature by
some other key cannot pass by bringing its own public key along.
"""
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seal_manifest as _ed  # noqa: E402  (RFC 8032 Ed25519, standard library only)

DOMAIN = b"1bit-os release SHA256SUMS v1\n"
STICK_SET_DOMAIN = b"1bit-os stick set v1\n"
MODELS_DOMAIN = b"1bit-os models manifest v1\n"
STICK_RECORD_DOMAIN = b"1bit-os stick record v1\n"
DOMAINS = {"release": DOMAIN, "stick-set": STICK_SET_DOMAIN, "models": MODELS_DOMAIN,
           "stick-record": STICK_RECORD_DOMAIN,
           "security-review": b"1bit engine security review v1\n"}
SIG_MAGIC = "1bit-release-sig 1"


def _die(msg, code=1):
    print("release_sign: " + msg, file=sys.stderr)
    raise SystemExit(code)


def _read_key(path, what):
    """A 32-byte key file: raw bytes, or one line of hex. Its bytes are returned and never echoed."""
    try:
        with open(path, "rb") as f:
            data = f.read(200)
    except OSError as e:
        _die("cannot read the %s key %s: %s" % (what, path, e.strerror))
    if len(data) == 32:
        return data
    try:
        text = data.decode("ascii").strip()
        if len(text) == 64:
            return bytes.fromhex(text)
    except (UnicodeDecodeError, ValueError):
        pass
    _die("the %s key %s is neither 32 raw bytes nor 64 hex characters" % (what, path))


def _read_sums(sums_path):
    """SHA256SUMS read ONCE, as bytes. Every check after this works on these bytes and never opens the file again:
    reading it twice (the signature over the first read, the digest from the second) let a file swapped in between
    pass with the attacker's digest under a genuine signature (a TOCTOU, review of #3442)."""
    try:
        with open(sums_path, "rb") as f:
            sums = f.read((1 << 20) + 1)
    except OSError as e:
        _die("cannot read %s: %s" % (sums_path, e.strerror))
    if not sums or len(sums) > 1 << 20:
        _die("%s is %s: a SHA256SUMS is a few lines" % (sums_path, "empty" if not sums else "over 1 MiB"))
    return sums


def _domain(name):
    """The signed message's prefix, by the name the CLI and the tools use. Pinned names only."""
    if name not in DOMAINS:
        _die("--domain takes %s, not %r" % (" or ".join(sorted(DOMAINS)), name), 2)
    return DOMAINS[name]


def _message(sums, domain=DOMAIN):
    return domain + sums


def sign(sums_path, seed, key_id, domain=DOMAIN):
    msg = _message(_read_sums(sums_path), domain)
    if not key_id or any(c.isspace() for c in key_id):
        _die("--key-id must be one word (it names the key in the .sig file)")
    pub = _ed.public_key(seed)
    sig = _ed.sign(seed, msg)
    if not _ed.verify(pub, msg, sig):
        _die("the signature does not verify against its own key (refusing to write it)")
    return "%s\nkey %s\npub %s\nsig %s\n" % (SIG_MAGIC, key_id, pub.hex(), sig.hex())


def _parse_sig(sig_path):
    try:
        with open(sig_path, "r", encoding="ascii") as f:
            lines = f.read(4096).splitlines()
    except (OSError, UnicodeDecodeError) as e:
        return None, "cannot read %s (%s)" % (sig_path, getattr(e, "strerror", None) or e)
    if not lines or lines[0].strip() != SIG_MAGIC:
        return None, "%s is not a 1bit release signature (no '%s' line)" % (sig_path, SIG_MAGIC)
    fields = {}
    for ln in lines[1:]:
        k, _, v = ln.strip().partition(" ")
        if k in ("key", "pub", "sig") and k not in fields:
            fields[k] = v.strip()
    try:
        sig = bytes.fromhex(fields.get("sig", ""))
        pub = bytes.fromhex(fields.get("pub", "")) if fields.get("pub") else None
    except ValueError:
        return None, "%s has a sig or pub line that is not hex" % sig_path
    if len(sig) != 64:
        return None, "%s carries no 64-byte signature" % sig_path
    return {"key": fields.get("key", "?"), "pub": pub, "sig": sig}, None


def verify_bytes(sums, sums_path, sig_path, pub, domain=DOMAIN):
    """(True, key id) or (False, why), for the SHA256SUMS bytes the caller already holds (and will parse)."""
    s, why = _parse_sig(sig_path)
    if s is None:
        return False, why
    if s["pub"] is not None and s["pub"] != pub:
        return False, "%s was signed by key %s (%s...), not by this release key (%s...)" % (
            sig_path, s["key"], s["pub"].hex()[:16], pub.hex()[:16])
    if not _ed.verify(pub, _message(sums, domain), s["sig"]):
        return False, "the signature in %s does not match %s: the file was changed, or signed by another key" % (
            sig_path, sums_path)
    return True, s["key"]


def verify(sums_path, sig_path, pub, domain=DOMAIN):
    """(True, key id) or (False, why)."""
    return verify_bytes(_read_sums(sums_path), sums_path, sig_path, pub, domain)


def _sums_entry(sums, name):
    """(digest, why) for the one line that records `name`, or (None, why) when there is no line for it or more than
    one: a signed document that names a file twice says nothing about which line is the file."""
    found = []
    for ln in sums.decode("utf-8", "replace").splitlines():
        parts = ln.strip().split(None, 1)
        if len(parts) == 2:
            digest, f = parts[0].lower(), parts[1].lstrip("*").strip()
            if os.path.basename(f) == name and len(digest) == 64:
                found.append(digest)
    if len(found) == 1:
        return found[0], None
    if not found:
        return None, "has no line for %s" % name
    return None, "has %d lines for %s: a signed document names each file once (the first says %s...)" % (
        len(found), name, found[0][:16])


def verify_image(image, sums_path, sig_path, pub, domain=DOMAIN):
    # one read: the digest below comes from the very bytes the signature was checked over
    sums = _read_sums(sums_path)
    ok, why = verify_bytes(sums, sums_path, sig_path, pub, domain)
    if not ok:
        return False, why
    want, why = _sums_entry(sums, os.path.basename(image))
    if want is None:
        return False, "the signed %s %s" % (sums_path, why)
    h = hashlib.sha256()
    try:
        with open(image, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    except OSError as e:
        return False, "cannot read %s: %s" % (image, e.strerror)
    if h.hexdigest() != want:
        return False, "%s has sha256 %s..., the signed SHA256SUMS says %s...: not the released image" % (
            image, h.hexdigest()[:16], want[:16])
    return True, "%s matches the signed SHA256SUMS (key %s)" % (os.path.basename(image), why)


def self_test():
    import tempfile
    bad = 0

    def want(name, cond):
        nonlocal bad
        print(("ok   " if cond else "FAIL ") + name)
        bad += 0 if cond else 1

    d = tempfile.mkdtemp(prefix="release-sign-selftest.")
    seed = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")  # RFC 8032 test 1
    other = bytes(range(32))
    pub = _ed.public_key(seed)
    img = os.path.join(d, "1bit-os-test.img")
    with open(img, "wb") as f:
        f.write(os.urandom(3 << 20))
    digest = hashlib.sha256(open(img, "rb").read()).hexdigest()
    sums = os.path.join(d, "SHA256SUMS")
    with open(sums, "w") as f:
        f.write("%s  1bit-os-test.img\n" % digest)
    sig = os.path.join(d, "SHA256SUMS.sig")
    with open(sig, "w") as f:
        f.write(sign(sums, seed, "test-v1"))
    want("RFC 8032 key: the public key is the RFC's",
         pub.hex() == "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
    want("a signed SHA256SUMS verifies", verify(sums, sig, pub)[0])
    want("the image verifies through its signed line", verify_image(img, sums, sig, pub)[0])
    want("the signature is over the DOMAIN-prefixed bytes, not the bare file",
         not _ed.verify(pub, open(sums, "rb").read(), bytes.fromhex(_parse_sig(sig)[0]["sig"].hex())))
    with open(sums, "a") as f:
        f.write("%s  extra.img\n" % ("0" * 64))
    want("a SHA256SUMS changed after signing is refused", not verify(sums, sig, pub)[0])
    with open(sums, "w") as f:
        f.write("%s  1bit-os-test.img\n" % digest)
    with open(img, "r+b") as f:
        f.seek(12345)
        f.write(b"\x00\x01\x02")
    want("a tampered image is refused (its sha256 is not the signed one)", not verify_image(img, sums, sig, pub)[0])
    want("another release key is refused", not verify(sums, sig, _ed.public_key(other))[0])
    forged = os.path.join(d, "forged.sig")
    with open(forged, "w") as f:
        f.write(sign(sums, other, "evil"))
    ok, why = verify(sums, forged, pub)
    want("a signature that brings its own public key is refused (%s)" % why[:40], not ok)
    with open(forged, "w") as f:
        f.write("not a signature\n")
    want("a file that is not a release signature is refused", not verify(sums, forged, pub)[0])
    want("an image with no line in the signed SHA256SUMS is refused",
         not verify_image(os.path.join(d, "SHA256SUMS.sig"), sums, sig, pub)[0])
    # engine#3914: the stick's set is its own document, so neither signature can be read as the other
    stick = os.path.join(d, "stick.sig")
    with open(stick, "w") as f:
        f.write(sign(sums, seed, "test-v1", _domain("stick-set")))
    want("a stick-set signature verifies as one", verify(sums, stick, pub, _domain("stick-set"))[0])
    want("a stick-set signature is refused as a release signature", not verify(sums, stick, pub)[0])
    want("a release signature is refused as a stick-set signature",
         not verify(sums, sig, pub, _domain("stick-set"))[0])
    # engine#3868 part 2: the model manifest's digest is a document of its own (1bit-model-get verifies it before it
    # trusts a single sha256 in the manifest), so neither it nor the other two can be read as each other
    msums = os.path.join(d, "models.json.sha256")
    with open(msums, "w") as f:
        f.write("%s  models.json\n" % digest)
    msig = os.path.join(d, "models.json.sha256.sig")
    with open(msig, "w") as f:
        f.write(sign(msums, seed, "test-v1", _domain("models")))
    want("a models signature verifies as one", verify(msums, msig, pub, _domain("models"))[0])
    want("a models signature is refused as a release signature", not verify(msums, msig, pub)[0])
    want("a models signature is refused as a stick-set signature",
         not verify(msums, msig, pub, _domain("stick-set"))[0])
    want("a release signature is refused as a models signature", not verify(msums, sig, pub, _domain("models"))[0])
    # engine#3868 signing: the per-stick record's digest is a fourth document, so no pair of the four can be read as
    # each other - the appliance verifies this one and nothing else about the stick's own claim of what shipped
    rsums = os.path.join(d, "record.sha256")
    with open(rsums, "w") as f:
        f.write("%s  models.json\n" % digest)
    rsig = os.path.join(d, "record.sha256.sig")
    with open(rsig, "w") as f:
        f.write(sign(rsums, seed, "test-v1", _domain("stick-record")))
    want("a stick-record signature verifies as one", verify(rsums, rsig, pub, _domain("stick-record"))[0])
    for other_domain, other_sums, other_sig in (("release", rsums, rsig), ("models", rsums, rsig),
                                                ("stick-record", msums, msig), ("stick-record", sums, sig)):
        want("a %s signature is not readable as a %s one" % ("models" if other_sums is msums or other_sig is msig
                                                              else "release", other_domain),
             not verify(other_sums, other_sig, pub, _domain(other_domain))[0])
    try:
        _domain("release " + "x")
        unknown_refused = False
    except SystemExit:
        unknown_refused = True
    want("an unknown --domain is refused, not hashed", unknown_refused)
    for p in os.listdir(d):
        os.unlink(os.path.join(d, p))
    os.rmdir(d)
    print("release_sign self-test: %s" % ("ok" if bad == 0 else "%d FAIL" % bad))
    return 0 if bad == 0 else 1


def main(argv):
    if argv[:1] == ["--self-test"]:
        return self_test()
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]

    def opt(name):
        if name in rest:
            i = rest.index(name)
            if i + 1 < len(rest):
                v = rest[i + 1]
                del rest[i:i + 2]
                return v
            _die("%s needs a value" % name, 2)
        return None

    if cmd == "sign":
        key, key_id, out = opt("--key"), opt("--key-id"), opt("--out")
        dom = _domain(opt("--domain") or "release")
        if len(rest) != 1 or not key or not key_id:
            _die("usage: sign <SHA256SUMS> --key <seed> --key-id <id> [--out <SHA256SUMS.sig>] "
                 "[--domain release|stick-set|models|stick-record|security-review]", 2)
        text = sign(rest[0], _read_key(key, "signing"), key_id, dom)
        out = out or rest[0] + ".sig"
        tmp = out + ".tmp"
        with open(tmp, "w", encoding="ascii") as f:
            f.write(text)
        os.replace(tmp, out)
        print("release_sign: signed %s -> %s (key %s, pub %s)" % (rest[0], out, key_id, text.split("pub ")[1][:16] + "..."))
        return 0
    if cmd in ("verify", "verify-image"):
        pub = opt("--pub")
        dom = _domain(opt("--domain") or "release")
        need = 2 if cmd == "verify" else 3
        if len(rest) != need or not pub:
            _die("usage: %s %s --pub <pub> [--domain release|stick-set|models|stick-record|security-review]" % (cmd, "<SHA256SUMS> <SHA256SUMS.sig>" if cmd == "verify"
                                               else "<image> <SHA256SUMS> <SHA256SUMS.sig>"), 2)
        p = _read_key(pub, "release public")
        ok, why = verify(*rest, p, dom) if cmd == "verify" else verify_image(*rest, p, dom)
        print(("release_sign: OK " + (why if cmd == "verify-image" else "signed by key " + why)) if ok
              else ("release_sign: REFUSED " + why), file=sys.stdout if ok else sys.stderr)
        return 0 if ok else 1
    if cmd == "pubkey":
        if len(rest) != 1:
            _die("usage: pubkey <seed>", 2)
        print(_ed.public_key(_read_key(rest[0], "signing")).hex())
        return 0
    _die("unknown command %r (sign, verify, verify-image, pubkey, --self-test)" % cmd, 2)

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
