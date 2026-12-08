<!--
Copyright 2026 bong-water-water-bong
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->
# Model trust: the manifest a download is decided by (engine#3868, part 2, step 3)

`1bit-model-get` installs nothing it cannot hash: every file it downloads is checked against the sha256 the release
manifest pins for it, and a file that does not match is deleted rather than renamed into place
(`os/v3/puppy/embed/usr/local/bin/1bit-model-get`, `one()`). Up to this step the manifest itself — 578 entries, 9167
files, 3 MB (`tools/model_picker_tsv.py`) at `/usr/share/1bit/models.json` — was trusted because it arrived inside the
read-only SFS. That is the same trust as `/usr/local/bin/1bit` and it holds for an image the user got from us; it does
not hold for a stick somebody handed them, and it says nothing about *which* release a fetched file came from. A
manifest is a statement about what this machine should download and install, so the release key is what makes that
statement ours.

## The three signed documents now

`tools/release_sign.py` signs a small document with the release key, and the signed message carries a prefix naming
which document it is (`DOMAINS`, `tools/release_sign.py:70-73`), so no signature can be read as another:

| document | bytes signed | `--domain` | used by |
|---|---|---|---|
| a release | `SHA256SUMS` of the image | `release` (default) | `1bit-update` (`docs/update-trust.md`) |
| the release stick's set | `/1bit/SHA256SUMS` on the data partition | `stick-set` | `1bit-update --target-data` |
| the model manifest | one line: `<sha256>  models.json` | `models` | `1bit-model-get`, this page |

The manifest is not signed directly. It is 3 MB and `release_sign.py` signs SHA256SUMS-shaped documents — it refuses
anything over 1 MiB outright ("a SHA256SUMS is a few lines"). So the image carries
`/usr/share/1bit/models.json.sha256` (the digest line) and `/usr/share/1bit/models.json.sha256.sig`, and the manifest is
hashed against the signed line: the same shape `verify-image` already gives the release image, one level down. A large
file whose digest is signed needs no new format, no new crypto and no new tool.

## What the downloader does now

`check_manifest()` (`1bit-model-get:118-150`) runs before the manifest is parsed, and therefore before any network
call:

- **no `.sha256`/`.sig` beside the manifest** → refuse, exit 4: only a release-signed manifest's digests are installed.
  `--allow-unsigned` waives *absence* (a hand-built image, a test fixture) and says so on stdout, in the same spirit as
  `1bit-update`'s own waiver.
- **signature present but not this release's** → refuse, and the waiver does not apply. That covers another key, a
  manifest edited after signing (the digest is compared to the signed line), and a signature over the same digest made
  for a different document (`--domain`).
- **a signed document that names the manifest twice** → refuse as ambiguous: the line that decides is the one whose
  basename matches (`release_sign._sums_entry`, one home for the rule), and first-match-wins would let a second line
  make a legitimately signed manifest look tampered with. One file, one line.
- **verified** → parse and fetch as before.

The verifier is imported, not shelled out to: `check_manifest` verifies and `load()` parses the *same buffer*
(`1bit-model-get:152`), so a manifest swapped between the signature check and the parse cannot be the one used. The
release key comes from `/etc/1bit/release-pub`, which `cut.sh` already bakes for the updater.

At the cut the trio is produced where the release key is, and installed beside the manifest (`cut.sh`, after
`RELEASE_PUB`): the BASE path signs `embed/usr/share/1bit/models.json`'s digest and adds two rows to the SFS manifest.
`RELEASE_KEY` unset prints the same NOTE the other signing steps print; the seed never leaves the cut host. When the key
*is* set the cut checks that `RELEASE_PUB` names the same key (`release_sign.py pubkey "$RELEASE_KEY"` against the
`/etc/1bit/release-pub` it just baked) and dies otherwise: a manifest signed by a key the image does not carry is a
manifest nothing can verify, and the image would refuse every fetch while its update signature said the cut was fine.

## What this does not cover yet

- **The per-stick record** (the other half of step 3): `/data/models/models.json` — what this stick actually holds —
  plus `1bit models verify` to check a stick offline with only the public key. An appliance cannot hold the release
  seed, so that record cannot be signed by the machine that extends it; see the plan on engine#3868. The design that
  avoids signing on the appliance: the record's digests are the release manifest's digests, so
  `1bit models verify` compares the stick's files against the *signed* manifest and reports, per model, `verified`
  (bytes match the release), `changed` (present, not the release's bytes) or `not from the release`.
- **A repository named by the user** — `1bit-model-get <owner>/<name>[@rev]`, the third source, and the only one whose
  bytes nothing of ours signs. What it does now: the release manifest is consulted *first*, so an id the signed
  manifest carries can never be redirected to a repository; otherwise the revision is resolved to a commit
  (`/api/models/<repo>/revision/<rev>`), the tree at that commit is listed, and a `.gguf` is accepted only if the Hub
  states a digest for it (`lfs.oid`, `lfs.size`) — verified against exactly that and nothing else. It prints
  `stated by the Hub`, then `NOTE <name> is not in this release's manifest`, because these are not bytes the release
  key signed. A repository holding more than one GGUF needs `--file <path>`: which quant to run is not the downloader's
  call. The bytes land in `<models>/<repository name>`, a bucket named the same way a release model's is, so a fetch
  into a bucket that already holds a file this fetch is not installing is **refused** (exit 4): without that, a
  repository called `one` would overwrite release model `one`'s signed bytes, report success, and leave the per-stick
  check blaming the release for a change this tool made. What it still cannot do: a stick's record cannot call such a
  fetch `verified`, only `downloaded, not from the release` (the per-stick record above is what tells those apart), and
  nothing records the fetch — `1bit models` does
  not yet know the model exists.
- **A woof-CE rebuild** (`WOOF=<clone>`, `os/v3/puppy/build.sh`): the release seed deliberately never enters the build
  container, so that path ships an unsigned manifest and `1bit-model-get` refuses unless given `--allow-unsigned`.
  Release images are BASE cuts; a woof image is a build to look at, not to fetch models on.
- **Freshness**: a signed manifest says which release it is from, not whether a newer one exists — the same freeze
  question `docs/update-trust.md` leaves open, one level down.

## What is measured

`model_get_test` (no GPU, no network): the signed fixture installs; no signature exits 4 with nothing written and
*nothing fetched* (the fixture server's request count does not move); `--allow-unsigned` installs and prints its note;
a manifest edited after signing exits 4 with both digests printed, and the flag does not help; another key, and a
`stick-set` signature over the same digest, both exit 4; a signed document naming the manifest twice exits 4 as
ambiguous; a missing release key and a verifier that cannot be imported both exit 4 naming what they looked for. A
repository the user names: one GGUF with a stated digest installs and says the digest is the Hub's and not the
release's; two GGUFs without `--file` exit 4 listing them, and `--file` installs only the one named; a `.gguf` with no
stated digest exits 5 with nothing created; bytes that are not the stated digest exit 3 with no file left behind; a
repository the Hub does not have exits 5 naming the request it made; and a repository whose name is a release model's
name exits 4, with that model's signed bytes still on disk — the arm fails before that check existed, which is how it
was found (review of #4051) — while the same repository fetched twice is not a collision and reports `have`.
`release_sign_test` covers the domain from the CLI, both directions. The `U2 model get` row (`os/v3/puppy/vm-check.sh`)
serves a signed fixture, the tree's verifier and that fixture's public key to the guest, so the VM arm `f` proves the
refusal on a booted image.

## Open questions for the owner

1. Is the per-stick record above the right shape, or should the stick's record be signed at `mkimage.sh` time (where the
   key is) and re-signed only at the next stick build? Signing it at stick time covers what shipped, not what was
   fetched since, and the appliance cannot sign at all.
2. `--allow-unsigned` on `1bit-model-get`: keep it, or refuse even a missing signature and require a rebuild? It exists
   for hand-built images and fixtures; on a released image the trio is always there.
3. Should the digest line live at `/usr/share/1bit/models.json.sha256` (beside the manifest, as now) or reuse the release
   `SHA256SUMS` (one more line in a document that is already signed, and the model manifest would then need to be
   installed where that file covers)? Beside it keeps the manifest's provenance with the manifest.
