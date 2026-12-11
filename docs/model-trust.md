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

`check_manifest()` (`1bit-model-get:109-142`) runs before the manifest is parsed, and therefore before any network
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
(`1bit-model-get:144`), so a manifest swapped between the signature check and the parse cannot be the one used. The
release key comes from `/etc/1bit/release-pub`, which `cut.sh` already bakes for the updater.

At the cut the trio is produced where the release key is, and installed beside the manifest (`cut.sh`, after
`RELEASE_PUB`): the BASE path signs `embed/usr/share/1bit/models.json`'s digest and adds two rows to the SFS manifest.
`RELEASE_KEY` unset prints the same NOTE the other signing steps print; the seed never leaves the cut host. When the key
*is* set the cut checks that `RELEASE_PUB` names the same key (`release_sign.py pubkey "$RELEASE_KEY"` against the
`/etc/1bit/release-pub` it just baked) and dies otherwise: a manifest signed by a key the image does not carry is a
manifest nothing can verify, and the image would refuse every fetch while its update signature said the cut was fine.

## The read side: `1bit-models-verify`

The other half of step 3: a read-only check of what a stick holds against the *signed* manifest the stick already
carries, plus the per-stick record below for the one thing a digest cannot say. It imports the downloader as a module
(`importlib.machinery.SourceFileLoader`, since the file has no `.py` suffix) and calls `load()` and `place()` from it,
so the paths and the trust rules cannot drift from the ones the download wrote.

One line per bucket in `$ONEBIT_MODELS_DIR`, then a summary:

- **verified** — every file the manifest pins for that model is present at the path the download would place it, at the
  pinned size and digest, **and nothing else is in its directory**. This is the release's bytes, whoever put them there.
- **changed** — present, but not the release's bytes; the file is named with what it should have been.
- **missing** — a pinned file is absent; the absent file is named.
- **unverified** — a pinned file is present but the manifest states no digest for it, so nobody compared its bytes. Not
  `changed` (that would claim a comparison nobody made) and not `verified` (that would claim one that never happened);
  a release entry without a digest is a manifest bug, and this is what it looks like from the stick.
- **stray** — every pinned file matches, but the directory holds files the manifest does not name (a stray shard, a
  superseded quant, a leftover `.part`); they are named and counted. This is the directory llama.cpp is pointed at, so
  an extra `w.gguf` or `*-00002-of-00003.gguf` is neither invisible nor harmless.
- **not from the release** — a bucket the manifest does not name: a repository the user fetched, or a file dropped in by
  hand. Reported, not an error.
- **ambiguous** — two manifest entries share the bucket's name, so the manifest cannot say which digests apply.

Exit 0 only when everything present is `verified` (buckets not from the release do not fail: they are reported), 1 for
`changed`, `missing`, `unverified`, `stray` or `ambiguous`, 4 when the manifest cannot be trusted (the same refusals,
and the same `--allow-unsigned` waiver, as the fetch). The summary counts each state separately. A model the manifest
names but the stick does not carry is **not** an error and is not listed: the manifest is the release's catalogue, a
stick carries the models someone chose to put on it.

It is read-only. It never fetches and never repairs; the test proves the fixture server's request count does not move.

## The licence gate: accepting terms before a fetch

The manifest carries, per model, the registry's own licence sentence when the terms are not permissive
(`licence.accept_reason`, written by `tools/model_picker_tsv.py` from `licence.flag` — 157 of 579 entries carry one, and
the text is the registry's, never re-derived here). `1bit-model-get` refuses such a model **before any transfer**, exit
6, with that sentence, the terms, the link, and the one command that records the acceptance:

```
REFUSED 1bit-MONSTER/gemma-3-4b-it-loom: weights licence gemma is not in PERMISSIVE, and this machine has no acceptance for it
   terms:   card mit / weights gemma
   where:   https://huggingface.co/…/README.md
   accept:  1bit-model-get --accept-licence 1bit-MONSTER/gemma-3-4b-it-loom   (records licence "gemma" in /data/1bit/accepted-licences.json, the key `1bit models accept-licence` writes)
   nothing was fetched
```

The record is the engine's, not a second format: `--accept-licence` writes
`{"accepted": {"<licence key>": {"at": "<ISO>Z", "shown": "<label>"}}}`, the same file name, schema **and key**
`1bit models accept-licence` writes (`.part`, `fsync`, rename), so a stick and a box agree about which licences a person
accepted rather than each keeping a private vocabulary. The key is the licence and not the model id, exactly as
`loom::licence_key()` builds it in `app/loom_community.h`: the weights licence name (`gemma`), `unstated:<repo>` when
the publisher states none, `other:<repo>` for `other`/`unknown` compared case-insensitively. Accepting one card therefore
covers every card under that licence — which is what `1bit models accept-licence` says when it accepts, and what a
person who accepted `gemma` on the box expects the stick to honour. `shown` is recorded, not revalidated: a registry
sentence that changes later does not revoke an acceptance, because the engine does not revoke one either, and what was
agreed to is the licence. A manifest cut before the key existed carries none and the model id is used, so an older
image's store keeps working. On a stick it defaults to `/data/1bit/accepted-licences.json`, because `/data` is the
partition a reboot does not wipe; the read-only rootfs would forget an acceptance at the first power cut. A model that
needs nothing is never asked about and never gets a store entry, and an id the manifest does not name is refused rather
than recorded: an acceptance of terms nobody can read is not one. The refusal is per model, so the rest of a plan still
installs. A repository id (`owner/name`) is not gated at all: the manifest is what carries `accept_reason`, and a repo
the user names is the user's own choice, verified against the Hub's digests rather than ours. The console's fetch asks once in the interactive path and records the acceptance with that same verb; `--run 4`
never accepts anything on a person's behalf — it hands the ids over and lets the tool refuse and say why (tested:
`model_picker_test` fails if the non-interactive path passes `--accept-licence`).

What this does not do: it shows no per-row "accepted" mark. The row already carries the licence and the gate, and the
fetch asks before it needs to; a third mark would be a second source for a fact the tool decides.

## What this does not cover yet

- **The per-stick record is two files, and only one of them is signed** (step 3, owner decision 2026-12-10):
  `mkimage.sh` writes `<models>/models.json` — every model the image *staged*, with paths and sizes and a `shipped`
  list — and signs the digest of that file (`models.json.sha256` + `.sig`, `--domain stick-record`, the release key);
  a fetch appends to `<models>/models.json.added` instead, which states for each model it put here the catalogued
  digest it verified the bytes against (`against`) and never touches the signed file. Two files because the machine
  that extends the record holds no release key: what it can honestly say is "I added these and here is the digest I
  checked them against", and what only the cut can say is "the image carried these". Read together, a model named in
  `models.json.added` is `verified after the cut`, a model the signed record lists as shipped is `verified`, and `1bit-models-verify` adds `; recorded: hub <repo>@<rev>` to a `verified` or a `not from the release`
  line when it finds one. `verified after the cut` is that distinction made a state: the same bytes the manifest pins,
  but the record says a fetch put them here rather than the image, so an inventory counts them apart and neither is an
  error. A record with no `shipped` list (an older stick) cannot say which, and leaves the model at plain `verified`.
  A recorded file with neither a repository nor a revision is `; recorded: release`: not a missing origin but the
  release's own catalogue, which put the file there without anything to fetch; an origin the record cannot state is
  never printed as unknown, because nobody reading it can act on "unknown".
  **The signature is checked by `1bit-models-verify`** against the release public key already on the stick
  (`/etc/1bit/release-pub`): `models.json.sha256` must be the digest of the `models.json` present, and the `.sig` must
  verify over that line with `--domain stick-record` — so a record edited after the cut, another key, and a signature
  made for the catalogue or the release set all fail. A signature that does not check is **not a failure of the
  stick**: every model drops to `unverifiable`, the line says why, and the exit code stays 0, because a record cannot
  turn the release's bytes into a problem. A stick with no signature at all reads the same way — `unverifiable` — which
  is what a dev build without `RELEASE_KEY` produces, and what every image cut before this existed reads as. The
  wording moves; the verdict never does: `verified after the cut` exits 0 exactly as `verified` does, no state becomes
  a failure on a record's word, and trust still comes from the signed manifest alone. An unreadable record is ignored,
  not obeyed. Every install on the stick shares the appended file, so `1bit-model-get` holds `<models>`'s own lock
  across the read-modify-write and puts the new copy in place with a rename: two installs at once cannot drop each
  other's entry, and a power cut cannot leave half a record — the signed file it never writes at all.
  `1bit-model-get --record-staged`, run by the build after the model copy and before `mkfs.ext4`, records what the
  image actually staged (`<models>/<file>.gguf`, `<models>/<dir>/model.q4nx`) with paths and sizes but no digests —
  the release manifest already states those, and this entry says what is *on* the stick, not what to trust — and lists
  those buckets under `shipped`. That list is a claim about bytes, and the signature is what makes it one a verifier
  can act on: a fetch of the same bucket leaves the signed list alone and wins at read time instead, because the bytes
  on disk are the fetch's now, and overwriting a signed claim to say so would mean an appliance re-signing with a key
  it does not have. The console's model picker reads all of it:
  `1bit-model-get --record` prints one `<bucket> TAB <origin> TAB <shipped|fetched>` line per model — text, because the
  menu is POSIX shell with no JSON parser — and a row takes its state from that third column when the record names the
  model, and says `(unrecorded)` for one the record does not name but the disk holds: a model the image carried and one
  installed before the record existed are the same fact to a record that predates neither, so the row says what it knows
  rather than claiming `shipped`. A fetched row carries the second column too — `(fetched hub loom-fun/b-small-loom@r1)`,
  `(fetched release@<rev>)` — so the list answers "whose bytes are these" without a second command, and prints the
  record's words rather than a reading of them; an origin the record left empty stays `(fetched)`. A tool that does not
  answer leaves the row with no state at all.
- **A repository named by the user** — `1bit-model-get <owner>/<name>[@rev]`, the third source, and the only one whose
  bytes nothing of ours signs. What it does now: the release manifest is consulted *first*, so an id the signed
  manifest carries can never be redirected to a repository; otherwise the revision is resolved to a commit
  (`/api/models/<repo>/revision/<rev>`), the tree at that commit is listed, and a `.gguf` is accepted only if the Hub
  states a digest for it (`lfs.oid`, `lfs.size`) — verified against exactly that and nothing else. It prints
  `stated by the Hub`, then `NOTE <name> is not in this release's manifest`, because these are not bytes the release
  key signed. A repository holding more than one GGUF needs `--file <path>`: which quant to run is not the downloader's
  call. A sharded model is not one file: a GGUF named `<stem>-0000N-of-0000M.gguf` is a fragment llama.cpp cannot
  load on its own, so naming one shard installs the shard set it belongs to (or, when a shard of the set is absent from
  the repository, refuses and names the missing shard) — the tool never installs a fragment and then says a model
  verified. A set that is complete and is all the repository holds needs no `--file` at all. The bytes land in
  `<models>/<repository name>`, a bucket named the same way a release model's is, so a fetch into a bucket that already
  holds a file this fetch is not installing is **refused** (exit 4): without that, a repository called `one` would
  overwrite release model `one`'s signed bytes, report success, and leave the per-stick check blaming the release for
  a change this tool made. What it still cannot do: a stick's record cannot call such a
  fetch `verified`, only `downloaded, not from the release` (the per-stick record above is what tells those apart, and
  is where the repository and commit of the fetch are written), and the picker lists a model the user fetched from a
  repository only if it is already on the stick — the release's own list is what the picker is generated from.
- **What `1bit-models-verify` cannot say**: which model a `changed` file was, when two models share files, and whether a
  `not from the release` bucket is still the revision it was fetched at. The record names that revision, but nothing
  compares the bucket's bytes against it: no program of ours holds a Hub digest for it afterwards, so the line says
  where the bytes came from when they landed, not what they are now.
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
ambiguous; a missing release key and a verifier that cannot be imported both exit 4 naming what they looked for. The
per-stick record, both halves: a fetch writes `models.json.added` with the catalogued digest it verified against and
does not write `models.json` at all (even when it installs over a bucket the image shipped); the record's states are
then measured as a table — unsigned and signed, listed as shipped or not, a rewritten record, a foreign signature, a
signed record with no `shipped` list (which does not guess), an unreadable record (which is not obeyed and not fatal),
a stripped origin (`recorded: release`) and a hand-edited entry — every one of which reads `unverifiable` rather than
`verified` or a failure when the record cannot be vouched for; and `mkimage_record_test` measures the build's half by
reading `mkimage.sh`: the record step once, inside the models branch, after the copy and before `mkfs.ext4`, its
refusal, the digest written beside it, the `--domain stick-record` signature from the release key, and a build with no
key saying `unverifiable`. A
repository the user names: one GGUF with a stated digest installs and says the digest is the Hub's and not the
release's; two GGUFs without `--file` exit 4 listing them, and `--file` installs only the one named; a `.gguf` with no
stated digest exits 5 with nothing created; bytes that are not the stated digest exit 3 with no file left behind; a
repository the Hub does not have exits 5 naming the request it made; and a repository whose name is a release model's
name exits 4, with that model's signed bytes still on disk — the arm fails before that check existed, which is how it
was found (review of #4051) — while the same repository fetched twice is not a collision and reports `have`. A sharded
repository (`w-00001-of-00002.gguf` twice): `--file` on the first shard installs both and says it took a set, the same
repository with no `--file` installs both, and a repository holding only the first shard of a two-shard set exits 4
naming `w-00002-of-00002.gguf` with nothing installed — those nine arms fail on the code before the set was understood
(engine#4058).
The read side is measured in the same file: a complete model verifies with its file count and the summary, with the
fixture server's request count unchanged; a same-length tamper is `changed` with the file named and exit 1; a deleted
pinned file is `missing` with the file named; a bucket the manifest does not name is reported and exits 0, and the
catalogue's other entries are not listed; a stray file inside a verified bucket is `stray`, named, and exits 1; a pinned
file the manifest states no digest for is `unverified`, not `changed`; an unsigned manifest exits 4 before any file is
hashed.
`model_picker_test` covers the picker's own commands, including the fetch (engine#3868 acceptance 4): with no network
path it names the models it cannot fetch — `needs network: <id> <id> - nothing was fetched` — and leaves the plan
byte-identical, so the repair is to plug the cable in and run the same item again rather than to re-choose; the same
plan with a wire hands the tool one argument per model, in plan order, and a file the tool refuses keeps the tool's own
reason on the screen. The picker asks the tool for the per-stick record before it ever thinks about fetching, so the
offline arm asserts the arguments the tool was given rather than that the tool was never run — the arm as first written
said "never runs the tool" and failed on a correct build.
The read side is reachable from the appliance, not only from a shell: the console's Models screen carries
`6 Check what is on this machine (verify)`, which runs `1bit-models-verify` and shows its own lines — the tool's per-model
state, not a summary, because `changed` and `stray` name the file a person has to act on. It is deliberately an action and
never a per-row read: the list loop draws 579 rows and a verify hashes every pinned file, so a menu that verified to draw
itself would read 20 GB to show a size. With no tool on the release the item says so instead of failing silently, and
`--run 4` drives the same function via `ONEBIT_PICK_VERIFY=1`.
`release_sign_test` covers the domain from the CLI, both directions. The `U2 model get` row (`os/v3/puppy/vm-check.sh`)
serves a signed fixture, the tree's verifier and that fixture's public key to the guest, so the VM arm `f` proves the
refusal on a booted image.

## Open questions for the owner

1. ~~The per-stick record is written and read as unsigned provenance~~ — **decided 2026-12-10**: signed at
   `mkimage.sh` time, where the key is; a fetch appends to a second file rather than editing the signed one, so what
   shipped stays provable and what was added later is stated by the machine that added it, with the catalogued digest
   it checked. A stick with no key reads `unverifiable`.
2. `--allow-unsigned` on `1bit-model-get`: keep it, or refuse even a missing signature and require a rebuild? It exists
   for hand-built images and fixtures; on a released image the trio is always there.
3. Should the digest line live at `/usr/share/1bit/models.json.sha256` (beside the manifest, as now) or reuse the release
   `SHA256SUMS` (one more line in a document that is already signed, and the model manifest would then need to be
   installed where that file covers)? Beside it keeps the manifest's provenance with the manifest.
