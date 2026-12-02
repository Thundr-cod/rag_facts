# facts. Changelog

Public version history for the facts. AI flash drive launchers and engine.

For setup help see [README.md](README.md).

---

## facts 0.0.7 — Library on disk (M7, unreleased)

- **Library on disk for very large collections** (Wikipedia and the like): `.system/library/ivf/`. Its vectors stay on the drive, grouped by similarity (IVF); each question reads only the nearest groups (~30 MB, a fraction of a second on a USB 3 stick), so launch RAM stays around 60 MB whatever its size. Every question searches it together with the user's `data/` and the in-RAM library; the best 5 excerpts win. Citations read `Wikipedia: Treaty of Ghent § Terms` (PDFs: `library/manual.pdf p.4`). `/sources` and the launch status line include it.
- **`facts --build-ivf <rag_data> <work>`** (drive builders) builds it from a prepped `rag_data` folder (`part-*.jsonl.gz` + `manifest.json`): re-split to the same 256-token chunks as the rest of facts (each piece repeats its article title), embed on the GPU (4 engine processes x 4 slots, 2,048-token passes: ~1,110 chunks/s on an RTX 5070, vs ~800 with one engine; settings can be changed with `FACTS_IVF_ENGINES`, `FACTS_IVF_SLOTS`, `FACTS_IVF_UBATCH`, `FACTS_IVF_REQUEST`, `FACTS_IVF_STEP` and don't change the result), train the groups (k-means), sort every chunk into its group, check search quality against an exact search (picks how many groups to read for ≥95% recall), then copy to the drive (`meta.bin` last, so a half-copied library is ignored).
- **Stop and resume:** Ctrl+C, a reboot or a crash lose at most a few seconds; running the same command continues. `facts --ivf-status <work>` shows progress and time left. A work folder started from a different `rag_data` or embedding model is refused, so old and new work are never mixed.
- **Same embedding model only:** on a drive whose `.system/embed/` model isn't the one the library was built with, it is switched off with a warning naming the expected model (it is never rebuilt on a user's PC). Chat, the user's documents and the in-RAM library keep working.
- **A page whose text starts with its own `#` lines no longer crashes the build or loses that text.** The splitter dropped the first two `#` lines of every prepped chunk as its title and section; a Wikibooks page of Octave code (one line starting with `# Octave commands`) lost its whole text, and the empty remainder crashed the chunker 1.4M chunks into the first full build. Now only lines matching the record's own title and section are dropped, and a record the splitter fails on is skipped with a warning instead of ending the run. A dry run of the splitter over all 26.6M prepped chunks (the ignored test `split_all`) finds no failures and counts 58.3M chunks.
- **An empty `.txt` or `.md` file in `data/` no longer crashes indexing** (`chunk_text` on empty text, since 0.0.3).
- **Requests to an engine share one connection pool**, and a batch over the model's input limit is split and resent as one request. A long build no longer runs out of Windows network ports (os error 10048).
- **Engine errors keep their reason** (e.g. an input over the embedding model's limit) instead of only the HTTP status.
- **New `ivf` build profile** (`cargo build --profile ivf`, opt-level 3) for the drive builder; the shipped launcher stays size-optimised. New direct dependency `flate2` (already used through pdf-extract; nothing new downloaded).
- Design, measurements and decisions: `facts-rs/IVF_DESIGN.md`.
- **The model picker no longer skips middle-sized models.** It benchmarked at most 3 (the 2 biggest that fit plus the smallest), so with 4+ models a slow PC could miss one in between that would have run fine and fall to the smallest. Now it tests biggest first and, after a too-slow result, skips only the models that can't be fast enough either (speed scales about with 1 / file size, with 20% slack); the smallest is always measured before giving up.

## facts 0.0.6 — Review fixes (unreleased)

- **Built-in library.** A drive can ship documents of its own in `.system/library/`, separate from the user's `data/`. `facts --build-library` builds their index (`.system/library/.index.bin`) ahead of time, so users never wait for it. Every question searches both sets; library passages are cited as `library/...`. The library needs no consent, is never encrypted, vaulted or deleted by `--forget`, and is matched by path and size (not date), so copying the drive doesn't re-index it. With no user documents, no consent or no passphrase, RAG runs on the library alone.

- **Pulling the drive right after encrypting can no longer lose a document.** Every vault file, key file and saved index is flushed to the drive before it replaces the old one, so the plaintext in `data/` is only deleted once its encrypted copy is really on the chip (before, it could still sit in the computer's write cache).
- **A failed encryption setup no longer leaves encryption half on.** If the vault key can't be written (drive full, write error), the new `.system/vault/` folder is removed again. Before, the empty folder made every launch ask for a passphrase that could open nothing, and `--encrypt` / `--decrypt` couldn't fix it.
- **One document that fails to index no longer turns off document search.** At launch, if new or changed files can't be indexed, the saved index is still used, with a warning; `/reindex` tries again.
- **Encrypting no longer holds all your documents in memory at once.** Newly vaulted files were kept decrypted in RAM until indexing ended (all of them during `--encrypt`, which doesn't index); now each is read back from the vault when needed.
- **`--decrypt` can no longer lose a document.** Each file is written through a temp file and a rename, so an interrupted run (Ctrl+C, a full drive, the drive pulled out) never leaves half a document under its real name. Before, a re-run took that cut-off file for your own copy and deleted the good one with the vault, and a normal launch re-encrypted the cut-off file over it. Files already back from an earlier run are recognised and kept.
- **Name clashes keep both files.** `--decrypt`: if `data/` already has a different file with the same name, the vaulted one comes back as `name (from vault).md`. Vaulting: the same document is just removed from `data/`; a newer one (an edit) replaces the vaulted copy; an older, different one is vaulted as `name (older copy).md` with a warning. (0.0.5 said "a newer file wins" but replaced on any clash.)
- **No plain index left behind with encryption on.** If `--encrypt` can't encrypt the index, the unencrypted one is deleted (it is rebuilt at the next launch), and any leftover `index.bin` is removed whenever the vault opens, `--ram-index` launches included.
- **`.system/vault/` is in `.gitignore`**, like `data/` and `.system/rag/`.
- **The local API key is no longer on the engine's command line**, where any program on the PC can read it; it is passed in the environment (`LLAMA_API_KEY`).
- **The model-pick file no longer names the computer:** `.system/.model-choice-<PC code>.txt`, a code made from the PC name. An old name-based file is renamed on that PC's next launch (no re-benchmark); files from PCs that never launch again keep their old names until deleted.
- **New vault format: one passphrase check per launch instead of one per document.** Each vault has its own random age key (X25519), stored locked with the passphrase (scrypt 2^18) in the hidden `.system/vault/.key.age` plus an identical `.key-copy.age`; a missing or damaged copy is rewritten from the good one at unlock. Documents and the index are encrypted to the key, so encrypting, re-indexing, `--ram-index` and `--decrypt` no longer cost about a second per file. Still plain age: `age -d -i .key.age -o notes.md notes.md.age`. Vaults made by the 0.0.5 test build aren't read (0.0.5 was never released); turn them off with 0.0.5's `--decrypt` first.
- **A damaged vault document no longer blocks `--decrypt`.** Every readable document comes back; the unreadable ones are listed and you choose: finish (they are kept, still encrypted, in `data/unreadable from vault/` with a copy of the locked key) or keep encryption on.
- **A long chat no longer ends the program.** Before, once the conversation outgrew the model's memory (its context: 8K tokens on 8–15 GB PCs), the engine refused the next question and facts quit with "The AI engine stopped answering", wiping the chat. Now, when an answer brings the chat past 75% of the context, the model writes a short handoff of the conversation (goals, facts, names, numbers, decisions, open questions) and the chat goes on from it: `(Earlier messages were summarized. /clear starts fresh.)`. A question that still doesn't fit triggers the same handoff and one retry; if the handoff itself doesn't fit, the oldest exchanges after the opening are dropped first. A question too long even for an empty chat gets a warning, and the chat keeps running. The handoff lives in memory only, like the chat.
- **A document that fails to read is retried, then tried again next launch.** A read or decrypt error is retried 3 times a second apart. If it still fails, the file is left out of the saved index with a warning (`Could not read ...; it will be tried again next launch.`) instead of being saved as "skipped" until it changes. Files that give no text (scans, broken PDFs) are still saved as skipped, as before.
- **The model pick survives a new drive letter:** the cache stores the model's file name, not its full path (old caches still work).
- **Nothing can hang a launch forever:** a benchmark is stopped after 5 minutes (counts as failed), and a PDF the reader can't finish in 60 s is skipped with a warning.
- **Faster re-indexing with many files:** unchanged files' chunks are copied in one pass (was files × chunks).
- **An embedding model whose header gives an input limit under 64 tokens** is skipped with a warning instead of crashing the launch.
- **Ctrl+C at a hidden passphrase prompt** turns terminal echo back on (Mac/Linux), and is handled during `--encrypt` / `--decrypt` too.
- **The launchers only stop this drive's engine** at start (matched by its path), not every llama-server on the PC.
- **Docs:** `--ram-index` with encryption still moves new `data/` files into the vault (the only thing it writes).

## facts 0.0.5 — Optional encryption (M5, unreleased)

- **Opt-in passphrase encryption** for your documents and the RAG index, off unless you choose it: answer `y` to `Protect your documents with a passphrase? [y/N]` after the first-use `yes`, or run `facts --encrypt`. The limits are shown first (forgotten passphrase = documents gone; flash wear-levelling may keep deleted plaintext; file names, models, engines and the model pick are not encrypted), and the passphrase is typed twice with no echo.
- **Vault:** each `.txt` / `.md` / `.pdf` in `data/` is encrypted into `.system/vault/<same path>.age`, decrypted from disk once to check it, and only then is the plaintext deleted; a failed check keeps the plaintext and warns. Files added later are vaulted at the next launch or `/reindex`; a newer plaintext replaces the vaulted copy.
- **Encrypted index:** `.system/rag/index.bin.age`, written atomically (temp file + rename; the temp file holds ciphertext only). Documents and index are decrypted into memory only; no decrypted temp files. Plaintext buffers and the passphrase are zeroed when dropped.
- **Each launch** asks for the passphrase before RAG loads (before the model picker, so you aren't asked mid-benchmark). Enter: `RAG: off (no passphrase)`, plain chat. Three wrong tries: `RAG: off (wrong passphrase 3 times)`. A normal launch decrypts only a check file and the index (about 2 s); documents are decrypted only when they need indexing.
- **`facts --decrypt`** puts plaintext copies back in `data/` (a newer file already there wins), checks each one, keeps the index as plain `index.bin` without re-embedding, and removes `.system/vault/`.
- **`--forget`** deletes the encrypted index but keeps the vault, and says so. **`--ram-index`** with encryption decrypts the vault into memory and saves no index.
- **Format of record:** standard age files (scrypt passphrase, work factor fixed at 2^18 so a drive encrypted on a fast PC still opens on a slow one): `age -d` opens them without `facts`.
- **Command line:** unknown options and conflicting ones (`--encrypt --decrypt`, `--forget --ram-index`) are now errors instead of being ignored.
- Without a terminal (piped input) the passphrase prompt reads a plain line, so scripted tests work; in a console it doesn't echo.
- New crates: `age` 0.12 (no default features), `rpassword` 7, `zeroize`; all pure Rust. Windows .exe 2.2 MB → 2.6 MB.
- Messages say "documents" instead of "data/" where encrypted files live in the vault (`No matching documents.`, `Indexing documents:`).

## facts 0.0.4 — PDF, commands, `--ram-index` (M4, unreleased)

- **PDF:** `.pdf` files in `data/` are indexed page by page (pure-Rust `pdf-extract`, no C code; Windows .exe 1.0 MB → 2.2 MB). Each chunk keeps its page, so tags and citations read `[1] report.pdf p.4`. PDFs with no text (scans) and damaged or password-protected ones are skipped, and every launch lists them (`[WARNING] Skipped data/...: reason`) until the file changes. Extraction runs on its own thread with a large stack, so a PDF that crashes the parser skips that file instead of ending the launch.
- **Chat commands:** `/sources` (passages behind the last answer: file, page, score, first words), `/reindex` (re-read `data/` without restarting; on failure the previous index stays), `/rag on|off` (and `/rag` for the current state). Unknown `/commands` print the list instead of going to the model. The `AI READY` banner lists them.
- **`--ram-index`:** builds the index in memory each launch and writes nothing to the drive; no consent question, status `(in memory only, not saved)`. An index saved earlier is neither read, changed nor deleted.
- **Launchers pass arguments on**, so `WindowsLaunch.bat --ram-index`, `bash LinuxLaunch.sh --ram-index` and `MacLaunch.command --ram-index` work.
- **Index format 2** (page per chunk, skipped files): older indexes are rebuilt automatically on the next launch.
- `MIN_SCORE` 0.52 re-checked with a browser-printed PDF: matches 0.61–0.88, unrelated questions and near-misses up to 0.51.
- **A GUIDE rewritten for the Rust launcher:** `llama-server`, the model picker and its per-PC cache, `/clear` `/exit`, the new commands, and a new "Asking your documents" section in each troubleshooting guide (RAG off reasons, skipped PDFs, `--forget`, `--ram-index`). README troubleshooting table extended.
- Encryption moved to M5.

## facts 0.0.3 — Ask your documents (M3, unreleased)

- **RAG for `.txt` and `.md`:** drop files into `data/` and ask about them. Answers use the 5 best-matching passages and list the files they came from (`Sources: [1] notes.md`); a question that matches nothing is answered from general knowledge, and `facts` says so.
- **Bring your own embedding model:** any GGUF embedding model in `.system/embed/` (files without a pooling type are rejected). `bge-small-en-v1.5` is the default and is used when there are several. It runs in its own `llama-server --embedding` on `127.0.0.1` with its own port and key, on the CPU, and its memory comes off the chat model's budget.
- **Consent and visibility:** before the first index `facts` asks; no `yes`, no index, plain chat. Every launch prints `RAG index: N chunks from M files (stored on this drive)`, or `RAG: off (reason)`.
- **Index:** `.system/rag/index.bin`, written atomically (temp file + rename). Only new or changed files (path, size, modified time) are embedded again; removed files drop out; a different embedding model or chunk setting rebuilds it. Chunks are about half the model's input limit (256 tokens for bge-small) with 10% overlap, split on paragraphs and headings, and checked against the model's real tokenizer.
- **`facts --forget`** deletes `.system/rag/`. Emptying `data/` deletes it too.
- **Zero-log kept for chat:** questions, answers and retrieved passages stay in memory; the conversation history keeps the plain question, not the passages.
- RAG needs 8 GB RAM; below that, plain chat with the reason shown.
- New model header reader (`model_header.rs`, reads GGUF metadata), used for the embedding model's input limit, vector size and pooling type.

## facts 0.0.2 — Release builds (M2, unreleased)

- **CI** (`.github/workflows/ci.yml`): every PR is tested and linted on Windows, macOS and Linux, and builds `facts-windows.exe`, a universal `facts-macos` (Apple Silicon + Intel, ad-hoc signed) and a static `facts-linux`.
- **Releases:** pushing a `vX.Y.Z` tag that matches the crate version publishes the three binaries plus `SHA256SUMS.txt`, with first-launch steps for unsigned builds.
- **Smaller, offline-only binary:** HTTP client built without TLS or gzip, so `facts` can only reach `127.0.0.1` (Windows .exe 2 MB → 0.9 MB).
- **Windows:** version info embedded in the .exe (unsigned files without it are flagged more often).
- README: download from Releases, checksum check, SmartScreen and Gatekeeper first-launch steps.

## facts 0.0.1 — Rust launcher (M1, unreleased)

One Rust program, `facts` (source in `facts-rs/`), now does everything the three launcher scripts did. The scripts shrink to their per-OS setup step plus starting `.system/facts-<os>`.

- **Any model, every OS:** drop any `.gguf` into `.system/`. `facts` keeps the models that fit (RAM + NVIDIA VRAM; free memory on Macs), benchmarks up to 3 (GPU vs CPU) and runs the biggest one that does 5+ tokens/sec (Intel Macs: the smallest that does). Fails out with the reason when every model is too big or too slow.
- **Per-PC cache:** the pick is saved as `.system/.model-choice-<PC>.txt` and re-tested on a new computer or when models change (replaces `.gpu_verified` / `.cpu_mode`). Same format as the earlier Windows picker.
- **Engine:** `llama-server` on `127.0.0.1` with a random port and a new API key each launch, web UI off, logs off. Terminal chat streams answers; `/clear` and `/exit`.
- **Zero-log kept:** history and session files wiped at launch, at exit and on Ctrl+C; conversation held in memory only; screen cleared on exit.
- **Mac fixes carried over:** Apple Silicon detected from hardware (Rosetta-safe), `--reasoning off` on the Intel engine.
- **Windows:** static C runtime (no VCRUNTIME140 error); launcher clears the downloaded-file mark with `Unblock-File`.
- Removed `pick-model.ps1` and `bench-decide.ps1`. Engines now need `llama-server` (and `llama-bench` for benchmarking) instead of `llama-cli`.

## facts. v1.5 — July 2026 *(current, this branch)*

The premium edition. Everything below ships on facts. v1.5 drives.

### Changed
- **New model: Qwen3.5-4B abliterated** (wangzhang abliteration, mradermacher GGUF quants) replaces Qwen3-4B-Instruct on every platform. Blind-judged head-to-head against the old model on identical hardware: the new model won 8 of 10 test prompts.
- **Intel Macs are now supported.** The Mac launcher detects your hardware and dispatches: Apple Silicon runs the Metal GPU engine (roughly 20 tokens/sec), Intel Macs run a custom CPU build from `.system/x86_64/` (roughly 7.7 tokens/sec, always Q4).
- **Context window now scales with RAM:** 8K default, 16K on 16GB machines, 32K on 32GB+. (Previously fixed at 8K.)
- **Windows GPU detection rebuilt:** the nvidia-smi VRAM check is gone. Windows now runs the same first-launch GPU-vs-CPU smart benchmark as Linux (any Vulkan GPU: NVIDIA, AMD, Intel) and caches the winner. Note: Build 5's warning about `-ngl auto` applied to the old engine; the v1.5 engine plus the per-machine benchmark makes it safe.
- **Thinking mode ships OFF** for fast, direct answers (`--reasoning-budget 0`, or `--reasoning off` on the Intel Mac build). Enabling it manually is documented in READ_ME_FIRST.txt under ADVANCED TWEAKS.

### Added
- **OSE boot logo** — the launchers print `ose-logo.txt` at startup (copy it into `.system/`).
- **Linux double-click launcher** — `Launch facts (Linux)` ELF wrapper, no terminal needed.
- **Exit wipe** — zero-log now covers exit too: history is wiped and the screen + scrollback cleared when you leave.
- **Failed benchmarks are no longer cached** — a stalled first-run bench (antivirus, busy machine) means CPU for that session only; the GPU is re-tested next launch.
- **A GUIDE refresh** — READ_ME_FIRST.txt (credits, honest platform notes, ADVANCED TWEAKS for thinking mode + context size) and all three TROUBLESHOOT guides rewritten for v1.5.

### Fixed
- **16GB machines were getting 8K context instead of 16K** on Linux and Windows (the OS reports slightly under the nominal RAM; the tier thresholds now account for it).
- **macOS 128KB cluster formatting** in our build pipeline was silently failing; retail v1.5 drives now genuinely ship with 128KB allocation units (verified on hardware).

---

## Build 5 — April 25, 2026

### Fixed
- **Acer Nitro 5 / RTX 3050 Laptop 4GB GPU crash on Windows.** The previous launcher hardcoded full-GPU offload (`-ngl 99`) regardless of how much VRAM the card had. On laptops with NVIDIA GPUs ≤4 GB VRAM, this caused `ErrorOutOfDeviceMemory: failed to allocate Vulkan1 buffer of size ~1 GB` and the AI never loaded. Affects RTX 3050 Laptop, RTX 4050 Laptop, GTX 1650 Mobile, and similar low-VRAM NVIDIA laptops.
- **Linux launcher trying to run a Mac binary.** The Linux launcher was pointing at `.system/llama-cli` (a Mac ARM64 binary). On Linux x86_64 this produced "cannot execute binary file: format error" — the launcher silently failed.
- **`-ngl auto` causing system freezes.** During investigation we discovered that `-ngl auto` (which is supposed to gracefully partial-offload) actively freezes systems with hybrid GPUs (NVIDIA + Intel iGPU on the same machine). This was never used in shipping launchers but documenting so we never try it again.

### Added
- **VRAM-aware GPU detection (Windows).** The launcher now queries actual VRAM via `nvidia-smi` and only enables `-ngl 99` if the card has enough VRAM for the selected model (5500 MiB for Q8, 3500 MiB for Q4). Otherwise it silently uses CPU mode — the AI loads correctly, just slower.
- **Native Linux engine.** New `.system/linux/` folder with native llama.cpp x86_64 binaries + Vulkan support. Replaces the legacy llamafile fallback path which didn't work with the current model architecture anyway.
- **Linux smart benchmark (GPU vs CPU).** First launch runs a ~30-second hidden benchmark that measures token throughput on BOTH the GPU (Vulkan, `-ngl 99`) and the CPU (`-ngl 0`), then picks the faster path. GPU only wins if it's at least 10% faster than CPU — this catches weak iGPUs (Intel UHD 6xx/7xx, low-end AMD Vega APUs) where Vulkan loads but the CPU is actually faster due to memory bandwidth and setup overhead. Result is cached in `.system/.gpu_verified` or `.system/.cpu_mode` so every subsequent launch is instant.
- **Aesthetic suppression markers.** New drives include `.metadata_never_index` (stops macOS from creating `.Spotlight-V100`) and a zero-byte `.fseventsd` file (stops macOS from creating the `.fseventsd` directory). Drives stay clean across mount/unmount cycles.

### Changed
- **Linux RAM threshold dropped from 16 GB → 15 GB** so that "16 GB" laptops (which Linux reports as 15.x GB after firmware reservations) now correctly select the Q8 model. Windows still uses 16 GB threshold (Windows reports raw installed RAM).
- **Engine version bumped to llama.cpp build b8783** on Windows + Linux (Mac stays on previous build for stability — if it ain't broke, don't fix it).

### Removed
- llamafile fallback in the Linux launcher. The bundled llamafile.exe v0.9.2 doesn't recognize the qwen3 model architecture — falling back to it just produced "unknown model architecture" errors. Native llama.cpp is the only Linux path now.

---

## Build 4 — April 9, 2026

### Changed
- **Windows engine swapped from llamafile.exe to native `llama-cli.exe` + Vulkan.** Adds a new `.system/windows/` folder containing the native Windows binary plus all required DLLs (Vulkan, CPU-architecture-specific optimizations). Vulkan support means GPU acceleration for NVIDIA, AMD, and Intel cards (previously llamafile only supported NVIDIA via CUDA on Windows).
- **Pinned llamafile.exe to v0.9.2.** Newer llamafile versions (0.9.3+) had broken GPU support on Windows. Pinned for safety as a fallback engine. (Note: in Build 5 this fallback was retired entirely — see above.)

### Added
- **`LinuxLaunch.sh`** for Linux users. Same features as the Mac/Windows launchers (zero-log, smart model selection, NVIDIA GPU detection).

### Known issues at the time
- Windows: `-ngl 99` hardcoded for any detected GPU. This caused the Nitro 5 / RTX 3050 4GB crash that wasn't caught until Build 5. ~40 drives shipped with this issue. If you have a Build 4 drive and hit this on a low-VRAM NVIDIA laptop, just download the Build 5 launchers from this repo and replace the files on your drive.

---

## Build 3 — March 26, 2026 *(reverted)*

A brief experiment switching Windows from llamafile to native llama-cli + Vulkan. Reverted within hours — `-ngl 99` on Vulkan tries to force ALL layers into VRAM (unlike CUDA which gracefully partial-offloads), and laptops with tight VRAM crashed immediately. The Vulkan approach was eventually shipped successfully in Build 4 (with NVIDIA-only gating) and Build 5 (with VRAM-aware gating).

---

## Build 2 — March 19, 2026

### Fixed
- **AI hanging forever on AMD / Intel iGPU systems on Windows.** The original launcher set `-ngl 99` (force GPU offload) for any detected GPU. On systems without an NVIDIA driver, llamafile would attempt CUDA initialization on a card that doesn't support it, and hang indefinitely with no error message. Two customer reports confirmed this.

### Changed
- **GPU detection narrowed to NVIDIA-only.** `WindowsLaunch.bat` now only sets `-ngl 99` if `nvidia-smi` is present and responsive. AMD, Intel, and GPU-less systems run on CPU automatically.

### Tradeoff
- AMD users with capable cards lose GPU acceleration → CPU mode. Acceptable because Windows + AMD + llamafile + Vulkan was unreliable at the time. AMD GPU support returned in Build 4 via the native Vulkan engine.

---

## Build 1 — Pre-March 2026 *(original)*

The first shipping build. Single-binary architecture using Mozilla's [llamafile](https://github.com/Mozilla-Ocho/llamafile) (cosmopolitan binary that runs on any OS). Mac used native llama.cpp. Windows + Linux both used llamafile.

| Component | What it was |
|---|---|
| Engine (Mac) | Native llama.cpp ARM64 |
| Engine (Windows + Linux) | llamafile.exe (cosmopolitan) |
| Model | Qwen3-4B-Instruct-2507-abliterated (Q4_K_M and Q8_0) |
| GPU strategy | `-ngl 99` blanket — full GPU offload on any detected GPU |

Worked great on Mac (Metal) and NVIDIA Windows machines. Triggered the issues that led to Builds 2-5 on other hardware.

---

## Update process for existing drives

If you have an older build (1-4) and want the current behavior, you don't need a new drive. Just:

1. Plug in your facts. drive
2. Download these three files from this repo:
   - `WindowsLaunch.bat`
   - `LinuxLaunch.sh`
   - `MacLaunch.command`
3. Drop them onto the drive root, replacing the old ones
4. Done — your drive is now Build 5

If you also want the new native engines (Vulkan support on Windows + Linux), download from [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) (build b8783 or newer) and follow the layout in the [README](README.md#whats-in-the-box).
