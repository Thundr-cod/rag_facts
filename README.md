# rag_facts 0.0.7

**Offline, uncensored, zero-log AI on a flash drive, that can answer from your own documents and a built-in offline library.**

No internet. No installation. No accounts. Plug in, double-click, ask anything.

rag_facts is a fork of [facts.](https://github.com/WEAREOSE/facts) by [Open Source Everything](https://opensourceeverything.io). It keeps the original's offline, zero-log chat and replaces its launcher scripts with one Rust program, `facts` (version 0.0.7, source in `facts-rs/`), that adds:

- **Ask your documents (RAG):** `.txt`, `.md` and `.pdf` files in `data/`, with cited sources, and optional passphrase encryption
- **Built-in library** and **library on disk** for huge collections like Wikipedia, searched without loading them into RAM
- **Reranker, follow-up rewriting and checked medicine doses** for better answers from the library
- **Any model, any OS:** drop in any `.gguf`; the launcher picks the best one for each PC
- **Terminal launch** from any folder

The full history is in [CHANGELOG.md](CHANGELOG.md). Report problems with rag_facts at [Thundr-cod/rag_facts](https://github.com/Thundr-cod/rag_facts/issues), not to OSE.

---

## Quick Start

1. Get a USB flash drive (16GB minimum, 32GB+ recommended; 64GB+ if you add a library on disk)
2. Format it as exFAT (128KB allocation units load models faster; on macOS: `newfs_exfat -b 131072`)
3. Clone or download this repo onto the drive
4. Download the models, engines and the `facts` launcher into the `.system/` folder (see below)
5. Double-click the launcher for your OS:
   - **Windows:** `WindowsLaunch.bat`
   - **Mac:** `MacLaunch.command` (Apple Silicon and Intel both supported)
   - **Linux:** `Launch facts (Linux)` (double-click) or `LinuxLaunch.sh` (terminal)

   Or from a terminal in any folder, type the path to `run` on the drive: `E:\facts\run` on Windows (your drive's letter), `/Volumes/facts/run.sh` on Mac, `/media/$USER/facts/run.sh` on Linux. Options go after it (`E:\facts\run --ram-index`). The double-click launchers above just call `run.cmd` / `run.sh` and keep the window open.

### Required Downloads (Not Included — Too Large for Git)

The default chat models (~7.2 GB total) go in the `.system/` folder. One is enough, and any other `.gguf` chat model works too: the launcher picks the best fit for each PC.

| File | Size | Source |
|------|------|--------|
| `Qwen3.5-4B-abliterated.Q8_0.gguf` | ~4.5GB | [HuggingFace](https://huggingface.co/mradermacher/Qwen3.5-4B-abliterated-GGUF) |
| `Qwen3.5-4B-abliterated.Q4_K_M.gguf` | ~2.7GB | [HuggingFace](https://huggingface.co/mradermacher/Qwen3.5-4B-abliterated-GGUF) |

For asking questions about your own documents (optional), the embedding model goes in `.system/embed/`, and the reranker (optional, sharpens which excerpts are used) in `.system/rerank/`:

| File | Size | Source |
|------|------|--------|
| `bge-small-en-v1.5-f16.gguf` → `.system/embed/` | ~67MB | [HuggingFace](https://huggingface.co/CompendiumLabs/bge-small-en-v1.5-gguf) (base model [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), MIT) |
| `bge-reranker-v2-m3-Q8_0.gguf` → `.system/rerank/` | ~0.6GB | A GGUF of [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) (Apache 2.0); used when the chat model runs on the GPU |
| `bge-reranker-v2-m3-Q4_K_M.gguf` → `.system/rerank/` | ~0.4GB | Same model, smaller; used on CPU-only PCs |

The reranker file names must match exactly. Without them, search still works, just less precisely.

Model credits: base model [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) by Alibaba Cloud (Qwen Team) · abliteration by [wangzhang](https://huggingface.co/wangzhang/Qwen3.5-4B-abliterated) (made with the Abliterix tool) · GGUF quantization by [mradermacher](https://huggingface.co/mradermacher/Qwen3.5-4B-abliterated-GGUF) · Apache 2.0.

Then the platform-specific AI engines from [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) (build b8783 or newer):

| Platform | What you need | Where it goes |
|---|---|---|
| **Windows** | `llama-*-bin-win-vulkan-x64.zip` (extract) | `.system/windows/` (needs `llama-server.exe`, `llama-bench.exe`, `ggml-vulkan.dll`, all `ggml-cpu-*.dll`, `llama.dll`) |
| **Mac (Apple Silicon)** | `llama-*-bin-macos-arm64.tar.gz` (extract) | `.system/` (needs `llama-server`, `llama-bench`, all `lib*.dylib`) |
| **Mac (Intel)** | Build llama.cpp from source for x86_64 (CPU) | `.system/x86_64/` (needs `llama-server`; build with AVX2 on for best speed) |
| **Linux** | `llama-*-bin-ubuntu-vulkan-x64.tar.gz` (extract) | `.system/linux/` (needs `llama-server`, `llama-bench`, all `lib*.so`) |

Then the `facts` launcher itself (Rust, source in `facts-rs/`). Download `facts-windows.exe`, `facts-macos` and `facts-linux` from this repo's [Releases](../../releases) page into `.system/`, and check them against the release's `SHA256SUMS.txt`. The builds are **not code-signed**; the release notes list the one-time first-launch steps for Windows and Mac.

Or build it yourself with [Rust](https://rustup.rs):

```
cd facts-rs
cargo build --release
# Windows: copy target\release\facts.exe ..\.system\facts-windows.exe
# Mac:     cp target/release/facts ../.system/facts-macos
# Linux:   cp target/release/facts ../.system/facts-linux
```

Every pull request is tested and built on Windows, macOS and Linux by `.github/workflows/ci.yml`; pushing a tag like `v0.0.2` publishes a release.

## Hardware Requirements

| | Minimum | Recommended |
|---|---------|-------------|
| **RAM** | 8GB | 16GB+ |
| **Windows** | 64-bit Windows 10/11 | Any GPU with a Vulkan driver (NVIDIA / AMD / Intel) |
| **Mac** | Apple Silicon (M1+) or Intel (2013+) | Apple Silicon for full GPU speed; Intel runs CPU mode (slower, fully functional) |
| **Linux** | Any modern x86_64 (glibc 2.32+) | Any GPU with a Vulkan driver (NVIDIA / AMD / Intel) |
| **Drive** | USB 2.0 works | USB 3.0 for faster load times |

## How It Works

1. Plug in the drive
2. Double-click the launcher for your OS
3. The OSE logo prints, ghost processes are killed, and all chat history is wiped (zero-log privacy — history is wiped at every launch AND at exit, and the exit clears the screen)
4. Your context window is sized to your RAM: 8K default, 16K on 16GB machines, 32K on 32GB+
5. The best model for this machine is picked. Any `.gguf` you drop in `.system/` is considered (a split model, `name-00001-of-0000N.gguf`, counts once with all its parts): `facts` keeps the models that fit your memory (RAM + the dedicated VRAM of your biggest GPU, NVIDIA, AMD or Intel; on Macs, free memory), sizing each model's context memory from its own GGUF header. It benchmarks them biggest first on GPU vs CPU (after a too-slow result it skips only the models that can't be fast enough either) and runs the biggest one that does at least 5 tokens/sec (Intel Macs: the smallest that does). The first launch on a new computer takes 30-90 seconds per model — it can look frozen, it is not. If every model is too big or too slow, it stops and tells you to add a smaller one. The pick is cached per computer in `.system/.model-choice-<PC code>.txt` (a code made from the computer's name, so the drive doesn't list the PCs it ran on); delete those files to force a re-test. (A Mac pick limited by low free memory is used for that launch only, not cached.)
6. The engine (`llama-server`) loads the model on `127.0.0.1` only, with a fresh access key each launch (10-60 seconds)
7. `AI READY` and the `>` prompt appear — start asking questions. `/help` lists every command: `/clear` starts over, `/exit` quits; `/sources`, `/library`, `/reindex` and `/rag on|off` work with your documents and the library (below)
8. A long chat never ends the program: near the context limit, facts summarizes the chat (in memory only) and goes on

### Ask your documents (RAG)

Put `.txt`, `.md` and `.pdf` files in the `data/` folder on the drive (subfolders are fine). On the next launch `facts` reads them and uses the best-matching passages to answer your questions, and lists the files (and PDF pages) it used under each answer (`Sources: [1] report.pdf p.4, [2] notes.md`). Questions that match nothing are answered from the model's general knowledge, and it says so.

How a question is answered:

- **Search:** your documents, the built-in library and the library on disk are searched together. With the reranker installed, the top 20 candidates (8 on CPU-only PCs) are read together with the question by `bge-reranker-v2-m3`, and unrelated ones (relevance under 0.02) are dropped; the best 5 excerpts are used. Duplicate excerpts (one page in two collections) are removed. The reranker is off on CPU-only PCs under 12 GB RAM, and turns itself off for the session if a rerank takes over 12 s.
- **Follow-ups:** a short message that leans on the chat ("what if I don't have a match?", "break it down into steps") is rewritten by the model into a standalone search, shown as `(Searching for: ...)`, using the last 3 exchanges. Standalone questions are searched as typed.
- **Medicine names:** brand names are searched with their generic names too ("tylenol" → acetaminophen, paracetamol).
- **Doses are checked in code, not left to the model.** For a child's dose with no weight given, facts asks for the weight (lb or kg) and remembers it until `/clear`. Medical references and your own documents come first; textbook exercises are never used as dose sources. Under the answer, facts quotes the dose rows of the cited excerpts word for word and flags any mg/mL amount that no excerpt contains as worked out by the AI. The model is told to give doses only from the excerpts, and otherwise to point to the label, a pharmacist or a doctor.
- **About the library:** the model knows which sources the library holds, so you can ask what's in it; `/library` lists them with counts.

- **Needs:** an embedding model in `.system/embed/` (see Required Downloads) and 8GB+ RAM. Without either, `facts` runs plain chat and prints why. Any GGUF embedding model works; with several, `bge-small-en-v1.5` is used if present, else the smallest.
- **What is saved:** this is the one exception to zero-log. To search your documents, `facts` keeps text passages from them plus their embeddings in `.system/rag/index.bin` on the drive. Before the first index it asks, and nothing is saved unless you type `yes`. Every launch prints `RAG index: N chunks from M files (stored on this drive)`.
- **What is not saved:** your questions, the answers and the passages pulled for them stay in memory only, as before.
- **Text files:** UTF-8, UTF-16 (Notepad's "Unicode") and Windows-1252 / Latin-1 are all read correctly.
- **PDFs:** text is read page by page, so answers cite the page. Each PDF is parsed in a separate child process, so one that crashes or hangs the reader (stopped after 60 s) only skips that file. Scanned PDFs (pictures of pages, no text) and damaged or password-protected ones are skipped, and every launch lists them: `[WARNING] Skipped data/scan.pdf: no text in this PDF (a scan? facts can't read images)`.
- **Updating:** new and edited files are indexed at launch, or mid-chat with `/reindex`; removed files drop out of the index. Emptying `data/` deletes the index.
- **Commands:** `/sources` shows the passages behind the last answer (file, page, match score, reranker relevance, first words). `/library` lists the library's sources. `/rag off` / `/rag on` stop and resume using your documents for the session; `/rag` says which is on.
- **Save nothing:** start with `--ram-index` (for example `WindowsLaunch.bat --ram-index`, `bash LinuxLaunch.sh --ram-index`) to build the index in memory every launch and write nothing to the drive. No consent question; the status line says `(in memory only, not saved)`. An index saved earlier is left as it is.
- **Deleting:** run `facts --forget` (for example `.system\facts-windows.exe --forget`) to delete `.system/rag/`. Your files in `data/` (and the encrypted vault, if encryption is on) are not touched.

#### Optional encryption

Without it, anyone holding the drive can read `data/` and the index. Encryption is off unless you turn it on (once it is on, new files in `data/` are encrypted even on launches where RAG can't run): answer `y` to `Protect your documents with a passphrase? [y/N]` after the first `yes`, or run `facts --encrypt` (for example `.system\facts-windows.exe --encrypt`). You type the passphrase twice; nothing shows while you type.

- **What happens:** each `.txt` / `.md` / `.pdf` in `data/` is encrypted into `.system/vault/<same path>.age`, decrypted once to check it, and only then is the plaintext deleted (a failed check keeps the plaintext and warns). The index is saved as `.system/rag/index.bin.age`. Documents and index are decrypted into memory only, never back onto the drive.
- **Each launch** asks for the passphrase before loading your documents. Enter skips it (`RAG: off (no passphrase)`, plain chat); 3 wrong tries also give plain chat. Files you add to `data/` later are encrypted at the next launch or `/reindex`. A file with the same name as a vaulted one replaces it if it is newer (an edit); an older, different copy is kept next to it as `name (older copy).md`.
- **Turning it off:** `facts --decrypt` asks for the passphrase, puts plaintext copies back in `data/` (if a different file with the same name is already there, both are kept: the vaulted one comes back as `name (from vault).md`), keeps the index (unencrypted) and deletes `.system/vault/`. A document that can't be decrypted (damaged) doesn't stop the others: they all come back, then it lists the unreadable ones and asks whether to finish; yes keeps them, still encrypted, in `data/unreadable from vault/` with a copy of the key.
- **`--forget`** deletes the (encrypted) index but never the vault: that is your documents. **`--ram-index`** decrypts the vault into memory and saves no index; new files in `data/` are still moved into the vault (the only thing it writes).
- **Format:** each vault has its own random [age](https://age-encryption.org) key, kept in the hidden `.system/vault/.key.age` (plus an identical `.key-copy.age`) and locked with your passphrase (scrypt, slow on purpose so guessing is slow). Unlocking takes about a second per launch; documents and the index are encrypted to the key, which is instant. If `facts` is ever gone, `age -d -i .key.age -o notes.md notes.md.age` (inside `.system/vault/`) opens a document; age asks for the passphrase.
- **Limits:** a forgotten passphrase means the documents are gone, with no recovery. Never delete the two hidden key files: without them the passphrase opens nothing. Flash drives spread writes across the chip, so plaintext deleted from `data/` may still be recoverable with lab tools; turn encryption on before adding files for the strongest protection. File names stay readable in `.system/vault/`. Models, engines and the per-PC model pick are not encrypted (nothing personal in them).

#### Built-in library (drive builders)

A drive can ship with its own set of documents, kept apart from the user's: put `.txt`, `.md` and `.pdf` files in `.system/library/` (subfolders are fine), then run `facts --build-library` once (for example `.system\facts-windows.exe --build-library`) to build their index, `.system/library/.index.bin`. Ship both; users then never wait for the library to be indexed. Re-running it only embeds new and changed files.

- **Searched with the user's documents:** every question searches both; library passages are cited as `library/guide.pdf p.4`. With no documents in `data/` (or no consent, or no passphrase) the library is still searched on its own.
- **Not the user's:** no consent question, never encrypted or moved into the vault, never deleted by `--forget`. Users don't need to touch it.
- **Copying drives:** library files are matched by path and size, not date, so imaging or copying the drive doesn't trigger a rebuild. Build the index with the same embedding model that ships in `.system/embed/`; with a different one it is rebuilt at first launch.
- **Not in git:** `.system/library/` is in `.gitignore`.

#### Library on disk (large prepped collections)

For collections far too big for RAM (Wikipedia and the like, already prepped into a `rag_data` folder of `part-*.jsonl.gz` chunk files plus `manifest.json`), the drive builder makes a **library on disk** in `.system/library/ivf/`. Its vectors stay on the drive, grouped by similarity; each question reads only the nearest groups (384 by default; on the full 58M-chunk library that is ~290 MB per question, 96.7% recall@5 against an exact search), so launch RAM stays around 60 MB however big it is. Design and measurements: `facts-rs/IVF_DESIGN.md`.

Build it on a PC with a GPU (embedding Wikipedia takes about a day and a half on an RTX 5070), with a build of facts optimised for speed:

```
cd facts-rs
set CARGO_TARGET_DIR=C:\facts-target
set RUSTFLAGS=-C target-feature=+crt-static -C target-cpu=native
cargo build --profile ivf
set FACTS_ROOT=D:\facts
C:\facts-target\ivf\facts.exe --build-ivf C:\path\to\rag_data C:\path\to\work_folder
```

Keep `CARGO_TARGET_DIR` and the work folder on a fast internal disk: compiling with the output on a USB stick took over 20 minutes and hadn't finished (50 s on an NVMe), and the build writes ~65 GB of work files. `FACTS_ROOT` is the drive; the embedding model and llama-server are taken from there and the finished library is copied there.

- **Speed:** by default 4 engine processes share the GPU, 4 requests each, 2,048 tokens per GPU pass (one engine can't keep a GPU busy). Override with `FACTS_IVF_ENGINES`, `FACTS_IVF_SLOTS`, `FACTS_IVF_UBATCH`, `FACTS_IVF_REQUEST` (texts per request) and `FACTS_IVF_STEP` (prepped chunks per checkpoint); they change only the speed, so they may differ between runs of one build. On a PC without a GPU, use `FACTS_IVF_ENGINES=1`.
- **Stop and resume:** Ctrl+C (or a reboot) at any point; run the same command again to continue. `facts --ivf-status <work_folder>` shows progress and time left. Changing `rag_data` or the embedding model mid-build is refused, so old and new work are never mixed.
- **Steps:** re-split chunks to 256 tokens and embed them (GPU), train the groups (k-means), sort every chunk into its group, check search quality against an exact search (picks how many groups to read for ≥95% recall), then copy to `.system/library/ivf/` (needs ~40 GB free on the drive; `meta.bin` is copied last, so a half-copied library is ignored).
- **Same model only:** it works only with the embedding model it was built with. On a drive with a different model in `.system/embed/` it is switched off with a warning naming the expected model; it is never rebuilt on a user's PC.
- **Citations:** `Wikipedia: Treaty of Ghent § Terms`; loose PDFs as `library/manual.pdf p.4`.

#### Tuning and debugging (environment variables)

| Variable | Effect |
|---|---|
| `FACTS_RERANK=0` | Turn the reranker off |
| `FACTS_RERANK_MIN` | Reranker relevance cutoff (default 0.02; scores show in `/sources`) |
| `FACTS_MIN_SCORE` | Embedding match cutoff (default 0.52) |
| `FACTS_DEBUG_PROMPT=1` | Print exactly what the model is sent, and the follow-up rewriter's reply (console only) |
| `FACTS_IVF_RECHECK=1` | Drive builders: re-run only the library-on-disk quality check and reinstall `meta.bin` |

Thinking mode is OFF for fast, direct answers. It and the context size are set in the launcher's source (`facts-rs/src/main.rs`); `A GUIDE/READ_ME_FIRST.txt` explains the trade-offs under ADVANCED TWEAKS.

## What's In the Box

```
rag_facts/
├── WindowsLaunch.bat              # Windows launcher (calls run.cmd, keeps the window open)
├── MacLaunch.command              # Mac launcher (calls run.sh)
├── LinuxLaunch.sh                 # Linux launcher (calls run.sh, keeps the window open)
├── run.cmd                        # Windows terminal launch: E:\facts\run (does the cleanup, starts facts-windows.exe)
├── run.sh                         # Mac/Linux terminal launch (does the cleanup, starts facts-macos / facts-linux)
├── Launch facts (Linux)           # Linux launcher (double-click ELF)
├── facts-rs/                      # Source of the facts launcher (Rust, v0.0.7)
│   └── IVF_DESIGN.md              # Library-on-disk design and measurements
├── data/                          # Your .txt / .md / .pdf documents for RAG (created at first launch)
├── CHANGELOG.md                   # Version history (0.0.1–0.0.7 are rag_facts)
├── FUTURE_WORK.md                 # Planned and deferred work
├── .github/                       # CI (Windows / macOS / Linux builds) and release notes
├── A GUIDE/
│   ├── READ_ME_FIRST.txt          # Product guide, ADVANCED TWEAKS & legal
│   ├── TROUBLESHOOT_WIN.txt       # Windows troubleshooting
│   ├── TROUBLESHOOT_MAC.txt       # Mac troubleshooting
│   └── TROUBLESHOOT_LINUX.txt     # Linux troubleshooting
└── .system/                       # Hidden folder (engines + models)
    ├── facts-windows.exe, facts-macos, facts-linux   # The launcher, one per OS (from Releases)
    ├── ose-logo.txt, ose-logo-win.txt   # Boot logo (in the repo; the Windows one is printed on Windows)
    ├── llama-server, llama-bench  # Mac Apple Silicon engine (ARM64)
    ├── lib*.dylib                 # Mac shared libraries
    ├── x86_64/                    # Intel Mac engine (CPU)
    ├── windows/                   # Windows engine (+ llama-bench.exe)
    ├── linux/                     # Linux engine (+ llama-bench)
    ├── embed/                     # Embedding model for RAG (bge-small-en-v1.5)
    ├── rerank/                    # Reranker for RAG (bge-reranker-v2-m3 Q8_0 + Q4_K_M, optional)
    ├── library/                   # Built-in documents shipped with the drive (+ hidden .index.bin)
    │   └── ivf/                   # Library on disk (huge collections, built with --build-ivf)
    ├── rag/index.bin              # Saved RAG index (only after you say yes; index.bin.age if encrypted)
    ├── vault/                     # Your documents, encrypted (only if you turn encryption on)
    ├── .model-choice-<PC code>.txt          # Cached model pick per computer
    ├── Qwen3.5-4B-abliterated.Q8_0.gguf     # Default model, high performance (~4.5GB)
    └── Qwen3.5-4B-abliterated.Q4_K_M.gguf   # Default model, efficiency (~2.7GB); any other .gguf works too
```

## Troubleshooting

Full per-platform guides live in `A GUIDE/`. Quick hits:

| Problem | Fix |
|---------|-----|
| First launch sits at "Testing <model>..." for a minute | Normal. One-time GPU-vs-CPU benchmark per model; the result is cached and future launches are instant. |
| Want to re-test the GPU after a driver update | Delete `.system/.model-choice-*.txt`, then relaunch. |
| "Every model is too big / too slow for this PC" | Add a smaller model to `.system/`, e.g. a Q4_K_M of a 1-4B model. |
| Terminal opens and closes instantly (Windows) | Antivirus quarantined `facts-windows.exe` or `llama-server.exe`. Windows Security → Protection History → restore + allow. |
| "Can't be opened" on double-click (Mac) | The launcher isn't code-signed. Right-click → Open → click "Open" in the dialog (macOS 15: System Settings → Privacy & Security → Open Anyway). Once only. |
| "Windows protected your PC" (SmartScreen) | The launcher isn't code-signed. Click "More info" → "Run anyway". Once only. |
| "Permission denied" (Mac/Linux) | `chmod -R +x` the drive's `.system` folder (see the platform guide). |
| Intel Mac | Fully supported: the launcher auto-detects and runs the CPU engine (slower than Apple Silicon, works fine). |
| Slow performance | Close other apps. The AI wants 4GB+ free RAM. |
| AI crashes mid-conversation | Not from a long chat any more: when the context window is nearly full, facts summarizes the chat (in memory only) and goes on, showing `(Earlier messages were summarized.)`. Otherwise likely RAM or antivirus; `/clear`, or close and relaunch. |
| `Could not read notes.md (...); it will be tried again next launch.` | The file couldn't be read 4 times in a row (antivirus or another program holding it, or a USB hiccup). It isn't searchable this launch and is read again at the next one. |
| `RAG: off (...)` at launch | The reason is in brackets: no files in `data/`, under 8GB RAM, no embedding model in `.system/embed/`, or you didn't type `yes`. Plain chat still works. Full list in the platform guide. |
| `[WARNING] Skipped data/x.pdf: no text in this PDF` | It's a scan (images, no text). Save it as a text PDF or `.txt` and put that in `data/`. |
| A new file in `data/` isn't used | Type `/reindex` (or relaunch). |
| "No matching documents" | Nothing was close enough to the question. Use words from the document; `/sources` shows what the last answer used. |
| `The reranker is too slow on this PC` | It's off for the rest of this chat; search still works. Set `FACTS_RERANK=0` to skip it from the start. |
| Library on disk switched off, warning names a model | `.system/embed/` holds a different embedding model than the library was built with. Put the named one back. |
| A dose is flagged as worked out by the AI | That amount isn't in any cited source. Go by the chart rows quoted under the answer, the label, or a pharmacist. |
| Want the saved index gone | `facts --forget` (e.g. `.system\facts-windows.exe --forget`), or run with `--ram-index` to never save one. |
| `RAG: off (no passphrase)` or `(wrong passphrase 3 times)` | Encryption is on: relaunch and type the passphrase. A forgotten passphrase can't be reset, and the encrypted documents are lost. |

## Tech Stack

| Component | Technology | License |
|-----------|-----------|---------|
| Launcher | `facts` (Rust, `facts-rs/`) | MIT |
| AI Engine (all platforms) | [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server` (native binaries) | MIT |
| GPU acceleration | Vulkan (Windows / Linux), Metal (Mac Apple Silicon) | — |
| Model (default; any GGUF works) | [Qwen3.5-4B abliterated](https://huggingface.co/mradermacher/Qwen3.5-4B-abliterated-GGUF) (wangzhang abliteration of Qwen3.5-4B) | Apache 2.0 |
| Context Window | 8K / 16K / 32K, sized to your RAM | — |
| Embeddings (RAG) | [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) by BAAI, via `llama-server --embedding` | MIT |
| Reranker (RAG) | [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) by BAAI, via `llama-server --reranking` | Apache 2.0 |
| Encryption | [age](https://age-encryption.org) format (Rust `age` crate) | MIT / Apache 2.0 |
| Library on disk | IVF index on the drive, see `facts-rs/IVF_DESIGN.md` | — |

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for the full version history.

## Support

- **rag_facts:** [github.com/Thundr-cod/rag_facts](https://github.com/Thundr-cod/rag_facts). Open an issue there for anything about the `facts` launcher, RAG, encryption, the library, the reranker or dose checks.
- **The original facts. (upstream):** [Open Source Everything](https://opensourceeverything.io) · [github.com/WEAREOSE](https://github.com/WEAREOSE) · support@opensourceeverything.io. They sell pre-built facts. drives; those run the original launcher, not rag_facts.

## License

The `facts` launcher (`facts-rs/`), launcher scripts and guide files are released under the MIT License.

The default AI model (Qwen3.5-4B) is licensed under Apache 2.0, bge-small-en-v1.5 under MIT, bge-reranker-v2-m3 under Apache 2.0, and llama.cpp under MIT by ggml-org.

---

*Privacy is urgency. It is more possible today than it will be tomorrow.*
