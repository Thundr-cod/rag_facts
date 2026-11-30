# Design: on-disk grouped (IVF) library for the prepped collection

Status: agreed with the owner 2026-11-29; implemented 2026-11-30 in `facts-rs/src/ivf.rs`
(`--build-ivf`, `--ivf-status`; search wired into `rag.rs`). For the prepped collection this replaces copying files into `.system/library/` (loose
.txt/.md/.pdf files keep using the in-RAM library, built by `--build-library`).

## Decisions (owner)

| Question | Decision |
| --- | --- |
| Index type | IVF: vectors grouped by similarity, stored on the drive, only the nearest groups read per question |
| What goes in | All 17 prepped sources in the owner's `rag_data` folder (one index) |
| Chunk size | Re-split to facts' 256-token target (same as today, `MIN_SCORE` was tuned on it) |
| Build work dir | A folder on the build PC's NVMe, finished index copied to the drive |
| gzip | `flate2` as a direct dependency (already in Cargo.lock via pdf-extract; nothing downloaded) |
| Model mismatch | Switch the on-disk library off with a warning naming the expected model (option 1 below) |
| Build runs | Stop any time, rerun the same command to resume (see "Stop and resume") |

## Measured on the build PC (2026-11-29)

- RTX 5070 (Vulkan, drive's own llama-server), bge-small f16, 8 slots, 64 per request:
  **~712 chunks/s** at ~163 tokens. CPU (Ryzen 9 7950X3D, 8 slots): ~271 chunks/s.
  facts today embeds with 1 slot, 16 per request, plus one `/tokenize` call per chunk, so the
  build needs its own faster path.
- Wikipedia text averages 4.07 chars/token (facts assumes 4), but outliers exist: one
  1,000-char chunk was 589 tokens, over bge-small's hard 512 limit.
- PNY USB 3.2 stick, uncached: 64 random 512 KB reads = 282 ms (114 MB/s); 64 x 64 KB = 78 ms.
- Build PC: 31 GB RAM, 32 threads, 847 GB free on C:. Drive: 115 GB, 108 GB free.

## Size estimate (after re-splitting to 256 tokens)

~2x the prepped chunk count: **~50M chunks** for Wikipedia, ~53M total.

| Part | Size |
| --- | --- |
| Vectors on drive (int8 + scale + id = 392 B each) | ~21 GB |
| Text on drive (deflate blocks) | ~15 GB (estimate) |
| Loaded into RAM at launch (centroids + offsets) | ~60 MB |
| Build temp (f16 vectors) | ~40 GB on C: |
| Embedding time (GPU, ~450 chunks/s at 256 tokens) | ~1.5 days, resumable |

## Whole drive after the build

| Part | Size |
| --- | --- |
| Today: chat model 4.48 GB + embed model 67 MB + Windows llama.cpp ~180 MB + launcher | ~4.5 GB |
| On-disk library (vectors ~21 GB + text 13-17 GB) | ~34-38 GB |
| **Shipped total** | **~39-43 GB** of the 115 GB stick |
| Not shipped: `facts-rs/target` build output (3.3 GB), `.git` (28 MB) | delete on release images |

Smaller option if needed later: compress vectors to ~48 B each (product quantization) for
~2.5 GB instead of ~21 GB, total ~20-24 GB, at some loss of search quality.

## Files (`.system/library/ivf/`)

- `meta.bin`: format version, embed model name + byte size, dim, chunker settings, `nlist`,
  default `nprobe`, source table (id -> title, e.g. "Wikipedia"), counts, build date.
- `centroids.bin`: `nlist x dim` f32. `nlist` = 32,768 (~1,600 chunks / ~600 KB per group).
- `lists.idx` + `lists.bin`: per group, contiguous records `[chunk id u32][scale f32][dim x i8]`.
- `text.idx` + `text.bin`: chunks in id order (source, then document), 64 per deflate block;
  each record = source id, document title, section, page (PDFs), text.

## Search (per question)

1. Embed the question (unchanged), score it against all centroids (in RAM, ~12M multiply-adds).
2. Read the `nprobe` nearest groups (~48 x 600 KB, ~0.3 s on the stick), score int8 x scale.
3. Merge with the user's index and the in-RAM library by score; top 5 overall, `MIN_SCORE` as today.
4. Read the text block for each shelf hit (5 small reads).

Citations: `Wikipedia: Treaty of Ghent § Negotiations`, PDFs keep `p.N`.

## Build (`facts --build-ivf <rag_data> --work <dir>`), each stage resumable

1. **Chunk**: stream `part-*.jsonl.gz`, re-split with `chunk_text` (256-token target), assign ids,
   write `text.bin`/`text.idx`. No per-chunk `/tokenize`: a batch the server rejects as too long
   is tokenized chunk by chunk and the offenders are split with `fit_tokens`.
2. **Embed**: llama-server with `-ngl 99 -np 8`, several requests in flight, f16 vectors to the
   work dir, checkpoint per part file.
3. **Train**: k-means (32,768 centroids) on a ~1M random sample, multithreaded, ~10 iterations.
4. **Assign**: every vector to its nearest centroid (two-level search over the centroids so this
   takes minutes, not hours).
5. **Write** `lists.*`: a counting pass, then write each vector to its slot as int8.
6. **Check**: recall@5 against exact brute-force search for ~500 held-out queries; pick the
   smallest `nprobe` with recall >= 0.95 and store it in `meta.bin`. Report it.
7. **Copy** `ivf/` to `D:\facts\.system\library\ivf\`.

### Stop and resume (owner will stop/start it during the week)

- **Stopping:** Ctrl+C, closing the window, a reboot or a crash are all safe. There is no special
  pause command: stopping *is* pausing.
- **Resuming:** run the same `facts --build-ivf ...` again. It reads `<work>/progress.json`, says
  which stage it is in and how far along (e.g. `Embedding: 18.2M / 53.1M chunks, resuming`), and
  continues from there.
- **How much is lost on a stop:** at most the last few seconds of work. Output is appended to the
  work files and `progress.json` records the last fully written batch (written via temp file +
  rename, after flushing the data). On resume, anything past that point is cut off and redone.
  - Chunk / embed: checkpoint after every batch.
  - k-means: checkpoint after every iteration (~1-2 min each).
  - Assign / write lists: checkpoint every 1M vectors.
  - Copy to the drive: per file, a half-copied file is re-copied.
- **Safety:** `progress.json` also records the inputs (rag_data manifest date, embed model name +
  size, settings). If any changed, it refuses to mix old and new work and says what changed,
  instead of silently producing a broken index.
- `facts --build-ivf --status <work>` prints progress and an estimate of time left without
  starting anything. Only the embed stage needs the GPU, so stopping for a game or other GPU work
  only matters during that stage.

## Runtime rules

- Model lock as today (name + byte size), but a mismatch **disables** the on-disk index with a
  warning. It is never rebuilt on a user's PC (1.5 days).
- Unencrypted, never touched by `--forget` / `--encrypt` / `--decrypt` (not the user's data).
- `Rag` hit numbering moves from "user chunks, then library chunks" to a small enum, since shelf
  text is read from disk at search time.
- `/sources` and the status line include it ("Library on disk: N chunks from 17 sources").

## Model mismatch: options (owner to choose)

The index only works with the exact embedding model it was built with. Options, which can be
combined:

1. **Disable with a warning** (current design). Simple; the user silently loses the library.
2. **The index carries its own model.** Copy the 67 MB `bge-small` file into
   `.system/library/ivf/`; the library always embeds questions with that copy, whatever is in
   `.system/embed/`. If both are the same file (normal case) only one embedding server runs. If
   the user swapped `.system/embed/`, a second small server starts (~0.4 GB RAM) just for library
   questions. Costs 67 MB of drive space. Mismatch becomes impossible unless someone deletes it.
3. **Prefer the matching model.** When `.system/embed/` holds several models, pick the one the
   index was built with (today facts picks bge-small-en-v1.5 by name, else the smallest).
4. **Match by content, not name.** If name + size don't match, hash the file (SHA-256, ~1 s on the
   stick) against the hash in `meta.bin`. A renamed but identical model still works. Only runs
   when the fast check fails.
5. **Re-embed only.** `facts --build-ivf --reembed` keeps the chunked text and redoes only
   embed + group + check for a new model: ~1.5 days on a GPU like the RTX 5070, much longer on
   a CPU. A tool for the drive builder, not for users.
6. **Keyword fallback.** On mismatch, search the library text by keywords instead. Needs a
   separate keyword index (~10-15 GB more, new dependency). Results get worse but never go away.

**Decision (owner, 2026-11-29): option 1 only.** On a mismatch the on-disk library is switched
off for that launch; chat, the user's documents and the in-RAM library keep working. The launch
warning names the model the index expects and the one found, e.g.
`[WARNING] Library on disk: off (built with bge-small-en-v1.5-f16.gguf, 67,308,128 bytes; found
other-model.gguf). Put the original model back in .system/embed/ to turn it on.`
Options 2-6 stay listed here in case this needs revisiting.

## Open items / risks

- `MIN_SCORE` (0.52) needs re-checking with 50M chunks: more near-misses will clear it. Also check
  that the user's `data/` documents still win when they are the better match.
- The manifest lists the three LibreTexts sources as nearly empty (0-31 chunks), but their part files hold 68k, 265k and 115k records (the manifest stats are wrong, the data is fine).
- Wikipedia and most sources are CC BY-SA: a shipped drive needs attribution/licence notes.
- Unit tests build a tiny IVF (small dim, synthetic vectors) end to end; the real build is checked
  by stage 6 plus a chat check: 5-10 questions whose answers are in known
  documents (the `Sources:` lines must cite them) and one off-topic question.

## Trial run (2026-11-30)

5 small sources (PDFs, Water, Knots, Medicine, Pathology): 11,730 prepped chunks re-split into
28,609 (2.44x, more than the 2x estimated), built in 54 s (embedding ~705 chunks/s end to end on
the RTX 5070), text ~200 B per chunk on disk. Recall@5 97.2% reading 4 of 17 groups. In chat,
questions on distillation, the bowline, tourniquets, granulomas and rescue signals cited the right
source (scores 0.76-0.85); an off-topic question still pulled two near-misses at 0.52-0.53, so
`MIN_SCORE` needs re-checking on the full build.

## Embedding speed tuning (2026-11-30)

The first full run went at ~800 chunks/s with the GPU only 65-70% busy (83 of 250 W) while
llama-server kept one CPU core busy: its main loop is single-threaded, so one engine can't feed the
GPU. Measured end to end with the build itself on 10,240 Wikipedia records (22,677 chunks):

| Engines x slots | Tokens per GPU pass | Chunks/s | GPU busy |
| --- | --- | --- | --- |
| 1 x 8 (old default) | 512 | 792-802 | 65% |
| 1 x 8 | 2,048 | 947-1,051 | 55-58% |
| 1 x 16 / 1 x 32 | 4,096-16,384 | 675-836 | 35-46% |
| 2 x 8 / 3 x 8 / 4 x 8 | 2,048 | 938-975 | 66-73% |
| **4 x 4 (new default)** | **2,048** | **1,107-1,124** | **89-93%** |
| 6 x 4 / 8 x 2 | 2,048 | 805-939 | 75-91% |

Returning vectors as base64 instead of JSON numbers made no difference (dropped). Vectors from
different settings agree to cosine >= 0.99987 (int8 values differ by at most 1), so settings can
change between runs of one build. With the GPU ~90% busy, the remaining gains would need the GPU
and a CPU engine together, which needs a pull-based worker pool instead of per-checkpoint batches
(not done).

Chunks per prepped chunk so far: Appropedia 2.62, Energypedia 3.04, Wikipedia sample 2.21.

Exact count from a dry run of the splitter over all 26,576,047 prepped chunks (no embedding,
19 s): **58,290,632 chunks**, 41.2 GB of chunk text (Wikipedia 53.6M, 2.18x). Splitting dense
pieces by token count while embedding adds a few percent (Energypedia: 2.66x dry, 3.04x built).
