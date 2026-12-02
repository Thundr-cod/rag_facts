//! The library on disk ("IVF"): a large prepped collection (rag_data: `part-*.jsonl.gz` files of
//! chunks) whose vectors stay on the drive. Vectors are grouped by similarity around `nlist`
//! centroids; a question reads only the `nprobe` nearest groups, so launch RAM stays ~60 MB however
//! big the collection is.
//!
//! `facts --build-ivf <rag_data> <work>` builds it in stages that can be stopped at any point and
//! resumed by running the same command (progress lives in `<work>/progress.json`), then copies the
//! result to `.system/library/ivf/`. See facts-rs/IVF_DESIGN.md.
//!
//! Files (all little-endian):
//! - `meta.bin`      bincode `Meta` (written last when copying: no meta = no index)
//! - `centroids.bin` nlist x dim f32
//! - `lists.idx`     nlist + 1 u64 record offsets into lists.bin
//! - `lists.bin`     records `[chunk id u32][scale f32][dim x i8]`, grouped by list
//! - `text.idx`      per block `[byte offset u64][first chunk id u32]`
//! - `text.bin`      deflate blocks, each a bincode `Vec<TextRec>` of consecutive chunks

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use flate2::read::{DeflateDecoder, GzDecoder};
use flate2::write::DeflateEncoder;
use flate2::Compression;
use serde::{Deserialize, Serialize};

use crate::rag::{self, EmbedModel};
use crate::vault;

pub const FORMAT_VERSION: u32 = 1;
const PROGRESS_VERSION: u32 = 1;
const FILES: [&str; 6] = ["centroids.bin", "lists.idx", "lists.bin", "text.idx", "text.bin", "meta.bin"];

pub fn dir(system_dir: &Path) -> PathBuf {
    rag::library_dir(system_dir).join("ivf")
}

// ---------------------------------------------------------------------------------------------
// Vector maths

/// Dot product with 16 independent sums, so the compiler can vectorise it.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
    let tail: f32 = ra.iter().zip(rb).map(|(x, y)| x * y).sum();
    for (x, y) in ca.iter().zip(cb) {
        for ((s, a), b) in acc.iter_mut().zip(x).zip(y) {
            *s += a * b;
        }
    }
    acc.iter().sum::<f32>() + tail
}

fn dot_i8(q: &[f32], v: &[i8]) -> f32 {
    let mut acc = [0f32; 16];
    let ((cq, rq), (cv, rv)) = (q.as_chunks::<16>(), v.as_chunks::<16>());
    let tail: f32 = rq.iter().zip(rv).map(|(x, &y)| x * y as f32).sum();
    for (x, y) in cq.iter().zip(cv) {
        for ((s, a), &b) in acc.iter_mut().zip(x).zip(y) {
            *s += a * b as f32;
        }
    }
    acc.iter().sum::<f32>() + tail
}

/// (scale, values) with v ~= values * scale.
fn quantize(v: &[f32]) -> (f32, Vec<i8>) {
    let max = v.iter().fold(0f32, |m, x| m.max(x.abs()));
    let scale = if max > 0.0 { max / 127.0 } else { 1.0 };
    (scale, v.iter().map(|x| (x / scale).round().clamp(-127.0, 127.0) as i8).collect())
}

fn dequantize(rec: &[u8], out: &mut [f32]) {
    let scale = f32::from_le_bytes(rec[..4].try_into().unwrap());
    for (o, &b) in out.iter_mut().zip(&rec[4..]) {
        *o = b as i8 as f32 * scale;
    }
}

fn threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get())
}

/// Nearest centroid (largest dot product) for every row of `vecs`, using all cores. Rows and
/// centroids are walked in tiles so a tile of centroids is reused from cache by many rows.
fn nearest(vecs: &[f32], cents: &[f32], dim: usize) -> Vec<u32> {
    let rows = vecs.len() / dim;
    let mut out = vec![0u32; rows];
    let per = rows.div_ceil(threads()).max(1);
    std::thread::scope(|s| {
        for (part, res) in vecs.chunks(per * dim).zip(out.chunks_mut(per)) {
            s.spawn(move || {
                let mut best = vec![f32::NEG_INFINITY; res.len()];
                for ctile in (0..cents.len() / dim).collect::<Vec<_>>().chunks(128) {
                    for (r, row) in part.chunks_exact(dim).enumerate() {
                        for &c in ctile {
                            let s = dot(row, &cents[c * dim..(c + 1) * dim]);
                            if s > best[r] {
                                best[r] = s;
                                res[r] = c as u32;
                            }
                        }
                    }
                }
            });
        }
    });
    out
}

/// Keeps the best `k` (id, score) pairs, best first.
struct TopK {
    k: usize,
    items: Vec<(u32, f32)>,
}

impl TopK {
    fn new(k: usize) -> TopK {
        TopK { k, items: Vec::with_capacity(k + 1) }
    }
    fn push(&mut self, id: u32, score: f32) {
        if self.items.len() == self.k && self.items.last().is_some_and(|l| score <= l.1) {
            return;
        }
        let at = self.items.partition_point(|x| x.1 >= score);
        self.items.insert(at, (id, score));
        self.items.truncate(self.k);
    }
}

// ---------------------------------------------------------------------------------------------
// The index as used at search time

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SourceInfo {
    pub title: String,
    pub pdf: bool, // loose PDFs: cited by file name + pages, like the in-RAM library
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Meta {
    pub version: u32,
    pub model: String,
    pub model_bytes: u64,
    pub dim: u32,
    pub nlist: u32,
    pub nprobe: u32,
    pub chunks: u64,
    pub sources: Vec<SourceInfo>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct TextRec {
    pub source: u16,
    pub doc: String,
    pub section: String,
    pub path: String,
    pub pages: String,
    pub text: String, // what was embedded: "# doc\n## section\n" + the piece
}

fn read_u64s(path: &Path) -> io::Result<Vec<u64>> {
    Ok(fs::read(path)?.as_chunks::<8>().0.iter().map(|b| u64::from_le_bytes(*b)).collect())
}

fn read_blocks(path: &Path) -> io::Result<Vec<(u64, u32)>> {
    Ok(fs::read(path)?
        .as_chunks::<12>()
        .0
        .iter()
        .map(|b| (u64::from_le_bytes(b[..8].try_into().unwrap()), u32::from_le_bytes(b[8..].try_into().unwrap())))
        .collect())
}

pub struct Shelf {
    dir: PathBuf,
    pub meta: Meta,
    centroids: Vec<f32>,
    lists: Vec<u64>,         // record offsets, nlist + 1
    blocks: Vec<(u64, u32)>, // text blocks: (byte offset, first chunk id)
    text_len: u64,
}

impl Shelf {
    /// Whether a (complete) library on disk is installed.
    pub fn present(system_dir: &Path) -> bool {
        dir(system_dir).join("meta.bin").exists()
    }

    /// Opens the library on disk for `model`. Err is why it's off (shown at launch); it is never
    /// rebuilt on the user's PC.
    pub fn open(dir: &Path, model: &EmbedModel) -> Result<Shelf, String> {
        let shelf = Shelf::open_any(dir).map_err(|e| format!("could not be read ({e})"))?;
        let m = &shelf.meta;
        if m.version != FORMAT_VERSION {
            return Err(format!("made by a different facts version (format {}, this one reads {FORMAT_VERSION})", m.version));
        }
        if m.model != model.name || m.model_bytes != model.bytes || m.dim as usize != model.dim {
            return Err(format!(
                "built with {} ({} bytes); found {} ({} bytes). Put the original model back in .system/embed/ to turn it on",
                m.model, m.model_bytes, model.name, model.bytes
            ));
        }
        Ok(shelf)
    }

    fn open_any(dir: &Path) -> io::Result<Shelf> {
        let meta: Meta = bincode::deserialize(&fs::read(dir.join("meta.bin"))?).map_err(io::Error::other)?;
        let centroids: Vec<f32> =
            fs::read(dir.join("centroids.bin"))?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        let lists = read_u64s(&dir.join("lists.idx"))?;
        let blocks = read_blocks(&dir.join("text.idx"))?;
        let text_len = fs::metadata(dir.join("text.bin"))?.len();
        let recs = fs::metadata(dir.join("lists.bin"))?.len() / rec_len(meta.dim as usize) as u64;
        if centroids.len() != meta.nlist as usize * meta.dim as usize
            || lists.len() != meta.nlist as usize + 1
            || lists.last() != Some(&meta.chunks)
            || recs != meta.chunks
            || blocks.first().is_some_and(|b| b.0 != 0 || b.1 != 0)
        {
            return Err(io::Error::other("its files don't match each other (an interrupted copy?)"));
        }
        Ok(Shelf { dir: dir.to_path_buf(), meta, centroids, lists, blocks, text_len })
    }

    /// Best `k` chunks scoring at least `min` (default number of groups read).
    pub fn search(&self, q: &[f32], k: usize, min: f32) -> io::Result<Vec<(u32, f32)>> {
        Ok(self.search_n(q, self.meta.nprobe as usize, k, min)?.0)
    }

    /// Best `k` chunks from the `nprobe` nearest groups; also returns the bytes read.
    fn search_n(&self, q: &[f32], nprobe: usize, k: usize, min: f32) -> io::Result<(Vec<(u32, f32)>, u64)> {
        let dim = self.meta.dim as usize;
        let mut near = TopK::new(nprobe.max(1));
        for (c, cent) in self.centroids.chunks_exact(dim).enumerate() {
            near.push(c as u32, dot(q, cent));
        }
        let mut probe: Vec<usize> = near.items.iter().map(|x| x.0 as usize).collect();
        probe.sort_unstable(); // read in file order
        let rl = rec_len(dim);
        let mut f = File::open(self.dir.join("lists.bin"))?;
        let (mut best, mut buf, mut read) = (TopK::new(k), vec![], 0u64);
        for l in probe {
            let (a, b) = (self.lists[l], self.lists[l + 1]);
            if a == b {
                continue;
            }
            buf.resize(((b - a) as usize) * rl, 0);
            f.seek(SeekFrom::Start(a * rl as u64))?;
            f.read_exact(&mut buf)?;
            read += buf.len() as u64;
            for r in buf.chunks_exact(rl) {
                let id = u32::from_le_bytes(r[..4].try_into().unwrap());
                let scale = f32::from_le_bytes(r[4..8].try_into().unwrap());
                let v: &[i8] = bytemuck_i8(&r[8..]);
                let s = dot_i8(q, v) * scale;
                if s >= min {
                    best.push(id, s);
                }
            }
        }
        Ok((best.items, read))
    }

    pub fn chunk(&self, id: u32) -> io::Result<TextRec> {
        let b = self.blocks.partition_point(|x| x.1 <= id).checked_sub(1).ok_or_else(|| io::Error::other("bad chunk id"))?;
        let (start, first) = self.blocks[b];
        let end = self.blocks.get(b + 1).map_or(self.text_len, |x| x.0);
        let mut raw = vec![0u8; (end - start) as usize];
        let mut f = File::open(self.dir.join("text.bin"))?;
        f.seek(SeekFrom::Start(start))?;
        f.read_exact(&mut raw)?;
        let mut plain = vec![];
        DeflateDecoder::new(&raw[..]).read_to_end(&mut plain)?;
        let mut recs: Vec<TextRec> = bincode::deserialize(&plain).map_err(io::Error::other)?;
        let i = (id - first) as usize;
        if i >= recs.len() {
            return Err(io::Error::other("bad chunk id"));
        }
        Ok(recs.swap_remove(i))
    }

    /// `Wikipedia: Treaty of Ghent § Negotiations`, or `library/manual.pdf p.4` for loose PDFs.
    pub fn label(&self, r: &TextRec) -> String {
        let src = self.meta.sources.get(r.source as usize);
        let pages = if r.pages.is_empty() { String::new() } else { format!(" p.{}", r.pages) };
        if src.is_some_and(|s| s.pdf) {
            return format!("library/{}{pages}", r.path);
        }
        let title = src.map_or("Library", |s| s.title.as_str());
        let section = if r.section.is_empty() { String::new() } else { format!(" § {}", r.section) };
        // A PDF inside a ZIM: its title field is often junk ("uta4394.tmp", "Unknown"); the file
        // name reads better.
        let doc = if !r.pages.is_empty() && !r.path.is_empty() { &r.path } else { &r.doc };
        format!("{title}: {doc}{section}{pages}")
    }
}

fn rec_len(dim: usize) -> usize {
    8 + dim
}

fn bytemuck_i8(b: &[u8]) -> &[i8] {
    // SAFETY: i8 and u8 have the same size, alignment and valid bit patterns.
    unsafe { std::slice::from_raw_parts(b.as_ptr().cast(), b.len()) }
}

// ---------------------------------------------------------------------------------------------
// Building

/// What the build needs from the embedding engine (a fake in tests).
pub trait Embedder: Sync {
    /// Unit-length vectors, one per text. Err containing "too long" when a text is over the
    /// model's input limit.
    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, String>;
    fn tokens(&self, text: &str) -> Result<usize, String>;
}

/// One or more embedding engines; requests take turns between them. Each engine's main loop is
/// single-threaded, so one engine can't keep a GPU busy: on an RTX 5070, 4 engines x 4 slots did
/// ~1,110 chunks/s (GPU ~90% busy) vs ~800 for 1 x 8 (GPU ~65%).
pub struct ServerEmbedder {
    pub servers: Vec<crate::chat::Server>,
    pub next: std::sync::atomic::AtomicUsize,
}

impl ServerEmbedder {
    fn server(&self) -> &crate::chat::Server {
        let i = self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        &self.servers[i % self.servers.len()]
    }
}

impl Embedder for ServerEmbedder {
    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, String> {
        rag::embed(self.server(), texts).map_err(|e| {
            if e.contains("exceed_context_size") || e.contains("too large") {
                format!("too long: {e}")
            } else {
                e
            }
        })
    }
    fn tokens(&self, text: &str) -> Result<usize, String> {
        rag::count_tokens(self.server(), text)
    }
}

impl Drop for ServerEmbedder {
    fn drop(&mut self) {
        for s in &mut self.servers {
            let _ = s.child.kill();
            let _ = s.child.wait();
        }
    }
}

#[derive(Clone)]
pub struct Cfg {
    pub target_bytes: usize,   // chunk size (facts' 256-token target x 4 chars/token)
    pub overlap_bytes: usize,  // overlap between pieces of one prepped chunk
    pub max_tokens: usize,     // the model's input limit, minus room for its start/end tokens
    pub records_per_step: usize, // prepped chunks per checkpoint
    pub request: usize,        // texts per embedding request
    pub per_list: usize,       // chunks per group (sets nlist)
    pub max_nlist: usize,
    pub sample_per_list: usize, // k-means training sample
    pub iters: usize,
    pub assign_batch: usize,   // vectors per checkpoint while assigning
    pub pass_bytes: usize,     // RAM used per pass while writing the groups
    pub check_queries: usize,
    pub target_recall: f32,
    pub stop_after_steps: Option<usize>, // tests: simulate a stop
    pub recheck: bool, // a finished build: redo only the quality check and reinstall meta.bin
}

impl Cfg {
    pub fn for_model(m: &EmbedModel) -> Cfg {
        let target = m.ctx / 2; // same as the in-RAM index (rag::EmbedModel::target_tokens)
        Cfg {
            target_bytes: target * 4,
            overlap_bytes: target / 10 * 4,
            max_tokens: m.ctx.saturating_sub(4),
            records_per_step: 2048, // ~5 s of embedding per checkpoint
            request: 64,
            per_list: 1600,
            max_nlist: 65536,
            sample_per_list: 32,
            iters: 10,
            assign_batch: 1 << 18,
            pass_bytes: 4 << 30,
            check_queries: 200,
            target_recall: 0.95,
            stop_after_steps: None,
            recheck: false,
        }
    }
    fn settings(&self) -> String {
        format!("ivf={FORMAT_VERSION};target={};overlap={};max={}", self.target_bytes, self.overlap_bytes, self.max_tokens)
    }
}

/// What the build was started from. A resume with different inputs is refused.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
struct Inputs {
    manifest_created: String,
    units: Vec<(String, u64)>, // part files: "source/part-00000.jsonl.gz", size
    model: String,
    model_bytes: u64,
    dim: usize,
    settings: String,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Default)]
enum Stage {
    #[default]
    Embed,
    Train,
    Assign,
    Lists,
    Check,
    Copy,
    Done,
}

#[derive(Serialize, Deserialize, Default, Debug)]
struct Progress {
    version: u32,
    inputs: Option<Inputs>,
    stage: Stage,
    total_records: u64, // prepped chunks, from the manifest (for the time estimate)
    // Embed: everything up to (unit, unit_records) is in the work files at these lengths.
    unit: usize,
    unit_records: u64,
    records: u64,
    chunks: u64,
    text_bytes: u64,
    blocks: u64,
    skipped_lines: u64,
    embed_secs: f64,
    // Train / assign / lists
    nlist: usize,
    iter: usize,
    assigned: u64,
    lists_done: usize,
    // Check / copy
    nprobe: usize,
    recall: Vec<(usize, f32, u64)>, // (nprobe, recall@5, bytes read per question)
    copied: Vec<String>,
}

pub struct Source {
    name: String,
    info: SourceInfo,
    records: u64,
}

#[derive(Deserialize)]
struct InRec {
    #[serde(default)]
    doc: String,
    #[serde(default)]
    section: String,
    #[serde(default)]
    path: String,
    #[serde(default)]
    pages: serde_json::Value,
    #[serde(default)]
    text: String,
}

/// Part files: ("source/part-00000.jsonl.gz", size).
type Units = Vec<(String, u64)>;

/// The manifest date, the sources (manifest order) and their part files.
fn read_sources(data: &Path) -> Result<(String, Vec<Source>, Units), String> {
    let raw = fs::read(data.join("manifest.json")).map_err(|e| format!("could not read {} ({e})", data.join("manifest.json").display()))?;
    // Windows tools often save JSON with a UTF-8 byte-order mark.
    let raw = raw.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(&raw);
    let manifest: serde_json::Value = serde_json::from_slice(raw).map_err(|e| format!("manifest.json is not valid JSON ({e})"))?;
    let created = manifest["created"].as_str().unwrap_or_default().to_string();
    let (mut sources, mut units) = (vec![], vec![]);
    for s in manifest["sources"].as_array().ok_or("manifest.json has no sources list")? {
        let name = s["source"].as_str().ok_or("a manifest source has no name")?.to_string();
        let mut parts: Vec<(String, u64)> = fs::read_dir(data.join(&name))
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| {
                let f = e.file_name().to_string_lossy().into_owned();
                (f.starts_with("part-") && f.ends_with(".jsonl.gz")).then(|| (format!("{name}/{f}"), e.metadata().map_or(0, |m| m.len())))
            })
            .collect();
        if parts.is_empty() {
            continue;
        }
        parts.sort();
        let pdf = s["type"].as_str() == Some("pdf");
        let title = s["metadata"]["Title"].as_str().map(str::to_string).unwrap_or_else(|| if pdf { "Library".into() } else { name.clone() });
        sources.push(Source { name, info: SourceInfo { title, pdf }, records: s["chunks"].as_u64().unwrap_or(0) });
        units.extend(parts);
    }
    if units.is_empty() {
        return Err(format!("no part-*.jsonl.gz files under {}", data.display()));
    }
    Ok((created, sources, units))
}

fn load_progress(work: &Path) -> Result<Progress, String> {
    match fs::read(work.join("progress.json")) {
        Ok(b) => serde_json::from_slice(&b).map_err(|e| format!("{} is damaged ({e})", work.join("progress.json").display())),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Progress { version: PROGRESS_VERSION, ..Default::default() }),
        Err(e) => Err(format!("could not read progress.json ({e})")),
    }
}

fn save_progress(work: &Path, p: &Progress) -> Result<(), String> {
    let bytes = serde_json::to_vec_pretty(p).map_err(|e| e.to_string())?;
    vault::write_atomic(&work.join("progress.json"), &bytes).map_err(|e| format!("could not save progress ({e})"))
}

fn io_err(what: &str) -> impl Fn(io::Error) -> String + '_ {
    move |e| format!("{what}: {e}")
}

/// Opens a work file for appending after cutting it to `len` (drops anything a stop left half
/// written).
fn append_at(path: &Path, len: u64) -> Result<File, String> {
    let f = OpenOptions::new().create(true).truncate(false).read(true).write(true).open(path).map_err(io_err("opening work file"))?;
    let have = f.metadata().map_err(io_err("work file"))?.len();
    if have < len {
        return Err(format!("{} is shorter than progress.json says ({have} < {len} bytes); the work folder is damaged", path.display()));
    }
    f.set_len(len).map_err(io_err("truncating work file"))?;
    let mut f = f;
    f.seek(SeekFrom::End(0)).map_err(io_err("work file"))?;
    Ok(f)
}

/// Starts the embedding engine (called only when a stage needs it).
pub type Start<'a> = dyn FnMut() -> Result<Box<dyn Embedder>, String> + 'a;
/// Embedded pieces of one request, in order.
type Embedded = Vec<(TextRec, Vec<f32>)>;

pub enum Outcome {
    Done(String),
    Stopped, // tests only (Cfg::stop_after_steps)
}

/// `facts --build-ivf <data> <work>`: runs (or resumes) every stage, then copies the index to
/// `dest`. `start` starts the embedding engine; it's only called for stages that need it.
pub fn build(
    data: &Path,
    work: &Path,
    dest: &Path,
    model: &EmbedModel,
    cfg: &Cfg,
    start: &mut Start,
) -> Result<Outcome, String> {
    fs::create_dir_all(work).map_err(|e| format!("could not create {} ({e})", work.display()))?;
    let (created, sources, units) = read_sources(data)?;
    let inputs = Inputs {
        manifest_created: created,
        units,
        model: model.name.clone(),
        model_bytes: model.bytes,
        dim: model.dim,
        settings: cfg.settings(),
    };
    let mut p = load_progress(work)?;
    match &p.inputs {
        None => {
            p.inputs = Some(inputs.clone());
            p.total_records = sources.iter().map(|s| s.records).sum();
            save_progress(work, &p)?;
        }
        Some(old) if *old == inputs => println!("  Resuming: {}", describe(&p)),
        Some(old) => return Err(changed(old, &inputs, work)),
    }
    if cfg.recheck {
        if p.stage != Stage::Done {
            return Err("FACTS_IVF_RECHECK needs a finished build; run without it to finish this one first.".into());
        }
        // Only meta.bin (the number of groups read) changes; the big files on the drive stay.
        p.stage = Stage::Check;
        p.copied = FILES.iter().filter(|f| **f != "meta.bin").map(|f| f.to_string()).collect();
        save_progress(work, &p)?;
    }
    let mut emb: Option<Box<dyn Embedder>> = None;
    let mut embedder = |emb: &mut Option<Box<dyn Embedder>>| -> Result<(), String> {
        if emb.is_none() {
            println!("  Starting the embedding engine ({})...", model.name);
            *emb = Some(start()?);
        }
        Ok(())
    };
    loop {
        match p.stage {
            Stage::Embed => {
                embedder(&mut emb)?;
                if stage_embed(data, work, &inputs.units, &sources, &mut p, emb.as_deref().unwrap(), model, cfg)? {
                    return Ok(Outcome::Stopped);
                }
                emb = None; // not needed again until the check; frees the GPU
            }
            Stage::Train => stage_train(work, &mut p, model.dim, cfg)?,
            Stage::Assign => stage_assign(work, &mut p, model.dim, cfg)?,
            Stage::Lists => stage_lists(work, &mut p, model.dim, cfg)?,
            Stage::Check => {
                embedder(&mut emb)?;
                stage_check(work, &mut p, &sources, emb.as_deref().unwrap(), model, cfg)?;
                emb = None;
            }
            Stage::Copy => stage_copy(work, dest, &mut p)?,
            Stage::Done => return Ok(Outcome::Done(summary(&p, dest))),
        }
    }
}

fn changed(old: &Inputs, new: &Inputs, work: &Path) -> String {
    let what = if old.model != new.model || old.model_bytes != new.model_bytes {
        format!("the embedding model (was {}, now {})", old.model, new.model)
    } else if old.settings != new.settings {
        "the chunk settings (a different facts version?)".into()
    } else if old.manifest_created != new.manifest_created {
        format!("rag_data was prepped again (manifest {} -> {})", old.manifest_created, new.manifest_created)
    } else {
        let gone = old.units.iter().find(|u| !new.units.contains(u));
        let added = new.units.iter().find(|u| !old.units.contains(u));
        match (gone, added) {
            (Some(g), _) => format!("rag_data changed ({} is gone or a different size)", g.0),
            (_, Some(a)) => format!("rag_data changed ({} is new)", a.0),
            _ => "rag_data changed".into(),
        }
    };
    format!(
        "This work folder was started with different inputs: {what}. Old and new work can't be mixed. Use an empty work folder (or delete {}) to start over.",
        work.display()
    )
}

fn describe(p: &Progress) -> String {
    match p.stage {
        Stage::Embed => {
            let pct = if p.total_records > 0 { p.records as f64 * 100.0 / p.total_records as f64 } else { 0.0 };
            format!("embedding, {} of ~{} prepped chunks read ({pct:.1}%), {} chunks embedded", p.records, p.total_records, p.chunks)
        }
        Stage::Train => format!("grouping (k-means), round {} of the training, {} groups", p.iter, p.nlist),
        Stage::Assign => format!("sorting chunks into groups, {} of {}", p.assigned, p.chunks),
        Stage::Lists => format!("writing groups, {} of {}", p.lists_done, p.nlist),
        Stage::Check => "checking search quality".into(),
        Stage::Copy => format!("copying to the drive ({} of {} files done)", p.copied.len(), FILES.len()),
        Stage::Done => "done".into(),
    }
}

/// `facts --ivf-status <work>`: progress and a time estimate, without starting anything.
pub fn status(work: &Path) -> Result<String, String> {
    if !work.join("progress.json").exists() {
        return Err(format!("No build in {} (no progress.json).", work.display()));
    }
    let p = load_progress(work)?;
    let mut s = format!("Stage: {}", describe(&p));
    if p.stage == Stage::Embed && p.records > 0 && p.embed_secs > 0.0 {
        let rate = p.records as f64 / p.embed_secs;
        let left = p.total_records.saturating_sub(p.records) as f64 / rate;
        s += &format!(
            "\n  Embedding time so far {:.1} h; about {:.1} h of embedding left at this speed ({:.0} prepped chunks/s), then ~1-2 h of grouping.",
            p.embed_secs / 3600.0,
            left / 3600.0,
            rate
        );
    }
    if p.skipped_lines > 0 {
        s += &format!("\n  {} unreadable lines in rag_data were skipped.", p.skipped_lines);
    }
    Ok(s)
}

fn summary(p: &Progress, dest: &Path) -> String {
    let size: u64 = FILES.iter().filter_map(|f| fs::metadata(dest.join(f)).ok()).map(|m| m.len()).sum();
    let recall = p.recall.iter().map(|(n, r, b)| format!("{n} groups: {:.0}% ({:.1} MB)", r * 100.0, *b as f64 / 1e6)).collect::<Vec<_>>().join(", ");
    format!(
        "Library on disk: {} chunks in {} groups, {:.1} GB, in {}.\n  Search reads {} groups per question. Recall@5 vs exact search: {recall}.{}",
        p.chunks,
        p.nlist,
        size as f64 / 1e9,
        dest.display(),
        p.nprobe,
        if p.skipped_lines > 0 { format!("\n  {} unreadable lines in rag_data were skipped.", p.skipped_lines) } else { String::new() }
    )
}

// --- Stage 1: chunk + embed ----------------------------------------------------------------

/// Re-splits one prepped chunk to the target size. Every piece repeats the title (and section)
/// line so it still says what it's about. Returns (header, pieces).
fn split(rec: &InRec, cfg: &Cfg) -> (String, Vec<String>) {
    // Drop the prep's own "# doc" / "## section" lines (re-added to every piece below), and only
    // those: a page can start with its own '#' lines (Octave or shell comments, Markdown).
    let mut body = rec.text.trim_start();
    for (mark, name) in [("# ", rec.doc.trim()), ("## ", rec.section.trim())] {
        let first = body.split_once('\n').map_or(body, |x| x.0);
        if !name.is_empty() && first.strip_prefix(mark).is_some_and(|l| l.trim() == name) {
            body = body.split_once('\n').map_or("", |x| x.1);
        }
    }
    let mut header = format!("# {}\n", rec.doc.trim());
    if !rec.section.trim().is_empty() {
        header += &format!("## {}\n", rec.section.trim());
    }
    if header.len() > 300 {
        let mut end = 300;
        while !header.is_char_boundary(end) {
            end -= 1;
        }
        header.truncate(end);
        header.push('\n');
    }
    let target = cfg.target_bytes.saturating_sub(header.len()).max(cfg.target_bytes / 2);
    let pieces = rag::chunk_text(body, target, cfg.overlap_bytes).into_iter().map(|(_, p)| p.to_string()).collect();
    (header, pieces)
}

struct Piece {
    rec: TextRec,
    header: String,
    body: String,
}

/// Embeds one request's pieces. A request the engine rejects as too long is redone piece by
/// piece, splitting the ones over the limit (by the engine's own token count).
fn embed_request(emb: &dyn Embedder, pieces: Vec<Piece>, cfg: &Cfg) -> Result<Embedded, String> {
    let texts: Vec<String> = pieces.iter().map(|p| format!("{}{}", p.header, p.body)).collect();
    match retry(|| emb.embed(&texts)) {
        Ok(rows) => {
            if rows.len() != texts.len() {
                return Err(format!("the embedding engine returned {} vectors for {} texts", rows.len(), texts.len()));
            }
            Ok(pieces.into_iter().zip(texts).zip(rows).map(|((p, t), v)| (TextRec { text: t, ..p.rec }, v)).collect())
        }
        Err(e) if e.starts_with("too long") => {
            // Count each piece once; split only the ones over the limit, then embed the request
            // again in one go (not one request per piece: dense tables make this common).
            let mut recs = vec![];
            for (p, text) in pieces.into_iter().zip(texts) {
                if retry(|| emb.tokens(&text))? <= cfg.max_tokens {
                    recs.push(TextRec { text, ..p.rec });
                    continue;
                }
                let head = retry(|| emb.tokens(&p.header))?;
                let limit = cfg.max_tokens.saturating_sub(head).max(16);
                let mut parts = vec![];
                rag::fit_tokens(0, &p.body, limit, &mut |t| retry(|| emb.tokens(t)), &mut parts)?;
                recs.extend(parts.into_iter().map(|(_, body)| TextRec { text: format!("{}{body}", p.header), ..p.rec.clone() }));
            }
            let mut out = vec![];
            for group in recs.chunks(cfg.request) {
                let texts: Vec<String> = group.iter().map(|r| r.text.clone()).collect();
                let rows = retry(|| emb.embed(&texts))?;
                if rows.len() != texts.len() {
                    return Err(format!("the embedding engine returned {} vectors for {} texts", rows.len(), texts.len()));
                }
                out.extend(group.iter().cloned().zip(rows));
            }
            Ok(out)
        }
        Err(e) => Err(e),
    }
}

/// Tries a call to the embedding engine up to 3 times (a busy GPU or a hiccup), not on "too long".
fn retry<T>(mut f: impl FnMut() -> Result<T, String>) -> Result<T, String> {
    let mut tries = 0;
    loop {
        match f() {
            Err(e) if tries < 2 && !e.starts_with("too long") => {
                tries += 1;
                std::thread::sleep(std::time::Duration::from_secs(2));
            }
            other => return other,
        }
    }
}

fn open_unit(data: &Path, unit: &str) -> Result<impl BufRead, String> {
    let f = File::open(data.join(unit)).map_err(|e| format!("could not open {unit} ({e})"))?;
    Ok(BufReader::with_capacity(1 << 20, GzDecoder::new(BufReader::with_capacity(1 << 20, f))))
}

/// Returns true when stopped early (tests).
#[allow(clippy::too_many_arguments)]
fn stage_embed(
    data: &Path,
    work: &Path,
    units: &[(String, u64)],
    sources: &[Source],
    p: &mut Progress,
    emb: &dyn Embedder,
    model: &EmbedModel,
    cfg: &Cfg,
) -> Result<bool, String> {
    let dim = model.dim;
    let mut text = append_at(&work.join("text.bin"), p.text_bytes)?;
    let mut tidx = append_at(&work.join("text.idx"), p.blocks * 12)?;
    let mut vecs = append_at(&work.join("vecs.bin"), p.chunks * (4 + dim as u64))?;
    let mut steps = 0;
    let mut last_print = Instant::now() - std::time::Duration::from_secs(60);
    while p.unit < units.len() {
        let unit = &units[p.unit].0;
        let src_name = unit.split('/').next().unwrap_or_default();
        let source = sources.iter().position(|s| s.name == src_name).unwrap_or(0) as u16;
        let mut lines = open_unit(data, unit)?.lines();
        for _ in 0..p.unit_records {
            match lines.next() {
                Some(Ok(_)) => {}
                _ => return Err(format!("{unit} has fewer lines than when this build started; rag_data changed")),
            }
        }
        loop {
            let t0 = Instant::now();
            let mut batch = vec![];
            let mut read = 0u64;
            let mut bad = 0u64;
            while read < cfg.records_per_step as u64 {
                let Some(line) = lines.next() else { break };
                let line = line.map_err(|e| format!("could not read {unit} ({e})"))?;
                read += 1;
                match serde_json::from_str::<InRec>(&line) {
                    Ok(r) => batch.push(r),
                    Err(_) => bad += 1,
                }
            }
            if read == 0 {
                break;
            }
            let mut pieces = vec![];
            for r in &batch {
                // One odd record must not end a day-long build: a splitter bug skips it, loudly.
                let Ok((header, bodies)) = std::panic::catch_unwind(|| split(r, cfg)) else {
                    println!("\n  [WARNING] Skipped {:?} in {unit}: the text splitter failed on it (a facts bug; please report).", r.doc);
                    bad += 1;
                    continue;
                };
                let pages = match &r.pages {
                    serde_json::Value::String(s) => s.clone(),
                    serde_json::Value::Null => String::new(),
                    v => v.to_string(),
                };
                for body in bodies {
                    let rec = TextRec { source, doc: r.doc.clone(), section: r.section.clone(), path: r.path.clone(), pages: pages.clone(), text: String::new() };
                    pieces.push(Piece { rec, header: header.clone(), body });
                }
            }
            // Requests run side by side (the engine has one slot per parallel request).
            let mut groups: Vec<Vec<Piece>> = vec![];
            for pc in pieces {
                match groups.last_mut() {
                    Some(g) if g.len() < cfg.request => g.push(pc),
                    _ => groups.push(vec![pc]),
                }
            }
            let results: Vec<Result<Embedded, String>> = std::thread::scope(|s| {
                let hs: Vec<_> = groups.into_iter().map(|g| s.spawn(move || embed_request(emb, g, cfg))).collect();
                hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("embedding thread crashed".into()))).collect()
            });
            let mut done = vec![];
            for r in results {
                done.extend(r?);
            }
            // Write: text blocks of up to 64 chunks, then the vectors, then the checkpoint.
            let mut tbuf = vec![];
            let mut ibuf = vec![];
            let mut id = p.chunks;
            let mut off = p.text_bytes;
            for block in done.chunks(64) {
                let recs: Vec<&TextRec> = block.iter().map(|(r, _)| r).collect();
                let mut enc = DeflateEncoder::new(vec![], Compression::default());
                enc.write_all(&bincode::serialize(&recs).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
                let z = enc.finish().map_err(|e| e.to_string())?;
                ibuf.extend_from_slice(&off.to_le_bytes());
                ibuf.extend_from_slice(&(id as u32).to_le_bytes());
                off += z.len() as u64;
                id += block.len() as u64;
                tbuf.extend(z);
            }
            let mut vbuf = Vec::with_capacity(done.len() * (4 + dim));
            for (_, v) in &done {
                if v.len() != dim {
                    return Err(format!("embedding has {} values, expected {dim}", v.len()));
                }
                let (scale, q) = quantize(v);
                vbuf.extend_from_slice(&scale.to_le_bytes());
                vbuf.extend(q.iter().map(|&x| x as u8));
            }
            if id > u32::MAX as u64 {
                return Err("more than 4 billion chunks; not supported".into());
            }
            for (f, b) in [(&mut text, &tbuf), (&mut tidx, &ibuf), (&mut vecs, &vbuf)] {
                f.write_all(b).map_err(io_err("writing work file"))?;
                f.sync_data().map_err(io_err("flushing work file"))?;
            }
            p.unit_records += read;
            p.records += read;
            p.skipped_lines += bad;
            p.chunks = id;
            p.text_bytes = off;
            p.blocks += ibuf.len() as u64 / 12;
            p.embed_secs += t0.elapsed().as_secs_f64();
            save_progress(work, p)?;
            if last_print.elapsed().as_secs() >= 5 {
                let rate = p.records as f64 / p.embed_secs.max(1e-9);
                let left = p.total_records.saturating_sub(p.records) as f64 / rate.max(1e-9);
                print!(
                    "\r  Embedding: {} / ~{} prepped chunks ({:.1}%), {} chunks, ~{:.1} h left   ",
                    p.records,
                    p.total_records,
                    p.records as f64 * 100.0 / p.total_records.max(1) as f64,
                    p.chunks,
                    left / 3600.0
                );
                let _ = io::stdout().flush();
                last_print = Instant::now();
            }
            steps += 1;
            if cfg.stop_after_steps == Some(steps) {
                return Ok(true);
            }
        }
        p.unit += 1;
        p.unit_records = 0;
        save_progress(work, p)?;
    }
    println!("\n  Embedding done: {} chunks from {} prepped chunks.", p.chunks, p.records);
    if p.chunks == 0 {
        return Err("rag_data gave no text to index".into());
    }
    p.stage = Stage::Train;
    save_progress(work, p)?;
    Ok(false)
}

// --- Stage 2-4: group ------------------------------------------------------------------------

/// Reads vectors `from..from+n` of vecs.bin as f32 rows.
fn read_vecs(work: &Path, dim: usize, from: u64, n: usize) -> Result<Vec<f32>, String> {
    let rl = 4 + dim;
    let mut f = File::open(work.join("vecs.bin")).map_err(io_err("vecs.bin"))?;
    f.seek(SeekFrom::Start(from * rl as u64)).map_err(io_err("vecs.bin"))?;
    let mut raw = vec![0u8; n * rl];
    f.read_exact(&mut raw).map_err(io_err("reading vecs.bin"))?;
    let mut out = vec![0f32; n * dim];
    for (r, o) in raw.chunks_exact(rl).zip(out.chunks_exact_mut(dim)) {
        dequantize(r, o);
    }
    Ok(out)
}

fn write_f32s(path: &Path, v: &[f32]) -> Result<(), String> {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    vault::write_atomic(path, &bytes).map_err(io_err("writing centroids"))
}

fn stage_train(work: &Path, p: &mut Progress, dim: usize, cfg: &Cfg) -> Result<(), String> {
    let n = p.chunks;
    if p.nlist == 0 {
        p.nlist = ((n as usize) / cfg.per_list).clamp(1, cfg.max_nlist);
        save_progress(work, p)?;
    }
    let nlist = p.nlist;
    // An evenly spread sample (chunks are stored source by source, so this covers them all).
    let m = (nlist * cfg.sample_per_list).min(n as usize).max(nlist);
    println!("  Grouping: {nlist} groups, trained on {m} of {n} chunks ({} rounds)...", cfg.iters);
    let mut sample = vec![0f32; m * dim];
    let mut f = File::open(work.join("vecs.bin")).map_err(io_err("vecs.bin"))?;
    let mut rec = vec![0u8; 4 + dim];
    for (i, row) in sample.chunks_exact_mut(dim).enumerate() {
        let at = (i as u64 * n) / m as u64;
        f.seek(SeekFrom::Start(at * rec.len() as u64)).map_err(io_err("vecs.bin"))?;
        f.read_exact(&mut rec).map_err(io_err("reading vecs.bin"))?;
        dequantize(&rec, row);
    }
    let cpath = work.join("centroids.bin");
    let mut cents: Vec<f32> = if p.iter == 0 {
        // Start from sample rows spread over the sample (deterministic, so a resume matches).
        (0..nlist).flat_map(|c| sample[(c * m / nlist) * dim..(c * m / nlist + 1) * dim].to_vec()).collect()
    } else {
        fs::read(&cpath).map_err(io_err("centroids.bin"))?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
    };
    while p.iter < cfg.iters {
        let t0 = Instant::now();
        let assign = nearest(&sample, &cents, dim);
        let mut sums = vec![0f32; nlist * dim];
        let mut counts = vec![0u32; nlist];
        for (row, &c) in sample.chunks_exact(dim).zip(&assign) {
            counts[c as usize] += 1;
            for (s, x) in sums[c as usize * dim..(c as usize + 1) * dim].iter_mut().zip(row) {
                *s += x;
            }
        }
        let mut empty = 0;
        for c in 0..nlist {
            let dst = &mut cents[c * dim..(c + 1) * dim];
            if counts[c] == 0 {
                // An empty group restarts at a sample row.
                let r = (c * 7919 + p.iter * 104729) % m;
                dst.copy_from_slice(&sample[r * dim..(r + 1) * dim]);
                empty += 1;
            } else {
                dst.copy_from_slice(&sums[c * dim..(c + 1) * dim]);
            }
            rag::normalise(dst); // cosine: centroids on the unit sphere
        }
        write_f32s(&cpath, &cents)?;
        p.iter += 1;
        save_progress(work, p)?;
        println!("    round {}/{} ({:.0} s, {empty} empty groups restarted)", p.iter, cfg.iters, t0.elapsed().as_secs_f64());
    }
    p.stage = Stage::Assign;
    save_progress(work, p)
}

fn load_centroids(work: &Path) -> Result<Vec<f32>, String> {
    Ok(fs::read(work.join("centroids.bin")).map_err(io_err("centroids.bin"))?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

fn stage_assign(work: &Path, p: &mut Progress, dim: usize, cfg: &Cfg) -> Result<(), String> {
    let cents = load_centroids(work)?;
    let mut out = append_at(&work.join("assign.bin"), p.assigned * 4)?;
    let t0 = Instant::now();
    let start = p.assigned;
    while p.assigned < p.chunks {
        let n = cfg.assign_batch.min((p.chunks - p.assigned) as usize);
        let rows = read_vecs(work, dim, p.assigned, n)?;
        let a = nearest(&rows, &cents, dim);
        let bytes: Vec<u8> = a.iter().flat_map(|x| x.to_le_bytes()).collect();
        out.write_all(&bytes).map_err(io_err("writing assign.bin"))?;
        out.sync_data().map_err(io_err("flushing assign.bin"))?;
        p.assigned += n as u64;
        save_progress(work, p)?;
        let rate = (p.assigned - start) as f64 / t0.elapsed().as_secs_f64().max(1e-9);
        print!(
            "\r  Sorting into groups: {} / {} ({:.0} min left)   ",
            p.assigned,
            p.chunks,
            (p.chunks - p.assigned) as f64 / rate / 60.0
        );
        let _ = io::stdout().flush();
    }
    println!();
    p.stage = Stage::Lists;
    save_progress(work, p)
}

fn stage_lists(work: &Path, p: &mut Progress, dim: usize, cfg: &Cfg) -> Result<(), String> {
    let nlist = p.nlist;
    let assign: Vec<u32> =
        fs::read(work.join("assign.bin")).map_err(io_err("assign.bin"))?.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    if assign.len() as u64 != p.chunks {
        return Err("assign.bin doesn't match progress.json; the work folder is damaged".into());
    }
    let mut offsets = vec![0u64; nlist + 1];
    for &a in &assign {
        offsets[a as usize + 1] += 1;
    }
    for i in 0..nlist {
        offsets[i + 1] += offsets[i];
    }
    let idx: Vec<u8> = offsets.iter().flat_map(|x| x.to_le_bytes()).collect();
    vault::write_atomic(&work.join("lists.idx"), &idx).map_err(io_err("writing lists.idx"))?;
    let rl = rec_len(dim);
    let vl = 4 + dim;
    let mut out = append_at(&work.join("lists.bin"), offsets[p.lists_done] * rl as u64)?;
    while p.lists_done < nlist {
        // One pass: as many whole groups as fit in pass_bytes (at least one).
        let a = p.lists_done;
        let mut b = a + 1;
        while b < nlist && (offsets[b + 1] - offsets[a]) as usize * rl <= cfg.pass_bytes {
            b += 1;
        }
        let base = offsets[a];
        let mut buf = vec![0u8; (offsets[b] - base) as usize * rl];
        let mut cursor: Vec<u64> = offsets[a..b].to_vec();
        let mut f = BufReader::with_capacity(8 << 20, File::open(work.join("vecs.bin")).map_err(io_err("vecs.bin"))?);
        let mut rec = vec![0u8; vl];
        for (id, &l) in assign.iter().enumerate() {
            f.read_exact(&mut rec).map_err(io_err("reading vecs.bin"))?;
            let l = l as usize;
            if l < a || l >= b {
                continue;
            }
            let at = (cursor[l - a] - base) as usize * rl;
            cursor[l - a] += 1;
            buf[at..at + 4].copy_from_slice(&(id as u32).to_le_bytes());
            buf[at + 4..at + rl].copy_from_slice(&rec);
        }
        out.write_all(&buf).map_err(io_err("writing lists.bin"))?;
        out.sync_data().map_err(io_err("flushing lists.bin"))?;
        p.lists_done = b;
        save_progress(work, p)?;
        println!("  Writing groups: {b} / {nlist}");
    }
    p.stage = Stage::Check;
    save_progress(work, p)
}

// --- Stage 5: check ---------------------------------------------------------------------------

fn write_meta(dir: &Path, p: &Progress, sources: &[Source], model: &EmbedModel) -> Result<(), String> {
    let meta = Meta {
        version: FORMAT_VERSION,
        model: model.name.clone(),
        model_bytes: model.bytes,
        dim: model.dim as u32,
        nlist: p.nlist as u32,
        nprobe: p.nprobe.max(1) as u32,
        chunks: p.chunks,
        sources: sources.iter().map(|s| s.info.clone()).collect(),
    };
    vault::write_atomic(&dir.join("meta.bin"), &bincode::serialize(&meta).map_err(|e| e.to_string())?).map_err(io_err("writing meta.bin"))
}

/// Exact best `k` for each query over every vector in vecs.bin (all cores).
fn exact(work: &Path, dim: usize, n: u64, queries: &[Vec<f32>], k: usize) -> Result<Vec<Vec<u32>>, String> {
    let rl = 4 + dim;
    let per = n.div_ceil(threads() as u64).max(1);
    let parts: Vec<Result<Vec<TopK>, String>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..n.div_ceil(per))
            .map(|t| {
                s.spawn(move || {
                    let (from, to) = (t * per, ((t + 1) * per).min(n));
                    let mut f = BufReader::with_capacity(4 << 20, File::open(work.join("vecs.bin")).map_err(io_err("vecs.bin"))?);
                    f.seek(SeekFrom::Start(from * rl as u64)).map_err(io_err("vecs.bin"))?;
                    let mut tops: Vec<TopK> = queries.iter().map(|_| TopK::new(k)).collect();
                    let (mut rec, mut row) = (vec![0u8; rl], vec![0f32; dim]);
                    for id in from..to {
                        f.read_exact(&mut rec).map_err(io_err("reading vecs.bin"))?;
                        dequantize(&rec, &mut row);
                        for (q, top) in queries.iter().zip(&mut tops) {
                            top.push(id as u32, dot(q, &row));
                        }
                    }
                    Ok(tops)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("check thread crashed".into()))).collect()
    });
    let mut all: Vec<TopK> = queries.iter().map(|_| TopK::new(k)).collect();
    for part in parts {
        for (dst, src) in all.iter_mut().zip(part?) {
            for (id, s) in src.items {
                dst.push(id, s);
            }
        }
    }
    Ok(all.into_iter().map(|t| t.items.into_iter().map(|x| x.0).collect()).collect())
}

fn stage_check(work: &Path, p: &mut Progress, sources: &[Source], emb: &dyn Embedder, model: &EmbedModel, cfg: &Cfg) -> Result<(), String> {
    const K: usize = 5;
    write_meta(work, p, sources, model)?;
    let shelf = Shelf::open_any(work).map_err(io_err("opening the work index"))?;
    // Questions: the start of chunks spread over the collection (without their title line).
    let nq = cfg.check_queries.min(p.chunks as usize).max(1);
    let mut texts = vec![];
    for i in 0..nq {
        let id = ((i as u64 * 2 + 1) * p.chunks / (nq as u64 * 2)) as u32;
        let rec = shelf.chunk(id).map_err(io_err("reading a chunk"))?;
        let body: String = rec.text.lines().filter(|l| !l.starts_with('#')).collect::<Vec<_>>().join(" ");
        let q: String = body.chars().take(200).collect();
        texts.push(format!("{}{}", model.query_prefix(), if q.trim().is_empty() { rec.doc } else { q }));
    }
    println!("  Checking search quality with {nq} test questions...");
    let mut queries = vec![];
    for t in texts.chunks(32) {
        queries.extend(retry(|| emb.embed(t))?);
    }
    let truth = exact(work, model.dim, p.chunks, &queries, K)?;
    p.recall.clear();
    let mut pick = None;
    for nprobe in [4usize, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512] {
        let nprobe = nprobe.min(p.nlist);
        if p.recall.last().is_some_and(|r| r.0 == nprobe) {
            break;
        }
        let (mut found, mut total, mut bytes) = (0usize, 0usize, 0u64);
        for (q, t) in queries.iter().zip(&truth) {
            let (hits, b) = shelf.search_n(q, nprobe, K, f32::NEG_INFINITY).map_err(io_err("test search"))?;
            found += t.iter().filter(|id| hits.iter().any(|h| h.0 == **id)).count();
            total += t.len();
            bytes += b;
        }
        let recall = found as f32 / total.max(1) as f32;
        p.recall.push((nprobe, recall, bytes / nq as u64));
        println!("    {nprobe} groups per question: recall@5 {:.1}%, {:.1} MB read", recall * 100.0, bytes as f64 / nq as f64 / 1e6);
        if recall >= cfg.target_recall {
            pick = Some(nprobe);
            break;
        }
    }
    p.nprobe = pick.unwrap_or_else(|| p.recall.last().map_or(1, |r| r.0));
    if pick.is_none() {
        println!("  [WARNING] Recall stayed under {:.0}%; using {} groups per question.", cfg.target_recall * 100.0, p.nprobe);
    }
    write_meta(work, p, sources, model)?;
    p.stage = Stage::Copy;
    save_progress(work, p)
}

// --- Stage 6: copy -----------------------------------------------------------------------------

fn copy_file(from: &Path, to: &Path) -> Result<(), String> {
    let total = fs::metadata(from).map_err(io_err("work file"))?.len();
    let mut part = to.as_os_str().to_owned();
    part.push(".part");
    let part = PathBuf::from(part);
    let mut r = BufReader::with_capacity(8 << 20, File::open(from).map_err(io_err("work file"))?);
    let mut w = BufWriter::with_capacity(8 << 20, File::create(&part).map_err(|e| format!("could not write {} ({e})", part.display()))?);
    let (mut done, mut buf, mut last) = (0u64, vec![0u8; 8 << 20], Instant::now());
    let name = to.file_name().unwrap_or_default().to_string_lossy().into_owned();
    loop {
        let n = r.read(&mut buf).map_err(io_err("reading work file"))?;
        if n == 0 {
            break;
        }
        w.write_all(&buf[..n]).map_err(|e| format!("could not write {} ({e}; is the drive full?)", part.display()))?;
        done += n as u64;
        if last.elapsed().as_secs() >= 2 {
            print!("\r  Copying {name}: {:.1} / {:.1} GB   ", done as f64 / 1e9, total as f64 / 1e9);
            let _ = io::stdout().flush();
            last = Instant::now();
        }
    }
    let f = w.into_inner().map_err(|e| e.to_string())?;
    f.sync_all().map_err(io_err("flushing the copy"))?;
    drop(f);
    fs::rename(&part, to).map_err(io_err("finishing the copy"))?;
    println!("\r  Copied {name} ({:.2} GB)                ", total as f64 / 1e9);
    Ok(())
}

fn stage_copy(work: &Path, dest: &Path, p: &mut Progress) -> Result<(), String> {
    fs::create_dir_all(dest).map_err(|e| format!("could not create {} ({e})", dest.display()))?;
    if p.copied.is_empty() {
        // An older index there must never be mixed with this one: no meta.bin = not installed.
        match fs::remove_file(dest.join("meta.bin")) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(format!("could not replace the old index ({e})")),
            _ => {}
        }
    }
    for f in FILES {
        if p.copied.iter().any(|c| c == f) {
            continue;
        }
        copy_file(&work.join(f), &dest.join(f))?;
        p.copied.push(f.to_string());
        save_progress(work, p)?;
    }
    p.stage = Stage::Done;
    save_progress(work, p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::GzEncoder;
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    const DIM: usize = 16;

    /// Bag-of-words vectors: texts sharing words point the same way. "Too long" over 60 words.
    struct Fake;
    impl Embedder for Fake {
        fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, String> {
            texts
                .iter()
                .map(|t| {
                    if t.split_whitespace().count() > 60 {
                        return Err("too long: exceed_context_size".into());
                    }
                    let mut v = vec![0f32; DIM];
                    for w in t.split_whitespace() {
                        let mut h = DefaultHasher::new();
                        w.hash(&mut h);
                        let x = h.finish();
                        v[(x % DIM as u64) as usize] += 1.0;
                        v[((x >> 8) % DIM as u64) as usize] -= 0.5;
                    }
                    rag::normalise(&mut v);
                    Ok(v)
                })
                .collect()
        }
        fn tokens(&self, text: &str) -> Result<usize, String> {
            Ok(text.split_whitespace().count())
        }
    }

    fn model() -> EmbedModel {
        EmbedModel { path: "x".into(), name: "fake.gguf".into(), bytes: 7, ctx: 64, dim: DIM }
    }

    fn cfg() -> Cfg {
        Cfg {
            target_bytes: 400, // ~90 words: some pieces go over max_tokens and must be split
            overlap_bytes: 20,
            max_tokens: 60,
            records_per_step: 3,
            request: 2,
            per_list: 8,
            max_nlist: 64,
            sample_per_list: 8,
            iters: 4,
            assign_batch: 7,
            pass_bytes: 400,
            check_queries: 10,
            target_recall: 0.95,
            stop_after_steps: None,
            recheck: false,
        }
    }

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("facts-ivf-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn word(i: usize) -> String {
        format!("w{}", (i * 2654435761) % 97)
    }

    /// rag_data with a wiki-like source (2 parts) and a pdf source.
    fn make_data(d: &Path) {
        let mut sources = vec![];
        let mut n = 0;
        for (src, parts, pdf) in [("wiki_en", 2, false), ("pdf", 1, true)] {
            fs::create_dir_all(d.join(src)).unwrap();
            let mut count = 0;
            for part in 0..parts {
                let mut gz = GzEncoder::new(File::create(d.join(src).join(format!("part-{part:05}.jsonl.gz"))).unwrap(), Compression::fast());
                for r in 0..8 {
                    n += 1;
                    let words = (0..(10 + (n * 7) % 70)).map(|i| word(i + n * 13)).collect::<Vec<_>>().join(" ");
                    let doc = format!("Doc {n}");
                    let text = format!("# {doc}\n## Part {r}\n{words}");
                    let line = serde_json::json!({ "id": n, "source": src, "doc": doc, "section": format!("Part {r}"), "path": format!("d{n}.pdf"), "pages": if pdf { serde_json::json!("2-3") } else { serde_json::json!(null) }, "text": text });
                    writeln!(gz, "{line}").unwrap();
                    count += 1;
                }
                if part == 0 {
                    writeln!(gz, "not json").unwrap(); // skipped, counted
                }
                gz.finish().unwrap();
            }
            sources.push(serde_json::json!({ "source": src, "type": if pdf { "pdf" } else { "zim" }, "metadata": { "Title": "Wiki" }, "chunks": count }));
        }
        fs::write(d.join("manifest.json"), serde_json::json!({ "created": "t1", "sources": sources }).to_string()).unwrap();
    }

    fn run(data: &Path, work: &Path, dest: &Path, cfg: &Cfg) -> Result<Outcome, String> {
        build(data, work, dest, &model(), cfg, &mut || Ok(Box::new(Fake) as Box<dyn Embedder>))
    }

    #[test]
    fn quantized_dot_is_close() {
        let mut v: Vec<f32> = (0..40).map(|i| (i as f32 * 0.37).sin()).collect();
        rag::normalise(&mut v);
        let (scale, q) = quantize(&v);
        let mut rec = scale.to_le_bytes().to_vec();
        rec.extend(q.iter().map(|&x| x as u8));
        let mut back = vec![0f32; 40];
        dequantize(&rec, &mut back);
        assert!((dot(&v, &back) - 1.0).abs() < 0.01);
        assert!((dot_i8(&v, &q) * scale - dot(&v, &back)).abs() < 1e-4);
    }

    #[test]
    fn split_repeats_the_title_and_keeps_every_word() {
        let words = (0..300).map(word).collect::<Vec<_>>().join(" ");
        let rec = InRec { doc: "Treaty".into(), section: "Terms".into(), path: String::new(), pages: serde_json::Value::Null, text: format!("# Treaty\n## Terms\n{words}") };
        let (header, pieces) = split(&rec, &cfg());
        assert_eq!(header, "# Treaty\n## Terms\n");
        assert!(pieces.len() > 2);
        assert!(pieces.iter().all(|p| header.len() + p.len() <= cfg().target_bytes && !p.contains("Treaty")));
        for w in words.split(' ') {
            assert!(pieces.iter().any(|p| p.split(' ').any(|x| x == w)));
        }
    }

    #[test]
    fn split_keeps_a_pages_own_hash_lines() {
        // Wikibooks "Linear Algebra/Input-Output Analysis M File": the whole page is one line of
        // Octave starting with '#'. It was taken for a section heading and dropped, and the empty
        // rest crashed chunk_text 1.4M chunks into the first full build.
        let code = format!("# Octave commands for Linear Algebra {}", "a=[1 2; 3 4]; b=[5; 6]; ".repeat(60));
        let rec = InRec { doc: "LA/M File".into(), section: String::new(), path: String::new(), pages: serde_json::Value::Null, text: format!("# LA/M File\n{code}") };
        let (header, pieces) = split(&rec, &cfg());
        assert_eq!(header, "# LA/M File\n");
        assert!(pieces[0].starts_with("# Octave commands"), "{:?}", pieces[0]);
        assert!(pieces.len() > 1);
        // A section line is dropped only when it is this record's section.
        let rec = InRec { section: "Usage".into(), text: "# LA/M File\n## Usage\n# not a heading\nbody".into(), ..rec };
        assert_eq!(split(&rec, &cfg()).1, vec!["# not a heading\nbody"]);
        // Nothing but the title: no pieces, no crash.
        let rec = InRec { section: String::new(), text: "# LA/M File".into(), ..rec };
        assert!(split(&rec, &cfg()).1.is_empty());
    }

    #[test]
    fn builds_searches_and_resumes_to_the_same_index() {
        let (data, root) = (tmp("data"), tmp("root"));
        make_data(&data);
        // Uninterrupted build.
        let (work1, dest1) = (root.join("w1"), root.join("d1"));
        let Outcome::Done(msg) = run(&data, &work1, &dest1, &cfg()).unwrap() else { panic!("stopped") };
        assert!(msg.contains("groups"), "{msg}");

        // Stopped after 2 steps, with a half-written tail (as if killed mid-write), then resumed.
        let (work2, dest2) = (root.join("w2"), root.join("d2"));
        let mut c = cfg();
        c.stop_after_steps = Some(2);
        assert!(matches!(run(&data, &work2, &dest2, &c).unwrap(), Outcome::Stopped));
        OpenOptions::new().append(true).open(work2.join("vecs.bin")).unwrap().write_all(&[1, 2, 3]).unwrap();
        OpenOptions::new().append(true).open(work2.join("text.bin")).unwrap().write_all(&[9; 50]).unwrap();
        assert!(matches!(run(&data, &work2, &dest2, &cfg()).unwrap(), Outcome::Done(_)));
        for f in FILES {
            assert_eq!(fs::read(dest1.join(f)).unwrap(), fs::read(dest2.join(f)).unwrap(), "{f} differs after a resume");
        }
        // Running again when done changes nothing.
        assert!(matches!(run(&data, &work2, &dest2, &cfg()).unwrap(), Outcome::Done(_)));
        assert_eq!(fs::read(dest1.join("meta.bin")).unwrap(), fs::read(dest2.join("meta.bin")).unwrap());
        // A re-check with a stricter target reads more groups; only meta.bin is rewritten.
        let lists_time = fs::metadata(dest2.join("lists.bin")).unwrap().modified().unwrap();
        let before: Meta = bincode::deserialize(&fs::read(dest2.join("meta.bin")).unwrap()).unwrap();
        let mut c = cfg();
        c.recheck = true;
        c.target_recall = 1.01; // never reached: ends on the largest group count tried
        assert!(matches!(run(&data, &work2, &dest2, &c).unwrap(), Outcome::Done(_)));
        let after: Meta = bincode::deserialize(&fs::read(dest2.join("meta.bin")).unwrap()).unwrap();
        assert!(after.nprobe >= before.nprobe && after.nprobe == after.nlist.min(512), "{} -> {}", before.nprobe, after.nprobe);
        assert_eq!(fs::metadata(dest2.join("lists.bin")).unwrap().modified().unwrap(), lists_time, "big files not copied again");
        let mut c = cfg();
        c.recheck = true;
        c.stop_after_steps = Some(1);
        let (work3, dest3) = (root.join("w3"), root.join("d3"));
        let err = run(&data, &work3, &dest3, &c).err().unwrap();
        assert!(err.contains("finished build"), "{err}");

        // Search: every chunk's own vector finds it, with readable labels.
        let shelf = Shelf::open(&dest1, &model()).unwrap();
        assert!(shelf.meta.chunks > 16, "lines were re-split: {}", shelf.meta.chunks);
        assert!(shelf.meta.nlist > 1);
        let mut found = 0;
        for id in 0..shelf.meta.chunks as u32 {
            let rec = shelf.chunk(id).unwrap();
            assert!(rec.text.starts_with(&format!("# {}\n## {}\n", rec.doc, rec.section)));
            assert!(rec.text.split_whitespace().count() <= 60, "too-long pieces were split");
            let q = Fake.embed(std::slice::from_ref(&rec.text)).unwrap().pop().unwrap();
            let (hits, _) = shelf.search_n(&q, shelf.meta.nlist as usize, 3, 0.0).unwrap();
            if hits.iter().any(|h| shelf.chunk(h.0).unwrap().text == rec.text) {
                found += 1;
            }
        }
        assert_eq!(found, shelf.meta.chunks, "exhaustive search finds every chunk");
        let first = shelf.chunk(0).unwrap();
        assert_eq!(shelf.label(&first), "Wiki: Doc 1 § Part 0");
        let last = shelf.chunk(shelf.meta.chunks as u32 - 1).unwrap();
        assert_eq!(shelf.label(&last), "library/d24.pdf p.2-3");
        let zim_pdf = TextRec { source: 0, doc: "uta4394.tmp".into(), section: String::new(), path: "files/Knots (9).pdf".into(), pages: "2".into(), text: String::new() };
        assert_eq!(shelf.label(&zim_pdf), "Wiki: files/Knots (9).pdf p.2");
        let st = status(&work2).unwrap();
        assert!(st.contains("done") && st.contains("2 unreadable lines"), "{st}");
        let _ = fs::remove_dir_all(&data);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn changed_inputs_and_models_are_refused() {
        let (data, root) = (tmp("data2"), tmp("root2"));
        make_data(&data);
        let (work, dest) = (root.join("w"), root.join("d"));
        let mut c = cfg();
        c.stop_after_steps = Some(1);
        assert!(matches!(run(&data, &work, &dest, &c).unwrap(), Outcome::Stopped));
        fs::write(data.join("manifest.json"), fs::read_to_string(data.join("manifest.json")).unwrap().replace("t1", "t2")).unwrap();
        let err = run(&data, &work, &dest, &cfg()).err().unwrap();
        assert!(err.contains("prepped again"), "{err}");
        fs::write(data.join("manifest.json"), fs::read_to_string(data.join("manifest.json")).unwrap().replace("t2", "t1")).unwrap();
        assert!(matches!(run(&data, &work, &dest, &cfg()).unwrap(), Outcome::Done(_)));
        let other = EmbedModel { name: "other.gguf".into(), ..model() };
        let err = Shelf::open(&dest, &other).err().unwrap();
        assert!(err.contains("built with fake.gguf") && err.contains("found other.gguf"), "{err}");
        let _ = fs::remove_dir_all(&data);
        let _ = fs::remove_dir_all(&root);
    }

    /// Dry run of the splitter over a whole rag_data (no embedding): any record that panics, and
    /// the exact chunk count per source. FACTS_SPLIT_DATA=<rag_data> cargo test --release
    /// split_all -- --ignored --nocapture
    #[test]
    #[ignore]
    fn split_all() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Mutex;
        let data = PathBuf::from(std::env::var("FACTS_SPLIT_DATA").expect("set FACTS_SPLIT_DATA"));
        let (_, sources, units) = read_sources(&data).unwrap();
        let c = Cfg::for_model(&EmbedModel { path: "x".into(), name: "x".into(), bytes: 1, ctx: 512, dim: 1 });
        let next = AtomicUsize::new(0);
        let totals = Mutex::new(std::collections::BTreeMap::<String, (u64, u64, u64)>::new()); // records, chunks, bytes
        let failed = Mutex::new(vec![]);
        std::thread::scope(|s| {
            for _ in 0..threads() {
                s.spawn(|| loop {
                    let u = next.fetch_add(1, Ordering::Relaxed);
                    let Some((unit, _)) = units.get(u) else { break };
                    let (mut recs, mut chunks, mut bytes) = (0u64, 0u64, 0u64);
                    for (i, line) in open_unit(&data, unit).unwrap().lines().enumerate() {
                        let line = line.unwrap();
                        recs += 1;
                        let Ok(r) = serde_json::from_str::<InRec>(&line) else { continue };
                        match std::panic::catch_unwind(|| split(&r, &c)) {
                            Ok((h, p)) => {
                                chunks += p.len() as u64;
                                bytes += p.iter().map(|x| (h.len() + x.len()) as u64).sum::<u64>();
                            }
                            Err(_) => failed.lock().unwrap().push(format!("{unit} line {}: {:?}", i + 1, r.doc)),
                        }
                    }
                    let src = unit.split('/').next().unwrap().to_string();
                    let mut t = totals.lock().unwrap();
                    let e = t.entry(src).or_default();
                    e.0 += recs;
                    e.1 += chunks;
                    e.2 += bytes;
                });
            }
        });
        let (mut r, mut ch, mut b) = (0, 0, 0);
        for s in &sources {
            if let Some(&(recs, chunks, bytes)) = totals.lock().unwrap().get(&s.name) {
                println!("{:42} {recs:>9} records -> {chunks:>10} chunks ({:.2}x, {:.1} GB text)", s.name, chunks as f64 / recs.max(1) as f64, bytes as f64 / 1e9);
                (r, ch, b) = (r + recs, ch + chunks, b + bytes);
            }
        }
        println!("TOTAL {r} records -> {ch} chunks ({:.2}x), {:.1} GB of chunk text", ch as f64 / r as f64, b as f64 / 1e9);
        let failed = failed.into_inner().unwrap();
        println!("splitter failures: {}", failed.len());
        for f in failed.iter().take(20) {
            println!("  {f}");
        }
        assert!(failed.is_empty());
    }

    #[test]
    fn half_copied_index_is_not_present() {
        let root = tmp("present");
        let sys = root.join(".system");
        assert!(!Shelf::present(&sys));
        fs::create_dir_all(dir(&sys)).unwrap();
        fs::write(dir(&sys).join("lists.bin"), b"x").unwrap();
        assert!(!Shelf::present(&sys));
        let _ = fs::remove_dir_all(&root);
    }
}
