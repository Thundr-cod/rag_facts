//! RAG over the user's documents in <drive>/data: find the embedding model, keep an index of
//! chunks + vectors in .system/rag/index.bin (the one thing facts saves, with consent), and pull
//! the best-matching chunks into each question. Questions, prompts and retrieved chunks stay in
//! memory only.
//!
//! The library is a second, separate set of documents that ships with the drive in
//! .system/library, with its own prebuilt index (.system/library/.index.bin, made by
//! `facts --build-library`). It is never vaulted, encrypted or deleted by `--forget`, and needs no
//! consent: it isn't the user's.

use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};
use serde_json::json;

use zeroize::Zeroizing;

use crate::chat::{self, Server};
use crate::ivf;
use crate::model_header;
use crate::rerank::Reranker;
use crate::vault::{self, Plain, Unlock, Vault};

const FORMAT_VERSION: u32 = 2; // 2: page per chunk, skipped files
const CHUNKER_VERSION: u32 = 1;
const PREFERRED_MODEL: &str = "bge-small-en-v1.5";
pub const MIN_RAM_GB: f64 = 7.0; // "8 GB" machines report ~7.7 GB
const TOP_K: usize = 5;
// Candidates for the reranker. GPU: 20 per search (a follow-up searches twice), all scored in
// about a second. CPU: 8 in all (20 took 8 s on a Ryzen desktop with the Q4 model).
const RERANK_CANDIDATES_GPU: usize = 20;
const RERANK_CANDIDATES_CPU: usize = 8;
// Cosine; below this a chunk is treated as unrelated. Tuned on bge-small-en-v1.5 (with its query
// prefix): unrelated questions scored up to 0.48, real matches 0.56 and up (M3, .txt/.md). Re-checked
// in M4 with a browser-printed PDF: matches 0.61-0.88, unrelated questions and near-misses up to 0.51.
const MIN_SCORE: f32 = 0.52;

/// The score cutoff: MIN_SCORE, or FACTS_MIN_SCORE while tuning it (scores show in /sources).
fn min_score() -> f32 {
    std::env::var("FACTS_MIN_SCORE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(MIN_SCORE)
}
const CHARS_PER_TOKEN: usize = 4; // English estimate; chunks are checked against the real tokenizer
const BATCH: usize = 16;
const MIN_MODEL_CTX: i64 = 64; // below this the chunker has no room to work (real models: 512+)
const PDF_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

pub struct EmbedModel {
    pub path: PathBuf,
    pub name: String,
    pub bytes: u64,
    pub ctx: usize,
    pub dim: usize,
}

impl EmbedModel {
    /// GB the embedding server takes from the chat model's budget: weights + small buffers at 512 ctx.
    pub fn need_gb(&self) -> f64 {
        self.bytes as f64 / 1_073_741_824.0 + 0.3
    }
    /// BAAI's English bge models retrieve better when short questions carry this instruction
    /// (documents are embedded as-is). Other models get the question unchanged.
    pub(crate) fn query_prefix(&self) -> &'static str {
        let n = self.name.to_lowercase();
        if n.contains("bge") && n.contains("-en") {
            "Represent this sentence for searching relevant passages: "
        } else {
            ""
        }
    }
    /// Half the input limit (256 tokens for bge-small): with ~400-token chunks a single fact inside a
    /// long, repetitive file scored below unrelated questions in testing; at 256 it scored above them.
    fn target_tokens(&self) -> usize {
        self.ctx / 2
    }
    fn settings(&self) -> String {
        let t = self.target_tokens();
        format!("chunker={CHUNKER_VERSION};target={t};overlap={};cpt={CHARS_PER_TOKEN}", t / 10)
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct FileEntry {
    pub path: String, // relative to data/, '/' separators so the index works on every OS
    pub size: u64,
    pub mtime: u64,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct Chunk {
    pub file: u32,
    pub page: u32, // 1-based PDF page; 0 for .txt and .md
    pub offset: u32, // byte offset in the file (in the page for PDFs)
    pub text: String,
}

#[derive(Serialize, Deserialize, Default)]
pub struct Index {
    version: u32,
    model: String,
    model_bytes: u64,
    dim: u32,
    settings: String,
    pub files: Vec<FileEntry>,
    pub chunks: Vec<Chunk>,
    vectors: Vec<f32>, // chunks.len() rows of `dim`
    pub skipped: Vec<(u32, String)>, // (file id, why) for files that gave no text, listed every launch
}

impl Index {
    fn new(m: &EmbedModel) -> Index {
        Index {
            version: FORMAT_VERSION,
            model: m.name.clone(),
            model_bytes: m.bytes,
            dim: m.dim as u32,
            settings: m.settings(),
            ..Default::default()
        }
    }
    fn matches(&self, m: &EmbedModel) -> bool {
        self.version == FORMAT_VERSION
            && self.model == m.name
            && self.model_bytes == m.bytes
            && self.dim as usize == m.dim
            && self.settings == m.settings()
    }
    fn vector(&self, i: usize) -> &[f32] {
        let d = self.dim as usize;
        &self.vectors[i * d..(i + 1) * d]
    }
}

/// What RAG indexes this launch.
pub struct Docs {
    pub model: EmbedModel,
    pub files: Vec<FileEntry>, // the user's documents (data/ or the vault)
    pub vault: Option<Vault>,
    pub user_docs: bool, // false: data/ isn't indexed this launch (none there, no consent, no passphrase)
    pub library: Vec<FileEntry>,
}

#[allow(clippy::large_enum_variant)] // made once per launch
pub enum Plan {
    Off(String),
    On(Docs),
}

pub fn data_dir(root: &Path) -> PathBuf {
    root.join("data")
}
fn rag_dir(system_dir: &Path) -> PathBuf {
    system_dir.join("rag")
}
fn index_path(system_dir: &Path) -> PathBuf {
    rag_dir(system_dir).join("index.bin")
}
fn index_age_path(system_dir: &Path) -> PathBuf {
    rag_dir(system_dir).join("index.bin.age") // the index when encryption is on
}
pub fn library_dir(system_dir: &Path) -> PathBuf {
    system_dir.join("library")
}
fn library_index_path(system_dir: &Path) -> PathBuf {
    library_dir(system_dir).join(".index.bin") // hidden, so scan() skips it
}

/// The library's documents. Modified times are left out (0): copying the library to a new drive
/// can change them, and that must not re-embed everything on first launch. A changed document is
/// noticed by its size.
pub fn library_scan(system_dir: &Path) -> Vec<FileEntry> {
    let mut files = scan(&library_dir(system_dir));
    files.iter_mut().for_each(|f| f.mtime = 0);
    files
}

/// `facts --forget`: deletes the saved index.
pub fn forget(system_dir: &Path) -> io::Result<bool> {
    let dir = rag_dir(system_dir);
    if !dir.exists() {
        return Ok(false);
    }
    fs::remove_dir_all(dir)?;
    Ok(true)
}

/// Every .txt / .md / .pdf under data/ (recursive, hidden files skipped), sorted by path.
pub fn scan(data: &Path) -> Vec<FileEntry> {
    scan_ext(data, &[".txt", ".md", ".pdf"])
}

/// Files under `dir` ending in one of `exts` (lowercase), recursive, hidden ones skipped.
pub fn scan_ext(dir: &Path, exts: &[&str]) -> Vec<FileEntry> {
    fn walk(dir: &Path, rel: &str, exts: &[&str], out: &mut Vec<FileEntry>) {
        let Ok(entries) = fs::read_dir(dir) else { return };
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') {
                continue; // includes macOS ._ files on exFAT
            }
            let rel = if rel.is_empty() { name.clone() } else { format!("{rel}/{name}") };
            let Ok(meta) = e.metadata() else { continue };
            let lower = name.to_lowercase();
            if meta.is_dir() {
                walk(&e.path(), &rel, exts, out);
            } else if exts.iter().any(|e| lower.ends_with(e)) {
                let mtime = meta.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
                out.push(FileEntry { path: rel, size: meta.len(), mtime });
            }
        }
    }
    let mut out = vec![];
    walk(dir, "", exts, &mut out);
    out.sort_by(|a, b| a.path.cmp(&b.path));
    out
}

/// The embedding model in .system/embed/: one valid file is used; with several, bge-small-en-v1.5
/// if present, else the smallest. Files without a pooling type aren't embedding models.
pub fn find_model(system_dir: &Path) -> Result<EmbedModel, String> {
    let dir = system_dir.join("embed");
    let mut found = vec![];
    for e in fs::read_dir(&dir).into_iter().flatten().flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if !name.to_lowercase().ends_with(".gguf") || name.starts_with('.') {
            continue;
        }
        let h = match model_header::read_header(&e.path()) {
            Ok(h) => h,
            Err(err) => {
                println!("  [WARNING] Skipping {name} in .system/embed: unreadable ({err}).");
                continue;
            }
        };
        let (Some(_), Some(ctx), Some(dim)) =
            (h.arch_int("pooling_type"), h.arch_int("context_length"), h.arch_int("embedding_length"))
        else {
            println!("  [WARNING] Skipping {name} in .system/embed: not an embedding model.");
            continue;
        };
        if ctx < MIN_MODEL_CTX || dim < 1 {
            println!("  [WARNING] Skipping {name} in .system/embed: its header gives an unusable input limit ({ctx} tokens) or vector size ({dim}).");
            continue;
        }
        let bytes = e.metadata().map_or(0, |m| m.len());
        found.push(EmbedModel { path: e.path(), name, bytes, ctx: ctx as usize, dim: dim as usize });
    }
    if found.is_empty() {
        return Err(format!("no embedding model in .system/embed (add {PREFERRED_MODEL} in GGUF format)"));
    }
    let many = found.len() > 1;
    let pick = match found.iter().position(|m| m.name.to_lowercase().contains(PREFERRED_MODEL)) {
        Some(i) => found.swap_remove(i),
        None => {
            found.sort_by_key(|m| m.bytes);
            found.swap_remove(0)
        }
    };
    if many {
        println!("  Several embedding models found; using {}.", pick.name);
    }
    Ok(pick)
}

fn ask(question: &str) -> String {
    print!("{question}");
    let _ = io::stdout().flush();
    let mut answer = String::new();
    let _ = io::stdin().lock().read_line(&mut answer);
    println!();
    answer.trim().to_string()
}

fn ask_consent() -> bool {
    println!();
    println!("  facts. will save searchable copies of the files in data/ on this drive.");
    println!("  They stay on this drive and never leave this computer. 'facts --forget' deletes them.");
    ask("  Type yes to continue (anything else: plain chat, nothing saved): ").eq_ignore_ascii_case("yes")
}

/// Sets up encryption: states the limits, asks for a passphrase twice, creates the vault.
pub fn setup_vault(system_dir: &Path) -> Result<Option<Vault>, String> {
    println!("\n  Encryption keeps your documents and the index locked with a passphrase on this drive.");
    println!("{}\n", vault::LIMITS);
    let Some(pass) = vault::ask_new_passphrase() else { return Ok(None) };
    println!("  Setting up encryption...");
    Vault::create(system_dir, pass).map(Some).map_err(|e| format!("could not create .system/vault ({e})"))
}

/// Unlocks the vault and moves new plaintext from data/ into it. Err is why RAG is off.
fn open_vault(root: &Path, system_dir: &Path, vault: Option<Vault>) -> Result<Vault, String> {
    let v = match vault {
        Some(v) => v,
        None => vault::ask_unlock(system_dir, "plain chat only").map_err(|e| match e {
            Unlock::Skipped => "no passphrase".to_string(),
            Unlock::Wrong => format!("wrong passphrase {} times", vault::TRIES),
            Unlock::Failed(why) => format!("could not open the vault: {why}"),
        })?,
    };
    for w in v.absorb(&data_dir(root)) {
        println!("  [WARNING] {w}");
    }
    // An unencrypted index left over (e.g. --encrypt couldn't encrypt it) is a plain copy of the
    // documents; drop it even on --ram-index launches, which never save.
    let _ = fs::remove_file(index_path(system_dir));
    Ok(v)
}

/// On a launch without RAG: asks for the passphrase to encrypt the new documents in data/.
fn vault_new_docs(root: &Path, system_dir: &Path) {
    println!("  data/ has new documents that aren't encrypted yet.");
    match vault::ask_unlock(system_dir, "leave them unencrypted for now") {
        Ok(v) => v.absorb(&data_dir(root)).iter().for_each(|w| println!("  [WARNING] {w}")),
        Err(_) => println!("  They stay unencrypted in data/ until a launch with the passphrase."),
    }
}

/// Decides whether RAG runs this launch. Asks for consent before the first saved index (and then
/// whether to encrypt); with `ram_only` (--ram-index) nothing is saved, so there's nothing to
/// consent to. With encryption on, asks for the passphrase, also when RAG can't run (low RAM, no
/// embedding model) but data/ has new files, so they don't sit there unencrypted.
pub fn plan(root: &Path, system_dir: &Path, ram_gb: f64, ram_only: bool) -> Plan {
    let data = data_dir(root);
    let _ = fs::create_dir_all(&data); // so users can see where documents go
    let encrypted = vault::is_on(system_dir);
    let library = library_scan(system_dir);
    let no_library = library.is_empty() && !ivf::Shelf::present(system_dir);
    let no_user_docs = scan(&data).is_empty() && (!encrypted || vault::scan(system_dir).is_empty());
    if no_user_docs && !ram_only {
        // Every document was removed: drop the saved copies too.
        let _ = forget(system_dir);
    }
    if no_user_docs && no_library {
        return Plan::Off("no .txt, .md or .pdf files in data/".into());
    }
    // RAG can't run: still move new documents into the vault.
    let off = |why: String| {
        if encrypted && !scan(&data).is_empty() {
            vault_new_docs(root, system_dir);
        }
        Plan::Off(why)
    };
    if ram_gb < MIN_RAM_GB {
        return off(format!("needs 8 GB RAM, this PC has {ram_gb:.0} GB"));
    }
    let model = match find_model(system_dir) {
        Ok(m) => m,
        Err(e) => return off(e),
    };
    if no_user_docs {
        return Plan::On(Docs { model, files: vec![], vault: None, user_docs: false, library });
    }
    // Without the user's documents, RAG still runs on the library.
    let library_only = |model, why: &str, library: Vec<FileEntry>| {
        if no_library {
            return Plan::Off(why.into());
        }
        println!("  Your documents: off ({why}); using the built-in library only.");
        Plan::On(Docs { model, files: vec![], vault: None, user_docs: false, library })
    };
    let mut new_vault = None;
    if !encrypted && !ram_only && !index_path(system_dir).exists() {
        if !ask_consent() {
            return library_only(model, "not allowed this launch; you'll be asked again next time", library);
        }
        if ask("  Protect your documents with a passphrase? [y/N]: ").eq_ignore_ascii_case("y") {
            match setup_vault(system_dir) {
                Ok(Some(v)) => new_vault = Some(v),
                Ok(None) => println!("  Encryption not turned on. 'facts --encrypt' turns it on later.\n"),
                Err(e) => println!("  [WARNING] Encryption not turned on: {e}\n"),
            }
        }
    }
    if !encrypted && new_vault.is_none() {
        return Plan::On(Docs { model, files: scan(&data), vault: None, user_docs: true, library });
    }
    match open_vault(root, system_dir, new_vault) {
        Ok(v) => Plan::On(Docs { model, files: v.scan(), vault: Some(v), user_docs: true, library }),
        Err(why) => library_only(model, &why, library),
    }
}

/// Points index entries at the same documents after they moved (data/ <-> vault): an entry that
/// matched `before` exactly is replaced by the entry `after` gives for its old path (old path,
/// new entry), so unchanged documents aren't embedded again.
fn remap(index: &mut Index, before: &[FileEntry], after: &[(String, FileEntry)]) {
    for e in &mut index.files {
        if before.contains(e) {
            if let Some((_, a)) = after.iter().find(|(old, _)| *old == e.path) {
                *e = a.clone();
            }
        }
    }
}

/// `facts --encrypt`: turns encryption on, moves data/ into the vault and encrypts the index.
pub fn encrypt_cmd(root: &Path, system_dir: &Path) -> Result<String, String> {
    if vault::is_on(system_dir) {
        return Ok("Encryption is already on.".into());
    }
    let Some(v) = setup_vault(system_dir)? else { return Ok("Encryption not turned on.".into()) };
    encrypt_with(root, system_dir, v)
}

/// `--encrypt` after the passphrase: everything but the questions, so tests can run it.
fn encrypt_with(root: &Path, system_dir: &Path, v: Vault) -> Result<String, String> {
    let data = data_dir(root);
    let before = scan(&data);
    for w in v.absorb(&data) {
        println!("  [WARNING] {w}");
    }
    if let Some(mut index) = load(system_dir, None) {
        let after: Vec<(String, FileEntry)> = v.scan().into_iter().map(|f| (f.path.clone(), f)).collect();
        remap(&mut index, &before, &after);
        if let Err(e) = save(system_dir, &index, Some(&v)) {
            // Never leave a plain copy of documents that are now encrypted.
            let _ = fs::remove_file(index_path(system_dir));
            return Err(format!(
                "Encryption is on and your documents are in .system/vault, but the index could not be encrypted ({e}). The unencrypted index was deleted; it is rebuilt at the next launch."
            ));
        }
    }
    // A plain index the load above couldn't read (damaged, old format) goes too.
    let _ = fs::remove_file(index_path(system_dir));
    Ok("Encryption is on. Your documents are in .system/vault; each launch asks for the passphrase.".into())
}

/// `facts --decrypt`: puts plaintext copies back in data/, keeps the index (unencrypted) and
/// removes the vault.
pub fn decrypt_cmd(root: &Path, system_dir: &Path) -> Result<String, String> {
    if !vault::is_on(system_dir) {
        return Ok("Encryption is not on.".into());
    }
    let v = vault::ask_unlock(system_dir, "cancel").map_err(|e| match e {
        Unlock::Skipped => "Nothing changed (no passphrase).".to_string(),
        Unlock::Wrong => "Wrong passphrase. Nothing changed.".to_string(),
        Unlock::Failed(why) => format!("Could not open the vault: {why}"),
    })?;
    decrypt_with(root, system_dir, v, &mut |unreadable| {
        println!("  These documents could not be decrypted (damaged?):");
        for f in unreadable {
            println!("    {f}");
        }
        ask(&format!(
            "  Turn encryption off anyway? They are kept, still encrypted, in data/{}/ [y/N]: ",
            vault::UNREADABLE
        ))
        .eq_ignore_ascii_case("y")
    })
}

/// `--decrypt` after the passphrase. `go_on` is asked (with the list) when some documents can't
/// be decrypted; no keeps encryption on.
fn decrypt_with(root: &Path, system_dir: &Path, v: Vault, go_on: &mut dyn FnMut(&[String]) -> bool) -> Result<String, String> {
    let before = v.scan();
    let data = data_dir(root);
    let out = v.export(&data).map_err(|e| format!("Could not decrypt everything ({e}). The vault was kept."))?;
    for (from, to) in out.written.iter().filter(|(from, to)| from != to) {
        println!("  data/{from} was already there and differs from the vaulted copy, so both were kept: the vaulted one is data/{to}.");
    }
    if !out.unreadable.is_empty() && !go_on(&out.unreadable) {
        return Err(format!(
            "Encryption stays on ({} document(s) could not be decrypted). The others are back in data/ too; the next launch encrypts them again.",
            out.unreadable.len()
        ));
    }
    let index = load(system_dir, Some(&v));
    if let Some(mut index) = index {
        let now = scan(&data);
        let after: Vec<(String, FileEntry)> = out
            .written
            .iter()
            .filter_map(|(from, to)| Some((from.clone(), now.iter().find(|f| f.path == *to)?.clone())))
            .collect();
        remap(&mut index, &before, &after);
        save(system_dir, &index, None).map_err(|e| format!("could not save the index ({e})"))?;
    }
    if !out.unreadable.is_empty() {
        v.set_aside(&data, &out.unreadable)
            .map_err(|e| format!("Could not move the unreadable documents out of .system/vault ({e}). Encryption stays on."))?;
    }
    let _ = fs::remove_file(index_age_path(system_dir));
    v.remove().map_err(|e| format!("Documents are back in data/, but .system/vault could not be removed ({e})."))?;
    let aside = if out.unreadable.is_empty() {
        String::new()
    } else {
        format!(" {} unreadable one(s) are in data/{}/.", out.unreadable.len(), vault::UNREADABLE)
    };
    Ok(format!("Encryption is off. {} document(s) are back in data/.{aside}", out.written.len()))
}

/// Byte positions where a chunk may start or end: paragraph and heading starts, plus word breaks
/// inside paragraphs longer than `max_gap` bytes. Includes 0 and text.len().
fn cuts(text: &str, max_gap: usize) -> Vec<usize> {
    let mut paras = vec![0];
    let (mut pos, mut prev_blank) = (0, false);
    for line in text.split_inclusive('\n') {
        let t = line.trim();
        if pos > 0 && ((prev_blank && !t.is_empty()) || t.starts_with('#')) {
            paras.push(pos);
        }
        prev_blank = t.is_empty();
        pos += line.len();
    }
    paras.push(text.len());
    paras.dedup();

    let mut out = vec![];
    for w in paras.windows(2) {
        let (mut a, b) = (w[0], w[1]);
        out.push(a);
        while b - a > max_gap {
            let mut limit = a + max_gap;
            while !text.is_char_boundary(limit) {
                limit -= 1;
            }
            let c = match text[a..limit].rfind(|c: char| c.is_ascii_whitespace()) {
                Some(i) if i > 0 => a + i + 1,
                _ if limit > a => limit, // one long word: cut mid-word
                _ => a + text[a..].chars().next().map_or(1, char::len_utf8),
            };
            out.push(c);
            a = c;
        }
    }
    out.push(text.len());
    out.dedup();
    out
}

/// Splits text into chunks of at most `target` bytes, breaking at paragraphs and headings where
/// possible, each chunk repeating about `overlap` bytes of the previous one. Returns (offset, text).
pub fn chunk_text(text: &str, target: usize, overlap: usize) -> Vec<(usize, &str)> {
    if text.is_empty() {
        return vec![]; // no cut after 0 to end a chunk at (an empty .txt, an empty page)
    }
    let overlap = overlap.min(target / 2);
    let cuts = cuts(text, target - overlap);
    let mut out = vec![];
    let mut start = 0;
    loop {
        let end = *cuts.iter().rev().find(|&&c| c > start && c - start <= target).expect("cuts are at most target apart");
        let raw = &text[start..end];
        let piece = raw.trim();
        if !piece.is_empty() {
            out.push((start + raw.len() - raw.trim_start().len(), piece));
        }
        if end == text.len() {
            return out;
        }
        if text[end..].starts_with('#') {
            start = end; // a new section: no overlap with the one before
            continue;
        }
        let mut from = end.saturating_sub(overlap).max(start + 1);
        while !text.is_char_boundary(from) {
            from += 1;
        }
        start = text[from..end].find(|c: char| c.is_ascii_whitespace()).map_or(from, |i| from + i + 1);
    }
}

/// Splits a chunk in half (at a word) until each part has at most `limit` tokens.
pub(crate) fn fit_tokens(
    offset: usize,
    text: &str,
    limit: usize,
    count: &mut impl FnMut(&str) -> Result<usize, String>,
    out: &mut Vec<(usize, String)>,
) -> Result<(), String> {
    if text.is_empty() {
        return Ok(());
    }
    let mut mid = text.len() / 2;
    while !text.is_char_boundary(mid) {
        mid += 1;
    }
    let mid = text[mid..].find(char::is_whitespace).map_or(mid, |i| mid + i);
    if mid == 0 || mid == text.len() || count(text)? <= limit {
        out.push((offset, text.to_string())); // fits, or a single character
        return Ok(());
    }
    let (a, b) = text.split_at(mid);
    fit_tokens(offset, a.trim_end(), limit, count, out)?;
    let lead = b.len() - b.trim_start().len();
    fit_tokens(offset + mid + lead, b.trim_start(), limit, count, out)
}

/// Unit-length copy (cosine similarity becomes a dot product).
pub fn normalise(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
}

/// Indexes of the best `k` rows (dot product with `q`) scoring at least `min`, best first.
pub fn top_k(vectors: &[f32], dim: usize, q: &[f32], k: usize, min: f32) -> Vec<(usize, f32)> {
    let mut scored: Vec<(usize, f32)> = vectors
        .chunks_exact(dim)
        .map(|row| row.iter().zip(q).map(|(a, b)| a * b).sum())
        .enumerate()
        .filter(|&(_, s)| s >= min)
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    scored.truncate(k);
    scored
}

/// Manifest diff: (old file ids to keep, current file positions to (re)index). A file is kept only
/// if path, size and modified time are all unchanged; files missing from `now` are dropped.
pub fn diff(old: &[FileEntry], now: &[FileEntry]) -> (Vec<usize>, Vec<usize>) {
    let mut keep = vec![];
    let mut fresh = vec![];
    for (i, f) in now.iter().enumerate() {
        match old.iter().position(|o| o == f) {
            Some(j) => keep.push(j),
            None => fresh.push(i),
        }
    }
    (keep, fresh)
}

/// Tag numbers like [2] that appear in the answer, in order, 1..=n only.
pub fn cited(answer: &str, n: usize) -> Vec<usize> {
    let mut out = vec![];
    for part in answer.split('[').skip(1) {
        if let Some((num, _)) = part.split_once(']') {
            if let Ok(i) = num.trim().parse::<usize>() {
                if (1..=n).contains(&i) && !out.contains(&i) {
                    out.push(i);
                }
            }
        }
    }
    out
}

pub(crate) fn embed(server: &Server, texts: &[String]) -> Result<Vec<Vec<f32>>, String> {
    let v = chat::post(server, "/v1/embeddings", &json!({ "input": texts, "model": "embed" }))?;
    let data = v["data"].as_array().ok_or("embedding server gave no data")?;
    let mut rows = vec![Vec::new(); texts.len()];
    for (pos, d) in data.iter().enumerate() {
        let i = d["index"].as_u64().map_or(pos, |i| i as usize);
        let mut vec: Vec<f32> = d["embedding"].as_array().ok_or("bad embedding")?.iter().filter_map(|x| x.as_f64()).map(|x| x as f32).collect();
        normalise(&mut vec);
        *rows.get_mut(i).ok_or("bad embedding index")? = vec;
    }
    Ok(rows)
}

pub(crate) fn count_tokens(server: &Server, text: &str) -> Result<usize, String> {
    let v = chat::post(server, "/tokenize", &json!({ "content": text }))?;
    v["tokens"].as_array().map(Vec::len).ok_or_else(|| "tokenizer gave no tokens".into())
}

/// The saved index; with a vault, the encrypted one, decrypted in memory.
fn load(system_dir: &Path, vault: Option<&Vault>) -> Option<Index> {
    match vault {
        None => bincode::deserialize(&fs::read(index_path(system_dir)).ok()?).ok(),
        Some(v) => bincode::deserialize(&v.decrypt_io(&fs::read(index_age_path(system_dir)).ok()?).ok()?).ok(),
    }
}

/// Saves the index through a temp file and a rename (replaces the old one in one step). With a
/// vault only ciphertext is written, and a leftover unencrypted index is deleted.
fn save(system_dir: &Path, index: &Index, vault: Option<&Vault>) -> io::Result<()> {
    fs::create_dir_all(rag_dir(system_dir))?;
    let bytes = Zeroizing::new(bincode::serialize(index).map_err(io::Error::other)?);
    let (path, bytes) = match vault {
        None => (index_path(system_dir), bytes),
        Some(v) => (index_age_path(system_dir), Zeroizing::new(v.encrypt(&bytes)?)),
    };
    vault::write_atomic(&path, &bytes)?;
    if vault.is_some() {
        match fs::remove_file(index_path(system_dir)) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
            _ => {}
        }
    }
    Ok(())
}

/// The library's index (never encrypted: the library isn't the user's).
fn load_library(system_dir: &Path) -> Option<Index> {
    bincode::deserialize(&fs::read(library_index_path(system_dir)).ok()?).ok()
}

fn save_library(system_dir: &Path, index: &Index) -> io::Result<()> {
    let path = library_index_path(system_dir);
    if index.files.is_empty() {
        return match fs::remove_file(path) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        };
    }
    vault::write_atomic(&path, &bincode::serialize(index).map_err(io::Error::other)?)
}

pub struct Rag {
    pub server: Server,
    pub model: EmbedModel,
    index: Index,   // the user's documents
    library: Index, // .system/library; in hit numbers its chunks come after the user's
    root: PathBuf,
    system_dir: PathBuf,
    persist: bool, // false with --ram-index: the index lives in memory only
    vault: Option<Vault>, // Some when encryption is on: documents are read from .system/vault
    user_docs: bool, // false: only the library is indexed this launch
    shelf: Option<ivf::Shelf>, // the library on disk (.system/library/ivf), if installed and usable
    pub reranker: Option<Reranker>, // orders the candidates and drops unrelated ones, when running
}

/// One excerpt found for a question.
#[derive(Clone, Debug)]
pub struct Hit {
    pub score: f32,               // embedding match (cosine)
    pub relevance: Option<f32>,   // the reranker's 0-1 score, when it ran
    pub label: String, // `notes.md`, `library/guide.pdf p.2`, `Wikipedia: Treaty of Ghent § Terms`
    pub text: String,
}

/// A text file's contents: UTF-8, UTF-16 with a byte-order mark (Notepad's "Unicode"), and
/// anything else as Windows-1252 (older Windows editors; covers Latin-1 too).
fn decode_text(b: &[u8]) -> String {
    let utf16 = |be: bool| {
        let units = b[2..].chunks_exact(2).map(|c| if be { u16::from_be_bytes([c[0], c[1]]) } else { u16::from_le_bytes([c[0], c[1]]) });
        char::decode_utf16(units).map(|c| c.unwrap_or('\u{FFFD}')).collect()
    };
    match b {
        [0xEF, 0xBB, 0xBF, rest @ ..] => String::from_utf8_lossy(rest).into_owned(),
        [0xFF, 0xFE, ..] => utf16(false),
        [0xFE, 0xFF, ..] => utf16(true),
        _ => match std::str::from_utf8(b) {
            Ok(s) => s.to_string(),
            Err(_) => b.iter().map(|&c| cp1252(c)).collect(),
        },
    }
}

/// Windows-1252 byte to char: Latin-1 except 0x80-0x9F (curly quotes, dashes, euro...).
fn cp1252(c: u8) -> char {
    const HIGH: [char; 32] = [
        '€', '\u{81}', '‚', 'ƒ', '„', '…', '†', '‡', 'ˆ', '‰', 'Š', '‹', 'Œ', '\u{8D}', 'Ž', '\u{8F}',
        '\u{90}', '‘', '’', '“', '”', '•', '–', '—', '˜', '™', 'š', '›', 'œ', '\u{9D}', 'ž', 'Ÿ',
    ];
    if (0x80..0xA0).contains(&c) { HIGH[(c - 0x80) as usize] } else { c as char }
}

/// A file's text as (page, text): one entry with page 0 for .txt / .md, one per page for PDFs.
/// Err is the reason the file is skipped.
fn read_text(name: &str, bytes: Plain) -> Result<Vec<(u32, String)>, String> {
    if !name.to_lowercase().ends_with(".pdf") {
        return Ok(vec![(0, decode_text(&bytes))]);
    }
    let pages = pdf_pages(bytes)?;
    if pages.iter().all(|p| p.trim().is_empty()) {
        return Err("no text in this PDF (a scan? facts can't read images)".into());
    }
    Ok(pages.into_iter().zip(1..).map(|(t, n)| (n, t)).filter(|(_, t)| !t.trim().is_empty()).collect())
}

/// PDF text per page. Parsed in a child copy of facts (`facts --pdf-text`), so a broken or hostile
/// PDF that makes the parser crash, overflow its stack or loop only skips that file: a child that
/// is still busy after PDF_TIMEOUT is killed. The bytes go through a pipe, never to disk.
pub fn pdf_pages(bytes: Plain) -> Result<Vec<String>, String> {
    // Tests run inside the test binary, which has no --pdf-text: parse in-process there.
    if cfg!(test) {
        return pdf_in_thread(bytes).map_err(|e| format!("could not read this PDF ({e})"));
    }
    let mut cmd = std::process::Command::new(std::env::current_exe().map_err(|e| format!("could not read this PDF ({e})"))?);
    cmd.arg(PDF_CHILD);
    let out = run_with_timeout(cmd, bytes, PDF_TIMEOUT).map_err(|e| format!("could not read this PDF ({e})"))?;
    serde_json::from_str::<Result<Vec<String>, String>>(&out)
        .unwrap_or_else(|_| Err("the PDF reader crashed on this file".into()))
        .map_err(|e| format!("could not read this PDF ({e})"))
}

/// The hidden option that runs facts as the PDF reader (see pdf_pages).
pub const PDF_CHILD: &str = "--pdf-text";

/// `facts --pdf-text`: PDF bytes on stdin, the pages (or the error) as JSON on stdout.
pub fn pdf_child() {
    let mut bytes = Zeroizing::new(vec![]);
    let r = io::Read::read_to_end(&mut io::stdin(), &mut bytes).map_err(|e| e.to_string()).and_then(|_| pdf_in_thread(bytes));
    print!("{}", serde_json::to_string(&r).unwrap_or_default());
}

/// Runs `cmd` with `input` on stdin and returns its stdout; kills it after `limit`.
fn run_with_timeout(mut cmd: std::process::Command, input: Plain, limit: std::time::Duration) -> Result<String, String> {
    use std::process::Stdio;
    let mut child = cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().map_err(|e| e.to_string())?;
    // Write and read on threads so neither full pipe can stall the other side.
    let mut stdin = child.stdin.take().ok_or("no stdin")?;
    let writer = std::thread::spawn(move || {
        let _ = stdin.write_all(&input);
    });
    let mut stdout = child.stdout.take().ok_or("no stdout")?;
    let reader = std::thread::spawn(move || {
        let mut s = String::new();
        let _ = io::Read::read_to_string(&mut stdout, &mut s);
        s
    });
    let start = std::time::Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if start.elapsed() < limit => std::thread::sleep(std::time::Duration::from_millis(50)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("still not done after {} s", limit.as_secs()));
            }
        }
    }
    let _ = writer.join();
    reader.join().map_err(|_| "reader failed".to_string())
}

const PDF_THREAD: &str = "facts-pdf";

/// Parses on a thread with a large stack (deeply nested PDFs) and turns a parser panic into Err.
fn pdf_in_thread(bytes: Plain) -> Result<Vec<String>, String> {
    static QUIET: std::sync::Once = std::sync::Once::new();
    QUIET.call_once(|| {
        // PDF reader panics are shown as a skip warning instead; every other panic as usual.
        let default = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if std::thread::current().name() != Some(PDF_THREAD) {
                default(info);
            }
        }));
    });
    std::thread::Builder::new()
        .name(PDF_THREAD.into())
        .stack_size(64 << 20)
        .spawn(move || pdf_extract::extract_text_from_mem_by_pages(&bytes).map_err(|e| e.to_string()))
        .map_err(|e| e.to_string())?
        .join()
        .unwrap_or_else(|_| Err("the PDF reader crashed on this file".into()))
}

/// A new index holding the chunks, vectors and skip notes of every unchanged file, renumbered to
/// its place in `files`. `keep` and `fresh` come from `diff(&old.files, files)`.
fn carry_over(model: &EmbedModel, files: &[FileEntry], old: &Index, keep: &[usize], fresh: &[usize]) -> Index {
    let mut index = Index::new(model);
    // Old chunks grouped by file once, so this is one pass, not files x chunks.
    let mut by_file = vec![vec![]; old.files.len()];
    for (c, chunk) in old.chunks.iter().enumerate() {
        if let Some(list) = by_file.get_mut(chunk.file as usize) {
            list.push(c);
        }
    }
    // keep lists the old id of each unchanged file, in the order of `files` (see diff).
    let mut kept = keep.iter();
    for new_id in (0..files.len()).filter(|i| fresh.binary_search(i).is_err()) {
        let old_id = *kept.next().expect("diff keeps every file it doesn't refresh");
        for &c in &by_file[old_id] {
            index.chunks.push(Chunk { file: new_id as u32, ..old.chunks[c].clone() });
            index.vectors.extend_from_slice(old.vector(c));
        }
        index.skipped.extend(old.skipped.iter().filter(|s| s.0 as usize == old_id).map(|s| (new_id as u32, s.1.clone())));
    }
    index
}

/// Brings `old` up to date with data/ (only new and changed files are embedded).
/// Returns None when nothing changed.
fn update(
    model: &EmbedModel,
    mut files: Vec<FileEntry>,
    server: &Server,
    old: &Index,
    read: &mut dyn FnMut(&str) -> io::Result<Plain>,
) -> Result<Option<Index>, String> {
    let (keep, fresh) = diff(&old.files, &files);
    if fresh.is_empty() && keep.len() == old.files.len() {
        return Ok(None);
    }

    let mut index = carry_over(model, &files, old, &keep, &fresh);
    let dim = model.dim;

    // Chunk new and changed files, checking each chunk against the model's real input limit.
    let target = model.target_tokens();
    let mut pending: Vec<Chunk> = vec![];
    let limit = model.ctx.saturating_sub(4); // room for the model's start/end tokens
    let mut unread = vec![];
    for &i in &fresh {
        let f = &files[i];
        let bytes = match read_retrying(&mut *read, &f.path, READ_RETRIES, RETRY_WAIT) {
            Ok(b) => b,
            Err(e) => {
                // A read that fails (antivirus lock, USB hiccup) isn't the file's fault: don't save
                // it as skipped, try again next launch.
                println!("\n  [WARNING] Could not read {} ({e}); it will be tried again next launch.", f.path);
                unread.push(i);
                continue;
            }
        };
        let pages = match read_text(&f.path, bytes) {
            Ok(p) => p,
            Err(why) => {
                index.skipped.push((i as u32, why)); // listed at launch, retried when the file changes
                continue;
            }
        };
        // PDF pages are chunked one by one so every chunk knows its page.
        for (page, text) in pages {
            let mut parts = vec![];
            for (off, piece) in chunk_text(&text, target * CHARS_PER_TOKEN, target / 10 * CHARS_PER_TOKEN) {
                fit_tokens(off, piece, limit, &mut |t| count_tokens(server, t), &mut parts)?;
            }
            pending.extend(parts.into_iter().map(|(off, text)| Chunk { file: i as u32, page, offset: off as u32, text }));
        }
    }

    let total = pending.len();
    for (n, batch) in pending.chunks(BATCH).enumerate() {
        print!("\r  Indexing documents: {}/{total} new chunks", (n * BATCH + batch.len()).min(total));
        let _ = io::stdout().flush();
        let texts: Vec<String> = batch.iter().map(|c| c.text.clone()).collect();
        for (c, row) in batch.iter().zip(embed(server, &texts)?) {
            if row.len() != dim {
                return Err(format!("embedding has {} values, expected {dim}", row.len()));
            }
            index.chunks.push(c.clone());
            index.vectors.extend(row);
        }
    }
    if total > 0 {
        println!();
    }
    for i in unread {
        files[i].size = NOT_READ; // matches no real file, so the next launch reads it again
    }
    index.files = files;
    Ok(Some(index))
}

/// Size recorded for a file that couldn't be read, so the next diff treats it as changed.
const NOT_READ: u64 = u64::MAX;
const READ_RETRIES: usize = 3;
const RETRY_WAIT: std::time::Duration = std::time::Duration::from_secs(1);

/// Reads a document, trying again up to `retries` times, `wait` apart.
fn read_retrying(
    read: &mut dyn FnMut(&str) -> io::Result<Plain>,
    path: &str,
    retries: usize,
    wait: std::time::Duration,
) -> io::Result<Plain> {
    let mut tries = 0;
    loop {
        match read(path) {
            Err(_) if tries < retries => {
                tries += 1;
                std::thread::sleep(wait);
            }
            other => return other,
        }
    }
}

/// The best TOP_K chunks from the user's index and the library together: (chunk number, score),
/// best first. Chunk numbers count the user's chunks first, then the library's.
/// Brand names of common medicines and their generic names. The library (WHO books, Wikipedia,
/// MDWiki) uses generic names, and the reranker barely links "tylenol" to a paracetamol dosing page
/// (0.10) until the generic name is in the question (0.82).
const BRANDS: &[(&str, &str)] = &[
    ("tylenol", "acetaminophen, paracetamol"),
    ("panadol", "paracetamol, acetaminophen"),
    ("calpol", "paracetamol, acetaminophen"),
    ("advil", "ibuprofen"),
    ("motrin", "ibuprofen"),
    ("nurofen", "ibuprofen"),
    ("aleve", "naproxen"),
    ("benadryl", "diphenhydramine"),
    ("claritin", "loratadine"),
    ("zyrtec", "cetirizine"),
    ("sudafed", "pseudoephedrine"),
    ("imodium", "loperamide"),
    ("pepto", "bismuth subsalicylate"),
    ("tums", "calcium carbonate"),
    ("pepcid", "famotidine"),
    ("prilosec", "omeprazole"),
    ("neosporin", "antibiotic ointment, bacitracin, neomycin"),
    ("epipen", "epinephrine, adrenaline"),
    ("narcan", "naloxone"),
    ("dramamine", "dimenhydrinate"),
    ("mucinex", "guaifenesin"),
    ("robitussin", "dextromethorphan, guaifenesin"),
];

/// The question with each medicine brand name followed by its generic name in brackets.
pub(crate) fn expand_brands(question: &str) -> String {
    let mut out = String::with_capacity(question.len());
    let mut word = String::new();
    let flush = |word: &mut String, out: &mut String| {
        out.push_str(word);
        let w = word.to_lowercase();
        let base = w.strip_suffix("'s").unwrap_or(&w);
        if let Some((_, generic)) = BRANDS.iter().find(|(b, _)| *b == base) {
            out.push_str(&format!(" ({generic})"));
        }
        word.clear();
    };
    for c in question.chars() {
        if c.is_alphanumeric() || c == '\'' || c == '-' {
            word.push(c);
        } else {
            flush(&mut word, &mut out);
            out.push(c);
        }
    }
    flush(&mut word, &mut out);
    out
}

/// An excerpt from a textbook exercise, worked example or case study.
fn is_exercise(label: &str, text: &str) -> bool {
    let l = label.to_lowercase();
    // Nursing-maths chapters ("5.12: Safe Dosage Range") ask the reader to calculate a dose.
    (l.contains("libretexts:") && text.to_lowercase().contains("calculat"))
        || l.starts_with("mathematics libretexts:")
        || l.starts_with("engineering libretexts:")
        || ["exercise", "practice makes perfect", "student lesson", "case study", "calculations", "homework", "quiz", "worked example"]
            .iter()
            .any(|w| l.contains(w))
}

/// An excerpt from a medical reference (Where There Is No Doctor and the other medical PDFs,
/// MDWiki) or from the user's own documents (labelled by their path, without "Source: ").
fn is_medical_reference(label: &str) -> bool {
    const REFS: &[&str] = &["library/", "Medical Library:", "Post Disaster Resource Library:", "MDWiki", "Libre Pathology:"];
    REFS.iter().any(|r| label.starts_with(r)) || !label.contains(": ")
}

/// The text of an excerpt without its "# title / ## section" lines, whitespace evened out: the
/// same page often sits in two sources (Wikipedia and MDWiki, one PDF in two collections), and
/// textbooks repeat one exercise in many chapters.
fn body_key(text: &str) -> String {
    let mut lines = text.lines().peekable();
    for _ in 0..2 {
        if lines.peek().is_some_and(|l| l.starts_with("# ") || l.starts_with("## ")) {
            lines.next();
        }
    }
    let flat: Vec<&str> = lines.flat_map(str::split_whitespace).collect();
    flat.join(" ").chars().take(300).collect()
}

/// Keeps the first (best) of excerpts with the same text.
fn dedupe(hits: Vec<Hit>) -> Vec<Hit> {
    let mut seen = std::collections::HashSet::new();
    hits.into_iter().filter(|h| seen.insert(body_key(&h.text))).collect()
}

fn best(user: &Index, library: &Index, dim: usize, q: &[f32], min: f32) -> Vec<(usize, f32)> {
    let n = user.chunks.len();
    let mut hits = top_k(&user.vectors, dim, q, TOP_K, min);
    hits.extend(top_k(&library.vectors, dim, q, TOP_K, min).into_iter().map(|(c, s)| (n + c, s)));
    hits.sort_by(|a, b| b.1.total_cmp(&a.1));
    hits.truncate(TOP_K);
    hits
}

/// Chunk number -> (its index, the chunk in it, label prefix).
fn locate<'a>(user: &'a Index, library: &'a Index, chunk: usize) -> (&'a Index, usize, &'static str) {
    match chunk.checked_sub(user.chunks.len()) {
        None => (user, chunk, ""),
        Some(c) => (library, c, "library/"),
    }
}

/// How a chunk is named in tags and citations: `notes.md`, `report.pdf p.4`, or
/// `library/guide.pdf p.2`.
fn label(user: &Index, library: &Index, chunk: usize) -> String {
    let (index, c, prefix) = locate(user, library, chunk);
    let file = &index.files[index.chunks[c].file as usize].path;
    match index.chunks[c].page {
        0 => format!("{prefix}{file}"),
        p => format!("{prefix}{file} p.{p}"),
    }
}

impl Rag {
    /// Loads the saved indexes (the user's not when `persist` is false: --ram-index), brings them
    /// up to date and saves what changed. If the update fails, the saved indexes are still used;
    /// with nothing usable the embedding server is stopped.
    pub fn open(root: &Path, system_dir: &Path, docs: Docs, server: Server, persist: bool) -> Result<Rag, String> {
        let Docs { model, files, vault, user_docs, library } = docs;
        let usable = |i: Option<Index>| i.filter(|i| i.matches(&model)).unwrap_or_else(|| Index::new(&model));
        let index = usable((persist && user_docs).then(|| load(system_dir, vault.as_ref())).flatten());
        let lib = usable(load_library(system_dir));
        let shelf = match ivf::Shelf::present(system_dir).then(|| ivf::Shelf::open(&ivf::dir(system_dir), &model)) {
            None => None,
            Some(Ok(s)) => Some(s),
            Some(Err(why)) => {
                println!("  [WARNING] Library on disk: off ({why}).");
                None
            }
        };
        let mut rag = Rag { server, model, index, library: lib, root: root.into(), system_dir: system_dir.into(), persist, vault, user_docs, shelf, reranker: None };
        match rag.refresh(files, library) {
            Ok(_) => Ok(rag),
            Err(e) if !rag.index.chunks.is_empty() || !rag.library.chunks.is_empty() || rag.shelf.is_some() => {
                println!("\n  [WARNING] Could not index new or changed documents ({e}); using the saved index. /reindex tries again.");
                Ok(rag)
            }
            Err(e) => {
                let _ = rag.server.child.kill();
                Err(e)
            }
        }
    }

    /// `/reindex` (and launch): embeds new and changed files from `files` (the user's; ignored
    /// unless `user_docs`) and `library`. Returns whether anything changed. On failure the
    /// previous index stays in use.
    fn refresh(&mut self, files: Vec<FileEntry>, library: Vec<FileEntry>) -> Result<bool, String> {
        let lib = self.refresh_library(library);
        let user = if self.user_docs { self.refresh_user(files) } else { Ok(false) };
        Ok(lib? | user?)
    }

    fn refresh_library(&mut self, files: Vec<FileEntry>) -> Result<bool, String> {
        let dir = library_dir(&self.system_dir);
        let mut read = |rel: &str| fs::read(dir.join(rel)).map(Zeroizing::new);
        let Some(index) = update(&self.model, files, &self.server, &self.library, &mut read)? else { return Ok(false) };
        self.library = index;
        if self.persist {
            if let Err(e) = save_library(&self.system_dir, &self.library) {
                println!("  [WARNING] Could not save the library index ({e}); it will be rebuilt next launch.");
            }
        }
        Ok(true)
    }

    fn refresh_user(&mut self, files: Vec<FileEntry>) -> Result<bool, String> {
        let data = data_dir(&self.root);
        let vault = &self.vault;
        let mut read = |rel: &str| match vault {
            Some(v) => v.read(rel),
            None => fs::read(data.join(rel)).map(Zeroizing::new),
        };
        let updated = update(&self.model, files, &self.server, &self.index, &mut read);
        let Some(index) = updated? else { return Ok(false) };
        self.index = index;
        if self.persist {
            // An emptied data/ deletes the saved copy, same rule as at launch.
            let saved = if self.index.files.is_empty() {
                forget(&self.system_dir).map(drop)
            } else {
                save(&self.system_dir, &self.index, self.vault.as_ref())
            };
            if let Err(e) = saved {
                println!("  [WARNING] Could not save the RAG index ({e}); it will be rebuilt next launch.");
            }
        }
        Ok(true)
    }

    /// `/reindex`: rescans data/ and the library without restarting.
    /// With encryption on, new files in data/ are vaulted first.
    pub fn reindex(&mut self) -> Result<bool, String> {
        let data = data_dir(&self.root);
        let files = match (&self.vault, self.user_docs) {
            (_, false) => {
                if !scan(&data).is_empty() {
                    println!("  Your documents in data/ weren't turned on this launch; restart facts to add them.");
                }
                vec![]
            }
            (Some(v), true) => {
                for w in v.absorb(&data) {
                    println!("  [WARNING] {w}");
                }
                v.scan()
            }
            (None, true) => scan(&data),
        };
        self.refresh(files, library_scan(&self.system_dir))
    }

    pub fn status(&self) -> String {
        let count = |i: &Index| (i.chunks.len(), i.chunks.iter().map(|c| c.file).collect::<std::collections::HashSet<_>>().len());
        let place = match (self.persist, self.vault.is_some()) {
            (true, true) => "stored encrypted on this drive",
            (true, false) => "stored on this drive",
            (false, _) => "in memory only, not saved",
        };
        let mut lines = vec![];
        if self.user_docs {
            let (chunks, files) = count(&self.index);
            lines.push(format!("RAG index: {chunks} chunks from {files} files ({place})"));
        }
        if !self.library.files.is_empty() {
            let (chunks, files) = count(&self.library);
            lines.push(format!("Library: {chunks} chunks from {files} files (built in)"));
        }
        if let Some(s) = &self.shelf {
            lines.push(format!("Library on disk: {} chunks from {} sources (built in)", s.meta.chunks, s.meta.sources.len()));
        }
        if let Some(r) = &self.reranker {
            lines.push(format!("Reranker: {} ({})", r.name, r.device.label()));
        }
        let (dir, place) = if self.vault.is_some() { ("", " in the vault") } else { ("data/", "") };
        for (f, why) in &self.index.skipped {
            lines.push(format!("[WARNING] Skipped {dir}{}{place}: {why}", self.index.files[*f as usize].path));
        }
        for (f, why) in &self.library.skipped {
            lines.push(format!("[WARNING] Skipped library/{}: {why}", self.library.files[*f as usize].path));
        }
        lines.join("\n  ")
    }

    /// Best excerpts for a question from the user's index, the library and the library on disk,
    /// best first. With the previous question, it also searches for both together, so a follow-up
    /// ("what if I have no match?") finds the topic it follows up on; the best of both searches win.
    /// `dose`: a medicine-dose question (exercises dropped, medical references first).
    pub fn search(&self, question: &str, previous: Option<&str>, dose: bool) -> Result<Vec<Hit>, String> {
        // Keep the text within the model's input limit.
        let max = self.model.target_tokens() * CHARS_PER_TOKEN;
        let clip = |s: &str| -> String {
            let mut end = s.len().min(max);
            while !s.is_char_boundary(end) {
                end -= 1;
            }
            format!("{}{}", self.model.query_prefix(), &s[..end])
        };
        let (question, previous) = (expand_brands(question), previous.filter(|p| !p.trim().is_empty()).map(expand_brands));
        let (question, previous) = (question.as_str(), previous.as_deref());
        let mut texts = vec![clip(question)];
        if let Some(p) = previous {
            texts.push(clip(&format!("{question}\n{p}")));
        }
        // With the reranker, more candidates: it picks the best and drops the unrelated.
        let rr = self.reranker.as_ref().filter(|r| r.on());
        let k = match rr {
            Some(r) if r.device == crate::picker::Device::Gpu => RERANK_CANDIDATES_GPU,
            Some(_) => RERANK_CANDIDATES_CPU,
            None => TOP_K,
        };
        let min = min_score();
        let mut hits = vec![];
        for q in embed(&self.server, &texts)? {
            hits.extend(self.search_one(&q, min, k));
        }
        hits.sort_by(|a, b| b.score.total_cmp(&a.score));
        let mut hits = dedupe(hits);
        if let Some(r) = rr {
            let gpu = r.device == crate::picker::Device::Gpu;
            if !gpu {
                hits.truncate(RERANK_CANDIDATES_CPU); // ~0.4 s per excerpt on a fast desktop CPU
            }
            let docs: Vec<String> = hits.iter().map(|h| h.text.clone()).collect();
            // On a GPU: the question alone, and with the previous one for a follow-up; an excerpt
            // counts by whichever reading it answers better. On a CPU, one pass with both.
            let both = previous.map(|p| format!("{p}\n{question}"));
            let queries: Vec<String> = match (gpu, both) {
                (true, Some(b)) => vec![question.to_string(), b],
                (false, Some(b)) => vec![b],
                (_, None) => vec![question.to_string()],
            };
            let mut best: Option<Vec<f32>> = None;
            for q in queries {
                let Some(s) = r.scores(&q, &docs) else { break };
                best = Some(match best {
                    None => s,
                    Some(b) => b.iter().zip(&s).map(|(a, b)| a.max(*b)).collect(),
                });
            }
            if let Some(scores) = best {
                for (h, s) in hits.iter_mut().zip(scores) {
                    h.relevance = Some(s);
                }
                let cut = crate::rerank::min_relevance();
                hits.retain(|h| h.relevance.is_some_and(|s| s >= cut));
                hits.sort_by(|a, b| b.relevance.unwrap_or(0.0).total_cmp(&a.relevance.unwrap_or(0.0)));
            }
        }
        if dose {
            // Textbook exercises dose made-up patients ("Aidan, 4, 22 pounds"): never a source for
            // a real dose. Medical references (and the user's own documents) go first when they're
            // a fair match; the rest keep their order behind them.
            hits.retain(|h| !is_exercise(&h.label, &h.text));
            hits.sort_by_key(|h| !(is_medical_reference(&h.label) && h.relevance.is_none_or(|r| r >= 0.1)));
        }
        hits.truncate(TOP_K);
        Ok(hits)
    }

    /// Stops the embedding engine and the reranker.
    pub fn stop(&mut self) {
        let mut servers = vec![&mut self.server];
        servers.extend(self.reranker.as_mut().map(|r| &mut r.server));
        for s in servers {
            let _ = s.child.kill();
            let _ = s.child.wait();
        }
    }

    /// The source names behind the library, for /library: built-in files, then the library on disk.
    pub fn library_sources(&self) -> Vec<String> {
        let mut out: Vec<String> = self.library.files.iter().map(|f| format!("library/{}", f.path)).collect();
        if let Some(s) = &self.shelf {
            // A source of loose PDFs is cited by file name (library/...), so name it that way.
            out.extend(s.meta.sources.iter().map(|src| if src.pdf { "PDF documents (cited as library/...)".to_string() } else { src.title.clone() }));
        }
        out
    }

    /// The user's document count and the library chunk count, for /library.
    pub fn counts(&self) -> (usize, u64) {
        let files = self.index.chunks.iter().map(|c| c.file).collect::<std::collections::HashSet<_>>().len();
        (files, self.library.chunks.len() as u64 + self.shelf.as_ref().map_or(0, |s| s.meta.chunks))
    }

    /// Best excerpts for one query vector, best first.
    fn search_one(&self, q: &[f32], min: f32, k: usize) -> Vec<Hit> {
        let mut hits: Vec<Hit> = best(&self.index, &self.library, self.model.dim, q, min)
            .into_iter()
            .map(|(c, score)| {
                let (index, i, _) = locate(&self.index, &self.library, c);
                Hit { score, relevance: None, label: label(&self.index, &self.library, c), text: index.chunks[i].text.clone() }
            })
            .collect();
        if let Some(shelf) = &self.shelf {
            let found = shelf.search(q, k, min).and_then(|ids| {
                ids.into_iter()
                    .map(|(id, score)| shelf.chunk(id).map(|r| Hit { score, relevance: None, label: shelf.label(&r), text: r.text }))
                    .collect::<std::io::Result<Vec<Hit>>>()
            });
            match found {
                Ok(h) => hits.extend(h),
                // A drive pulled out or a damaged file: the other documents still answer.
                Err(e) => println!("  [WARNING] The library on disk could not be read ({e})."),
            }
        }
        hits
    }

    /// The user message for this turn: tagged excerpts, then the question.
    pub fn prompt(&self, question: &str, hits: &[Hit]) -> String {
        // Search always returns its best matches, so some excerpts are off topic: the model is told
        // to skip them silently instead of describing them.
        // The question comes first as well as last: after a few turns on one topic, a small model
        // (Qwen3.5-4B) answered the old topic when the new question only followed ~5,000
        // characters of excerpts.
        let mut s = format!(
            "New question: {question}\n\nExcerpts from documents that may help are below. Use the ones that answer the new question and cite them by their tags, like [1], at the end of each sentence that uses them. Ignore excerpts that don't help, and don't mention or describe them. If none of them answer it, answer from general knowledge without citations.\n\n",
        );
        for (n, h) in hits.iter().enumerate() {
            s.push_str(&format!("[{}] {}\n{}\n\n", n + 1, h.label, h.text));
        }
        s.push_str(&format!("Answer this new question: {question}"));
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dose_sources_skip_exercises_and_prefer_references() {
        assert!(is_exercise("Mathematics LibreTexts: 8.7: Quantway Core 3.1 Workforce (Health Care) - Student Lesson § Using a Dosage Chart", ""));
        assert!(is_exercise("Medicine LibreTexts: 5.11: Weight-Based Calculations", ""));
        assert!(is_exercise("Medicine LibreTexts: 5.12: Safe Dosage Range", "Calculate the acceptable dosage range for Declan."));
        assert!(is_exercise("Medicine LibreTexts: 41.3.0: Chapter 1 § Case Study", ""));
        assert!(!is_exercise("library/en_wtnd_2025_gp.pdf p.42-43", "children 3 to 7 years: 250 mg") && !is_exercise("Wikipedia: Paracetamol § Dosage", "calculated by weight"));
        assert!(!is_exercise("Medicine LibreTexts: Analgesics", "Acetaminophen relieves pain and fever."));
        assert!(is_medical_reference("library/en_wtnd_2025_gp.pdf p.42-43"));
        assert!(is_medical_reference("Medical Library: files/First Aid and Medicine (11).pdf p.426"));
        assert!(is_medical_reference("MDWiki Medical Encyclopedia: Paracetamol"));
        assert!(is_medical_reference("notes/kids.md"), "the user's own documents");
        assert!(!is_medical_reference("Wikipedia: Tylenol § Advertising"));
    }

    #[test]
    fn brand_names_get_their_generic_name() {
        assert_eq!(expand_brands("how much Tylenol can I give?"), "how much Tylenol (acetaminophen, paracetamol) can I give?");
        assert_eq!(expand_brands("children's tylenol"), "children's tylenol (acetaminophen, paracetamol)");
        assert_eq!(expand_brands("advil's dose"), "advil's (ibuprofen) dose");
        assert_eq!(expand_brands("tylenolx and stums"), "tylenolx and stums", "whole words only");
        assert_eq!(expand_brands(""), "");
    }

    #[test]
    fn duplicate_excerpts_are_dropped() {
        let hit = |label: &str, text: &str| Hit { score: 0.7, relevance: None, label: label.into(), text: text.into() };
        let hits = vec![
            hit("Wikipedia: Aspirin", "# Aspirin\n## Dose\nTake  one\ntablet."),
            hit("MDWiki: Aspirin", "# Aspirin\n## Dose\nTake one tablet."),
            hit("Maths: 7.7E", "# 7.7E: Exercises\n## Example 41\nSolve q/2 = 4."),
            hit("Maths: 2.6E", "# 2.6E: Exercises\n## Example 41\nSolve q/2 = 4."),
            hit("Wikipedia: Aspirin", "# Aspirin\n## History\nFirst made in 1897."),
            hit("notes.md", "# my own heading\nTake two tablets."),
        ];
        let labels: Vec<String> = dedupe(hits).into_iter().map(|h| h.label).collect();
        assert_eq!(labels, ["Wikipedia: Aspirin", "Maths: 7.7E", "Wikipedia: Aspirin", "notes.md"]);
    }

    fn words(n: usize) -> String {
        (0..n).map(|i| format!("w{i}")).collect::<Vec<_>>().join(" ")
    }

    #[test]
    fn short_text_is_one_chunk() {
        assert_eq!(chunk_text("  hello world \n", 100, 10), vec![(2, "hello world")]);
        assert!(chunk_text("   \n\n ", 100, 10).is_empty());
        assert!(chunk_text("", 100, 10).is_empty());
    }

    #[test]
    fn chunks_fit_overlap_and_cover_everything() {
        let text = format!("# Intro\n{}\n\n{}\n\n# Next\n{}\n", words(80), words(300), words(40));
        let chunks = chunk_text(&text, 400, 40);
        assert!(chunks.len() > 3);
        for (off, c) in &chunks {
            assert!(c.len() <= 400, "{} bytes", c.len());
            assert_eq!(&text[*off..off + c.len()], *c);
        }
        for pair in chunks.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            assert!(b.0 > a.0, "chunks move forward");
            let a_end = a.0 + a.1.len();
            // Overlap, except where a chunk ends on a paragraph/heading break.
            assert!(b.0 < a_end || text[a_end..b.0].trim().is_empty());
        }
        for w in text.split_whitespace() {
            assert!(chunks.iter().any(|(_, c)| c.split_whitespace().any(|x| x == w)), "{w} lost");
        }
        assert!(chunks.iter().any(|(_, c)| c.starts_with("# Next")), "heading starts a chunk");
    }

    #[test]
    fn long_word_and_unicode_split_safely() {
        let text = "Ã©".repeat(300) + " " + &"x".repeat(500);
        let chunks = chunk_text(&text, 101, 10);
        assert!(chunks.iter().all(|(_, c)| c.len() <= 101 && !c.is_empty()));
        assert_eq!(chunks.iter().map(|(_, c)| c.matches('x').count()).max(), Some(101));
    }

    #[test]
    fn oversized_chunks_split_by_token_count() {
        let text = words(100);
        let mut out = vec![];
        let mut count = |t: &str| Ok(t.split_whitespace().count());
        fit_tokens(7, &text, 30, &mut count, &mut out).unwrap();
        assert!(out.len() >= 4);
        assert!(out.iter().all(|(_, t)| t.split_whitespace().count() <= 30));
        assert_eq!(out.iter().map(|(_, t)| t.split_whitespace().count()).sum::<usize>(), 100);
        assert_eq!(&text[out[1].0 - 7..out[1].0 - 7 + out[1].1.len()], out[1].1);
    }

    #[test]
    fn scoring_picks_best_above_minimum() {
        let mut rows = vec![1.0, 0.0, 0.6, 0.8, 0.0, 1.0, -1.0, 0.0];
        rows.as_chunks_mut::<2>().0.iter_mut().for_each(|r| normalise(r));
        let hits = top_k(&rows, 2, &[1.0, 0.0], 2, 0.5);
        assert_eq!(hits.iter().map(|h| h.0).collect::<Vec<_>>(), vec![0, 1]);
        assert!((hits[1].1 - 0.6).abs() < 1e-6);
        assert!(top_k(&rows, 2, &[0.0, -1.0], 5, 0.5).is_empty());
    }

    #[test]
    fn manifest_diff() {
        let f = |p: &str, size, mtime| FileEntry { path: p.into(), size, mtime };
        let old = [f("a.md", 10, 1), f("b.txt", 20, 2), f("gone.md", 5, 5)];
        let now = [f("a.md", 10, 1), f("b.txt", 21, 3), f("new/c.md", 7, 7)];
        assert_eq!(diff(&old, &now), (vec![0], vec![1, 2]));
        assert_eq!(diff(&[], &now), (vec![], vec![0, 1, 2]));
    }

    #[test]
    fn finds_cited_tags() {
        assert_eq!(cited("Paris [2] is big [1][2]. See [7] and [x].", 5), vec![2, 1]);
        assert!(cited("no tags", 5).is_empty());
    }

    #[test]
    fn index_round_trips_and_detects_model_change() {
        let m = EmbedModel { path: "x".into(), name: "bge.gguf".into(), bytes: 9, ctx: 512, dim: 2 };
        let mut i = Index::new(&m);
        i.vectors = vec![0.5, 0.5];
        let back: Index = bincode::deserialize(&bincode::serialize(&i).unwrap()).unwrap();
        assert!(back.matches(&m) && back.vector(0) == [0.5, 0.5]);
        assert!(!back.matches(&EmbedModel { bytes: 10, ..m }));
    }

    /// A minimal valid PDF with one page per entry (Helvetica text; an empty entry = a page with no
    /// text, like a scan).
    fn make_pdf(pages: &[&str]) -> Vec<u8> {
        let n = pages.len();
        let kids: Vec<String> = (0..n).map(|i| format!("{} 0 R", 4 + 2 * i)).collect();
        let mut objs = vec![
            "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
            format!("<< /Type /Pages /Kids [{}] /Count {n} >>", kids.join(" ")),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".to_string(),
        ];
        for (i, text) in pages.iter().enumerate() {
            let stream = if text.is_empty() { String::new() } else { format!("BT /F1 12 Tf 72 720 Td ({text}) Tj ET") };
            objs.push(format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents {} 0 R >>",
                5 + 2 * i
            ));
            objs.push(format!("<< /Length {} >>\nstream\n{stream}\nendstream", stream.len()));
        }
        let mut out = b"%PDF-1.4\n".to_vec();
        let mut offsets = vec![];
        for (i, o) in objs.iter().enumerate() {
            offsets.push(out.len());
            out.extend(format!("{} 0 obj\n{o}\nendobj\n", i + 1).bytes());
        }
        let xref = out.len();
        out.extend(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).bytes());
        for off in offsets {
            out.extend(format!("{off:010} 00000 n \n").bytes());
        }
        out.extend(format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", objs.len() + 1).bytes());
        out
    }

    #[test]
    fn text_files_in_other_encodings() {
        assert_eq!(decode_text("Zoë – “ok”".as_bytes()), "Zoë – “ok”");
        assert_eq!(decode_text(b"\xEF\xBB\xBFbom"), "bom");
        assert_eq!(decode_text(b"Zo\xEB \x96 \x93ok\x94 \x80"), "Zoë – “ok” €", "Windows-1252");
        let le: Vec<u8> = [0xFF, 0xFE].into_iter().chain("Zoë".encode_utf16().flat_map(u16::to_le_bytes)).collect();
        let be: Vec<u8> = [0xFE, 0xFF].into_iter().chain("Zoë".encode_utf16().flat_map(u16::to_be_bytes)).collect();
        assert_eq!((decode_text(&le), decode_text(&be)), ("Zoë".into(), "Zoë".into()));
    }

    #[test]
    fn stuck_child_is_killed() {
        let mut cmd = std::process::Command::new(if cfg!(windows) { "ping" } else { "sleep" });
        cmd.args(if cfg!(windows) { &["-n", "30", "127.0.0.1"][..] } else { &["30"][..] });
        let start = std::time::Instant::now();
        let r = run_with_timeout(cmd, Zeroizing::new(vec![]), std::time::Duration::from_secs(1));
        assert!(r.unwrap_err().contains("still not done"));
        assert!(start.elapsed() < std::time::Duration::from_secs(10), "killed, not waited for");

        let mut cat = std::process::Command::new(if cfg!(windows) { "findstr" } else { "cat" });
        if cfg!(windows) {
            cat.arg("^");
        }
        let out = run_with_timeout(cat, Zeroizing::new(b"piped".to_vec()), std::time::Duration::from_secs(10)).unwrap();
        assert_eq!(out.trim(), "piped");
    }

    #[test]
    fn pdf_text_keeps_page_numbers() {
        let dir = std::env::temp_dir().join(format!("facts-pdf-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let pdf = dir.join("Report.PDF");
        fs::write(&pdf, make_pdf(&["Zephyr starts in March.", "", "The budget is 42 krone."])).unwrap();
        let pages = read_text(&pdf.to_string_lossy(), Zeroizing::new(fs::read(&pdf).unwrap())).unwrap();
        assert_eq!(pages.iter().map(|p| p.0).collect::<Vec<_>>(), vec![1, 3], "empty page 2 dropped");
        assert!(pages[0].1.contains("Zephyr starts in March"), "{:?}", pages[0].1);
        assert!(pages[1].1.contains("42 krone"));

        fs::write(&pdf, make_pdf(&["", ""])).unwrap();
        assert!(read_text(&pdf.to_string_lossy(), Zeroizing::new(fs::read(&pdf).unwrap())).unwrap_err().contains("no text"));
        fs::write(&pdf, b"%PDF-1.4 this is not really a pdf").unwrap();
        assert!(read_text(&pdf.to_string_lossy(), Zeroizing::new(fs::read(&pdf).unwrap())).unwrap_err().contains("could not read"));

        let txt = dir.join("a.txt");
        fs::write(&txt, "plain").unwrap();
        assert_eq!(read_text(&txt.to_string_lossy(), Zeroizing::new(fs::read(&txt).unwrap())).unwrap(), vec![(0, "plain".to_string())]);
        let found: Vec<String> = scan(&dir).into_iter().map(|f| f.path).collect();
        assert_eq!(found, vec!["Report.PDF", "a.txt"]);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn rejects_files_that_are_not_embedding_models() {
        let dir = std::env::temp_dir().join(format!("facts-test-{}", std::process::id()));
        let embed = dir.join("embed");
        fs::create_dir_all(&embed).unwrap();
        fs::write(embed.join("junk.gguf"), b"not a model").unwrap();
        assert!(find_model(&dir).is_err());
        fs::write(embed.join("bge-small-en-v1.5-q8_0.gguf"), crate::model_header::tests::fake_embed_header()).unwrap();
        let m = find_model(&dir).unwrap();
        assert_eq!((m.ctx, m.dim), (512, 384));
        let _ = fs::remove_dir_all(dir);
    }
    #[test]
    fn encrypted_index_round_trips() {
        let sys = crate::vault::tests::test_dir("index");
        let v = crate::vault::tests::quick(&sys, "pw");
        let m = EmbedModel { path: "x".into(), name: "bge.gguf".into(), bytes: 9, ctx: 512, dim: 2 };
        let mut i = Index::new(&m);
        i.vectors = vec![0.5, 0.5];
        i.chunks.push(Chunk { file: 0, page: 0, offset: 0, text: "zebra-secret-77".into() });
        fs::create_dir_all(rag_dir(&sys)).unwrap();
        fs::write(index_path(&sys), b"old plain index").unwrap();
        save(&sys, &i, Some(&v)).unwrap();
        assert!(!index_path(&sys).exists(), "the unencrypted index is removed");
        let raw = fs::read(index_age_path(&sys)).unwrap();
        assert!(raw.starts_with(b"age-encryption.org/v1"));
        assert!(!raw.windows(15).any(|w| w == b"zebra-secret-77"));
        let back = load(&sys, Some(&v)).unwrap();
        assert!(back.matches(&m) && back.chunks[0].text == "zebra-secret-77");
        assert!(load(&sys, None).is_none());
        let _ = fs::remove_dir_all(sys);
    }

    #[test]
    fn remap_follows_moved_documents() {
        let f = |p: &str, size, mtime| FileEntry { path: p.into(), size, mtime };
        let m = EmbedModel { path: "x".into(), name: "bge.gguf".into(), bytes: 9, ctx: 512, dim: 2 };
        let mut i = Index::new(&m);
        i.files = vec![f("a.md", 10, 1), f("b.md", 20, 2)];
        // b.md changed after it was indexed, so it must not be marked as up to date.
        let moved = |old: &str, e| (old.to_string(), e);
        remap(&mut i, &[f("a.md", 10, 1), f("b.md", 21, 3)], &[moved("a.md", f("a.md", 99, 9)), moved("b.md", f("b.md", 98, 9))]);
        assert_eq!(i.files, vec![f("a.md", 99, 9), f("b.md", 20, 2)]);
        // A document that came back under a new name keeps its chunks under that name.
        remap(&mut i, &[f("a.md", 99, 9)], &[moved("a.md", f("a (from vault).md", 5, 5))]);
        assert_eq!(i.files[0], f("a (from vault).md", 5, 5));
    }

    fn tiny_model() -> EmbedModel {
        EmbedModel { path: "x".into(), name: "bge.gguf".into(), bytes: 9, ctx: 512, dim: 1 }
    }

    fn chunk(file: u32, text: &str) -> Chunk {
        Chunk { file, page: 0, offset: 0, text: text.into() }
    }

    #[test]
    fn reads_are_retried_and_unread_files_come_back() {
        let wait = std::time::Duration::ZERO;
        let mut fails = 2;
        let mut flaky = |_: &str| {
            if fails > 0 {
                fails -= 1;
                Err(io::Error::other("locked"))
            } else {
                Ok(Zeroizing::new(b"ok".to_vec()))
            }
        };
        assert_eq!(*read_retrying(&mut flaky, "a.md", 3, wait).unwrap(), b"ok", "third try works");
        let mut calls = 0;
        let mut broken = |_: &str| {
            calls += 1;
            Err(io::Error::other("gone"))
        };
        assert!(read_retrying(&mut broken, "a.md", 3, wait).is_err());
        assert_eq!(calls, 4, "one try plus three retries");
        // A file saved as not read is new again at the next launch.
        let f = FileEntry { path: "a.md".into(), size: 5, mtime: 1 };
        let saved = FileEntry { size: NOT_READ, ..f.clone() };
        assert_eq!(diff(&[saved], &[f]), (vec![], vec![0]));
    }

    #[test]
    fn unchanged_files_keep_their_chunks_renumbered() {
        let f = |p: &str, size| FileEntry { path: p.into(), size, mtime: 1 };
        let mut old = Index::new(&tiny_model());
        old.files = vec![f("a.md", 1), f("b.md", 2), f("c.md", 3)];
        // Chunks not grouped by file, like an index after a /reindex.
        old.chunks = vec![chunk(2, "c1"), chunk(0, "a1"), chunk(2, "c2"), chunk(1, "b1")];
        old.vectors = vec![3.0, 1.0, 3.5, 2.0];
        old.skipped = vec![(1, "scan".into())];
        let now = [f("b.md", 2), f("new.md", 9), f("c.md", 3)]; // a removed, new added
        let (keep, fresh) = diff(&old.files, &now);
        let i = carry_over(&tiny_model(), &now, &old, &keep, &fresh);
        let got: Vec<(u32, &str, f32)> = i.chunks.iter().zip(&i.vectors).map(|(c, v)| (c.file, c.text.as_str(), *v)).collect();
        assert_eq!(got, vec![(0, "b1", 2.0), (2, "c1", 3.0), (2, "c2", 3.5)]);
        assert_eq!(i.skipped, vec![(0, "scan".to_string())]);
    }

    #[test]
    fn encrypt_then_decrypt_keeps_documents_and_index() {
        let root = crate::vault::tests::test_dir("cmds");
        let (sys, data) = (root.join(".system"), root.join("data"));
        fs::create_dir_all(data.join("sub")).unwrap();
        for (p, t) in [("a.md", "alpha"), ("sub/b.txt", "beta"), ("c.md", "gamma")] {
            fs::write(data.join(p), t).unwrap();
        }
        let mut index = Index::new(&tiny_model());
        index.files = scan(&data);
        index.chunks = vec![chunk(0, "alpha"), chunk(1, "gamma"), chunk(2, "beta")];
        index.vectors = vec![1.0, 1.0, 1.0];
        save(&sys, &index, None).unwrap();

        let v = crate::vault::tests::quick(&sys, "pw");
        encrypt_with(&root, &sys, v).unwrap();
        assert!(scan(&data).is_empty(), "data/ moved into the vault");
        assert!(!index_path(&sys).exists() && index_age_path(&sys).exists(), "only the encrypted index");
        let v = Vault::unlock(&sys, "pw".to_string().into()).unwrap();
        let enc = load(&sys, Some(&v)).unwrap();
        assert_eq!(enc.files, v.scan(), "index points at the vaulted files: nothing re-embedded");

        // Damage c.md in the vault. Saying no keeps encryption on.
        fs::write(dir_of(&sys).join("c.md.age"), b"bad sector").unwrap();
        let mut asked = vec![];
        let no = decrypt_with(&root, &sys, v, &mut |u| {
            asked = u.to_vec();
            false
        });
        assert!(no.is_err() && vault::is_on(&sys));
        assert_eq!(asked, vec!["c.md"]);

        let v = Vault::unlock(&sys, "pw".to_string().into()).unwrap();
        let msg = decrypt_with(&root, &sys, v, &mut |_| true).unwrap();
        assert!(msg.contains("2 document(s) are back"), "{msg}");
        assert!(!vault::is_on(&sys) && !index_age_path(&sys).exists());
        assert_eq!(fs::read_to_string(data.join("sub/b.txt")).unwrap(), "beta");
        assert!(data.join(vault::UNREADABLE).join("c.md.age").exists());
        let plain = load(&sys, None).unwrap();
        let now = scan(&data);
        for f in ["a.md", "sub/b.txt"] {
            let entry = plain.files.iter().find(|e| e.path == f).unwrap();
            assert_eq!(Some(entry), now.iter().find(|e| e.path == f), "{f} matches data/: nothing re-embedded");
        }
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn empty_data_deletes_the_saved_index_except_on_ram_index() {
        let root = crate::vault::tests::test_dir("plan");
        let sys = root.join(".system");
        let saved = || {
            save(&sys, &Index::new(&tiny_model()), None).unwrap();
        };
        saved();
        assert!(matches!(plan(&root, &sys, 16.0, true), Plan::Off(_)));
        assert!(index_path(&sys).exists(), "--ram-index never deletes");
        assert!(matches!(plan(&root, &sys, 16.0, false), Plan::Off(_)));
        assert!(!rag_dir(&sys).exists(), "no documents: the saved copy goes");

        // With a vaulted document, data/ being empty doesn't mean the documents are gone.
        saved();
        let v = crate::vault::tests::quick(&sys, "pw");
        fs::write(data_dir(&root).join("a.md"), "alpha").unwrap();
        assert!(v.absorb(&data_dir(&root)).is_empty());
        // ram_gb 0 stops plan() before any question is asked.
        assert!(matches!(plan(&root, &sys, 0.0, false), Plan::Off(why) if why.contains("8 GB")));
        assert!(index_path(&sys).exists(), "vaulted documents keep the index");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn library_hits_merge_with_the_users_and_are_labelled() {
        let m = EmbedModel { dim: 2, ..tiny_model() };
        let f = |p: &str| FileEntry { path: p.into(), size: 1, mtime: 0 };
        let mut user = Index::new(&m);
        user.files = vec![f("notes.md")];
        user.chunks = vec![chunk(0, "mine"), chunk(0, "unrelated")];
        user.vectors = vec![0.8, 0.6, 0.0, 1.0];
        let mut lib = Index::new(&m);
        lib.files = vec![f("guide.pdf")];
        lib.chunks = vec![Chunk { page: 3, ..chunk(0, "theirs") }];
        lib.vectors = vec![1.0, 0.0];
        let hits = best(&user, &lib, 2, &[1.0, 0.0], MIN_SCORE);
        assert_eq!(hits.iter().map(|h| h.0).collect::<Vec<_>>(), vec![2, 0], "library first (better score), unrelated dropped");
        assert_eq!(label(&user, &lib, 2), "library/guide.pdf p.3");
        assert_eq!(label(&user, &lib, 0), "notes.md");
        assert_eq!(locate(&user, &lib, 2).0.chunks[0].text, "theirs");
        // No user documents: library chunks are numbered from 0.
        let none = Index::new(&m);
        assert_eq!(best(&none, &lib, 2, &[1.0, 0.0], MIN_SCORE), vec![(0, 1.0)]);
        assert_eq!(label(&none, &lib, 0), "library/guide.pdf p.3");
    }

    #[test]
    fn library_is_separate_from_the_users_documents() {
        let root = crate::vault::tests::test_dir("library");
        let sys = root.join(".system");
        let lib = library_dir(&sys);
        fs::create_dir_all(lib.join("manuals")).unwrap();
        fs::write(lib.join("manuals/pump.md"), "pump").unwrap();
        fs::create_dir_all(sys.join("embed")).unwrap();
        fs::write(sys.join("embed/bge-small-en-v1.5-q8_0.gguf"), crate::model_header::tests::fake_embed_header()).unwrap();

        // The library index is saved next to the documents but never scanned as one.
        let mut index = Index::new(&tiny_model());
        index.files = library_scan(&sys);
        save_library(&sys, &index).unwrap();
        assert!(library_index_path(&sys).exists());
        assert_eq!(library_scan(&sys), vec![FileEntry { path: "manuals/pump.md".into(), size: 4, mtime: 0 }], "mtime left out");
        assert_eq!(load_library(&sys).unwrap().files, index.files);

        // An empty data/ still runs RAG on the library, without consent, and never offers a vault.
        match plan(&root, &sys, 16.0, false) {
            Plan::On(d) => assert!(!d.user_docs && d.files.is_empty() && d.vault.is_none() && d.library.len() == 1),
            Plan::Off(why) => panic!("RAG off: {why}"),
        }
        // --forget and encryption leave the library alone.
        save(&sys, &Index::new(&tiny_model()), None).unwrap();
        assert!(forget(&sys).unwrap());
        fs::write(data_dir(&root).join("mine.md"), "mine").unwrap();
        encrypt_with(&root, &sys, crate::vault::tests::quick(&sys, "pw")).unwrap();
        assert!(lib.join("manuals/pump.md").exists() && library_index_path(&sys).exists());
        let v = Vault::unlock(&sys, "pw".to_string().into()).unwrap();
        assert_eq!(v.scan().iter().map(|f| f.path.as_str()).collect::<Vec<_>>(), vec!["mine.md"], "only the user's file is vaulted");

        // Removing every library document deletes its index.
        save_library(&sys, &Index::new(&tiny_model())).unwrap();
        assert!(!library_index_path(&sys).exists());
        let _ = fs::remove_dir_all(root);
    }

    fn dir_of(sys: &Path) -> PathBuf {
        sys.join("vault")
    }

    /// Every file under `dir` modified since `since` (bounded size), for leak checks.
    fn recent_files(dir: &Path, since: std::time::SystemTime, out: &mut Vec<PathBuf>) {
        for e in fs::read_dir(dir).into_iter().flatten().flatten() {
            let Ok(meta) = e.metadata() else { continue };
            if meta.is_dir() {
                recent_files(&e.path(), since, out);
            } else if meta.len() < 50 << 20 && meta.modified().is_ok_and(|t| t >= since) {
                out.push(e.path());
            }
        }
    }

    #[test]
    fn nothing_decrypted_lands_on_disk() {
        let start = std::time::SystemTime::now() - std::time::Duration::from_secs(2);
        let root = crate::vault::tests::test_dir("leak");
        let (sys, data) = (root.join(".system"), root.join("data"));
        fs::create_dir_all(&data).unwrap();
        let marker = &format!("quokka-{}-marker", std::process::id()); // built at run time: the test binary itself must not match
        fs::write(data.join("note.md"), format!("The code is {marker}.")).unwrap();
        fs::write(data.join("r.pdf"), make_pdf(&[marker])).unwrap();
        let v = crate::vault::tests::quick(&sys, "pw");
        assert!(v.absorb(&data).is_empty());
        // Read and parse both documents from the vault, then save and reload the index.
        let mut index = Index::new(&EmbedModel { path: "x".into(), name: "m".into(), bytes: 1, ctx: 512, dim: 1 });
        for f in v.scan() {
            for (page, text) in read_text(&f.path, v.read(&f.path).unwrap()).unwrap() {
                assert!(text.contains(marker));
                index.chunks.push(Chunk { file: 0, page, offset: 0, text });
            }
        }
        index.files = v.scan();
        save(&sys, &index, Some(&v)).unwrap();
        assert_eq!(load(&sys, Some(&v)).unwrap().chunks.len(), 2);

        let mut files = vec![];
        recent_files(&root, start, &mut files);
        recent_files(&std::env::temp_dir(), start, &mut files);
        files.sort();
        files.dedup();
        for p in files {
            // Other tests running in parallel write their own files; only our marker matters.
            let Ok(bytes) = fs::read(&p) else { continue };
            assert!(!bytes.windows(marker.len()).any(|w| w == marker.as_bytes()), "plaintext in {}", p.display());
        }
        let _ = fs::remove_dir_all(root);
    }
}
