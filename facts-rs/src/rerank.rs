//! Reranker: a small cross-encoder (bge-reranker-v2-m3) that reads the question and each candidate
//! excerpt together and scores how well the excerpt answers it. The embedding search finds
//! candidates fast but its scores can't tell "War Gardens" from "Trainz textures" at 58M chunks
//! (both 0.75); the reranker can, so it orders the candidates and drops the unrelated ones.
//!
//! Two sizes ship in .system/rerank: Q8_0 for PCs whose chat model runs on the GPU, Q4_K_M (smaller,
//! faster) for CPU-only PCs. It's off on small CPU-only PCs, with FACTS_RERANK=0, or when missing.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde_json::json;

use crate::chat::{self, Server};
use crate::picker::Device;

pub const DIR: &str = "rerank";
const GPU_MODEL: &str = "bge-reranker-v2-m3-Q8_0.gguf";
const CPU_MODEL: &str = "bge-reranker-v2-m3-Q4_K_M.gguf";
/// Below this much RAM a CPU-only PC keeps its memory and time for the chat model.
const MIN_CPU_RAM_GB: f64 = 12.0;
/// Relevance (0-1) below which an excerpt is treated as unrelated. FACTS_RERANK_MIN overrides it.
/// Measured (Q8_0): unrelated excerpts 0.000-0.006 (Trainz textures for "farming plot", a
/// library's history for "king of France"); partial matches 0.04-0.2; right answers 0.5-0.99.
const MIN_RELEVANCE: f32 = 0.02;
/// A rerank slower than this turns the reranker off for the session (search still works).
const TOO_SLOW: Duration = Duration::from_secs(12);
/// Characters of each excerpt the reranker reads (chunks are ~1,000; this keeps every pair short).
const DOC_CHARS: usize = 1500;

pub struct Reranker {
    pub server: Server,
    pub name: String,
    pub device: Device,
    off: std::cell::Cell<bool>,
}

/// GB the reranker takes from the chat model's budget (the larger file, plus buffers).
pub fn need_gb(system_dir: &Path) -> f64 {
    std::fs::metadata(system_dir.join(DIR).join(GPU_MODEL)).map_or(0.0, |m| m.len() as f64 / 1_073_741_824.0 + 0.4)
}

/// Which model file this PC uses, or why the reranker is off.
pub fn choose(system_dir: &Path, device: Device, ram_gb: f64) -> Result<PathBuf, String> {
    if std::env::var("FACTS_RERANK").is_ok_and(|v| v.trim() == "0") {
        return Err("off (FACTS_RERANK=0)".into());
    }
    if device == Device::Cpu && ram_gb < MIN_CPU_RAM_GB {
        return Err(format!("off on this PC (CPU only, under {MIN_CPU_RAM_GB:.0} GB RAM)"));
    }
    let dir = system_dir.join(DIR);
    let (first, second) = if device == Device::Gpu { (GPU_MODEL, CPU_MODEL) } else { (CPU_MODEL, GPU_MODEL) };
    [first, second]
        .iter()
        .map(|f| dir.join(f))
        .find(|p| p.exists())
        .ok_or_else(|| "not installed".into())
}

/// Starts the reranking engine on the chat model's device and waits until it's ready.
pub fn start(engine: &Path, model: &Path, device: Device) -> Result<Reranker, String> {
    // 4 slots of 1,024 tokens: a question and one excerpt per slot, scored side by side.
    let extra = ["--reranking", "-np", "4", "-b", "1024", "-ub", "1024"];
    let mut server = chat::start_server(engine, model, 4096, device.ngl(), &extra).map_err(|e| format!("could not start it: {e}"))?;
    if let Err(e) = chat::wait_ready(&mut server) {
        let _ = server.child.kill();
        return Err(e);
    }
    let name = model.file_name().unwrap_or_default().to_string_lossy().into_owned();
    Ok(Reranker { server, name, device, off: false.into() })
}

/// The cutoff: MIN_RELEVANCE, or FACTS_RERANK_MIN while tuning it (scores show in /sources).
pub fn min_relevance() -> f32 {
    std::env::var("FACTS_RERANK_MIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(MIN_RELEVANCE)
}

/// llama-server returns bge rerankers' raw logit; 0-1 reads better and makes the cutoff easy to
/// reason about.
pub fn relevance(logit: f32) -> f32 {
    1.0 / (1.0 + (-logit).exp())
}

impl Reranker {
    /// Whether it's still in use this session (a too-slow PC turns it off).
    pub fn on(&self) -> bool {
        !self.off.get()
    }

    /// Relevance (0-1) of each document to the query, in input order. None: not used this time
    /// (off, failed, or too slow; the caller keeps the embedding order).
    pub fn scores(&self, query: &str, docs: &[String]) -> Option<Vec<f32>> {
        if self.off.get() || docs.is_empty() {
            return None;
        }
        let docs: Vec<String> = docs.iter().map(|d| d.chars().take(DOC_CHARS).collect()).collect();
        let start = Instant::now();
        let reply = chat::post(&self.server, "/v1/rerank", &json!({ "query": query, "documents": docs, "top_n": docs.len() }));
        let took = start.elapsed();
        let v = match reply {
            Ok(v) => v,
            Err(e) => {
                println!("  [WARNING] The reranker failed ({e}); using the plain search order.\n");
                return None;
            }
        };
        if took > TOO_SLOW {
            self.off.set(true);
            println!("  (The reranker is too slow on this PC ({:.0} s); it's off for the rest of this chat.)\n", took.as_secs_f64());
        }
        let mut out = vec![0.0f32; docs.len()];
        for r in v["results"].as_array()? {
            let i = r["index"].as_u64()? as usize;
            let s = r["relevance_score"].as_f64().or_else(|| r["score"].as_f64())? as f32;
            *out.get_mut(i)? = relevance(s);
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relevance_maps_logits_to_0_1() {
        assert_eq!(relevance(0.0), 0.5);
        assert!(relevance(5.0) > 0.99 && relevance(-5.0) < 0.01);
        assert!((relevance(-2.0) - 0.119).abs() < 0.001);
    }

    #[test]
    fn picks_the_file_for_the_device() {
        let root = crate::vault::tests::test_dir("rerank");
        let dir = root.join(DIR);
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(choose(&root, Device::Gpu, 32.0).unwrap_err(), "not installed");
        std::fs::write(dir.join(CPU_MODEL), b"x").unwrap();
        assert_eq!(choose(&root, Device::Gpu, 32.0).unwrap(), dir.join(CPU_MODEL), "falls back to the one there is");
        std::fs::write(dir.join(GPU_MODEL), b"x").unwrap();
        assert_eq!(choose(&root, Device::Gpu, 32.0).unwrap(), dir.join(GPU_MODEL));
        assert_eq!(choose(&root, Device::Cpu, 16.0).unwrap(), dir.join(CPU_MODEL));
        assert!(choose(&root, Device::Cpu, 8.0).unwrap_err().contains("CPU only"));
        assert!(need_gb(&root) > 0.4);
        let _ = std::fs::remove_dir_all(root);
    }
}
