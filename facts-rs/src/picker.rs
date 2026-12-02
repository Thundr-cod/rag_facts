//! Model picker (port of pick-model.ps1 + bench-decide.ps1).
//! Keeps every .gguf in .system that fits this PC's memory, benchmarks them biggest first (GPU vs
//! CPU, ~30-90 s each), skipping the ones a too-slow result shows can't be fast enough either, and
//! picks the biggest one that runs at MIN_TPS or faster. The pick is cached per
//! computer and per set of model files in .system/.model-choice-<PC id>.txt (same contents as the
//! PowerShell picker's cache; its host-named file is renamed to the id on first use).

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const MIN_TPS: f64 = 5.0; // below this, chat is slower than reading speed

pub struct Model {
    pub name: String,
    pub path: PathBuf,
    pub gb: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Device {
    Gpu,
    Cpu,
}

impl Device {
    pub fn label(self) -> &'static str {
        match self {
            Device::Gpu => "GPU",
            Device::Cpu => "CPU",
        }
    }
    /// -ngl value for llama-server: "auto" fits as many layers as VRAM holds.
    pub fn ngl(self) -> &'static str {
        match self {
            Device::Gpu => "auto",
            Device::Cpu => "0",
        }
    }
}

pub struct Pick {
    pub path: PathBuf,
    pub device: Device,
    pub tps: f64, // 0 = not measured this launch
}

/// GB a model needs: weights + KV cache for the context + ~0.5 GB runtime.
// shortcut: KV is scaled from Qwen3.5-4B (~0.14 GB per 1K context per 4.5 GB of weights); real KV
// depends on the architecture, so the benchmark is the real judge. Upgrade: read the GGUF header.
pub fn need_gb(file_gb: f64, ctx: u32) -> f64 {
    file_gb + (ctx as f64 / 1024.0) * 0.14 * (file_gb / 4.5) + 0.5
}

/// Models that fit, biggest first.
pub fn select_candidates(models: &[Model], budget_gb: f64, ctx: u32) -> Vec<&Model> {
    let mut fit: Vec<&Model> = models.iter().filter(|m| need_gb(m.gb, ctx) <= budget_gb).collect();
    fit.sort_by(|a, b| b.gb.total_cmp(&a.gb));
    fit
}

/// After a model of `slow_gb` ran at `tps` (below MIN_TPS), drop the untested models that can't
/// reach MIN_TPS either. Generation speed is bound by memory reads, so it scales about with
/// 1 / file size. The guess gets 20% slack, and the smallest model smaller than the slow one is
/// always kept: a smaller model may fit the GPU whole where the slow one spilled into RAM, and a
/// "too slow" failure should mean the smallest one was measured too slow.
pub fn prune_after_slow<'a>(rest: &[&'a Model], slow_gb: f64, tps: f64) -> Vec<&'a Model> {
    let smallest = rest.iter().filter(|m| m.gb < slow_gb).min_by(|a, b| a.gb.total_cmp(&b.gb));
    rest.iter()
        .filter(|m| tps * slow_gb / m.gb >= MIN_TPS * 0.8 || smallest.is_some_and(|s| std::ptr::eq(*s, **m)))
        .copied()
        .collect()
}

/// Token-generation speed from llama-bench's table: the row with a `tgNN` cell, last number on it.
pub fn parse_tps(out: &str) -> Option<f64> {
    let line = out.lines().find(|l| {
        l.split('|').any(|f| {
            let f = f.trim();
            f.len() > 2 && f.starts_with("tg") && f[2..].bytes().all(|b| b.is_ascii_digit())
        })
    })?;
    line.split('|').rev().find_map(|f| {
        let num: String = f.trim().chars().take_while(|c| c.is_ascii_digit() || *c == '.').collect();
        num.parse().ok()
    })
}

/// GPU vs CPU benchmark. GPU must beat CPU by 10% to win. One side failing (e.g. the model only
/// fits with GPU help) lets the other win with 0 for the loser; both failing returns None.
pub fn decide(gpu: Option<f64>, cpu: Option<f64>) -> Option<(Device, f64, f64)> {
    match (gpu, cpu) {
        (None, None) => None,
        (Some(g), None) => Some((Device::Gpu, g, 0.0)),
        (None, Some(c)) => Some((Device::Cpu, c, 0.0)),
        (Some(g), Some(c)) if g > c * 1.1 => Some((Device::Gpu, g, c)),
        (Some(g), Some(c)) => Some((Device::Cpu, c, g)),
    }
}

/// A benchmark that takes longer than this is stuck (a normal one takes 30-90 s) and counts as failed.
const BENCH_TIMEOUT: Duration = Duration::from_secs(300);

fn bench(bench_exe: &Path, model: &Path, ngl: &str) -> Option<f64> {
    let mut child = Command::new(bench_exe)
        .arg("-m").arg(model)
        .args(["-ngl", ngl, "-p", "0", "-n", "32", "--no-warmup"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    // Read on a thread so a full pipe can't stall the benchmark while we wait.
    let mut stdout = child.stdout.take()?;
    let reader = std::thread::spawn(move || {
        let mut s = String::new();
        let _ = stdout.read_to_string(&mut s);
        s
    });
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if start.elapsed() < BENCH_TIMEOUT => std::thread::sleep(Duration::from_millis(200)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
    parse_tps(&reader.join().ok()?)
}

pub fn list_models(system_dir: &Path) -> Vec<Model> {
    // shortcut: split models (name-00001-of-00003.gguf) are sized per part. Upgrade if anyone ships them.
    let Ok(entries) = fs::read_dir(system_dir) else { return vec![] };
    entries
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let lower = name.to_lowercase();
            let meta = e.metadata().ok()?;
            (meta.is_file() && lower.ends_with(".gguf") && !lower.contains("mmproj")).then(|| Model {
                gb: meta.len() as f64 / 1_073_741_824.0,
                path: e.path(),
                name,
            })
        })
        .collect()
}

/// Cache key: every model's name and byte size, plus the context size.
pub fn signature(models: &[Model], ctx: u32) -> String {
    let mut parts: Vec<String> = models
        .iter()
        .map(|m| format!("{}:{}", m.name, (m.gb * 1_073_741_824.0).round() as u64))
        .collect();
    parts.sort();
    format!("{}|ctx={ctx}", parts.join(";"))
}

/// Parses a cached line "OK|<model file>|GPU|<tps>|<other>". Only the file name counts, found in
/// `system_dir`, so the pick survives a new drive letter or mount point (older caches, like the
/// PowerShell picker's, hold a full path).
pub fn parse_pick(line: &str, system_dir: &Path) -> Option<Pick> {
    let f: Vec<&str> = line.split('|').collect();
    if f.len() < 4 || f[0] != "OK" {
        return None;
    }
    let device = match f[2] {
        "GPU" => Device::Gpu,
        "CPU" => Device::Cpu,
        _ => return None,
    };
    let name = f[1].rsplit(['/', '\\']).next()?;
    Some(Pick { path: system_dir.join(name), device, tps: f[3].parse().ok()? })
}

/// NVIDIA VRAM in GB, 0 when there is none (-ngl auto spills what doesn't fit into RAM).
// shortcut: AMD/Intel VRAM isn't read, so those count as RAM-only (on Apple Silicon RAM is the VRAM).
pub fn nvidia_vram_gb() -> f64 {
    Command::new("nvidia-smi")
        .args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8_lossy(&o.stdout).lines().next()?.trim().parse::<f64>().ok())
        .map_or(0.0, |mib| mib / 1024.0)
}

/// A stable id for this computer that doesn't reveal its name: FNV-1a of the host name, in hex.
/// (Not a secret against someone who guesses names, just not readable at a glance.)
pub fn pc_id(host: &str) -> String {
    let h = host.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3));
    format!("{h:016x}")
}

/// `budget` = usable GB for model + context. `prefer_small` benches smallest first (Intel Macs:
/// CPU-only, where Q8 pushes a 16 GB Mac into swap, so the old launcher always used Q4).
pub fn pick(system_dir: &Path, engine_dir: &Path, budget: f64, ctx: u32, host: &str, prefer_small: bool) -> Result<Pick, String> {
    let models = list_models(system_dir);
    if models.is_empty() {
        return Err("No .gguf model files found in the .system folder.".into());
    }

    let cache_file = system_dir.join(format!(".model-choice-{}.txt", pc_id(host)));
    // Older launchers named the file after the computer; rename it so the drive doesn't list
    // every PC it ran on, and the pick survives.
    let old = system_dir.join(format!(".model-choice-{host}.txt"));
    if old.exists() && fs::rename(&old, &cache_file).is_err() {
        let _ = fs::remove_file(&old);
    }
    let sig = signature(&models, ctx);
    if let Ok(text) = fs::read_to_string(&cache_file) {
        let mut lines = text.lines();
        if lines.next() == Some(sig.as_str()) {
            if let Some(p) = lines.next().and_then(|l| parse_pick(l, system_dir)).filter(|p| p.path.exists()) {
                return Ok(p);
            }
        }
    }

    let mut cands = select_candidates(&models, budget, ctx);
    if prefer_small {
        cands.reverse();
    }
    if cands.is_empty() {
        let small = models.iter().min_by(|a, b| a.gb.total_cmp(&b.gb)).unwrap();
        return Err(format!(
            "Every model is too big for this PC. The smallest ({}) needs about {:.1} GB, this PC has about {budget:.1} GB usable. Add a smaller model (for example a Q4_K_M of a 1-4B model).",
            small.name, need_gb(small.gb, ctx)
        ));
    }

    let bench_exe = engine_dir.join(format!("llama-bench{}", std::env::consts::EXE_SUFFIX));
    if !bench_exe.exists() {
        // No benchmark tool on this engine (some Mac builds): trust the fit check, let -ngl auto place layers.
        return Ok(Pick { path: cands[0].path.clone(), device: Device::Gpu, tps: 0.0 });
    }

    let mut fastest: Option<(&str, f64)> = None;
    let mut queue = cands.clone();
    while !queue.is_empty() {
        let m = queue.remove(0);
        println!("  Testing {} ({:.1} GB)...", m.name, m.gb);
        let Some((device, tps, other)) = decide(bench(&bench_exe, &m.path, "99"), bench(&bench_exe, &m.path, "0")) else {
            continue;
        };
        if tps >= MIN_TPS {
            let line = format!("OK|{}|{}|{tps}|{other}", m.name, device.label());
            // Only cache when both devices were measured; a one-sided result may be a transient failure.
            if other > 0.0 {
                let _ = fs::write(&cache_file, format!("{sig}\n{line}\n"));
            }
            return Ok(Pick { path: m.path.clone(), device, tps });
        }
        if fastest.is_none_or(|(_, f)| tps > f) {
            fastest = Some((&m.name, tps));
        }
        queue = prune_after_slow(&queue, m.gb, tps);
    }

    match fastest {
        // Every benchmark broke (often antivirus holding llama-bench on first run): don't lock anything
        // in, run the smallest model that fits on CPU this session and test again next launch.
        None => {
            let smallest = cands.iter().min_by(|a, b| a.gb.total_cmp(&b.gb)).unwrap();
            Ok(Pick { path: smallest.path.clone(), device: Device::Cpu, tps: 0.0 })
        }
        Some((name, tps)) => Err(format!(
            "Every model that fits runs too slowly on this PC (best: {name} at {tps} tokens/sec, need {MIN_TPS}+). Add a smaller model (for example a Q4_K_M of a 1-4B model)."
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(name: &str, gb: f64) -> Model {
        Model { name: name.into(), path: PathBuf::from(name), gb }
    }
    fn names(v: Vec<&Model>) -> String {
        v.iter().map(|m| m.name.as_str()).collect::<Vec<_>>().join(",")
    }

    #[test]
    fn need_matches_measured_4b_model() {
        // Stock 4.5 GB model at 32K: ~9.5 GB (measured ~9.9 GB on an RTX 5070).
        assert_eq!((need_gb(4.5, 32768) * 10.0).round() / 10.0, 9.5);
    }

    #[test]
    fn candidates() {
        let ms = [m("tiny", 1.0), m("small", 2.5), m("mid", 4.5), m("big", 8.0), m("huge", 40.0)];
        assert_eq!(names(select_candidates(&ms, 16.0, 8192)), "big,mid,small,tiny"); // all that fit, biggest first
        assert_eq!(names(select_candidates(&ms, 7.0, 8192)), "mid,small,tiny");
        assert!(select_candidates(&ms, 1.0, 8192).is_empty()); // nothing fits -> fail out
    }

    #[test]
    fn slow_result_skips_models_that_cant_make_it() {
        // This drive's set: 4B Q8, 4B Q4, 2B Q4, 0.8B Q8.
        let (q4, b2, b08) = (m("4b-q4", 2.52), m("2b", 1.18), m("0.8b", 0.76));
        let rest = [&q4, &b2, &b08];
        // CPU laptop: 4B Q8 at 3 t/s predicts 4B Q4 ~5, 2B ~10.6: all still worth testing.
        assert_eq!(names(prune_after_slow(&rest, 4.17, 3.0)), "4b-q4,2b,0.8b");
        // Slow PC: 4B Q8 at 1.3 t/s. 4B Q4 (~2.2) is skipped; the 2B (~4.6) is still tried.
        assert_eq!(names(prune_after_slow(&rest, 4.17, 1.3)), "2b,0.8b");
        // Hopeless: only the smallest is kept, so the failure is measured, not guessed.
        assert_eq!(names(prune_after_slow(&rest, 4.17, 0.3)), "0.8b");
        // Smallest-first order (Intel Macs): bigger models are never kept just for being smallest.
        assert!(prune_after_slow(&[&b2, &q4], 0.76, 2.0).is_empty());
    }

    #[test]
    fn parses_llama_bench_table() {
        let out = "| model | size | params | backend | ngl | test | t/s |\n\
                   | --- | ---: | ---: | --- | --: | ---: | ---: |\n\
                   | qwen35 4B Q8_0 | 4.17 GiB | 4.21 B | Vulkan | 99 | tg32 | 94.52 ± 1.03 |";
        assert_eq!(parse_tps(out), Some(94.52));
        assert_eq!(parse_tps("error: failed to load model"), None);
    }

    #[test]
    fn gpu_needs_ten_percent_margin() {
        assert_eq!(decide(Some(94.5), Some(9.3)).unwrap().0, Device::Gpu);
        assert_eq!(decide(Some(10.5), Some(10.0)).unwrap().0, Device::Cpu);
        assert_eq!(decide(None, Some(8.0)).unwrap(), (Device::Cpu, 8.0, 0.0));
        assert!(decide(None, None).is_none());
    }

    #[test]
    fn pc_id_hides_the_name() {
        assert_eq!(pc_id(""), "cbf29ce484222325"); // FNV-1a offset basis
        assert_eq!(pc_id("a"), "af63dc4c8601ec8c"); // published FNV-1a 64 test vector
        assert_ne!(pc_id("JOHNS-LAPTOP"), pc_id("johns-laptop2"));
        assert!(!pc_id("JOHNS-LAPTOP").contains("JOHN"));
    }

    #[test]
    fn reads_powershell_cache_line() {
        let sys = Path::new("E:/facts/.system");
        let p = parse_pick(r"OK|D:\facts\.system\Qwen3.5-4B-abliterated.Q8_0.gguf|GPU|94.52|9.33", sys).unwrap();
        assert_eq!((p.device, p.tps), (Device::Gpu, 94.52));
        assert_eq!(p.path, sys.join("Qwen3.5-4B-abliterated.Q8_0.gguf"), "old full path, new drive letter");
        assert_eq!(parse_pick("OK|small.gguf|CPU|8|0", sys).unwrap().path, sys.join("small.gguf"));
        assert!(parse_pick("FAIL|nope", sys).is_none());
    }
}
