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
    pub gb: f64, // all parts of a split model together
    /// KV cache bytes per token of context, from the GGUF header (None: header unreadable).
    pub kv_bytes: Option<f64>,
}

/// KV cache bytes per token: K and V (f16) for each attention layer. Hybrid models (Qwen3.5)
/// put attention on every `full_attention_interval`-th layer; the rest keep a fixed-size state.
pub fn kv_bytes(h: &crate::model_header::Header) -> Option<f64> {
    let layers = h.arch_int("block_count")?;
    let attn_layers = layers / h.arch_int("full_attention_interval").unwrap_or(1).max(1);
    let heads = h.arch_int("attention.head_count")?;
    // A per-layer head_count_kv is an array, which the header reader skips: count every head then.
    let kv_heads = h.arch_int("attention.head_count_kv").unwrap_or(heads);
    let k = h.arch_int("attention.key_length").or_else(|| Some(h.arch_int("embedding_length")? / heads.max(1)))?;
    let v = h.arch_int("attention.value_length").unwrap_or(k);
    Some((attn_layers * kv_heads * (k + v) * 2) as f64)
}

/// KV bytes per token of Qwen3.5-4B, the model the 0.14 GB per 1K context was measured on.
const REF_KV_BYTES: f64 = 32768.0;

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

/// GB a model needs: weights + context memory + ~0.5 GB runtime. Context memory was measured at
/// ~0.14 GB per 1K context on Qwen3.5-4B (KV cache plus the compute buffers that grow with it) and
/// is scaled by the model's KV size from its header. Without a header it scales by file size.
pub fn need_gb(m: &Model, ctx: u32) -> f64 {
    let scale = m.kv_bytes.map_or(m.gb / 4.5, |kv| kv / REF_KV_BYTES);
    m.gb + (ctx as f64 / 1024.0) * 0.14 * scale + 0.5
}

/// Models that fit, biggest first.
pub fn select_candidates(models: &[Model], budget_gb: f64, ctx: u32) -> Vec<&Model> {
    let mut fit: Vec<&Model> = models.iter().filter(|m| need_gb(m, ctx) <= budget_gb).collect();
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

/// For a split model's part (`name-00002-of-00003.gguf`): (`name`, part number).
pub fn split_part(file: &str) -> Option<(&str, u32)> {
    let stem = file.get(..file.len().checked_sub(5)?)?; // ".gguf"
    let (rest, of) = stem.rsplit_once("-of-")?;
    let (base, part) = rest.rsplit_once('-')?;
    let digits = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    (digits(part) && digits(of)).then(|| (base, part.parse().unwrap()))
}

/// Models in .system. A split model is listed once, by its first part (the one llama.cpp is
/// given), with the size of all its parts.
pub fn list_models(system_dir: &Path) -> Vec<Model> {
    let Ok(entries) = fs::read_dir(system_dir) else { return vec![] };
    let files: Vec<(String, PathBuf, u64)> = entries
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let lower = name.to_lowercase();
            let meta = e.metadata().ok()?;
            (meta.is_file() && lower.ends_with(".gguf") && !lower.contains("mmproj")).then(|| (name, e.path(), meta.len()))
        })
        .collect();
    files
        .iter()
        .filter(|(name, ..)| split_part(name).is_none_or(|(_, n)| n == 1))
        .map(|(name, path, len)| {
            let bytes = match split_part(name) {
                Some((base, _)) => files.iter().filter(|(n, ..)| split_part(n).is_some_and(|(b, _)| b == base)).map(|f| f.2).sum(),
                None => *len,
            };
            Model {
                name: name.clone(),
                path: path.clone(),
                gb: bytes as f64 / 1_073_741_824.0,
                kv_bytes: crate::model_header::read_header(path).ok().as_ref().and_then(kv_bytes),
            }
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

/// Dedicated VRAM of the biggest GPU in GB, 0 when there is none (-ngl auto spills what doesn't
/// fit into RAM). NVIDIA from nvidia-smi; AMD and Intel from the Windows display-driver registry
/// or Linux amdgpu sysfs. Not called on Macs (on Apple Silicon RAM is the VRAM).
pub fn vram_gb() -> f64 {
    let nvidia = Command::new("nvidia-smi")
        .args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8_lossy(&o.stdout).lines().filter_map(|l| l.trim().parse::<f64>().ok()).reduce(f64::max))
        .map(|mib| mib / 1024.0);
    // nvidia-smi is exact for NVIDIA cards; the registry rounds and would count them twice.
    nvidia.unwrap_or_else(|| other_vram_bytes() as f64 / 1_073_741_824.0)
}

#[cfg(windows)]
fn other_vram_bytes() -> u64 {
    let out = Command::new("reg")
        .args([
            "query",
            r"HKLM\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}",
            "/s",
            "/v",
            "HardwareInformation.qwMemorySize",
        ])
        .output();
    out.map_or(0, |o| max_reg_qword(&String::from_utf8_lossy(&o.stdout)))
}

#[cfg(not(windows))]
fn other_vram_bytes() -> u64 {
    // amdgpu: /sys/class/drm/card0/device/mem_info_vram_total holds the bytes.
    fs::read_dir("/sys/class/drm").into_iter().flatten().flatten()
        .filter_map(|e| fs::read_to_string(e.path().join("device/mem_info_vram_total")).ok()?.trim().parse().ok())
        .max()
        .unwrap_or(0)
}

/// Biggest `REG_QWORD 0x...` value in `reg query` output.
#[cfg_attr(not(windows), allow(dead_code))]
fn max_reg_qword(out: &str) -> u64 {
    out.lines()
        .filter_map(|l| u64::from_str_radix(l.split("REG_QWORD").nth(1)?.trim().trim_start_matches("0x"), 16).ok())
        .max()
        .unwrap_or(0)
}

/// A stable id for this computer that doesn't reveal its name: FNV-1a of the host name, in hex.
/// (Not a secret against someone who guesses names, just not readable at a glance.)
pub fn pc_id(host: &str) -> String {
    let h = host.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3));
    format!("{h:016x}")
}

/// `budget` = usable GB for model + context. `prefer_small` benches smallest first (Intel Macs:
/// CPU-only, where Q8 pushes a 16 GB Mac into swap, so the old launcher always used Q4).
/// `budgets` = (now, full): a Mac sizes to free memory now, below its full budget. When that cut
/// rules out a model, the pick is used this launch but not cached, so a Mac that was busy once
/// isn't held to a small model. A cached pick that doesn't fit the budget now is picked again.
pub fn pick(system_dir: &Path, engine_dir: &Path, budgets: (f64, f64), ctx: u32, host: &str, prefer_small: bool) -> Result<Pick, String> {
    let (budget, full) = budgets;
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
            if let Some(p) = lines.next().and_then(|l| parse_pick(l, system_dir))
                .filter(|p| models.iter().any(|m| m.path == p.path && need_gb(m, ctx) <= budget)) {
                return Ok(p);
            }
        }
    }

    let mut cands = select_candidates(&models, budget, ctx);
    let remember = cands.len() == select_candidates(&models, full, ctx).len();
    if prefer_small {
        cands.reverse();
    }
    if cands.is_empty() {
        let small = models.iter().min_by(|a, b| a.gb.total_cmp(&b.gb)).unwrap();
        return Err(format!(
            "Every model is too big for this PC. The smallest ({}) needs about {:.1} GB, this PC has about {budget:.1} GB usable. Add a smaller model (for example a Q4_K_M of a 1-4B model).",
            small.name, need_gb(small, ctx)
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
            if other > 0.0 && remember {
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
        Model { name: name.into(), path: PathBuf::from(name), gb, kv_bytes: None }
    }
    fn names(v: Vec<&Model>) -> String {
        v.iter().map(|m| m.name.as_str()).collect::<Vec<_>>().join(",")
    }

    #[test]
    fn need_matches_measured_4b_model() {
        // Stock 4.5 GB model at 32K: ~9.5 GB (measured ~9.9 GB on an RTX 5070).
        assert_eq!((need_gb(&m("4b", 4.5), 32768) * 10.0).round() / 10.0, 9.5);
        // From the header: the same KV as the measured model gives the same answer...
        assert_eq!(need_gb(&Model { kv_bytes: Some(REF_KV_BYTES), ..m("4b", 4.5) }, 32768), need_gb(&m("4b", 4.5), 32768));
        // ...and a Q4 of it needs the same context memory as the Q8, not less.
        let q4 = Model { kv_bytes: Some(REF_KV_BYTES), ..m("4b-q4", 2.52) };
        assert!((need_gb(&q4, 32768) - 2.52 - 0.5 - 32.0 * 0.14).abs() < 1e-9);
    }

    #[test]
    fn kv_from_qwen35_header() {
        use crate::model_header::{Header, Val};
        // Qwen3.5-4B: 32 layers, attention on every 4th, 4 KV heads of 256 (K and V).
        let kv = [
            ("general.architecture", Val::Str("qwen35".into())),
            ("qwen35.block_count", Val::Int(32)),
            ("qwen35.full_attention_interval", Val::Int(4)),
            ("qwen35.attention.head_count", Val::Int(16)),
            ("qwen35.attention.head_count_kv", Val::Int(4)),
            ("qwen35.attention.key_length", Val::Int(256)),
            ("qwen35.attention.value_length", Val::Int(256)),
        ];
        let h = Header { kv: kv.into_iter().map(|(k, v)| (k.to_string(), v)).collect() };
        assert_eq!(kv_bytes(&h), Some(REF_KV_BYTES));
        // A plain transformer (no interval, no key_length): every layer, embedding / heads per head.
        let kv = [
            ("general.architecture", Val::Str("llama".into())),
            ("llama.block_count", Val::Int(32)),
            ("llama.attention.head_count", Val::Int(32)),
            ("llama.attention.head_count_kv", Val::Int(8)),
            ("llama.embedding_length", Val::Int(4096)),
        ];
        let h = Header { kv: kv.into_iter().map(|(k, v)| (k.to_string(), v)).collect() };
        assert_eq!(kv_bytes(&h), Some((32 * 8 * (128 + 128) * 2) as f64)); // 4096 / 32 heads = 128
    }

    #[test]
    fn split_models_listed_once_with_total_size() {
        assert_eq!(split_part("big-Q4-00002-of-00003.gguf"), Some(("big-Q4", 2)));
        assert_eq!(split_part("Qwen3.5-4B.Q8_0.gguf"), None);
        let dir = std::env::temp_dir().join(format!("facts-split-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        for (f, n) in [("big-00001-of-00002.gguf", 300), ("big-00002-of-00002.gguf", 700), ("small.gguf", 50)] {
            fs::write(dir.join(f), vec![0u8; n]).unwrap();
        }
        let mut ms = list_models(&dir);
        ms.sort_by(|a, b| a.name.cmp(&b.name));
        let got: Vec<(&str, u64)> = ms.iter().map(|m| (m.name.as_str(), (m.gb * 1_073_741_824.0).round() as u64)).collect();
        assert_eq!(got, vec![("big-00001-of-00002.gguf", 1000), ("small.gguf", 50)]);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn reads_registry_vram() {
        let out = "\r\nHKEY_LOCAL_MACHINE\\...\\0000\r\n    HardwareInformation.qwMemorySize    REG_QWORD    0x2fc300000\r\n\r\n\
                   HKEY_LOCAL_MACHINE\\...\\0001\r\n    HardwareInformation.qwMemorySize    REG_QWORD    0x20000000\r\n";
        assert_eq!(max_reg_qword(out), 0x2fc300000);
        assert_eq!(max_reg_qword("ERROR: nothing"), 0);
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
