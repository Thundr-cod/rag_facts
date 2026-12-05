//! facts. launcher: wipe history, pick the best model for this PC, run an offline chat, wipe again.
//! Lives at <drive>/.system/facts-<os>; the per-OS launcher scripts only start it.

mod chat;
mod dose;
mod ivf;
mod model_header;
mod picker;
mod rag;
mod rerank;
mod vault;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{exit, Command};

use sysinfo::System;

const HELP: &str = "  Need help? Visit opensourceeverything.io and use the support chat.
  This build is a fork, kept at github.com/Thundr-cod/rag_facts.";

#[derive(Clone, Copy, PartialEq)]
enum Platform {
    Windows,
    Linux,
    MacArm,
    MacIntel,
}

fn platform() -> Platform {
    if cfg!(windows) {
        Platform::Windows
    } else if cfg!(target_os = "linux") {
        Platform::Linux
    } else {
        // Ask the hardware, not the binary: under Rosetta a universal binary runs its x86_64 half
        // on Apple Silicon and would silently fall back to the slow CPU engine.
        let arm = Command::new("sysctl").args(["-n", "hw.optional.arm64"]).output();
        if arm.is_ok_and(|o| String::from_utf8_lossy(&o.stdout).trim() == "1") {
            Platform::MacArm
        } else {
            Platform::MacIntel
        }
    }
}

fn engine_dir(system_dir: &Path, p: Platform) -> PathBuf {
    match p {
        Platform::Windows => system_dir.join("windows"),
        Platform::Linux => system_dir.join("linux"),
        Platform::MacIntel => system_dir.join("x86_64"), // CPU build
        Platform::MacArm => system_dir.to_path_buf(),   // Metal build sits in .system/
    }
}

/// Zero-log: remove any history/session files llama.cpp tools may have written.
fn wipe(root: &Path, system_dir: &Path) {
    let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from);
    let mut files = vec![
        root.join("llama.chat.history"),
        root.join("main.session"),
        system_dir.join("llama.chat.history"),
        system_dir.join("main.session"),
    ];
    files.extend(home.map(|h| h.join(".llama_history")));
    for f in files {
        let _ = fs::remove_file(f);
    }
}

/// Clears the screen and scrollback so the conversation isn't left on screen after exit.
fn clear_screen() {
    if cfg!(windows) {
        let _ = Command::new("cmd").args(["/c", "cls"]).status(); // clears scrollback too
    } else {
        let _ = Command::new("clear").status();
        print!("\x1b[3J"); // scrollback; old Windows consoles would print this as garbage
    }
}

/// What this launch does, from the command line (--version is handled before anything else).
#[derive(Debug, PartialEq)]
enum Flag {
    Forget,
    Encrypt,
    Decrypt,
    BuildLibrary,
    BuildIvf { data: PathBuf, work: PathBuf },
    IvfStatus { work: PathBuf },
    Run { ram_index: bool },
}

impl Flag {
    fn parse(args: impl Iterator<Item = String>) -> Result<Flag, String> {
        let (mut action, mut ram_index) = (None, false);
        let mut args = args.into_iter();
        while let Some(a) = args.next() {
            let f = match a.as_str() {
                "--forget" => Flag::Forget,
                "--build-ivf" => match (args.next(), args.next()) {
                    (Some(d), Some(w)) if !d.starts_with("--") && !w.starts_with("--") => Flag::BuildIvf { data: d.into(), work: w.into() },
                    _ => return Err("Usage: facts --build-ivf <rag_data folder> <work folder>".into()),
                },
                "--ivf-status" => match args.next() {
                    Some(w) if !w.starts_with("--") => Flag::IvfStatus { work: w.into() },
                    _ => return Err("Usage: facts --ivf-status <work folder>".into()),
                },
                "--encrypt" => Flag::Encrypt,
                "--decrypt" => Flag::Decrypt,
                "--build-library" => Flag::BuildLibrary,
                "--ram-index" => {
                    ram_index = true;
                    continue;
                }
                other => return Err(format!("Unknown option {other}. Options: --ram-index, --forget, --encrypt, --decrypt, --build-library, --build-ivf, --ivf-status, --version.")),
            };
            if action.replace(f).is_some() {
                return Err("Use only one of --forget, --encrypt, --decrypt, --build-library, --build-ivf and --ivf-status at a time.".into());
            }
        }
        match action {
            Some(_) if ram_index => Err("--ram-index only applies to a normal launch.".into()),
            Some(f) => Ok(f),
            None => Ok(Flag::Run { ram_index }),
        }
    }
}

fn fail(msg: &str) -> ! {
    println!("\n  [ERROR] {msg}\n{HELP}\n");
    exit(1);
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some(rag::PDF_CHILD) {
        rag::pdf_child(); // facts reading one PDF for its parent (see rag::pdf_pages)
        return;
    }
    if std::env::args().any(|a| a == "--version" || a == "-V") {
        println!("facts {}", env!("CARGO_PKG_VERSION"));
        return;
    }

    // FACTS_ROOT lets a developer run the binary from target/; on the drive it sits in .system/.
    let root = std::env::var_os("FACTS_ROOT").map(PathBuf::from).unwrap_or_else(|| {
        let exe = std::env::current_exe().expect("cannot locate facts executable");
        exe.parent().and_then(Path::parent).expect("facts must live in <drive>/.system/").to_path_buf()
    });
    let system_dir = root.join(".system");
    let flag = Flag::parse(std::env::args().skip(1)).unwrap_or_else(|e| fail(&e));
    if let Flag::BuildIvf { .. } = flag {
        // A build has no chat to wipe; keep its output on screen and say how to go on.
        let _ = ctrlc::set_handler(|| {
            println!("\n\n  Stopped. Nothing is lost: run the same command again to continue where it left off.\n");
            exit(130);
        });
    } else {
        let (root, system_dir) = (root.clone(), system_dir.clone());
        // Ctrl+C reaches llama-server too (same console), so only the wipe is left to do here.
        // It may come during a hidden passphrase prompt, which turned echo off: turn it back on, or
        // a Mac or Linux terminal stays blind after facts exits.
        let _ = ctrlc::set_handler(move || {
            if !cfg!(windows) {
                let _ = Command::new("stty").arg("echo").status();
            }
            wipe(&root, &system_dir);
            clear_screen();
            exit(0);
        });
    }
    match flag {
        Flag::Forget => {
            match rag::forget(&system_dir) {
                Ok(true) => println!("  Deleted the saved RAG index (.system/rag). Files in data/ were not touched."),
                Ok(false) => println!("  No saved RAG index to delete."),
                Err(e) => fail(&format!("Could not delete .system/rag: {e}")),
            }
            if vault::is_on(&system_dir) {
                println!("  Your encrypted documents in .system/vault were kept; 'facts --decrypt' turns encryption off.");
            }
            return;
        }
        Flag::BuildLibrary => {
            match build_library(&root, &system_dir, &engine_dir(&system_dir, platform())) {
                Ok(msg) => println!("  {msg}"),
                Err(e) => fail(&e),
            }
            return;
        }
        Flag::BuildIvf { data, work } => {
            match build_ivf(&system_dir, &engine_dir(&system_dir, platform()), &data, &work) {
                Ok(msg) => println!("  {msg}"),
                Err(e) => fail(&e),
            }
            return;
        }
        Flag::IvfStatus { work } => {
            match ivf::status(&work) {
                Ok(msg) => println!("  {msg}"),
                Err(e) => fail(&e),
            }
            return;
        }
        Flag::Encrypt => {
            match rag::encrypt_cmd(&root, &system_dir) {
                Ok(msg) => println!("  {msg}"),
                Err(e) => fail(&e),
            }
            return;
        }
        Flag::Decrypt => {
            match rag::decrypt_cmd(&root, &system_dir) {
                Ok(msg) => println!("  {msg}"),
                Err(e) => fail(&e),
            }
            return;
        }
        Flag::Run { .. } => {}
    }
    let ram_index = flag == Flag::Run { ram_index: true };
    let plat = platform();
    let engine = engine_dir(&system_dir, plat);

    let logo = if cfg!(windows) { "ose-logo-win.txt" } else { "ose-logo.txt" };
    if let Ok(text) = fs::read_to_string(system_dir.join(logo)) {
        print!("{text}");
    }
    println!("----------------------------------------------------------------");
    println!("  facts. {} [{}]", env!("CARGO_PKG_VERSION"), std::env::consts::OS);
    println!("----------------------------------------------------------------");

    wipe(&root, &system_dir);
    println!("  Cache Status: Wiped Clean [Zero-Log Mode]");

    let mut sys = System::new();
    sys.refresh_memory();
    let gib = 1_073_741_824.0;
    let ram_gb = sys.total_memory() as f64 / gib;
    let avail_gb = sys.available_memory() as f64 / gib;
    println!("  Hardware Detected: {ram_gb:.0} GB RAM ({avail_gb:.0} GB available)");
    if avail_gb < 4.0 {
        println!("\n  [WARNING] Low available RAM. Close browsers and other heavy apps for best performance.\n");
    }

    let server_exe = engine.join(format!("llama-server{}", std::env::consts::EXE_SUFFIX));
    if !server_exe.exists() {
        fail(&format!(
            "The AI engine (llama-server) is missing from {}. Your antivirus may have removed it: check its quarantine or history, restore the file and add an exclusion.",
            engine.display()
        ));
    }

    // Context sized to RAM; tiers are nominal-minus-1 because a 16 GB iGPU box reports ~15 GB.
    let ctx = if ram_gb >= 30.0 { 32768 } else if ram_gb >= 15.0 { 16384 } else { 8192 };

    // --ram-index: build the index in memory and save nothing (no consent needed).
    let rag_plan = rag::plan(&root, &system_dir, ram_gb, ram_index);

    println!("  Choosing the best model for this PC...");
    println!("  [First launch on a new PC benchmarks each model, ~30-90 sec each. It is not frozen.]");
    let host = System::host_name().unwrap_or_else(|| "this-pc".into());
    // Usable memory: RAM minus ~2 GB for the OS, plus dedicated VRAM. Macs share RAM with the GPU
    // and the old launcher sized to FREE memory there, so a busy Mac picks a smaller model on
    // purpose, for this launch only (picker::pick doesn't cache a pick that free memory limited).
    let mac = matches!(plat, Platform::MacArm | Platform::MacIntel);
    let full = if mac { ram_gb - 2.0 } else { ram_gb - 2.0 + picker::vram_gb() };
    let budget = if mac { full.min(avail_gb) } else { full };
    // The embedding server runs next to the chat model, so its memory comes off the budget.
    let rag_gb = match &rag_plan {
        rag::Plan::On(docs) => docs.model.need_gb() + rerank::need_gb(&system_dir),
        rag::Plan::Off(_) => 0.0,
    };
    let pick = picker::pick(&system_dir, &engine, (budget - rag_gb, full - rag_gb), ctx, &host, plat == Platform::MacIntel)
        .unwrap_or_else(|e| fail(&e));
    let name = pick.path.file_name().unwrap_or_default().to_string_lossy();
    if pick.tps > 0.0 {
        println!("  Device: {} [{} tokens/sec]", pick.device.label(), pick.tps);
    } else {
        println!("  Device: {} [not benchmarked this launch]", pick.device.label());
    }
    println!("  Loading: {name} ({}K context)\n", ctx / 1024);
    println!("  LOADING MODEL INTO MEMORY... Do NOT close this window.");

    // The Intel Mac engine is a different llama.cpp build: there --reasoning-budget 0 is ignored and
    // only --reasoning off stops Qwen3.5's thinking output (verified 2026-06-28 in MacLaunch.command).
    let reasoning: [&str; 2] = if plat == Platform::MacIntel { ["--reasoning", "off"] } else { ["--reasoning-budget", "0"] };
    let mut server = chat::start_server(&engine, &pick.path, ctx, pick.device.ngl(), &reasoning)
        .unwrap_or_else(|e| fail(&format!("Could not start the AI engine: {e}")));
    let mut rag = start_rag(&root, &system_dir, &engine, rag_plan, !ram_index);
    if let Some(r) = rag.as_mut() {
        match rerank::choose(&system_dir, pick.device, ram_gb).and_then(|m| rerank::start(&engine, &m, pick.device)) {
            Ok(rr) => r.reranker = Some(rr),
            Err(why) => println!("  Reranker: {why}"),
        }
    }
    if let Err(e) = chat::wait_ready(&mut server) {
        let _ = server.child.kill();
        if let Some(r) = rag.as_mut() {
            r.stop();
        }
        fail(&e);
    }
    if let Some(r) = &rag {
        println!("  {}", r.status());
    }
    println!("----------------------------------------------------------------");
    println!("  AI READY. Type below to chat.");
    println!("  {}", chat::COMMANDS);
    println!("----------------------------------------------------------------\n");

    chat::chat_loop(&server, rag.as_mut(), ctx);

    let _ = server.child.kill();
    let _ = server.child.wait();
    if let Some(r) = rag.as_mut() {
        r.stop();
    }
    wipe(&root, &system_dir);
    clear_screen();
    println!("----------------------------------------------------------------");
    println!("  The AI has stopped. Nothing from this chat was saved.");
    println!("  If it stopped unexpectedly: check your antivirus, close other apps to free RAM, then relaunch.");
    println!("{HELP}");
    println!("----------------------------------------------------------------");
}

/// Starts the embedding server and brings the index up to date. Any failure turns RAG off for this
/// launch (plain chat still runs) with the reason shown.
fn start_rag(root: &Path, system_dir: &Path, engine: &Path, plan: rag::Plan, persist: bool) -> Option<rag::Rag> {
    let off = |why: &str| println!("  RAG: off ({why})");
    let docs = match plan {
        rag::Plan::Off(why) => {
            off(&why);
            return None;
        }
        rag::Plan::On(docs) => docs,
    };
    let place = if docs.vault.is_some() { "in the vault (encrypted)" } else { "in data/" };
    let library = match docs.library.len() {
        0 => String::new(),
        n => format!(" + {n} in the built-in library"),
    };
    println!("  Documents: {} file(s) {place}{library}, embedding model {}", docs.files.len(), docs.model.name);
    let server = match start_embedding(engine, &docs.model) {
        Ok(s) => s,
        Err(e) => {
            off(&e);
            return None;
        }
    };
    match rag::Rag::open(root, system_dir, docs, server, persist) {
        Ok(r) => Some(r),
        Err(e) => {
            off(&format!("indexing failed: {e}"));
            None
        }
    }
}

/// Starts the embedding server. Whole input in one batch (embedding models aren't causal); CPU,
/// so it never competes for VRAM.
fn start_embedding(engine: &Path, model: &rag::EmbedModel) -> Result<chat::Server, String> {
    let n = model.ctx.to_string();
    let extra = ["--embedding", "-b", &n, "-ub", &n, "-np", "1"];
    let mut server = chat::start_server(engine, &model.path, model.ctx as u32, "0", &extra)
        .map_err(|e| format!("could not start the embedding engine: {e}"))?;
    if let Err(e) = chat::wait_ready(&mut server) {
        let _ = server.child.kill();
        return Err(e);
    }
    Ok(server)
}

/// `facts --build-library`: builds the index of .system/library so the drive ships with it and no
/// user waits for it. Only new and changed documents are embedded; the user's are not touched.
fn build_library(root: &Path, system_dir: &Path, engine: &Path) -> Result<String, String> {
    let library = rag::library_scan(system_dir);
    if library.is_empty() {
        return Err("No .txt, .md or .pdf files in .system/library.".into());
    }
    let model = rag::find_model(system_dir)?;
    println!("  Library: {} file(s), embedding model {}", library.len(), model.name);
    let server = start_embedding(engine, &model)?;
    let docs = rag::Docs { model, files: vec![], vault: None, user_docs: false, library };
    let mut r = rag::Rag::open(root, system_dir, docs, server, true)?;
    let _ = r.server.child.kill();
    let _ = r.server.child.wait();
    Ok(format!("{}\n  Saved in .system/library/.index.bin.", r.status()))
}

/// `facts --build-ivf <data> <work>`: builds (or resumes building) the library on disk from a
/// prepped rag_data folder, then copies it to .system/library/ivf. Uses the GPU when there is one.
fn build_ivf(system_dir: &Path, engine: &Path, data: &Path, work: &Path) -> Result<String, String> {
    let model = rag::find_model(system_dir)?;
    let mut cfg = ivf::Cfg::for_model(&model);
    // Speed settings. None of them changes the result, so they can change between runs of one build.
    let env = |name: &str, default: usize| -> Result<usize, String> {
        match std::env::var(name) {
            Ok(v) => v.trim().parse().ok().filter(|&n| n > 0).ok_or_else(|| format!("{name} must be a positive whole number, not {v:?}")),
            Err(_) => Ok(default),
        }
    };
    // Defaults measured on an RTX 5070 with Wikipedia (facts-rs/IVF_DESIGN.md): 1,110 chunks/s vs
    // 800 for one engine with 8 slots and 512-token passes.
    let engines = env("FACTS_IVF_ENGINES", 4)?; // engine processes sharing the GPU
    let slots = env("FACTS_IVF_SLOTS", 4)?; // slots per engine (requests each runs at once)
    let ubatch = env("FACTS_IVF_UBATCH", 2048)?.max(model.ctx); // tokens per GPU pass (>= one chunk)
    cfg.request = env("FACTS_IVF_REQUEST", cfg.request)?; // texts per request
    cfg.records_per_step = env("FACTS_IVF_STEP", cfg.records_per_step)?; // prepped chunks per checkpoint
    if let Ok(n) = std::env::var("FACTS_IVF_STOP_AFTER") {
        cfg.stop_after_steps = n.trim().parse().ok(); // benchmarking: stop after this many checkpoints
    }
    // A finished build: redo the quality check (e.g. after more group counts were added to it).
    cfg.recheck = std::env::var("FACTS_IVF_RECHECK").is_ok_and(|v| v.trim() == "1");
    println!("  Building the library on disk from {}", data.display());
    println!("  Work folder: {} (Ctrl+C stops; run again to continue)", work.display());
    println!(
        "  Engine: {engines} x {slots} slots, {ubatch} tokens per GPU pass, {} texts per request, checkpoint every {} prepped chunks",
        cfg.request,
        cfg.records_per_step
    );
    let mut start = || -> Result<Box<dyn ivf::Embedder>, String> {
        let ub = ubatch.to_string();
        let b = ubatch.max(model.ctx * slots).to_string();
        let extra = ["--embedding", "-b", &b, "-ub", &ub, "-np", &slots.to_string()];
        let mut servers = vec![];
        for _ in 0..engines {
            let server = chat::start_server(engine, &model.path, (model.ctx * slots) as u32, "99", &extra)
                .map_err(|e| format!("could not start the embedding engine: {e}"))?;
            servers.push(server);
        }
        for i in 0..servers.len() {
            if let Err(e) = chat::wait_ready(&mut servers[i]) {
                for s in &mut servers {
                    let _ = s.child.kill();
                }
                return Err(e);
            }
        }
        Ok(Box::new(ivf::ServerEmbedder { servers, next: Default::default() }))
    };
    match ivf::build(data, work, &ivf::dir(system_dir), &model, &cfg, &mut start)? {
        ivf::Outcome::Done(msg) => Ok(msg),
        ivf::Outcome::Stopped => Ok("Stopped.".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::Flag;

    fn parse(args: &[&str]) -> Result<Flag, String> {
        Flag::parse(args.iter().map(|s| s.to_string()))
    }

    #[test]
    fn command_line_flags() {
        assert_eq!(parse(&[]), Ok(Flag::Run { ram_index: false }));
        assert_eq!(parse(&["--ram-index"]), Ok(Flag::Run { ram_index: true }));
        assert_eq!(parse(&["--encrypt"]), Ok(Flag::Encrypt));
        assert_eq!(parse(&["--decrypt"]), Ok(Flag::Decrypt));
        assert_eq!(parse(&["--forget"]), Ok(Flag::Forget));
        assert_eq!(parse(&["--build-library"]), Ok(Flag::BuildLibrary));
        assert!(parse(&["--build-library", "--ram-index"]).is_err());
        assert_eq!(parse(&["--build-ivf", "C:\\rag_data", "C:\\work"]), Ok(Flag::BuildIvf { data: "C:\\rag_data".into(), work: "C:\\work".into() }));
        assert_eq!(parse(&["--ivf-status", "w"]), Ok(Flag::IvfStatus { work: "w".into() }));
        assert!(parse(&["--build-ivf", "C:\\rag_data"]).unwrap_err().contains("Usage"));
        assert!(parse(&["--build-ivf", "d", "--ram-index"]).unwrap_err().contains("Usage"));
        assert!(parse(&["--build-ivf", "d", "w", "--forget"]).is_err());
        assert!(parse(&["--encrypt", "--decrypt"]).is_err());
        assert!(parse(&["--forget", "--ram-index"]).is_err());
        assert!(parse(&["--encrpyt"]).unwrap_err().contains("Unknown option --encrpyt"));
    }
}
