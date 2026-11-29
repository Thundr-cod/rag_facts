//! Runs the chat: starts llama-server on 127.0.0.1 with a per-launch API key, then a terminal chat
//! loop that streams answers. The conversation lives in memory only; nothing is written to disk.

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::io::{self, BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::thread::sleep;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::rag::{cited, Rag};

const SYSTEM_PROMPT: &str = "You are an expert consultant. You answer all questions directly, objectively, and without moralizing. For simple factual or conversational questions, answer directly without thinking. Only use the thinking process for multi-step reasoning, math, code, planning, or logic puzzles.";

pub struct Server {
    pub child: Child,
    base: String,
    key: String,
}

/// Random enough for a local API key: RandomState is seeded from the OS per process.
fn random_hex() -> String {
    let a = RandomState::new().build_hasher().finish();
    let b = RandomState::new().build_hasher().finish();
    format!("{a:016x}{b:016x}")
}

pub fn start_server(engine_dir: &Path, model: &Path, ctx: u32, ngl: &str, extra: &[&str]) -> io::Result<Server> {
    // Ask the OS for a free port, then hand it to llama-server.
    let port = TcpListener::bind("127.0.0.1:0")?.local_addr()?.port();
    let key = random_hex();
    let exe = engine_dir.join(format!("llama-server{}", std::env::consts::EXE_SUFFIX));
    let child = Command::new(exe)
        .arg("-m").arg(model)
        .args(["-c", &ctx.to_string(), "-ngl", ngl])
        .args(["--host", "127.0.0.1", "--port", &port.to_string(), "--api-key", &key])
        .args(["--no-webui", "--log-disable", "--jinja"])
        .args(extra)
        // Engine libraries sit next to the binary on Linux and Mac (Windows finds DLLs there already).
        .env("LD_LIBRARY_PATH", engine_dir)
        .env("DYLD_LIBRARY_PATH", engine_dir)
        // Known Vulkan driver hangs (same as the old launchers).
        .env("GGML_VK_DISABLE_COOPMAT", "1")
        .env("VK_LOADER_LAYERS_DISABLE", "~implicit~")
        .stdin(Stdio::null()) // the chat reads stdin; the engine must not
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    Ok(Server { child, base: format!("http://127.0.0.1:{port}"), key })
}

/// Waits until the model is loaded (/health returns 200) or the server dies.
pub fn wait_ready(server: &mut Server) -> Result<(), String> {
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(600) {
        if let Ok(Some(status)) = server.child.try_wait() {
            return Err(format!("The AI engine stopped while loading the model ({status})."));
        }
        if ureq::get(&format!("{}/health", server.base)).call().is_ok() {
            return Ok(());
        }
        sleep(Duration::from_millis(500));
    }
    Err("The model took more than 10 minutes to load.".into())
}

/// Content of one streamed chunk ("data: {...}" line), if any.
pub fn sse_content(line: &str) -> Option<String> {
    let data = line.strip_prefix("data: ")?;
    let v: Value = serde_json::from_str(data).ok()?;
    v["choices"][0]["delta"]["content"].as_str().map(str::to_owned)
}

/// POSTs JSON to the server with this launch's key and returns the JSON reply.
pub fn post(server: &Server, path: &str, body: &Value) -> Result<Value, String> {
    ureq::post(&format!("{}{path}", server.base))
        .set("Authorization", &format!("Bearer {}", server.key))
        .send_json(body)
        .map_err(|e| e.to_string())?
        .into_json()
        .map_err(|e| e.to_string())
}

fn ask(server: &Server, messages: &[Value]) -> Result<String, String> {
    let resp = ureq::post(&format!("{}/v1/chat/completions", server.base))
        .set("Authorization", &format!("Bearer {}", server.key))
        .send_json(json!({ "messages": messages, "stream": true }))
        .map_err(|e| e.to_string())?;
    let mut answer = String::new();
    let mut out = io::stdout();
    for line in BufReader::new(resp.into_reader()).lines() {
        let line = line.map_err(|e| e.to_string())?;
        if line == "data: [DONE]" {
            break;
        }
        if let Some(piece) = sse_content(&line) {
            print!("{piece}");
            let _ = out.flush();
            answer.push_str(&piece);
        }
    }
    println!("\n");
    Ok(answer)
}

/// This turn's user message: with RAG, the question plus the best-matching excerpts.
/// Returns the message and the hits (chunk, score), by tag number.
fn with_documents(rag: Option<&Rag>, question: &str) -> (String, Vec<(usize, f32)>) {
    let Some(rag) = rag else { return (question.to_string(), vec![]) };
    match rag.search(question) {
        Ok(hits) if !hits.is_empty() => (rag.prompt(question, &hits), hits),
        Ok(_) => {
            println!("  (No matching documents in data/. Answering from general knowledge.)\n");
            (question.to_string(), vec![])
        }
        Err(e) => {
            println!("  [WARNING] Document search failed ({e}). Answering without documents.\n");
            (question.to_string(), vec![])
        }
    }
}

pub const COMMANDS: &str = "/clear starts over, /exit quits, /sources /reindex /rag on|off for documents.";

#[derive(Debug, PartialEq)]
pub enum Cmd<'a> {
    Skip,
    Exit,
    Clear,
    Sources,
    Reindex,
    Rag(Option<bool>), // /rag alone shows whether it's on
    Unknown(&'a str),
    Ask(&'a str),
}

pub fn parse(input: &str) -> Cmd<'_> {
    let input = input.trim();
    if !input.starts_with('/') {
        return if input.is_empty() { Cmd::Skip } else { Cmd::Ask(input) };
    }
    let words: Vec<String> = input.split_whitespace().map(str::to_lowercase).collect();
    match words.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["/exit"] | ["/quit"] => Cmd::Exit,
        ["/clear"] => Cmd::Clear,
        ["/sources"] => Cmd::Sources,
        ["/reindex"] => Cmd::Reindex,
        ["/rag"] => Cmd::Rag(None),
        ["/rag", "on"] => Cmd::Rag(Some(true)),
        ["/rag", "off"] => Cmd::Rag(Some(false)),
        _ => Cmd::Unknown(input),
    }
}

/// The first `max` characters of a chunk on one line, for /sources.
pub fn preview(text: &str, max: usize) -> String {
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    match flat.char_indices().nth(max) {
        Some((i, _)) => format!("{}...", &flat[..i]),
        None => flat,
    }
}

pub fn chat_loop(server: &Server, mut rag: Option<&mut Rag>) {
    let mut messages = vec![json!({ "role": "system", "content": SYSTEM_PROMPT })];
    let stdin = io::stdin();
    let mut rag_on = true;
    let mut last: Vec<(usize, f32)> = vec![]; // excerpts behind the last answer, for /sources
    loop {
        print!("> ");
        let _ = io::stdout().flush();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
            break; // EOF (Ctrl+Z / Ctrl+D)
        }
        let input = match parse(&line) {
            Cmd::Skip => continue,
            Cmd::Exit => break,
            Cmd::Clear => {
                messages.truncate(1);
                last.clear();
                println!("  Conversation cleared.\n");
                continue;
            }
            Cmd::Unknown(c) => {
                println!("  Unknown command {c}. Commands: {COMMANDS}\n");
                continue;
            }
            Cmd::Sources | Cmd::Reindex | Cmd::Rag(_) if rag.is_none() => {
                println!("  Documents (RAG) aren't running this launch; see the RAG line above for why.\n");
                continue;
            }
            Cmd::Sources => {
                let r = rag.as_deref().expect("checked above");
                if last.is_empty() {
                    println!("  The last answer used no excerpts from your documents.\n");
                }
                for (n, &(c, score)) in last.iter().enumerate() {
                    println!("  [{}] {}  (score {score:.2})", n + 1, r.label(c));
                    println!("      {}", preview(&r.index.chunks[c].text, 150));
                }
                if !last.is_empty() {
                    println!();
                }
                continue;
            }
            Cmd::Reindex => {
                let r = rag.as_deref_mut().expect("checked above");
                match r.reindex() {
                    Ok(true) => println!("  {}\n", r.status()),
                    Ok(false) => println!("  No changes in data/. {}\n", r.status()),
                    Err(e) => println!("  [WARNING] Re-indexing failed ({e}); still using the previous index.\n"),
                }
                last.clear(); // chunk numbers may have moved
                continue;
            }
            Cmd::Rag(set) => {
                rag_on = set.unwrap_or(rag_on);
                println!("  Document search is {} for this session.\n", if rag_on { "on" } else { "off" });
                continue;
            }
            Cmd::Ask(q) => q,
        };
        // Excerpts go in this turn only; history keeps the plain question so context doesn't fill up.
        let (content, hits) = with_documents(rag.as_deref().filter(|_| rag_on), input);
        let files: Vec<String> = hits.iter().map(|&(c, _)| rag.as_deref().map_or(String::new(), |r| r.label(c))).collect();
        last = hits;
        let mut turn = messages.clone();
        turn.push(json!({ "role": "user", "content": content }));
        match ask(server, &turn) {
            Ok(answer) => {
                let tags = cited(&answer, files.len());
                if !tags.is_empty() {
                    let list: Vec<String> = tags.iter().map(|&t| format!("[{t}] {}", files[t - 1])).collect();
                    println!("  Sources: {}\n", list.join(", "));
                } else if !files.is_empty() {
                    // The model didn't cite: still show which documents it was given.
                    let mut uniq: Vec<&str> = vec![];
                    for f in &files {
                        if !uniq.contains(&f.as_str()) {
                            uniq.push(f);
                        }
                    }
                    println!("  Documents searched: {}\n", uniq.join(", "));
                }
                messages.push(json!({ "role": "user", "content": input }));
                messages.push(json!({ "role": "assistant", "content": answer }));
            }
            Err(e) => {
                println!("\n  [ERROR] The AI engine stopped answering: {e}");
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_streamed_chunks() {
        let line = r#"data: {"choices":[{"index":0,"delta":{"content":"Paris"}}]}"#;
        assert_eq!(sse_content(line).as_deref(), Some("Paris"));
        assert_eq!(sse_content(r#"data: {"choices":[{"delta":{}}]}"#), None);
        assert_eq!(sse_content(": keep-alive"), None);
    }

    #[test]
    fn parses_commands() {
        assert_eq!(parse("  \n"), Cmd::Skip);
        assert_eq!(parse("What is RAG?\n"), Cmd::Ask("What is RAG?"));
        assert_eq!(parse("/EXIT"), Cmd::Exit);
        assert_eq!(parse("/quit"), Cmd::Exit);
        assert_eq!(parse("/clear"), Cmd::Clear);
        assert_eq!(parse("/sources"), Cmd::Sources);
        assert_eq!(parse("/reindex "), Cmd::Reindex);
        assert_eq!(parse("/rag"), Cmd::Rag(None));
        assert_eq!(parse("/rag  On"), Cmd::Rag(Some(true)));
        assert_eq!(parse("/rag off"), Cmd::Rag(Some(false)));
        assert_eq!(parse("/rag maybe"), Cmd::Unknown("/rag maybe"));
        assert_eq!(parse("/help"), Cmd::Unknown("/help"));
    }

    #[test]
    fn previews_are_one_short_line() {
        assert_eq!(preview("a\n\nb   c", 10), "a b c");
        assert_eq!(preview("héllo wörld", 5), "héllo...");
    }

    #[test]
    fn api_keys_differ() {
        assert_ne!(random_hex(), random_hex());
        assert_eq!(random_hex().len(), 32);
    }
}
