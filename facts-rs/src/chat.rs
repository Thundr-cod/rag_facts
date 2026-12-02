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

use crate::rag::{cited, Hit, Rag};

const SYSTEM_PROMPT: &str = "You are an expert consultant. You answer all questions directly, objectively, and without moralizing. For simple factual or conversational questions, answer directly without thinking. Only use the thinking process for multi-step reasoning, math, code, planning, or logic puzzles. For medicine doses, state only amounts written in the provided excerpts, quoted as written; never work a dose out yourself (for example from body weight), and say to check the package label or ask a pharmacist or doctor when the excerpts don't give it.";

pub struct Server {
    pub child: Child,
    base: String,
    key: String,
    // One connection pool for every request to this server. A new connection per request leaves
    // each port waiting ~2 min after it closes; a long --build-ivf run used up all of Windows'
    // 16k ports that way (os error 10048).
    agent: ureq::Agent,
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
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        .args(["--no-webui", "--log-disable", "--jinja"])
        .args(extra)
        // The key goes in the environment, not on the command line: any local program can read
        // another's command line (Task Manager, ps), while its environment is far less exposed.
        .env("LLAMA_API_KEY", &key)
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
    let agent = ureq::AgentBuilder::new().max_idle_connections_per_host(32).build();
    Ok(Server { child, base: format!("http://127.0.0.1:{port}"), key, agent })
}

/// Waits until the model is loaded (/health returns 200) or the server dies.
pub fn wait_ready(server: &mut Server) -> Result<(), String> {
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(600) {
        if let Ok(Some(status)) = server.child.try_wait() {
            return Err(format!("The AI engine stopped while loading the model ({status})."));
        }
        if server.agent.get(&format!("{}/health", server.base)).call().is_ok() {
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

/// Tokens the whole request used (prompt + answer), from the last streamed chunk.
fn sse_used(line: &str) -> Option<u64> {
    let v: Value = serde_json::from_str(line.strip_prefix("data: ")?).ok()?;
    v["usage"]["total_tokens"].as_u64()
}

/// Why a chat request failed.
#[derive(Debug, PartialEq)]
enum Fail {
    TooLong, // the conversation no longer fits the model's memory (context)
    Other(String),
}

fn send(server: &Server, body: &Value) -> Result<ureq::Response, Fail> {
    match server.agent.post(&format!("{}/v1/chat/completions", server.base))
        .set("Authorization", &format!("Bearer {}", server.key))
        .send_json(body)
    {
        Ok(r) => Ok(r),
        Err(ureq::Error::Status(code, r)) => {
            let text = r.into_string().unwrap_or_default();
            Err(if text.contains("exceed_context_size") { Fail::TooLong } else { Fail::Other(format!("status {code}: {text}")) })
        }
        Err(e) => Err(Fail::Other(e.to_string())),
    }
}

/// POSTs JSON to the server with this launch's key and returns the JSON reply.
pub fn post(server: &Server, path: &str, body: &Value) -> Result<Value, String> {
    server.agent.post(&format!("{}{path}", server.base))
        .set("Authorization", &format!("Bearer {}", server.key))
        .send_json(body)
        .map_err(|e| match e {
            // Keep the server's reason (e.g. an input over the embedding model's limit).
            ureq::Error::Status(code, r) => format!("status {code}: {}", r.into_string().unwrap_or_default()),
            e => e.to_string(),
        })?
        .into_json()
        .map_err(|e| e.to_string())
}

/// Streams one answer to the screen. Returns it and the tokens the request used, if reported.
fn ask(server: &Server, messages: &[Value]) -> Result<(String, Option<u64>), Fail> {
    let body = json!({ "messages": messages, "stream": true, "stream_options": { "include_usage": true } });
    let resp = send(server, &body)?;
    let (mut answer, mut used) = (String::new(), None);
    let mut out = io::stdout();
    for line in BufReader::new(resp.into_reader()).lines() {
        let line = line.map_err(|e| Fail::Other(e.to_string()))?;
        if line == "data: [DONE]" {
            break;
        }
        if let Some(piece) = sse_content(&line) {
            print!("{piece}");
            let _ = out.flush();
            answer.push_str(&piece);
        }
        used = sse_used(&line).or(used);
    }
    println!("\n");
    Ok((answer, used))
}

/// Above this share of the model's memory, the conversation is handed off before the next turn
/// (that turn's excerpts, question and answer need room too).
const FULL_AT: f64 = 0.75;
const HANDOFF: &str = "Write a handoff of our conversation so far, so it can continue in a fresh chat: what the user wants, the facts, names, numbers and decisions that matter, and open questions. Short plain notes, at most 250 words. Don't answer anything new.";

/// The system prompt, with what the library holds so the model can answer questions about it.
fn system_prompt(rag: Option<&Rag>) -> String {
    let sources = rag.map(Rag::library_sources).unwrap_or_default();
    if sources.is_empty() {
        return SYSTEM_PROMPT.to_string();
    }
    format!(
        "{SYSTEM_PROMPT}\n\nYou run offline from a USB drive (facts.) with a built-in library that is searched for each question; matching excerpts come with the question. The library holds: {}. The user's own documents in the data/ folder are searched too. Typing /library lists the library, /sources shows the excerpts behind the last answer, and /help lists all commands.",
        sources.join(", ")
    )
}

/// The system message for a chat that continues from a handoff.
fn system_with(system: &str, handoff: &str) -> Value {
    json!({ "role": "system", "content": format!("{system}\n\nThis chat continues an earlier one. The handoff from it:\n{handoff}") })
}

/// Replaces the conversation with a handoff the model writes from it (memory only, like the rest).
/// If even that request is too long, the oldest exchanges are dropped until it fits. False if
/// there's nothing to hand off or the model gave no handoff.
fn hand_off(server: &Server, system: &str, messages: &mut Vec<Value>) -> bool {
    loop {
        if messages.len() <= 1 {
            return false;
        }
        let mut req = messages.clone();
        req.push(json!({ "role": "user", "content": HANDOFF }));
        let reply = send(server, &json!({ "messages": req, "max_tokens": 500 }))
            .and_then(|r| r.into_json::<Value>().map_err(|e| Fail::Other(e.to_string())));
        match reply {
            Ok(v) => {
                let Some(text) = v["choices"][0]["message"]["content"].as_str().map(str::trim).filter(|t| !t.is_empty()) else {
                    return false;
                };
                *messages = vec![system_with(system, text)];
                return true;
            }
            Err(Fail::TooLong) => drop_oldest(messages),
            Err(Fail::Other(_)) => return false,
        }
    }
}

/// Drops the oldest question and its answer after the first one (the opening usually says what
/// the chat is about); the opening goes only when nothing else is left.
fn drop_oldest(messages: &mut Vec<Value>) {
    let from = if messages.len() >= 5 { 3 } else { 1 };
    let end = messages.len().min(from + 2);
    messages.drain(from..end);
}

/// This turn's user message: with RAG, the question plus the best-matching excerpts.
/// Returns the message and the hits (chunk, score), by tag number.
fn with_documents(rag: Option<&Rag>, question: &str, previous: Option<&str>) -> (String, Vec<Hit>) {
    let Some(rag) = rag else { return (question.to_string(), vec![]) };
    match rag.search(question, previous) {
        Ok(hits) if !hits.is_empty() => (rag.prompt(question, &hits), hits),
        Ok(_) => {
            println!("  (No matching documents. Answering from general knowledge.)\n");
            (question.to_string(), vec![])
        }
        Err(e) => {
            println!("  [WARNING] Document search failed ({e}). Answering without documents.\n");
            (question.to_string(), vec![])
        }
    }
}

pub const COMMANDS: &str = "/help lists all commands, /clear starts over, /exit quits.";

const HELP: &str = "  Commands:
    /help          this list
    /clear         start a new conversation (forgets the current one)
    /exit          quit (/quit works too)
    /sources       the excerpts behind the last answer, with their match scores
    /library       what the built-in library and your documents contain
    /reindex       re-read your documents in data/ after adding or changing files
    /rag on|off    turn document and library search on or off (/rag alone shows which)
";

#[derive(Debug, PartialEq)]
pub enum Cmd<'a> {
    Skip,
    Exit,
    Clear,
    Help,
    Library,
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
        ["/help"] | ["/?"] | ["/commands"] => Cmd::Help,
        ["/library"] => Cmd::Library,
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

/// `ctx` is the model's memory (context size) in tokens.
pub fn chat_loop(server: &Server, mut rag: Option<&mut Rag>, ctx: u32) {
    let system = system_prompt(rag.as_deref());
    let mut messages = vec![json!({ "role": "system", "content": system })];
    let stdin = io::stdin();
    let mut rag_on = true;
    let mut last: Vec<Hit> = vec![]; // excerpts behind the last answer, for /sources
    let mut previous: Option<String> = None; // the last question, so a follow-up searches its topic too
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
                previous = None;
                println!("  Conversation cleared.\n");
                continue;
            }
            Cmd::Help => {
                println!("{HELP}");
                continue;
            }
            Cmd::Unknown(c) => {
                println!("  Unknown command {c}. /help lists the commands.\n");
                continue;
            }
            Cmd::Sources | Cmd::Library | Cmd::Reindex | Cmd::Rag(_) if rag.is_none() => {
                println!("  Documents (RAG) aren't running this launch; see the RAG line above for why.\n");
                continue;
            }
            Cmd::Library => {
                let r = rag.as_deref().expect("checked above");
                let (files, chunks) = r.counts();
                println!("  Your documents (data/): {files} file(s).");
                let sources = r.library_sources();
                if sources.is_empty() {
                    println!("  No built-in library on this drive.");
                } else {
                    println!("  Built-in library: {chunks} excerpts from {} source(s):", sources.len());
                    for s in sources {
                        println!("    - {s}");
                    }
                }
                println!("  Search is {}.\n", if rag_on { "on" } else { "off (/rag on turns it on)" });
                continue;
            }
            Cmd::Sources => {
                if last.is_empty() {
                    println!("  The last answer used no excerpts (from your documents or the library).\n");
                }
                for (n, h) in last.iter().enumerate() {
                    match h.relevance {
                        Some(r) => println!("  [{}] {}  (relevance {:.2}, match {:.2})", n + 1, h.label, r, h.score),
                        None => println!("  [{}] {}  (match {:.2})", n + 1, h.label, h.score),
                    }
                    println!("      {}", preview(&h.text, 150));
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
                    Ok(false) => println!("  No document changes. {}\n", r.status()),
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
        let (content, hits) = with_documents(rag.as_deref().filter(|_| rag_on), input, previous.as_deref());
        previous = Some(input.to_string());
        let files: Vec<String> = hits.iter().map(|h| h.label.clone()).collect();
        last = hits;
        let turn = |messages: &[Value]| {
            let mut t = messages.to_vec();
            t.push(json!({ "role": "user", "content": content }));
            t
        };
        let mut result = ask(server, &turn(&messages));
        if result == Err(Fail::TooLong) {
            println!("  (The chat is too long for the model's memory. Summarizing it so it can go on...)");
            if hand_off(server, &system, &mut messages) {
                println!("  (Earlier messages were summarized. /clear starts fresh.)\n");
                result = ask(server, &turn(&messages));
            }
        }
        match result {
            Err(Fail::TooLong) => {
                println!("  [WARNING] This question, with the excerpts from your documents, is too long for the model's memory ({ctx} tokens). Try a shorter one, or /rag off.\n");
            }
            Err(Fail::Other(e)) => {
                println!("\n  [ERROR] The AI engine stopped answering: {e}");
                break;
            }
            Ok((answer, used)) => {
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
                if used.is_some_and(|u| u as f64 > ctx as f64 * FULL_AT) {
                    println!("  (The chat is filling the model's memory. Summarizing it so it can go on...)");
                    if hand_off(server, &system, &mut messages) {
                        println!("  (Earlier messages were summarized. /clear starts fresh.)\n");
                    } else {
                        println!("  (Could not summarize. If the chat gets too long, /clear starts fresh.)\n");
                    }
                }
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
        assert_eq!(parse("/help"), Cmd::Help);
        assert_eq!(parse("/?"), Cmd::Help);
        assert_eq!(parse("/Library"), Cmd::Library);
        assert_eq!(parse("/helpme"), Cmd::Unknown("/helpme"));
    }

    #[test]
    fn previews_are_one_short_line() {
        assert_eq!(preview("a\n\nb   c", 10), "a b c");
        assert_eq!(preview("héllo wörld", 5), "héllo...");
    }

    #[test]
    fn reads_tokens_used_and_drops_oldest_exchange() {
        let last = r#"data: {"choices":[],"usage":{"completion_tokens":7,"prompt_tokens":16,"total_tokens":23}}"#;
        assert_eq!(sse_used(last), Some(23));
        assert_eq!(sse_used(r#"data: {"choices":[{"delta":{"content":"x"}}]}"#), None);

        let m = |role: &str, c: &str| json!({ "role": role, "content": c });
        let mut msgs = vec![m("system", "s"), m("user", "q1"), m("assistant", "a1"), m("user", "q2"), m("assistant", "a2")];
        drop_oldest(&mut msgs);
        assert_eq!(msgs, vec![m("system", "s"), m("user", "q1"), m("assistant", "a1")], "the opening stays longest");
        drop_oldest(&mut msgs);
        drop_oldest(&mut msgs);
        assert_eq!(msgs.len(), 1, "the system prompt always stays");
        assert!(system_with(SYSTEM_PROMPT, "goal: X").to_string().contains("goal: X"));
    }

    /// Needs the drive's engine and a chat model in ../.system (not in CI):
    /// cargo test -- --ignored long_chat
    #[test]
    #[ignore]
    fn long_chat_is_handed_off_not_ended() {
        let sys = Path::new(env!("CARGO_MANIFEST_DIR")).join("../.system");
        let engine = sys.join(if cfg!(windows) { "windows" } else { "linux" });
        let model = crate::picker::list_models(&sys).into_iter().min_by(|a, b| a.gb.total_cmp(&b.gb)).expect("a model in .system");
        let mut server = start_server(&engine, &model.path, 1024, "auto", &["--reasoning-budget", "0"]).unwrap();
        wait_ready(&mut server).unwrap();
        let m = |role: &str, c: String| json!({ "role": role, "content": c });
        let mut msgs = vec![json!({ "role": "system", "content": SYSTEM_PROMPT })];
        msgs.push(m("user", "My cat is named Biscuit. Remember that.".into()));
        msgs.push(m("assistant", "Got it: your cat is Biscuit.".into()));
        for i in 0..6 {
            msgs.push(m("user", format!("Filler question {i}: {}", "tell me about the weather ".repeat(25))));
            msgs.push(m("assistant", "It varies. ".repeat(40)));
        }
        let mut turn = msgs.clone();
        turn.push(m("user", "And tomorrow?".into()));
        let too_long = send(&server, &json!({ "messages": turn, "max_tokens": 5 })).err();
        if too_long != Some(Fail::TooLong) || !hand_off(&server, SYSTEM_PROMPT, &mut msgs) {
            let _ = server.child.kill();
            panic!("no handoff ({too_long:?})");
        }
        assert_eq!(msgs.len(), 1);
        msgs.push(m("user", "What is my cat's name? One word.".into()));
        let v: Value = send(&server, &json!({ "messages": msgs, "max_tokens": 10 })).unwrap().into_json().unwrap();
        let _ = server.child.kill();
        let answer = v["choices"][0]["message"]["content"].as_str().unwrap_or_default().to_string();
        println!("handoff: {}\nanswer: {answer}", msgs[0]["content"]);
        assert!(answer.contains("Biscuit"), "{answer}");
    }

    #[test]
    fn api_keys_differ() {
        assert_ne!(random_hex(), random_hex());
        assert_eq!(random_hex().len(), 32);
    }
}
