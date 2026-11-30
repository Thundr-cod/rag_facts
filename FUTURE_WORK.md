# Future work

Known issues found in the 0.0.6 audit, not fixed yet. Smallest fix named for each.

## Small bugs

- **Long non-Latin questions break document search** (`facts-rs/src/rag.rs`, `Rag::search`).
  The question is cut to `target_tokens * 4` characters, assuming ~4 characters per token. Chinese or
  Japanese is ~1 token per character, so a long question goes over the embedding model's 512-token
  limit, the embed request fails, and the answer comes without documents.
  Fix: count the question's tokens once with `count_tokens` and cut it in proportion when it's over.

- **A mistyped passphrase can be reported as "could not open the vault"** (`facts-rs/src/vault.rs`,
  `Vault::unlock`). With `.key-copy.age` damaged and the passphrase mistyped, the damaged copy's
  error overwrites `Wrong`, so there is no retry and the reason is wrong.
  Fix: keep `Unlock::Wrong` once seen; only replace `err` while it isn't `Wrong`.

- **Typing a non-UTF-8 character ends the chat** (`facts-rs/src/chat.rs`, `chat_loop`; also
  `rag::ask`). In a terminal not set to UTF-8 (e.g. a Latin-1 Linux locale), `read_line` returns an
  error, which `unwrap_or(0)` treats as end of input, and the AI stops.
  Fix: `read_until(b'\n', &mut buf)` and `String::from_utf8_lossy`.

## Lean

- **Two POST helpers do the same job** (`facts-rs/src/chat.rs`, `send` and `post`). Both build a
  request with the auth header. Keep `send`; make `post` call it and `into_json`. About -6 lines.

- **Wrappers that only pass calls through.** `rag::pdf_pages` only calls `pdf_pages_within` with a
  fixed timeout (no other caller), and `Vault::decrypt` only exists for `decrypt_io` (which needs an
  `unreachable!()`). Fold each pair into one function. About -10 lines.
