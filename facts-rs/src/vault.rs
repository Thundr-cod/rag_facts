//! Opt-in passphrase encryption (off by default). When it's on, documents live in
//! <drive>/.system/vault/ as one age file per document (`<path in data/>.age`, so file names stay
//! visible), and the RAG index is saved as .system/rag/index.bin.age. Everything is decrypted into
//! memory only.
//!
//! Each vault has its own random age key (X25519), stored locked with the passphrase (scrypt) in
//! .system/vault/.key.age, plus an identical .key-copy.age so one bad sector can't lose every
//! document. Unlocking costs one slow scrypt step per launch; documents and the index are then
//! encrypted to that key, which is instant. Everything is standard age: if facts is ever gone,
//! `age -d -i .key.age -o notes.md notes.md.age` opens a document (age asks for the passphrase).

use std::fs;
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};

use age::secrecy::{ExposeSecret, SecretString};
use zeroize::Zeroizing;

use crate::rag::FileEntry;

/// scrypt cost N = 2^18 (256 MB, about a second on a recent PC) for the key file. Fixed rather
/// than age's per-PC calibration: a drive encrypted on a fast PC must still open on a slow one.
const LOG_N: u8 = 18;
const KEYS: [&str; 2] = [".key.age", ".key-copy.age"]; // hidden, so never listed as documents
pub const TRIES: usize = 3;

pub type Plain = Zeroizing<Vec<u8>>;

pub struct Vault {
    dir: PathBuf,
    recipient: age::x25519::Recipient,
    identity: age::x25519::Identity,
}

pub fn dir(system_dir: &Path) -> PathBuf {
    system_dir.join("vault")
}

/// Vaulted documents without unlocking (names and sizes aren't secret).
pub fn scan(system_dir: &Path) -> Vec<FileEntry> {
    scan_dir(&dir(system_dir))
}

fn scan_dir(dir: &Path) -> Vec<FileEntry> {
    crate::rag::scan_ext(dir, &[".age"])
        .into_iter()
        .filter_map(|f| Some(FileEntry { path: f.path.strip_suffix(".age")?.to_string(), ..f }))
        .collect()
}

/// Encryption is on while .system/vault/ exists.
pub fn is_on(system_dir: &Path) -> bool {
    dir(system_dir).is_dir()
}

/// Asks for a secret without echoing it. When stdin isn't a terminal (a script or test harness
/// piping input) it reads a plain line instead.
pub fn read_secret(prompt: &str) -> SecretString {
    let line = if io::stdin().is_terminal() {
        rpassword::prompt_password(prompt).unwrap_or_default()
    } else {
        print!("{prompt}");
        let _ = io::stdout().flush();
        let mut s = String::new();
        let _ = io::stdin().lock().read_line(&mut s);
        println!();
        let end = s.trim_end_matches(['\r', '\n']).len();
        s.truncate(end);
        s
    };
    SecretString::from(line)
}

fn is_empty(s: &SecretString) -> bool {
    s.expose_secret().is_empty()
}

fn same(a: &SecretString, b: &SecretString) -> bool {
    a.expose_secret() == b.expose_secret()
}

pub const LIMITS: &str = "  Before you turn it on:
  - If you forget the passphrase, your documents are gone. Nobody can recover them.
  - Flash drives spread writes across the chip, so documents deleted from data/ may still be
    recoverable with lab tools. For the strongest protection, turn encryption on before adding files.
  - File names stay readable in .system/vault/. Models, engines and the model pick are not
    encrypted (they hold nothing personal).
  - The hidden .key.age and .key-copy.age files in .system/vault/ hold the vault's key (locked
    with your passphrase). Without them the documents can't be opened, even with the passphrase.";

/// Asks for a new passphrase twice. None if the user gives up (empty or two mismatches).
pub fn ask_new_passphrase() -> Option<SecretString> {
    for _ in 0..2 {
        let a = read_secret("  New passphrase (Enter = cancel): ");
        if is_empty(&a) {
            return None;
        }
        let b = read_secret("  Type it again: ");
        if same(&a, &b) {
            return Some(a);
        }
        println!("  The two passphrases didn't match.");
    }
    None
}

#[derive(Debug, PartialEq)]
pub enum Unlock {
    Skipped,
    Wrong,
    Failed(String),
}

/// Asks for the passphrase up to TRIES times. Enter = skip (`on_enter` says what that means).
pub fn ask_unlock(system_dir: &Path, on_enter: &str) -> Result<Vault, Unlock> {
    for n in 1..=TRIES {
        let pass = read_secret(&format!("  Passphrase for your documents (Enter = {on_enter}): "));
        if is_empty(&pass) {
            return Err(Unlock::Skipped);
        }
        match Vault::unlock(system_dir, pass) {
            Err(Unlock::Wrong) if n < TRIES => println!("  Wrong passphrase, try again."),
            other => return other,
        }
    }
    Err(Unlock::Wrong)
}

fn decrypt_err(e: age::DecryptError) -> Unlock {
    match e {
        // A wrong passphrase shows up as a failed decryption of the file key; a document
        // encrypted to another key as no matching key.
        age::DecryptError::NoMatchingKeys | age::DecryptError::DecryptionFailed => Unlock::Wrong,
        e => Unlock::Failed(e.to_string()),
    }
}

/// Writes `bytes` to a temp file next to `path`, flushes it to the drive, reads it back to check it,
/// then renames it into place, so a crash, a full drive or a pulled drive never leaves half a file
/// under the real name. The flush matters: callers delete the plaintext right after, and without it
/// the bytes may still sit in the OS cache when the drive is pulled out.
/// The temp name isn't a document type, so it's never scanned or indexed.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".facts-tmp");
    let tmp = PathBuf::from(tmp);
    let result = (|| {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        if *Zeroizing::new(fs::read(&tmp)?) != *bytes {
            return Err(io::Error::other(format!("{} didn't match after writing", path.display())));
        }
        fs::rename(&tmp, path)?;
        // The rename lives in the folder's entry; flush that too (best effort: Windows can't open folders).
        #[cfg(unix)]
        if let Some(dir) = path.parent() {
            let _ = fs::File::open(dir).and_then(|d| d.sync_all());
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

/// The key, locked with the passphrase, as an age identity file.
fn lock_key(identity: &age::x25519::Identity, pass: SecretString, log_n: u8) -> io::Result<Vec<u8>> {
    let mut r = age::scrypt::Recipient::new(pass);
    r.set_work_factor(log_n);
    let text = Zeroizing::new(format!("{}\n", identity.to_string().expose_secret()).into_bytes());
    age::encrypt(&r, &text).map_err(io::Error::other)
}

impl Vault {
    fn with_key(dir: PathBuf, identity: age::x25519::Identity) -> Vault {
        Vault { dir, recipient: identity.to_public(), identity }
    }

    /// Turns encryption on: creates .system/vault/ with a new key, locked with `pass`.
    pub fn create(system_dir: &Path, pass: SecretString) -> io::Result<Vault> {
        Self::create_with(system_dir, pass, LOG_N)
    }
    fn create_with(system_dir: &Path, pass: SecretString, log_n: u8) -> io::Result<Vault> {
        let v = Vault::with_key(dir(system_dir), age::x25519::Identity::generate());
        fs::create_dir_all(&v.dir)?;
        let made = lock_key(&v.identity, pass, log_n).and_then(|locked| KEYS.iter().try_for_each(|name| write_atomic(&v.dir.join(name), &locked)));
        if let Err(e) = made {
            // The folder alone means "encryption is on": without a key that state could never be
            // opened or turned off. Callers only create when no vault exists, so nothing else is in it.
            let _ = fs::remove_dir_all(&v.dir);
            return Err(e);
        }
        Ok(v)
    }

    /// Opens the vault if `pass` is right. A missing or damaged key copy is rewritten from the
    /// good one.
    pub fn unlock(system_dir: &Path, pass: SecretString) -> Result<Vault, Unlock> {
        let dir = dir(system_dir);
        let mut copies: Vec<Vec<u8>> = KEYS.iter().filter_map(|n| fs::read(dir.join(n)).ok()).collect();
        copies.dedup(); // the usual case: two identical copies, one scrypt step
        if copies.is_empty() {
            return Err(Unlock::Failed(if dir.join(".check.age").exists() {
                "this vault was made by the facts 0.0.5 test build; turn it off with that version's --decrypt".into()
            } else {
                "the vault key (.system/vault/.key.age) is missing".into()
            }));
        }
        let mut scrypt = age::scrypt::Identity::new(pass);
        scrypt.set_max_work_factor(LOG_N);
        let mut err = Unlock::Wrong;
        for locked in &copies {
            let text = match age::decrypt(&scrypt, locked) {
                Ok(t) => Zeroizing::new(t),
                Err(e) => {
                    err = decrypt_err(e);
                    continue;
                }
            };
            let identity = std::str::from_utf8(&text)
                .ok()
                .and_then(|s| s.lines().find(|l| l.starts_with("AGE-SECRET-KEY-"))?.parse().ok())
                .ok_or_else(|| Unlock::Failed("the vault key is damaged".into()))?;
            for name in KEYS {
                if fs::read(dir.join(name)).ok().as_ref() != Some(locked) {
                    let _ = write_atomic(&dir.join(name), locked);
                }
            }
            return Ok(Vault::with_key(dir, identity));
        }
        Err(err)
    }

    pub fn encrypt(&self, plain: &[u8]) -> io::Result<Vec<u8>> {
        age::encrypt(&self.recipient, plain).map_err(io::Error::other)
    }

    fn decrypt(&self, cipher: &[u8]) -> Result<Plain, Unlock> {
        age::decrypt(&self.identity, cipher).map(Zeroizing::new).map_err(decrypt_err)
    }

    pub fn decrypt_io(&self, cipher: &[u8]) -> io::Result<Plain> {
        self.decrypt(cipher).map_err(|e| match e {
            Unlock::Wrong => io::Error::other("wrong passphrase or damaged file"),
            Unlock::Failed(why) => io::Error::other(why),
            Unlock::Skipped => unreachable!(),
        })
    }

    fn path_of(&self, rel: &str) -> PathBuf {
        self.dir.join(format!("{rel}.age"))
    }

    /// Vaulted documents, with the .age file's size and time (paths without ".age").
    pub fn scan(&self) -> Vec<FileEntry> {
        scan_dir(&self.dir)
    }

    /// A document's plaintext, in memory.
    pub fn read(&self, rel: &str) -> io::Result<Plain> {
        self.decrypt_io(&fs::read(self.path_of(rel))?)
    }

    /// Moves every .txt / .md / .pdf in data/ into the vault: encrypt, write, decrypt the written
    /// file to check it, and only then delete the plaintext. When the vault already has that path:
    /// the same document is just removed from data/, a newer one (an edit) replaces the vaulted
    /// copy, and an older, different one is vaulted next to it under a new name, so nothing is lost.
    /// Returns warnings (files that stay in data/, and copies kept side by side).
    pub fn absorb(&self, data: &Path) -> Vec<String> {
        let files = crate::rag::scan(data);
        let mut warnings = vec![];
        for (n, f) in files.iter().enumerate() {
            print!("\r  Encrypting data/ into the vault: {}/{}", n + 1, files.len());
            let _ = io::stdout().flush();
            match self.absorb_one(&data.join(&f.path), &f.path) {
                Ok(Some(kept_as)) => warnings.push(format!(
                    "data/{0} is older than the vaulted {0} and differs from it, so both were kept: the one from data/ is now {kept_as}.",
                    f.path
                )),
                Ok(None) => {}
                Err(e) => warnings.push(format!("Kept data/{} unencrypted ({e}); it isn't searchable until it can be encrypted.", f.path)),
            }
        }
        if !files.is_empty() {
            println!();
        }
        warnings
    }

    /// Vaults data/<rel>. Some(new name) when it was kept next to a different vaulted copy.
    fn absorb_one(&self, src: &Path, rel: &str) -> io::Result<Option<String>> {
        let plain = Zeroizing::new(fs::read(src)?);
        let mut to = rel.to_string();
        if let Ok(vaulted) = fs::metadata(self.path_of(rel)) {
            // An unreadable vaulted copy counts as different and is replaced.
            if self.decrypt_io(&fs::read(self.path_of(rel))?).is_ok_and(|v| v == plain) {
                fs::remove_file(src)?;
                return Ok(None);
            }
            let newer = match (fs::metadata(src)?.modified(), vaulted.modified()) {
                (Ok(s), Ok(v)) => s > v,
                _ => true,
            };
            if !newer {
                to = free_name(rel, "older copy", |r| self.path_of(r).exists());
            }
        }
        self.store(src, &to, &plain, None)?;
        Ok((to != rel).then_some(to))
    }

    /// Vaults one file's bytes as <rel>.age, then deletes `src`. `check` overrides the identity
    /// used to verify (tests use it to force a failed check).
    fn store(&self, src: &Path, rel: &str, plain: &[u8], check: Option<&age::x25519::Identity>) -> io::Result<()> {
        let dst = self.path_of(rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)?;
        }
        // The ciphertext must decrypt to the document, and the file on disk must equal the
        // ciphertext (write_atomic reads it back), so the copy on disk opens to the document.
        let cipher = self.encrypt(plain)?;
        let back = age::decrypt(check.unwrap_or(&self.identity), &cipher).map_err(|e| io::Error::other(format!("check failed: {e}")))?;
        if *Zeroizing::new(back) != *plain {
            return Err(io::Error::other("check failed: the encrypted copy didn't match"));
        }
        write_atomic(&dst, &cipher).map_err(|e| io::Error::other(format!("check failed: {e}")))?;
        fs::remove_file(src)
    }

    /// `facts --decrypt`: writes every readable document back into data/ (checked, through
    /// write_atomic, so an interrupted run never leaves half a document under its real name). If
    /// data/ already has a different file at that path, both are kept: the vaulted one gets a new
    /// name. A document that can't be decrypted is listed and skipped, so it can't block the
    /// others. A failed write stops the run (the vault stays as it is).
    pub fn export(&self, data: &Path) -> io::Result<Export> {
        let mut out = Export::default();
        for f in self.scan() {
            let Ok(plain) = self.read(&f.path) else {
                out.unreadable.push(f.path);
                continue;
            };
            let mut to = f.path.clone();
            if data.join(&to).exists() {
                if *Zeroizing::new(fs::read(data.join(&to))?) == *plain {
                    out.written.push((f.path, to)); // already back (e.g. an earlier, interrupted run)
                    continue;
                }
                to = free_name(&f.path, "from vault", |r| data.join(r).exists());
            }
            let dst = data.join(&to);
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent)?;
            }
            write_atomic(&dst, &plain)?;
            out.written.push((f.path, to));
        }
        Ok(out)
    }

    /// Moves documents that couldn't be decrypted, still encrypted, and a copy of the locked key
    /// into data/<UNREADABLE>/, so turning encryption off loses nothing that might be recovered
    /// later (`age -d -i .key.age ...`). .age files there are never scanned or vaulted.
    pub fn set_aside(&self, data: &Path, rels: &[String]) -> io::Result<()> {
        let aside = data.join(UNREADABLE);
        for rel in rels {
            let dst = aside.join(format!("{rel}.age"));
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::rename(self.path_of(rel), dst)?;
        }
        fs::copy(self.dir.join(KEYS[0]), aside.join(KEYS[0])).map(drop)
    }

    pub fn remove(self) -> io::Result<()> {
        fs::remove_dir_all(&self.dir)
    }
}

/// Where `--decrypt` keeps documents it couldn't decrypt, inside data/.
pub const UNREADABLE: &str = "unreadable from vault";

/// What `export` did: (vault path, path in data/) per document written back, and the documents
/// it couldn't decrypt.
#[derive(Default, Debug)]
pub struct Export {
    pub written: Vec<(String, String)>,
    pub unreadable: Vec<String>,
}

/// `dir/name (tag).ext`, or `(tag 2)`, `(tag 3)`... until `taken` says it's free.
fn free_name(rel: &str, tag: &str, taken: impl Fn(&str) -> bool) -> String {
    let name_at = rel.rfind('/').map_or(0, |i| i + 1);
    let (stem, ext) = match rel[name_at..].rfind('.') {
        Some(i) if i > 0 => rel.split_at(name_at + i),
        _ => (rel, ""),
    };
    (1..)
        .map(|n| if n == 1 { format!("{stem} ({tag}){ext}") } else { format!("{stem} ({tag} {n}){ext}") })
        .find(|r| !taken(r))
        .expect("some name is free")
}

#[cfg(test)]
pub mod tests {
    use super::*;

    pub fn test_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("facts-vault-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    /// A vault with a cheap work factor so tests run fast.
    pub fn quick(system_dir: &Path, pass: &str) -> Vault {
        Vault::create_with(system_dir, SecretString::from(pass.to_string()), 10).unwrap()
    }

    fn unlock(system_dir: &Path, pass: &str) -> Result<Vault, Unlock> {
        Vault::unlock(system_dir, SecretString::from(pass.to_string()))
    }

    #[test]
    fn round_trip_and_wrong_passphrase() {
        let sys = test_dir("rt");
        let v = quick(&sys, "correct horse");
        let c = v.encrypt(b"secret notes").unwrap();
        assert!(c.starts_with(b"age-encryption.org/v1\n-> X25519 "), "a standard age file, to the vault key");
        assert_eq!(*v.decrypt_io(&c).unwrap(), b"secret notes");
        let key = fs::read(dir(&sys).join(KEYS[0])).unwrap();
        assert!(key.starts_with(b"age-encryption.org/v1\n-> scrypt "), "the key is locked with the passphrase");
        assert_eq!(key, fs::read(dir(&sys).join(KEYS[1])).unwrap());

        let again = unlock(&sys, "correct horse").unwrap();
        assert_eq!(*again.decrypt_io(&c).unwrap(), b"secret notes", "same key after unlocking");
        assert_eq!(unlock(&sys, "wrong horse").err(), Some(Unlock::Wrong));
        let other = quick(&test_dir("rt2"), "correct horse");
        assert!(other.decrypt_io(&c).is_err(), "another vault with the same passphrase has another key");
        let _ = fs::remove_dir_all(sys);
    }

    #[test]
    fn a_lost_or_damaged_key_copy_is_rebuilt() {
        let sys = test_dir("keys");
        let v = quick(&sys, "pw");
        let c = v.encrypt(b"doc").unwrap();
        let good = fs::read(dir(&sys).join(KEYS[0])).unwrap();
        fs::remove_file(dir(&sys).join(KEYS[0])).unwrap();
        assert_eq!(*unlock(&sys, "pw").unwrap().decrypt_io(&c).unwrap(), b"doc");
        assert_eq!(fs::read(dir(&sys).join(KEYS[0])).unwrap(), good, "missing copy rewritten");

        fs::write(dir(&sys).join(KEYS[1]), b"bad sector").unwrap();
        assert!(unlock(&sys, "pw").is_ok());
        assert_eq!(fs::read(dir(&sys).join(KEYS[1])).unwrap(), good, "damaged copy rewritten");
        assert_eq!(unlock(&sys, "nope").err(), Some(Unlock::Wrong));

        for k in KEYS {
            fs::remove_file(dir(&sys).join(k)).unwrap();
        }
        assert!(matches!(unlock(&sys, "pw"), Err(Unlock::Failed(why)) if why.contains("missing")));
        let _ = fs::remove_dir_all(sys);
    }

    #[test]
    fn an_unreadable_document_doesnt_block_the_others() {
        let root = test_dir("damaged");
        let (sys, data) = (root.join(".system"), root.join("data"));
        fs::create_dir_all(&data).unwrap();
        for n in ["a.md", "b.md", "c.md"] {
            fs::write(data.join(n), n).unwrap();
        }
        let v = quick(&sys, "pw");
        assert!(v.absorb(&data).is_empty());
        fs::write(v.path_of("b.md"), b"bad sector").unwrap();
        let out = v.export(&data).unwrap();
        assert_eq!(out.unreadable, vec!["b.md"]);
        assert_eq!(out.written.len(), 2);
        assert_eq!(fs::read_to_string(data.join("c.md")).unwrap(), "c.md", "files after it come back too");
        v.set_aside(&data, &out.unreadable).unwrap();
        assert_eq!(fs::read(data.join(UNREADABLE).join("b.md.age")).unwrap(), b"bad sector");
        assert!(data.join(UNREADABLE).join(KEYS[0]).exists(), "with the locked key");
        assert!(crate::rag::scan(&data).iter().all(|f| !f.path.starts_with(UNREADABLE)), "never scanned");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn absorb_moves_files_and_keeps_paths() {
        let root = test_dir("absorb");
        let (sys, data) = (root.join(".system"), root.join("data"));
        fs::create_dir_all(data.join("sub")).unwrap();
        fs::write(data.join("sub/a.md"), "alpha").unwrap();
        fs::write(data.join("b.txt"), "beta").unwrap();
        fs::write(data.join("photo.jpg"), "not a document").unwrap();
        let v = quick(&sys, "pw");
        assert!(v.absorb(&data).is_empty());
        assert!(!data.join("sub/a.md").exists() && !data.join("b.txt").exists());
        assert!(data.join("photo.jpg").exists(), "other files are left alone");
        let paths: Vec<String> = v.scan().into_iter().map(|f| f.path).collect();
        assert_eq!(paths, vec!["b.txt", "sub/a.md"], "key files are hidden");
        assert_eq!(*v.read("sub/a.md").unwrap(), b"alpha");

        // --decrypt puts them back.
        let same = |p: &str| (p.to_string(), p.to_string());
        assert_eq!(v.export(&data).unwrap().written, vec![same("b.txt"), same("sub/a.md")]);
        assert_eq!(fs::read_to_string(data.join("sub/a.md")).unwrap(), "alpha");
        v.remove().unwrap();
        assert!(!is_on(&sys));
        let _ = fs::remove_dir_all(root);
    }

    fn set_age(path: &Path, secs_ago: u64) {
        let t = std::time::SystemTime::now() - std::time::Duration::from_secs(secs_ago);
        fs::File::options().write(true).open(path).unwrap().set_modified(t).unwrap();
    }

    #[test]
    fn absorb_never_drops_a_different_document() {
        let root = test_dir("collide");
        let (sys, data) = (root.join(".system"), root.join("data"));
        fs::create_dir_all(&data).unwrap();
        for (name, text) in [("same.md", "one"), ("edit.md", "v1"), ("old.md", "new text")] {
            fs::write(data.join(name), text).unwrap();
        }
        let v = quick(&sys, "pw");
        assert!(v.absorb(&data).is_empty());
        for name in ["same.md", "edit.md", "old.md"] {
            set_age(&v.path_of(name), 100); // vaulted 100 s ago
        }

        fs::write(data.join("same.md"), "one").unwrap(); // the same document again
        fs::write(data.join("edit.md"), "v2").unwrap(); // edited after it was vaulted
        fs::write(data.join("old.md"), "old text").unwrap(); // an older backup copy
        set_age(&data.join("old.md"), 1000);
        let warnings = v.absorb(&data);
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].contains("old (older copy).md"));
        assert!(crate::rag::scan(&data).is_empty(), "everything vaulted");
        let read = |v: &Vault, p: &str| String::from_utf8(v.read(p).unwrap().to_vec()).unwrap();
        assert_eq!(read(&v, "same.md"), "one");
        assert_eq!(read(&v, "edit.md"), "v2", "the newer edit replaces the vaulted copy");
        assert_eq!(read(&v, "old.md"), "new text", "the newer vaulted copy is kept");
        assert_eq!(read(&v, "old (older copy).md"), "old text");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn export_keeps_both_and_survives_a_rerun() {
        let root = test_dir("export");
        let (sys, data) = (root.join(".system"), root.join("data"));
        fs::create_dir_all(&data).unwrap();
        fs::write(data.join("a.md"), "alpha").unwrap();
        fs::write(data.join("b.md"), "beta").unwrap();
        let v = quick(&sys, "pw");
        assert!(v.absorb(&data).is_empty());
        // An earlier --decrypt got a.md back; b.md in data/ is a different file.
        fs::write(data.join("a.md"), "alpha").unwrap();
        fs::write(data.join("b.md"), "cut off").unwrap();
        let out = v.export(&data).unwrap().written;
        assert_eq!(out, vec![("a.md".into(), "a.md".into()), ("b.md".into(), "b (from vault).md".into())]);
        assert_eq!(fs::read_to_string(data.join("b.md")).unwrap(), "cut off");
        assert_eq!(fs::read_to_string(data.join("b (from vault).md")).unwrap(), "beta");
        assert_eq!(fs::read_dir(&data).unwrap().count(), 3, "no temp files left");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn free_names() {
        let none = |_: &str| false;
        assert_eq!(free_name("sub/a.b.md", "x", none), "sub/a.b (x).md");
        assert_eq!(free_name("README", "x", none), "README (x)");
        assert_eq!(free_name(".rc", "x", none), ".rc (x)");
        assert_eq!(free_name("a.md", "x", |r| r == "a (x).md"), "a (x 2).md");
    }

    #[test]
    fn failed_check_keeps_the_plaintext() {
        let root = test_dir("verify");
        let (sys, data) = (root.join(".system"), root.join("data"));
        fs::create_dir_all(&data).unwrap();
        fs::write(data.join("a.md"), "alpha").unwrap();
        let v = quick(&sys, "pw");
        let other = age::x25519::Identity::generate();
        let plain = Zeroizing::new(fs::read(data.join("a.md")).unwrap());
        assert!(v.store(&data.join("a.md"), "a.md", &plain, Some(&other)).is_err());
        assert_eq!(fs::read_to_string(data.join("a.md")).unwrap(), "alpha", "plaintext kept");
        assert!(v.scan().is_empty(), "no vaulted copy, no temp file left");
        assert_eq!(fs::read_dir(&v.dir).unwrap().count(), 2, "only the two key files");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn a_failed_create_leaves_encryption_off() {
        let sys = test_dir("create-fail");
        // A folder where the key file should go makes the key write fail.
        fs::create_dir_all(dir(&sys).join(KEYS[0])).unwrap();
        assert!(Vault::create_with(&sys, SecretString::from("pw".to_string()), 10).is_err());
        assert!(!is_on(&sys), "no keyless vault left behind");
        let _ = fs::remove_dir_all(sys);
    }

    #[test]
    fn write_atomic_leaves_no_temp_file() {
        let d = test_dir("atomic");
        write_atomic(&d.join("a.md"), b"one").unwrap();
        write_atomic(&d.join("a.md"), b"two").unwrap();
        assert_eq!(fs::read(d.join("a.md")).unwrap(), b"two");
        assert!(write_atomic(&d.join("missing-dir/a.md"), b"x").is_err());
        assert_eq!(fs::read_dir(&d).unwrap().count(), 1);
        let _ = fs::remove_dir_all(d);
    }
}
