//! Opt-in passphrase encryption (off by default). When it's on, documents live in
//! <drive>/.system/vault/ as one age file per document (`<path in data/>.age`, so file names stay
//! visible), and the RAG index is saved as .system/rag/index.bin.age. Everything is decrypted into
//! memory only. Each file is plain age with an scrypt passphrase, so `age -d` opens it if facts is
//! ever gone.

use std::collections::HashMap;
use std::fs;
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};

use age::secrecy::SecretString;
use zeroize::Zeroizing;

use crate::rag::FileEntry;

/// scrypt cost N = 2^18 (256 MB, about a second on a recent PC). Fixed rather than age's per-PC
/// calibration: a drive encrypted on a fast PC must still open on a slow one.
const LOG_N: u8 = 18;
const CHECK: &str = ".check.age"; // a known text, to tell a wrong passphrase before anything else
const CHECK_TEXT: &[u8] = b"facts. vault";
pub const TRIES: usize = 3;

pub type Plain = Zeroizing<Vec<u8>>;

pub struct Vault {
    dir: PathBuf,
    recipient: age::scrypt::Recipient,
    identity: age::scrypt::Identity,
    /// Plaintext of files vaulted this launch, so indexing them doesn't decrypt them again.
    cache: HashMap<String, Plain>,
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
    use age::secrecy::ExposeSecret;
    s.expose_secret().is_empty()
}

fn same(a: &SecretString, b: &SecretString) -> bool {
    use age::secrecy::ExposeSecret;
    a.expose_secret() == b.expose_secret()
}

pub const LIMITS: &str = "  Before you turn it on:
  - If you forget the passphrase, your documents are gone. Nobody can recover them.
  - Flash drives spread writes across the chip, so documents deleted from data/ may still be
    recoverable with lab tools. For the strongest protection, turn encryption on before adding files.
  - File names stay readable in .system/vault/. Models, engines and the model pick are not
    encrypted (they hold nothing personal).";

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
        // A wrong scrypt passphrase shows up as a failed decryption of the file key.
        age::DecryptError::NoMatchingKeys | age::DecryptError::DecryptionFailed => Unlock::Wrong,
        e => Unlock::Failed(e.to_string()),
    }
}

/// Writes through a temp file and a rename, so a crash never leaves half a file. The temp file
/// holds ciphertext only.
fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let tmp = path.with_extension("age.tmp");
    fs::write(&tmp, bytes)?;
    fs::rename(tmp, path)
}

impl Vault {
    fn new(dir: PathBuf, pass: SecretString, log_n: u8) -> Vault {
        let mut recipient = age::scrypt::Recipient::new(pass.clone());
        recipient.set_work_factor(log_n);
        let mut identity = age::scrypt::Identity::new(pass);
        identity.set_max_work_factor(LOG_N.max(log_n));
        Vault { dir, recipient, identity, cache: HashMap::new() }
    }

    /// Turns encryption on: creates .system/vault/ with the check file.
    pub fn create(system_dir: &Path, pass: SecretString) -> io::Result<Vault> {
        Self::create_with(system_dir, pass, LOG_N)
    }
    fn create_with(system_dir: &Path, pass: SecretString, log_n: u8) -> io::Result<Vault> {
        let v = Vault::new(dir(system_dir), pass, log_n);
        fs::create_dir_all(&v.dir)?;
        write_atomic(&v.dir.join(CHECK), &v.encrypt(CHECK_TEXT)?)?;
        Ok(v)
    }

    /// Opens the vault if `pass` is right.
    pub fn unlock(system_dir: &Path, pass: SecretString) -> Result<Vault, Unlock> {
        let v = Vault::new(dir(system_dir), pass, LOG_N);
        match fs::read(v.dir.join(CHECK)) {
            Ok(c) => {
                let plain = v.decrypt(&c)?;
                if *plain != CHECK_TEXT {
                    return Err(Unlock::Failed("the vault check file is damaged".into()));
                }
            }
            // Check file lost: test the passphrase on a document instead, then write a new one.
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                if let Some(f) = v.scan().first() {
                    let c = fs::read(v.path_of(&f.path)).map_err(|e| Unlock::Failed(e.to_string()))?;
                    v.decrypt(&c)?;
                }
                let c = v.encrypt(CHECK_TEXT).map_err(|e| Unlock::Failed(e.to_string()))?;
                write_atomic(&v.dir.join(CHECK), &c).map_err(|e| Unlock::Failed(e.to_string()))?;
            }
            Err(e) => return Err(Unlock::Failed(e.to_string())),
        }
        Ok(v)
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

    /// Forgets plaintext kept from this launch's vaulting (zeroed on drop).
    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }

    /// A document's plaintext, in memory.
    pub fn read(&mut self, rel: &str) -> io::Result<Plain> {
        if let Some(p) = self.cache.remove(rel) {
            return Ok(p);
        }
        self.decrypt_io(&fs::read(self.path_of(rel))?)
    }

    /// Moves every .txt / .md / .pdf in data/ into the vault: encrypt, write, decrypt the written
    /// file to check it, and only then delete the plaintext. A newer file in data/ replaces the
    /// vaulted copy. Returns warnings for files that stay in data/.
    pub fn absorb(&mut self, data: &Path) -> Vec<String> {
        let files = crate::rag::scan(data);
        let mut warnings = vec![];
        for (n, f) in files.iter().enumerate() {
            print!("\r  Encrypting data/ into the vault: {}/{}", n + 1, files.len());
            let _ = io::stdout().flush();
            match self.store(&data.join(&f.path), &f.path, None) {
                Ok(plain) => {
                    self.cache.insert(f.path.clone(), plain);
                }
                Err(e) => warnings.push(format!("Kept data/{} unencrypted ({e}); it isn't searchable until it can be encrypted.", f.path)),
            }
        }
        if !files.is_empty() {
            println!();
        }
        warnings
    }

    /// Vaults one file. `check` overrides the identity used to verify (tests use it to force a
    /// failed check).
    fn store(&self, src: &Path, rel: &str, check: Option<&age::scrypt::Identity>) -> io::Result<Plain> {
        let plain = Zeroizing::new(fs::read(src)?);
        let dst = self.path_of(rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = dst.with_extension("age.tmp");
        let result = (|| {
            fs::write(&tmp, self.encrypt(&plain)?)?;
            let written = fs::read(&tmp)?;
            let back = age::decrypt(check.unwrap_or(&self.identity), &written).map_err(io::Error::other)?;
            if Zeroizing::new(back) != plain {
                return Err(io::Error::other("the encrypted copy didn't match"));
            }
            fs::rename(&tmp, &dst)
        })();
        if let Err(e) = result {
            let _ = fs::remove_file(&tmp); // the vaulted copy (if any) and the plaintext stay as they were
            return Err(io::Error::other(format!("check failed: {e}")));
        }
        fs::remove_file(src)?;
        Ok(plain)
    }

    /// `facts --decrypt`: writes every document back into data/ (a newer plaintext already there
    /// wins) and checks each one. Returns the documents written; the vault itself is removed by
    /// the caller once everything succeeded.
    pub fn export(&mut self, data: &Path) -> io::Result<Vec<String>> {
        let mut written = vec![];
        for f in self.scan() {
            let dst = data.join(&f.path);
            if dst.exists() {
                continue;
            }
            let plain = self.read(&f.path).map_err(|e| io::Error::other(format!("{}: {e}", f.path)))?;
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(&dst, &plain)?;
            if *Zeroizing::new(fs::read(&dst)?) != *plain {
                return Err(io::Error::other(format!("data/{} didn't match after writing", f.path)));
            }
            written.push(f.path);
        }
        Ok(written)
    }

    pub fn remove(self) -> io::Result<()> {
        fs::remove_dir_all(&self.dir)
    }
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
        assert!(c.starts_with(b"age-encryption.org/v1\n-> scrypt "), "a standard age scrypt file");
        assert_eq!(*v.decrypt_io(&c).unwrap(), b"secret notes");

        assert!(unlock(&sys, "correct horse").is_ok());
        assert_eq!(unlock(&sys, "wrong horse").err(), Some(Unlock::Wrong));
        let _ = fs::remove_dir_all(sys);
    }

    #[test]
    fn absorb_moves_files_and_keeps_paths() {
        let root = test_dir("absorb");
        let (sys, data) = (root.join(".system"), root.join("data"));
        fs::create_dir_all(data.join("sub")).unwrap();
        fs::write(data.join("sub/a.md"), "alpha").unwrap();
        fs::write(data.join("b.txt"), "beta").unwrap();
        fs::write(data.join("photo.jpg"), "not a document").unwrap();
        let mut v = quick(&sys, "pw");
        assert!(v.absorb(&data).is_empty());
        assert!(!data.join("sub/a.md").exists() && !data.join("b.txt").exists());
        assert!(data.join("photo.jpg").exists(), "other files are left alone");
        let paths: Vec<String> = v.scan().into_iter().map(|f| f.path).collect();
        assert_eq!(paths, vec!["b.txt", "sub/a.md"], "check file is hidden");
        assert_eq!(*v.read("sub/a.md").unwrap(), b"alpha"); // from the cache
        assert_eq!(*v.read("sub/a.md").unwrap(), b"alpha"); // from disk

        // --decrypt puts them back.
        assert_eq!(v.export(&data).unwrap(), vec!["b.txt", "sub/a.md"]);
        assert_eq!(fs::read_to_string(data.join("sub/a.md")).unwrap(), "alpha");
        v.remove().unwrap();
        assert!(!is_on(&sys));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn failed_check_keeps_the_plaintext() {
        let root = test_dir("verify");
        let (sys, data) = (root.join(".system"), root.join("data"));
        fs::create_dir_all(&data).unwrap();
        fs::write(data.join("a.md"), "alpha").unwrap();
        let v = quick(&sys, "pw");
        let other = age::scrypt::Identity::new(SecretString::from("not pw".to_string()));
        assert!(v.store(&data.join("a.md"), "a.md", Some(&other)).is_err());
        assert_eq!(fs::read_to_string(data.join("a.md")).unwrap(), "alpha", "plaintext kept");
        assert!(v.scan().is_empty(), "no vaulted copy, no temp file left");
        assert_eq!(fs::read_dir(&v.dir).unwrap().count(), 1, "only the check file");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn lost_check_file_is_rebuilt() {
        let root = test_dir("check");
        let (sys, data) = (root.join(".system"), root.join("data"));
        fs::create_dir_all(&data).unwrap();
        fs::write(data.join("a.md"), "alpha").unwrap();
        let mut v = quick(&sys, "pw");
        v.absorb(&data);
        fs::remove_file(dir(&sys).join(CHECK)).unwrap();
        assert_eq!(unlock(&sys, "nope").err(), Some(Unlock::Wrong));
        assert!(unlock(&sys, "pw").is_ok());
        assert!(dir(&sys).join(CHECK).exists());
        let _ = fs::remove_dir_all(root);
    }
}
