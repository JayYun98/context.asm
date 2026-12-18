use context_asm::{Cache, Config, Tier};
use std::fs;
use std::io::Result;
use std::os::fd::AsFd;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process::Command;
use std::thread;
use std::time::Duration;

const KEY: &[u32] = &[u32::MAX, 0, 7];
const DOMAIN: [u8; 32] = [29; 32];
fn config() -> Config {
    Config {
        slots: 4,
        page_bytes: 4096,
        record_limit: 32768,
        ram_bytes: 32768,
        storage_bytes: 65536,
        ..Config::default()
    }
}

struct Temp(PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn python(dir: &Temp, code: &str) {
    let status = Command::new("python3")
        .args(["-B", "-c", code])
        .arg(&dir.0)
        .env(
            "PYTHONPATH",
            concat!(env!("CARGO_MANIFEST_DIR"), "/../python"),
        )
        .status()
        .unwrap();
    assert!(status.success());
}

#[test]
fn python_to_rust_and_back() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("ctx-rust-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let tmp = Temp(dir);
    python(
        &tmp,
        r#"
import sys
from context_asm import Cache, Config
opts = Config(4, 32768, 4096, 32768, 65536)
with Cache(bytes([29])*32, sys.argv[1], opts) as c:
    c.put([0xffffffff, 0, 7], b'a'*4096 + b'b'*4096 + b'c'*719)
"#,
    );
    let mut want = vec![b'a'; 4096];
    want.extend(vec![b'b'; 4096]);
    want.extend(vec![b'c'; 719]);
    {
        let mut store = Cache::open(&tmp.0, DOMAIN, config())?;
        assert!(Cache::inspect(&tmp.0).is_err());
        assert!(!store.submit_exact(&[0xffffffff, 0, 7, 8])?);
        assert!(store.submit_exact(KEY)?);
        assert_eq!(store.complete(true)?, Some(3));
        let hit = store.lookup(KEY)?.unwrap();
        assert_eq!(hit.tier, Tier::Ram);
        assert_eq!(hit.payload, want);
        let exported = store.export(KEY)?.unwrap();
        let mut copy = Cache::new(DOMAIN, config())?;
        assert!(copy.import(&exported[..exported.len() - 1]).is_err());
        copy.import(&exported)?;
        assert_eq!(copy.lookup(KEY)?.unwrap().payload, want);
        store.fork(KEY, &[1, 2], want.len() as u64, &[(4095, b"X\0Y")])?;
        assert_eq!(store.metrics()?.shared_pages, 1);
        assert!(store.fork(KEY, &[1, 2], 4, &[(3, b"bad")]).is_err());
        assert_eq!(store.lookup(KEY)?.unwrap().payload, want);
    }
    {
        let mut store = Cache::open(&tmp.0, DOMAIN, config())?;
        assert!(store.submit(&[1, 2])?); // Drop must drain, discard and release the lock.
    }
    {
        let mut view = Cache::inspect(&tmp.0)?;
        assert_eq!(view.entries()?.len(), 2);
        assert_eq!(view.generation(), Some(2));
        assert_eq!(view.domain(), DOMAIN);
        assert!(view.put(KEY, b"forbidden").is_err());
        want[4095..4098].copy_from_slice(b"X\0Y");
        assert!(view.lookup_exact(&[1, 2, 9])?.is_none());
        assert_eq!(view.lookup_exact(&[1, 2])?.unwrap().payload, want);
        assert_eq!(view.lookup(&[1, 2, 9])?.unwrap().payload, want);
    }
    python(
        &tmp,
        r#"
import sys
from context_asm import Cache
with Cache.inspect(sys.argv[1]) as view:
    before = view.match([0xffffffff,0,7]).payload
    assert before == b'a'*4096 + b'b'*4096 + b'c'*719
    assert view.match([1,2,9]).payload == before[:4095]+b'X\0Y'+before[4098:]
"#,
    );
    Ok(())
}

#[test]
fn connected_peer() -> Result<()> {
    let (a, b) = UnixStream::pair()?;
    for stream in [&a, &b] {
        stream.set_read_timeout(Some(Duration::from_secs(5)))?;
        stream.set_write_timeout(Some(Duration::from_secs(5)))?;
    }
    let server = thread::spawn(move || -> Result<bool> {
        let mut store = Cache::new(DOMAIN, config())?;
        store.put(KEY, b"binary\0value")?;
        store.serve(a.as_fd())
    });
    let mut client = Cache::new(DOMAIN, config())?;
    assert_eq!(client.fetch(b.as_fd(), KEY)?, 3);
    assert!(server.join().unwrap()?);
    assert_eq!(client.lookup(KEY)?.unwrap().payload, b"binary\0value");
    Ok(())
}
