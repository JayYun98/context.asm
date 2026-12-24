use context_asm::Region::{Append, Keep, Replace};
use context_asm::{Cache, Config, PrefixPlan, Tier, TierCosts};
use std::fs;
use std::io::{ErrorKind, Result};
use std::path::{Path, PathBuf};

const DOMAIN: [u8; 32] = [43; 32];
const PAGE: usize = 4096;
const PROMPT: &[u32] = &[u32::MAX, 0, 2, 3, 4, 5, 6, 7, 8];
const ENOSPC: i32 = 28;
const EROFS: i32 = 30;

fn config() -> Config {
    Config {
        slots: 4,
        record_limit: 32768,
        page_bytes: PAGE as u64,
        ram_bytes: 32768,
        storage_bytes: 65536,
        ..Config::default()
    }
}

struct Store(PathBuf);

impl Store {
    fn fresh(name: &str) -> Result<Self> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../build");
        fs::create_dir_all(&root)?;
        let dir = root.join(format!("rust-{name}-{}", std::process::id()));
        fs::create_dir(&dir)?;
        Ok(Self(dir))
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn group_failure_preserves_the_entire_generation() -> Result<()> {
    let dir = Store::fresh("group")?;
    let mut cfg = config();
    cfg.storage_bytes = 2 * cfg.page_bytes;
    cfg.ram_bytes = 0;
    let a = &PROMPT[..2];
    let b = &PROMPT[..4];
    {
        let mut cache = Cache::open(&dir.0, DOMAIN, cfg)?;
        cache.put_many(&[(a, b"a\0"), (b, b"before")])?;
        let duplicate = cache.put_many(&[(a, b"updated"), (a, b"again")]);
        assert_eq!(duplicate.unwrap_err().kind(), ErrorKind::InvalidInput);
        let large = vec![1; PAGE + 1];
        let full = cache.put_many(&[(a, b"changed"), (PROMPT, &large)]);
        assert_eq!(full.unwrap_err().raw_os_error(), Some(ENOSPC));
        assert_eq!(cache.lookup_exact(a)?.unwrap().payload, b"a\0");
        assert!(cache.lookup_exact(PROMPT)?.is_none());
    }
    let mut reader = Cache::inspect(&dir.0)?;
    assert_eq!(reader.generation(), Some(1));
    let denied = reader.put_many(&[(b, b"x")]);
    assert_eq!(denied.unwrap_err().raw_os_error(), Some(EROFS));
    let invalid_key = reader.put_many(&[(&[], b"x")]);
    assert_eq!(invalid_key.unwrap_err().raw_os_error(), Some(EROFS));
    assert_eq!(reader.lookup_exact(a)?.unwrap().payload, b"a\0");
    assert_eq!(reader.lookup_exact(b)?.unwrap().payload, b"before");
    assert!(reader.lookup_exact(PROMPT)?.is_none());
    Ok(())
}

#[test]
fn hybrid_capture_survives_restart() -> Result<()> {
    let dir = Store::fresh("hybrid")?;
    let key = &PROMPT[..2];
    let child = &PROMPT[..3];
    let k = [b'k'; PAGE];
    let v = [b'v'; PAGE];
    let old = [&k[..], &v, b"old", b"tail"].concat();
    let next = [&k[..], b"K\0", &v, b"V", b"new\0state", b"tail"].concat();
    {
        let mut cache = Cache::open(&dir.0, DOMAIN, config())?;
        cache.put(key, &old)?;
        let regions = [
            Append(k.len(), b"K\0"),
            Append(v.len(), b"V"),
            Replace(3, b"new\0state"),
            Keep(4),
        ];
        cache.capture_regions(key, child, &regions)?;
        assert_eq!(cache.metrics()?.shared_pages, 1);
    }
    let mut reader = Cache::inspect(&dir.0)?;
    assert_eq!(reader.generation(), Some(2));
    let denied = reader.capture_regions(key, PROMPT, &[Keep(old.len())]);
    assert_eq!(denied.unwrap_err().raw_os_error(), Some(EROFS));
    assert_eq!(reader.lookup_exact(child)?.unwrap().payload, next);
    assert_eq!(reader.lookup_exact(key)?.unwrap().payload, old);
    Ok(())
}

#[test]
fn ram_capture_rejects_bad_partitions_and_non_extensions() -> Result<()> {
    let mut cache = Cache::new(DOMAIN, config())?;
    let key = &PROMPT[..2];
    assert_eq!(
        cache.put_many(&[(key, b"base")]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    cache.put(key, b"base")?;
    for regions in [
        &[][..],
        &[Keep(3)],
        &[Replace(4, b"")],
        &[Keep(0), Keep(4)],
        &[Keep(1), Keep(usize::MAX)],
    ] {
        let err = cache.capture_regions(key, PROMPT, regions).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
    }
    assert!(cache.capture_regions(key, key, &[Keep(4)]).is_err());
    assert!(cache.capture_regions(key, &[1, 2, 3], &[Keep(4)]).is_err());
    assert!(cache.lookup_exact(PROMPT)?.is_none());
    cache.capture_regions(key, PROMPT, &[Append(4, b"!")])?;
    assert_eq!(cache.lookup_exact(PROMPT)?.unwrap().payload, b"base!");
    Ok(())
}

#[test]
fn plan_prices_without_io_then_borrows_the_chosen_cut() -> Result<()> {
    let dir = Store::fresh("plan")?;
    let mut cfg = config();
    cfg.ram_bytes = cfg.page_bytes;
    let mut cache = Cache::open(&dir.0, DOMAIN, cfg)?;
    cache.put(&PROMPT[..8], b"long")?;
    cache.put(&PROMPT[..4], b"short")?;
    let costs = TierCosts {
        ram: 1,
        device: 0,
        file: 60,
        token: 10,
    };
    assert!(cache.plan_prefix(PROMPT, 8, 4).is_err());
    assert!(cache
        .set_costs(Some(TierCosts { token: 0, ..costs }))
        .is_err());
    cache.set_costs(Some(costs))?;
    let before = cache.metrics()?;
    assert!(cache.plan_prefix(PROMPT, 10, 4).is_err());
    assert!(cache.plan_prefix(PROMPT, 8, 0).is_err());
    assert_eq!(cache.plan_prefix(PROMPT, 3, 1)?.tokens, 0);
    assert_eq!(cache.plan_prefix(PROMPT, 8, 3)?.tokens, 0);
    let plan = cache.plan_prefix(PROMPT, 8, 4)?;
    assert_eq!(
        plan,
        PrefixPlan {
            tokens: 4,
            restore: 1,
            total: 51,
            cold: 90
        }
    );
    assert!(!plan.should_save(1, 5, 45, 1));
    assert!(plan.should_save(2, 5, 45, 1));
    assert!(!plan.should_save(u64::MAX, 52, 0, 0));
    assert!(plan.should_save(u64::MAX, 5, u64::MAX, u64::MAX));
    let after = cache.metrics()?;
    assert_eq!(after.read_bytes, before.read_bytes);
    assert_eq!(after.requests, before.requests);
    let hit = cache.lookup_exact(&PROMPT[..plan.tokens])?.unwrap();
    assert_eq!(hit.tokens, plan.tokens);
    assert_eq!(hit.tier, Tier::Ram);
    assert_eq!(hit.payload, b"short");

    cache.set_costs(Some(TierCosts {
        ram: 40,
        file: 80,
        ..costs
    }))?;
    let cold = cache.plan_prefix(PROMPT, 8, 4)?;
    assert_eq!(
        cold,
        PrefixPlan {
            tokens: 0,
            restore: 0,
            total: 90,
            cold: 90
        }
    );
    cache.set_costs(None)?;
    assert!(cache.plan_prefix(PROMPT, 8, 4).is_err());
    assert_eq!(cache.lookup(PROMPT)?.unwrap().payload, b"long");
    Ok(())
}

#[test]
fn read_only_planning_does_not_validate_payloads() -> Result<()> {
    let dir = Store::fresh("rejected")?;
    {
        let mut cache = Cache::open(&dir.0, DOMAIN, config())?;
        cache.put(&PROMPT[..8], b"saved")?;
    }
    fs::write(dir.0.join("ctx.pages"), b"wrong")?;
    let mut reader = Cache::inspect(&dir.0)?;
    reader.set_costs(Some(TierCosts {
        ram: 1,
        device: 0,
        file: 5,
        token: 10,
    }))?;
    let plan = reader.plan_prefix(PROMPT, 8, 4)?;
    assert_eq!((plan.tokens, plan.restore, plan.total), (8, 5, 15));
    assert_eq!(reader.metrics()?.read_bytes, 0);
    assert!(reader.lookup_exact(&PROMPT[..plan.tokens])?.is_none());
    assert_eq!(reader.metrics()?.rejected, 1);
    Ok(())
}
