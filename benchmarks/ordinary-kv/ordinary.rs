// One binary and one input generator for the two linked stores.
use kvpack::wire::{
    CacheKind, Codec, DType, FamilyState, Layout, RepresentationFamilyId, RepresentationMode,
    SemanticModelId, StateKey, StaticDimension, TokenAxisRule,
};
use kvpack::{
    AuthenticatedRestorePlan, ExportCutPolicy, ExportDeclaration, ExportSession,
    ExportStateDeclaration, LocalStore, RestoreCancellation, RestoreLimits, RestoreRequest,
    RestoreStatePlan, StoreConfig, StoreError, VerifiedRestoreSink, WritePolicy,
};
use std::fs::{self, File};
use std::os::fd::AsRawFd;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

// One packed token-major matrix per export. The single-cut control
// changes row width for both engines to give the store exactly 256 rows.
static ROW: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
fn width() -> usize {
    *ROW.get().unwrap()
}
const PAGE: u64 = 65536;

// Keep allocation, input generation and byte checks outside the timer.
fn payload(n: usize, tag: u32) -> Vec<u8> {
    let mut data = vec![0; n * width()];
    let mut x = 0x9e3779b97f4a7c15 ^ tag as u64;
    for chunk in data.chunks_exact_mut(8) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        chunk.copy_from_slice(&x.to_le_bytes());
    }
    data
}

fn io() -> [Option<u64>; 2] {
    let text = fs::read_to_string("/proc/self/io").ok();
    ["read_bytes:", "write_bytes:"].map(|k| {
        text.as_ref()?
            .lines()
            .find_map(|line| line.strip_prefix(k))?
            .trim()
            .parse()
            .ok()
    })
}

fn usage() -> libc::rusage {
    let mut r: libc::rusage = unsafe { std::mem::zeroed() };
    assert_eq!(unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut r) }, 0);
    r
}

fn cpu() -> u64 {
    let r = usage();
    ((r.ru_utime.tv_sec + r.ru_stime.tv_sec) * 1_000_000 + r.ru_utime.tv_usec + r.ru_stime.tv_usec)
        as u64
}

fn peak_kib() -> u64 {
    fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|text| {
            text.lines()
                .find_map(|line| line.strip_prefix("VmHWM:"))?
                .split_whitespace()
                .next()?
                .parse()
                .ok()
        })
        .unwrap_or_else(|| usage().ru_maxrss as u64) // Linux KiB if procfs is unavailable.
}

fn measure<T>(phase: &str, op: impl FnOnce() -> T) -> T {
    let io0 = io();
    let cpu0 = cpu();
    let clock = Instant::now();
    let result = op();
    let ns = clock.elapsed().as_nanos();
    let cpu_us = cpu() - cpu0;
    let io1 = io();
    // Missing or regressing counters are unknown (JSON null), never a cache hit.
    let delta = |i: usize| io1[i]?.checked_sub(io0[i]?);
    println!(
        "{}",
        serde_json::json!({"phase":phase, "ns":ns, "cpu_us":cpu_us,
        "read_bytes":delta(0), "write_bytes":delta(1)})
    );
    result
}

#[repr(C)]
struct Span {
    ids: *const u32,
    count: u64,
}
impl From<&[u32]> for Span {
    fn from(s: &[u32]) -> Self {
        Self {
            ids: s.as_ptr(),
            count: s.len() as u64,
        }
    }
}
#[repr(C)]
struct Append {
    kind: u64,
    offset: u64,
    retained: u64,
    tail: *const u8,
    n: u64,
}
#[repr(C)]
struct Hit {
    tokens: u64,
    bytes: u64,
}
type Handle = *mut std::ffi::c_void;
extern "C" {
    fn cc_create_paged(config: *const u64, domain: *const u8) -> Handle;
    fn cc_bind(c: Handle, fd: u64, slots: u64) -> u64;
    fn cc_put(c: Handle, ids: *const u32, n: u64, src: *const u8, bytes: u64) -> u64;
    fn cc_capture_regions(c: Handle, from: Span, to: Span, parts: *const Append, count: u64)
        -> i64;
    fn cc_key_size(c: Handle, key: Span) -> i64;
    fn cc_match(c: Handle, ids: *const u32, n: u64, dst: *mut u8, bytes: u64) -> Hit;
    fn cc_status(c: Handle) -> i64;
    fn cc_tier(c: Handle) -> u64;
    fn cc_destroy(c: Handle) -> i64;
}

struct Context(Handle);
impl Drop for Context {
    fn drop(&mut self) {
        unsafe {
            cc_destroy(self.0);
        }
    }
}
impl Context {
    fn open(root: &Path, bytes: u64, slots: u64) -> Self {
        let dir = File::open(root).unwrap();
        let config = [
            slots,
            bytes + 4 * (bytes / width() as u64) + 80,
            PAGE,
            slots * bytes.div_ceil(PAGE) * PAGE,
            slots * bytes.div_ceil(PAGE) * PAGE,
            0,
        ];
        let cache = unsafe { cc_create_paged(config.as_ptr(), [17u8; 32].as_ptr()) };
        assert!(!cache.is_null());
        let result = Self(cache);
        assert_eq!(unsafe { cc_bind(cache, dir.as_raw_fd() as u64, slots) }, 1);
        assert_eq!(unsafe { cc_status(cache) }, 0);
        result
    }
    fn save(&self, ids: &[u32], src: &[u8], parent: usize) {
        assert_eq!(src.len(), ids.len() * width());
        if parent == 0 {
            assert_eq!(
                unsafe {
                    cc_put(
                        self.0,
                        ids.as_ptr(),
                        ids.len() as u64,
                        src.as_ptr(),
                        src.len() as u64,
                    )
                },
                1
            );
        } else {
            let tail = &src[parent * width()..];
            let part = Append {
                kind: 1,
                offset: 0,
                retained: (parent * width()) as u64,
                tail: tail.as_ptr(),
                n: tail.len() as u64,
            };
            assert_eq!(
                unsafe { cc_capture_regions(self.0, ids[..parent].into(), ids.into(), &part, 1) },
                0
            );
        }
        assert_eq!(unsafe { cc_status(self.0) }, 0);
    }
    fn restore(&self, ids: &[u32], dst: &mut [u8]) -> u64 {
        let hit = unsafe {
            cc_match(
                self.0,
                ids.as_ptr(),
                ids.len() as u64,
                dst.as_mut_ptr(),
                dst.len() as u64,
            )
        };
        assert_eq!(hit.tokens, ids.len() as u64);
        assert_eq!(hit.bytes, dst.len() as u64);
        unsafe { cc_tier(self.0) }
    }
}

fn semantic() -> SemanticModelId {
    SemanticModelId {
        weights_config: [1; 32],
        adapters: [2; 32],
        tokenizer_template: [3; 32],
        position_semantics: [4; 32],
        qualified_math: [5; 32],
    }
}
fn state() -> StateKey {
    StateKey::new(0, "kv")
}
fn family() -> RepresentationFamilyId {
    RepresentationFamilyId {
        engine_cache_abi: [6; 32],
        mode: RepresentationMode::Native,
        page_size_tokens: 256,
        topology: [7; 32],
        shard_map: [8; 32],
        states: vec![FamilyState {
            key: state(),
            cache_kind: CacheKind::OrdinaryKv,
            dtype: DType::U8,
            codec: Codec::Raw,
            codec_version: 1,
            layout: Layout::Contiguous,
            token_axis_rule: TokenAxisRule::Direct,
            token_axis: 0,
            elements_per_token: width() as u64,
            dimensions: vec![
                StaticDimension::Token,
                StaticDimension::Fixed(width() as u64),
            ],
            dependencies: vec![],
        }],
    }
}

struct Kv(Arc<LocalStore>, bool);
impl Kv {
    fn open(root: &Path, encrypted: bool) -> Self {
        let path = root.join("keys/local.key");
        if !path.exists() {
            kvpack::create_store_key_random(&path, root).unwrap();
        }
        let key = kvpack::load_store_key(&path, root).unwrap();
        let cfg = StoreConfig {
            object_root: root.join("objects"),
            catalog_path: root.join("catalog/db.sqlite"),
            operator_tenant_id: b"ordinary".to_vec(),
            key_epoch: 1,
            minimum_readable_key_epoch: 1,
            catalog_epoch: 1,
            quota_bytes: 8 << 30,
            staging_quota_bytes: 8 << 30,
            endurance_bytes_per_five_minutes: 8 << 30,
        };
        Self(Arc::new(LocalStore::open(cfg, key).unwrap()), encrypted)
    }
    fn request(ids: &[u32]) -> RestoreRequest {
        RestoreRequest {
            semantic_model: semantic(),
            family: family(),
            input_tokens: ids.to_vec(),
            auxiliary_inputs: vec![],
            minimum_key_epoch: 1,
            maximum_candidates: 8,
        }
    }
    fn plan(&self, ids: &[u32]) -> AuthenticatedRestorePlan {
        let candidates = self.0.restore_candidates(Self::request(ids)).unwrap();
        let plan = AuthenticatedRestorePlan::build(
            self.0.clone(),
            &candidates[0],
            RestoreLimits::default(),
        )
        .unwrap();
        assert_eq!(plan.matched_cut().token_count as usize, ids.len());
        plan
    }

    fn save(&self, ids: &[u32], data: &[u8], parent: usize) -> usize {
        let n = ids.len() as u64;
        let declaration = ExportDeclaration {
            semantic_model: semantic(),
            input_tokens: ids.to_vec(),
            auxiliary_inputs: vec![],
            family: family(),
            states: vec![ExportStateDeclaration {
                key: state(),
                strides: vec![width() as u64, 1],
                atomic_group: 1,
            }],
        };
        let mut id = [9; 32];
        id[..8].copy_from_slice(&n.to_le_bytes());
        id[8..12].copy_from_slice(&ids[0].to_le_bytes());
        let policy = WritePolicy::exact_qualified(id, semantic(), &declaration.family)
            .unwrap()
            .with_encryption(self.1);
        // v1 derives full and delta manifests within each public export.
        // A second export presents the whole state to its deduplication path.
        assert!(parent < ids.len());
        let mut writer = ExportSession::begin(
            self.0.clone(),
            declaration,
            ExportCutPolicy::production_v1(),
            policy,
        )
        .unwrap();
        writer
            .next_state(state())
            .unwrap()
            .write_source(&mut &data[..])
            .unwrap();
        let published = writer.commit().unwrap();
        assert_eq!(
            published.exact_final.input_cut.token_count as usize,
            ids.len()
        );
        let final_id = published.exact_final.manifest_id;
        let includes_final = published
            .checkpoints
            .iter()
            .any(|c| c.manifest_id == final_id);
        published.checkpoints.len() + usize::from(!includes_final)
    }
    fn restore(&self, ids: &[u32], out: &mut [u8]) {
        let plan = self.plan(ids);
        let mut sink = Destination {
            out,
            committed: false,
            written: 0,
        };
        let result = plan
            .restore_parallel(&mut sink, &RestoreCancellation::default(), 4)
            .unwrap();
        assert!(sink.committed);
        result.engine_free().unwrap();
    }
}

// The caller cannot observe the scratch slice before the sink commits.
struct Destination<'a> {
    out: &'a mut [u8],
    committed: bool,
    written: usize,
}
impl VerifiedRestoreSink for Destination<'_> {
    fn begin_restore(&mut self, _: [u8; 32], plans: &[RestoreStatePlan]) -> Result<(), StoreError> {
        assert_eq!(plans.len(), 1);
        assert_eq!(plans[0].plaintext_bytes as usize, self.out.len());
        Ok(())
    }
    fn write_verified_chunk(
        &mut self,
        channel: &StateKey,
        offset: u64,
        buf: &[u8],
    ) -> Result<(), StoreError> {
        assert_eq!(channel, &state());
        self.out[offset as usize..][..buf.len()].copy_from_slice(buf);
        self.written += buf.len();
        Ok(())
    }
    fn commit_restore(&mut self) -> Result<(), StoreError> {
        assert_eq!(self.written, self.out.len());
        self.committed = true;
        Ok(())
    }
    fn abort_restore(&mut self) {
        self.committed = false;
    }
    fn reset_restore(&mut self) {
        self.committed = false;
        self.written = 0;
    }
}

enum Db {
    Native(Context),
    Pack(Kv),
}
impl Db {
    fn save(&self, ids: &[u32], data: &[u8], parent: usize) -> usize {
        match self {
            Self::Native(c) => {
                c.save(ids, data, parent);
                1
            }
            Self::Pack(k) => k.save(ids, data, parent),
        }
    }
    fn check(&self, ids: &[u32], src: &[u8], expect: u64, phase: &str) {
        let mut dst = vec![0xa5; src.len()];
        measure(phase, || match self {
            Self::Native(c) => assert_eq!(c.restore(ids, &mut dst), expect),
            Self::Pack(k) => k.restore(ids, &mut dst),
        });
        assert!(dst == src, "restored bytes differ");
    }
    fn lookup(&self, ids: &[u32]) {
        match self {
            Self::Native(c) => assert_eq!(unsafe { cc_key_size(c.0, ids.into()) }, width() as i64),
            Self::Pack(k) => {
                let rows = k.0.restore_candidates(Kv::request(ids)).unwrap();
                assert!(rows[0].manifest_id().is_some());
            }
        }
    }
}

fn published(count: usize) {
    println!("{}", serde_json::json!({"checkpoints": count}));
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let root = Path::new(&args[2]);
    let mb: usize = args[3].parse().unwrap();
    let change: usize = args[4].parse().unwrap();
    let catalog: usize = args[5].parse().unwrap();
    let op = &args[6];
    assert!((1..=1024).contains(&mb) && change <= 50 && catalog <= 1024);
    let single = args.get(7).is_some_and(|s| s == "single");
    let row = if single && catalog == 0 {
        mb * 4096
    } else {
        8192
    };
    ROW.set(row).unwrap();
    let tokens = if catalog > 0 {
        1
    } else {
        mb * (1 << 20) / width()
    };
    let slots = if catalog > 0 { catalog } else { 2 };
    let ids: Vec<_> = (0..tokens as u32).collect();
    let src = payload(tokens, 0);
    let db = measure("open", || match args[1].as_str() {
        "context" => Db::Native(Context::open(root, src.len() as u64, slots as u64)),
        "kvpack" => Db::Pack(Kv::open(root, true)),
        "kvpack-plain" => Db::Pack(Kv::open(root, false)),
        _ => panic!("unknown store"),
    });
    if catalog > 0 {
        if op == "write" {
            for i in 0..catalog as u32 {
                published(db.save(&[i], &payload(1, i), 0));
            }
        } else {
            let last = catalog as u32 - 1;
            db.check(&[last], &payload(1, last), 2, "catalog_check");
            measure("lookup_128", || {
                for i in 0..128 {
                    db.lookup(&[((i * 197 + 13) % catalog) as u32])
                }
            });
        }
    } else if op == "write" {
        if change > 0 {
            let parent = tokens - (tokens * change).div_ceil(100);
            published(measure("parent", || {
                db.save(&ids[..parent], &src[..parent * width()], 0)
            }));
            published(measure("append", || db.save(&ids, &src, parent)));
        } else {
            published(measure("full", || db.save(&ids, &src, 0)));
        }
        db.check(&ids, &src, 1, "live");
    } else {
        assert_eq!(op, "read");
        db.check(&ids, &src, 2, "reopen");
    }
    let kib = peak_kib();
    println!("{}", serde_json::json!({"verified":true,"peak_kib":kib}));
}
