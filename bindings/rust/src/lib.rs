//! One native owner; a borrowed state cannot outlive the next mutable operation.
//!
//! ```compile_fail
//! use context_asm::{Cache, Config};
//! let mut cache = Cache::new([0; 32], Config::default()).unwrap();
//! cache.put(&[1], b"state").unwrap();
//! let view = cache.lookup(&[1]).unwrap().unwrap();
//! cache.put(&[2], b"other").unwrap();
//! println!("{:?}", view.payload);
//! ```

#[cfg(not(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64"
)))]
compile_error!("context.asm requires Linux x86-64 LP64");

use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::io::{Error, ErrorKind, Result};
use std::marker::PhantomData;
use std::os::fd::{AsRawFd, BorrowedFd};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::ptr::{self, NonNull};
use std::rc::Rc;
use std::slice;

#[derive(Clone, Copy, Debug)]
#[repr(u64)]
pub enum Io {
    Auto,
    Worker,
    Ring,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub slots: u64,
    pub record_limit: u64,
    pub page_bytes: u64,
    pub ram_bytes: u64,
    pub storage_bytes: u64,
    pub io: Io,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            slots: 8,
            record_limit: 128 << 20,
            page_bytes: 65536,
            ram_bytes: 64 << 20,
            storage_bytes: 512 << 20,
            io: Io::Auto,
        }
    }
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct Metrics {
    pub checkpoints: u64,
    pub logical_bytes: u64,
    pub references: u64,
    pub unique_pages: u64,
    pub ram_bytes: u64,
    pub storage_bytes: u64,
    pub device_bytes: u64,
    pub ram_limit: u64,
    pub storage_limit: u64,
    pub device_limit: u64,
    pub requests: u64,
    pub misses: u64,
    pub ram_hits: u64,
    pub file_hits: u64,
    pub device_hits: u64,
    pub mixed_hits: u64,
    pub reused_tokens: u64,
    pub captures: u64,
    pub forks: u64,
    pub shared_pages: u64,
    pub evictions: u64,
    pub read_bytes: u64,
    pub written_bytes: u64,
    pub uploads: u64,
    pub downloads: u64,
    pub rejected: u64,
    pub ring_reads: u64,
    pub worker_reads: u64,
    pub discarded: u64,
    pub ring_error: i64,
    pub device_errors: u64,
    pub device_evictions: u64,
    pub uploaded_bytes: u64,
    pub downloaded_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    Ram,
    File,
    Device,
    Mixed,
}

#[derive(Debug)]
pub struct Hit<'a> {
    pub tokens: usize,
    pub payload: &'a [u8],
    pub tier: Tier,
}

/// Each region consumes the given number of bytes from the parent, in order.
#[derive(Debug, Clone, Copy)]
pub enum Region<'a> {
    Keep(usize),
    Append(usize, &'a [u8]),
    Replace(usize, &'a [u8]),
}

/// Prices per distinct page and per input token, in the same units.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TierCosts {
    pub ram: u64,
    pub device: u64,
    pub file: u64,
    pub token: u64,
}

/// A price estimate, not a validated hit. Costs saturate at `u64::MAX`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PrefixPlan {
    /// Zero means cold prefill. Otherwise use `lookup_exact(&prompt[..tokens])`.
    pub tokens: usize,
    pub restore: u64,
    /// Restore plus prefill of the remaining prompt.
    pub total: u64,
    pub cold: u64,
}

impl PrefixPlan {
    /// Compare a new complete cut against the best existing path for the
    /// same input. Charge total write and retention costs once, not per hit.
    pub fn should_save(&self, hits: u64, restore: u64, write: u64, retain: u64) -> bool {
        let saved = self.total.saturating_sub(restore);
        u128::from(saved) * u128::from(hits) > u128::from(write) + u128::from(retain)
    }
}

#[repr(C)]
#[derive(Default)]
struct Catalog {
    options: Config,
    domain: [u8; 32],
    generation: u64,
    entries: u64,
}
#[repr(C)]
struct Span {
    ids: *const u32,
    count: u64,
}
#[repr(C)]
struct PutItem {
    key: Span,
    data: *const u8,
    bytes: u64,
}
#[repr(C)]
struct RawRegion {
    op: u64,
    parent_offset: u64,
    parent_bytes: u64,
    data: *const u8,
    bytes: u64,
}
#[repr(C)]
struct Edit {
    offset: u64,
    bytes: u64,
    data: *const u8,
}
#[repr(C)]
struct Sizes {
    tokens: u64,
    bytes: u64,
}
type Raw = *mut c_void;
const _: [(); 272] = [(); std::mem::size_of::<Metrics>()];
const _: [(); 96] = [(); std::mem::size_of::<Catalog>()];

extern "C" {
    fn cc_paged_abi_version() -> u32;
    fn cc_create_paged(cfg: *const Config, domain: *const u8) -> Raw;
    fn cc_destroy(c: Raw) -> i64;
    fn cc_bind(c: Raw, dir: u64, files: u64) -> u64;
    fn cc_status(c: Raw) -> i64;
    fn cc_open_catalog(dir: i32, info: *mut Catalog, c: *mut Raw) -> i64;
    fn cc_key_at(c: Raw, index: u64, key: *mut Span, bytes: *mut u64) -> i64;
    fn cc_put(c: Raw, ids: *const u32, count: u64, data: *const u8, bytes: u64) -> u64;
    fn cc_put_many(c: Raw, items: *const PutItem, count: u64) -> i64;
    fn cc_capture_regions(
        c: Raw,
        parent: Span,
        child: Span,
        regions: *const RawRegion,
        count: u64,
    ) -> i64;
    fn cc_borrow(c: Raw, ids: *const u32, count: u64, ptr: *mut *const u8) -> Sizes;
    fn cc_borrow_exact(c: Raw, ids: *const u32, count: u64, ptr: *mut *const u8) -> Sizes;
    fn cc_tier(c: Raw) -> u64;
    fn cc_tier_set_costs(c: Raw, costs: *const TierCosts) -> i64;
    fn cc_tier_plan_prefix(
        c: Raw,
        prompt: Span,
        limit: u64,
        alignment: u64,
        out: *mut PrefixPlan,
    ) -> i64;
    fn cc_fork(
        c: Raw,
        parent: Span,
        target: Span,
        bytes: u64,
        edits: *const Edit,
        count: u64,
    ) -> i64;
    fn cc_metrics_read(c: Raw, metrics: *mut Metrics) -> i64;
    fn cc_export(c: Raw, ids: *const u32, count: u64, data: *mut u8, capacity: u64) -> Sizes;
    fn cc_import(c: Raw, data: *const u8, bytes: u64) -> u64;
    fn cc_flush(c: Raw, ids: *const u32, count: u64) -> i64;
    fn cc_submit(c: Raw, ids: *const u32, count: u64) -> u64;
    fn cc_submit_exact(c: Raw, ids: *const u32, count: u64) -> u64;
    fn cc_complete(c: Raw, wait: u64) -> i64;
    fn cc_serve(c: Raw, fd: u64) -> i64;
    fn cc_fetch(c: Raw, fd: u64, ids: *const u32, count: u64) -> i64;
}

fn check(rc: i64) -> Result<u64> {
    if rc < 0 {
        Err(Error::from_raw_os_error((-rc) as i32))
    } else {
        Ok(rc as u64)
    }
}

fn validate_abi() -> Result<()> {
    if unsafe { cc_paged_abi_version() } != 1 {
        return Err(Error::new(ErrorKind::Unsupported, "paged ABI mismatch"));
    }
    Ok(())
}

fn raw_span(ids: &[u32]) -> Span {
    Span {
        ids: ids.as_ptr(),
        count: ids.len() as u64,
    }
}

fn span(ids: &[u32]) -> Result<Span> {
    if ids.is_empty() || ids.len() > 1048576 {
        return Err(ErrorKind::InvalidInput.into());
    }
    Ok(raw_span(ids))
}

fn directory(path: &Path) -> Result<File> {
    // Linux x86-64: O_DIRECTORY | O_NOFOLLOW.
    OpenOptions::new()
        .read(true)
        .custom_flags(0x10000 | 0x20000)
        .open(path)
}

pub struct Cache {
    raw: NonNull<c_void>,
    dir: Option<File>,
    config: Config,
    domain: [u8; 32],
    generation: Option<u64>,
    owner: PhantomData<Rc<()>>,
}

impl Drop for Cache {
    fn drop(&mut self) {
        // The fd remains live until outstanding reads have been drained.
        unsafe {
            cc_destroy(self.raw.as_ptr());
        }
    }
}

impl Cache {
    pub fn new(domain: [u8; 32], config: Config) -> Result<Self> {
        validate_abi()?;
        let raw = NonNull::new(unsafe { cc_create_paged(&config, domain.as_ptr()) }).ok_or_else(
            || {
                Error::new(
                    ErrorKind::InvalidInput,
                    "invalid configuration or unavailable memory",
                )
            },
        )?;
        Ok(Self {
            raw,
            dir: None,
            config,
            domain,
            generation: None,
            owner: PhantomData,
        })
    }

    /// Open a dedicated, existing directory as its exclusive writer.
    pub fn open(path: impl AsRef<Path>, domain: [u8; 32], config: Config) -> Result<Self> {
        let file = directory(path.as_ref())?;
        let mut cache = Self::new(domain, config)?;
        let ptr = cache.raw.as_ptr();
        if unsafe { cc_bind(ptr, file.as_raw_fd() as u64, config.slots) } == 0 {
            check(unsafe { cc_status(ptr) })?;
            return Err(ErrorKind::InvalidInput.into());
        }
        cache.dir = Some(file);
        Ok(cache)
    }

    /// Shared offline reader. The native handle owns a duplicate directory fd.
    pub fn inspect(path: impl AsRef<Path>) -> Result<Self> {
        validate_abi()?;
        let file = directory(path.as_ref())?;
        let mut meta = Catalog::default();
        let mut raw = ptr::null_mut();
        check(unsafe { cc_open_catalog(file.as_raw_fd(), &mut meta, &mut raw) })?;
        Ok(Self {
            raw: NonNull::new(raw).ok_or(ErrorKind::InvalidData)?,
            dir: None,
            config: meta.options,
            domain: meta.domain,
            generation: Some(meta.generation),
            owner: PhantomData,
        })
    }

    pub fn domain(&self) -> [u8; 32] {
        self.domain
    }
    pub fn config(&self) -> Config {
        self.config
    }
    pub fn generation(&self) -> Option<u64> {
        self.generation
    }

    pub fn metrics(&self) -> Result<Metrics> {
        let mut m = Metrics::default();
        check(unsafe { cc_metrics_read(self.raw.as_ptr(), &mut m) })?;
        Ok(m)
    }

    pub fn entries(&self) -> Result<Vec<(Vec<u32>, u64)>> {
        let mut entries = Vec::new();
        for i in 0..self.metrics()?.checkpoints {
            let mut key = Span {
                ids: ptr::null(),
                count: 0,
            };
            let mut bytes = 0;
            check(unsafe { cc_key_at(self.raw.as_ptr(), i, &mut key, &mut bytes) })?;
            // Each key points to an aligned array owned by this live cache.
            entries.push((
                unsafe { slice::from_raw_parts(key.ids, key.count as usize) }.to_vec(),
                bytes,
            ));
        }
        Ok(entries)
    }

    pub fn put(&mut self, ids: &[u32], payload: &[u8]) -> Result<()> {
        let key = span(ids)?;
        if payload.is_empty()
            || payload.len() as u64 + 80 + key.count * 4 > self.config.record_limit
        {
            return Err(ErrorKind::InvalidInput.into());
        }
        let c = self.raw.as_ptr();
        let ok = unsafe {
            cc_put(
                c,
                key.ids,
                key.count,
                payload.as_ptr(),
                payload.len() as u64,
            )
        };
        check(unsafe { cc_status(c) })?;
        if ok == 0 {
            return Err(Error::new(ErrorKind::Other, "checkpoint not admitted"));
        }
        Ok(())
    }

    fn check_publication(&self, rc: i64) -> Result<()> {
        check(rc)?;
        check(unsafe { cc_status(self.raw.as_ptr()) })?;
        Ok(())
    }

    /// Publish 1 to 128 distinct checkpoints in one generation of an open writer.
    /// A directory sync error can leave the whole group visible but not durable.
    pub fn put_many(&mut self, items: &[(&[u32], &[u8])]) -> Result<()> {
        let mut batch = Vec::new();
        batch
            .try_reserve_exact(items.len())
            .map_err(|_| ErrorKind::OutOfMemory)?;
        for &(ids, data) in items {
            batch.push(PutItem {
                key: raw_span(ids),
                data: data.as_ptr(),
                bytes: data.len() as u64,
            });
        }
        let rc = unsafe { cc_put_many(self.raw.as_ptr(), batch.as_ptr(), batch.len() as u64) };
        self.check_publication(rc)
    }

    /// Extend an exact parent key in RAM or on disk. Partition the entire parent
    /// payload into nonempty regions. Only an append may supply empty data.
    /// A directory sync error can leave the child visible but not durable.
    pub fn capture_regions(
        &mut self,
        parent: &[u32],
        child: &[u32],
        regions: &[Region<'_>],
    ) -> Result<()> {
        const APPEND: u64 = 1;
        const REPLACE: u64 = 2;
        let mut parts = Vec::new();
        parts
            .try_reserve_exact(regions.len())
            .map_err(|_| ErrorKind::OutOfMemory)?;
        let mut offset = 0u64;
        for &region in regions {
            let (op, len, data): (_, _, &[u8]) = match region {
                Region::Keep(n) => (APPEND, n, &[]),
                Region::Append(n, data) => (APPEND, n, data),
                Region::Replace(n, data) => (REPLACE, n, data),
            };
            parts.push(RawRegion {
                op,
                parent_offset: offset,
                parent_bytes: len as u64,
                data: data.as_ptr(),
                bytes: data.len() as u64,
            });
            // C rejects an oversized region before consulting the next offset.
            offset = offset.saturating_add(len as u64);
        }
        let rc = unsafe {
            cc_capture_regions(
                self.raw.as_ptr(),
                raw_span(parent),
                raw_span(child),
                parts.as_ptr(),
                parts.len() as u64,
            )
        };
        self.check_publication(rc)
    }

    /// Set prices for this handle. The token price must be positive.
    /// Pass `None` to reset the policy and disable prefix planning.
    pub fn set_costs(&mut self, costs: Option<TierCosts>) -> Result<()> {
        let prices = costs
            .as_ref()
            .map_or(ptr::null(), |c| c as *const TierCosts);
        check(unsafe { cc_tier_set_costs(self.raw.as_ptr(), prices) })?;
        Ok(())
    }

    /// Price saved prefixes without reading payloads. The token limit is
    /// inclusive, and each eligible length must be a multiple of alignment.
    pub fn plan_prefix(
        &mut self,
        prompt: &[u32],
        limit: usize,
        alignment: usize,
    ) -> Result<PrefixPlan> {
        let mut plan = PrefixPlan::default();
        check(unsafe {
            cc_tier_plan_prefix(
                self.raw.as_ptr(),
                raw_span(prompt),
                limit as u64,
                alignment as u64,
                &mut plan,
            )
        })?;
        Ok(plan)
    }

    /// Borrow the longest matching prefix.
    pub fn lookup<'a>(&'a mut self, ids: &[u32]) -> Result<Option<Hit<'a>>> {
        self.read(ids, false)
    }

    /// For full-prompt logits: never restore a shorter prefix.
    pub fn lookup_exact<'a>(&'a mut self, ids: &[u32]) -> Result<Option<Hit<'a>>> {
        self.read(ids, true)
    }

    fn read<'a>(&'a mut self, ids: &[u32], exact: bool) -> Result<Option<Hit<'a>>> {
        let key = span(ids)?;
        let mut ptr = ptr::null();
        let c = self.raw.as_ptr();
        let read = if exact { cc_borrow_exact } else { cc_borrow };
        let result = unsafe { read(c, key.ids, key.count, &mut ptr) };
        if result.tokens == 0 {
            return Ok(None);
        }
        let tier = match unsafe { cc_tier(c) } {
            1 => Tier::Ram,
            2 => Tier::File,
            3 => Tier::Device,
            4 => Tier::Mixed,
            _ => return Err(ErrorKind::InvalidData.into()),
        };
        // cc_tier preserves the payload. The exclusive borrow rules out
        // every other call (including Drop) for the lifetime of the slice.
        let payload = unsafe { slice::from_raw_parts(ptr, result.bytes as usize) };
        Ok(Some(Hit {
            tokens: result.tokens as usize,
            payload,
            tier,
        }))
    }

    pub fn fork(
        &mut self,
        parent: &[u32],
        target: &[u32],
        len: u64,
        edits: &[(u64, &[u8])],
    ) -> Result<()> {
        let mut patches = Vec::with_capacity(edits.len());
        for &(offset, data) in edits {
            patches.push(Edit {
                offset,
                bytes: data.len() as u64,
                data: data.as_ptr(),
            });
        }
        let c = self.raw.as_ptr();
        let rc = unsafe {
            cc_fork(
                c,
                span(parent)?,
                span(target)?,
                len,
                patches.as_ptr(),
                patches.len() as u64,
            )
        };
        self.check_publication(rc)
    }

    pub fn export(&mut self, ids: &[u32]) -> Result<Option<Vec<u8>>> {
        let key = span(ids)?;
        let mut data = Vec::new();
        data.try_reserve_exact(self.config.record_limit as usize)
            .map_err(|_| ErrorKind::OutOfMemory)?;
        let sizes = unsafe {
            cc_export(
                self.raw.as_ptr(),
                key.ids,
                key.count,
                data.as_mut_ptr(),
                self.config.record_limit,
            )
        };
        if sizes.tokens == 0 {
            return Ok(None);
        }
        // cc_export writes exactly sizes.bytes, never more than capacity.
        unsafe {
            data.set_len(sizes.bytes as usize);
        }
        Ok(Some(data))
    }

    pub fn import(&mut self, record: &[u8]) -> Result<()> {
        let rc = unsafe { cc_import(self.raw.as_ptr(), record.as_ptr(), record.len() as u64) };
        if rc == 0 {
            return Err(Error::new(
                ErrorKind::InvalidData,
                "invalid or incompatible record, or insufficient capacity",
            ));
        }
        Ok(())
    }

    pub fn flush(&mut self, ids: &[u32]) -> Result<()> {
        let key = span(ids)?;
        check(unsafe { cc_flush(self.raw.as_ptr(), key.ids, key.count) })?;
        Ok(())
    }

    pub fn submit(&mut self, ids: &[u32]) -> Result<bool> {
        let key = span(ids)?;
        Ok(unsafe { cc_submit(self.raw.as_ptr(), key.ids, key.count) } != 0)
    }

    pub fn submit_exact(&mut self, ids: &[u32]) -> Result<bool> {
        let key = span(ids)?;
        Ok(unsafe { cc_submit_exact(self.raw.as_ptr(), key.ids, key.count) } != 0)
    }

    /// None means pending. Some(0) means idle, missed or discarded.
    pub fn complete(&mut self, wait: bool) -> Result<Option<u64>> {
        let n = unsafe { cc_complete(self.raw.as_ptr(), u64::from(wait)) };
        if n == -11 {
            return Ok(None);
        }
        check(n).map(Some)
    }

    /// The caller owns the blocking socket and its timeouts.
    pub fn serve(&mut self, socket: BorrowedFd<'_>) -> Result<bool> {
        match unsafe { cc_serve(self.raw.as_ptr(), socket.as_raw_fd() as u64) } {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(Error::new(ErrorKind::Other, "peer request failed")),
        }
    }

    pub fn fetch(&mut self, socket: BorrowedFd<'_>, ids: &[u32]) -> Result<u64> {
        let key = span(ids)?;
        let n = unsafe {
            cc_fetch(
                self.raw.as_ptr(),
                socket.as_raw_fd() as u64,
                key.ids,
                key.count,
            )
        };
        if n < 0 {
            return Err(Error::new(ErrorKind::Other, "peer fetch failed"));
        }
        Ok(n as u64)
    }
}
