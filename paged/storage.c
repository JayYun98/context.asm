/* A catalog owns the live extent set. Extents in the previous generation
   remain immutable until the replacement catalog and directory are synced. */
#include "internal.h"
#include <fcntl.h>
#include <linux/falloc.h>
#include <sys/file.h>
#include <sys/stat.h>

#define INDEX "ctx.index"
#define DATA "ctx.pages"
#define NEXT ".ctx.index.next"
#define LIMIT (256ull << 20)
#define OPEN_FLAGS (O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)

typedef struct {
    uint8_t magic[8];
    uint64_t size, count, page_bytes;
    uint8_t domain[32];
    uint64_t digest, slots, limit, storage, generation;
} Header;

typedef struct {
    uint64_t count, bytes, last;
    uint32_t ids[];
} Key;

typedef struct {
    uint64_t number, hash;
} Ref;

_Static_assert(offsetof(Header, digest) == 64, "shared checksum offset");
_Static_assert(sizeof(Header) == 104 && sizeof(Key) == 24 && sizeof(Ref) == 16,
               "CTXPG001 catalog layout");

static size_t key_bytes(uint64_t count) {
    return sizeof(Key) + ((count + 1) & ~1ull) * 4;
}

static int open_file(int dir, const char *name, int flags) {
    int fd = os(__NR_openat, dir, (long)name, flags | OPEN_FLAGS, 0600, 0, 0);
    if (fd < 0) return fd;
    struct stat st;
    long rc = os(__NR_fstat, fd, (long)&st, 0, 0, 0, 0);
    if (!rc && S_ISREG(st.st_mode) && st.st_nlink == 1) return fd;
    os(__NR_close, fd, 0, 0, 0, 0, 0);
    return rc ? rc : -EINVAL;
}

static void finish(int fd) {
    if (fd >= 0) os(__NR_close, fd, 0, 0, 0, 0, 0);
}

static int transfer(int fd, void *buf, size_t n, uint64_t off, int writing, size_t *progress) {
    while (n) {
        long rc = os(writing ? __NR_pwrite64 : __NR_pread64, fd, (long)buf, n, off, 0, 0);
        if (rc == -EINTR) continue;
        if (rc <= 0) return rc ? rc : -EIO;
        if (progress) *progress += rc;
        off += rc;
        n -= rc;
        buf = (uint8_t *)buf + rc;
    }
    return 0;
}

int pc_read_page(Store *s, Page *p, void *dst) {
    if (!p->stored) return -EIO;
    uint64_t off = body(s, p) - s->arena;
    int rc = transfer(s->fd, dst, p->bytes, off, 0, NULL);
    if (rc) return rc;
    s->stats.read_bytes += p->bytes;
    return pc_hash(dst, p->bytes) == p->hash ? 0 : -EBADMSG;
}

/* The caller establishes consecutive nonresident file pages. Verify
   every page before the staging buffer can be used or retained. */
int pc_read_run(Store *s, Page *first, uint64_t count, uint8_t *dst) {
    if (count == 1) return pc_read_page(s, first, dst);
    size_t stride = s->options.page_bytes;
    size_t bytes = (count - 1) * stride + first[count - 1].bytes;
    int rc = transfer(s->fd, dst, bytes, body(s, first) - s->arena, 0, NULL);
    if (rc) return rc;
    s->stats.read_bytes += bytes;
    for (uint64_t i = 0; i < count; ++i)
        if (pc_hash(dst + i * stride, first[i].bytes) != first[i].hash) return -EBADMSG;
    return 0;
}

int pc_load(Store *s, Page *p) {
    if (!p->resident) {
        int rc = pc_read_page(s, p, body(s, p));
        if (rc) return rc;
    }
    pc_touch(s, p);
    return 0;
}

void pc_reclaim(Store *s, Page *p, uint64_t count) {
    if (s->fd < 0 || s->fault) return;
    /* Reuse never depends on hole punching support. */
    os(__NR_fallocate, s->fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE,
       body(s, p) - s->arena, count * s->options.page_bytes, 0, 0);
}

static int load_index(Store *s, const Header *h) {
    if (h->slots != s->options.slots || h->limit != s->options.record_limit ||
        h->page_bytes != s->options.page_bytes || h->storage != s->storage_ceiling ||
        !equal(h->domain, s->domain, sizeof(h->domain))) return -EXDEV;

    const uint8_t *cur = (const uint8_t *)(h + 1);
    const uint8_t *end = (const uint8_t *)h + h->size;
    /* At most half full. A hash only selects candidates for full comparison. */
    uint16_t seen[2 * CC_MAX_SLOTS] = {0};
    for (uint64_t i = 0; i < h->count; ++i) {
        if ((size_t)(end - cur) < sizeof(Key)) return -EBADMSG;
        const Key *key = (const Key *)cur;
        if (!key->count || key->count > CC_MAX_TOKENS || !key->bytes ||
            key->bytes > h->limit || sizeof(Record) + key->count * 4 + key->bytes > h->limit)
            return -EBADMSG;
        const uint64_t pages = pages_for(s, key->bytes);
        uint64_t size = key_bytes(key->count) + pages * sizeof(Ref);
        if ((uint64_t)(end - cur) < size) return -EBADMSG;
        unsigned pos = pc_hash(key->ids, key->count * 4) % (2 * CC_MAX_SLOTS);
        while (seen[pos]) {
            Entry *prev = s->entries[seen[pos] - 1];
            if (prev->count == key->count && equal(tokens(prev), key->ids, key->count * 4))
                return -EBADMSG;
            pos = (pos + 1) % (2 * CC_MAX_SLOTS);
        }
        seen[pos] = i + 1;
        Entry *e = pc_entry(s, key->ids, key->count, key->bytes);
        if (!e) return -ENOMEM;
        const Ref *refs = (const Ref *)(cur + key_bytes(key->count));
        for (uint64_t j = 0; j < pages; ++j) {
            if (pc_reference(s, e, j, refs[j].number, refs[j].hash)) {
                pc_drop(s, e);
                return -EBADMSG;
            }
        }
        e->last = key->last;
        if (s->clock < e->last) s->clock = e->last;
        pc_install(s, i, e);
        cur += size;
    }
    if (end != cur || s->stats.unique_pages * h->page_bytes > h->storage) return -EBADMSG;
    s->generation = h->generation;
    s->stats.storage_bytes = s->stats.unique_pages * h->page_bytes;
    if (s->stats.storage_bytes > s->stats.storage_limit) return -ENOSPC;
    return 0;
}

static int read_index(int dir, Header **out) {
    int fd = open_file(dir, INDEX, O_RDONLY);
    if (fd < 0) return fd;
    long n = os(__NR_lseek, fd, 0, SEEK_END, 0, 0, 0);
    int rc = -EBADMSG;
    if (n >= (long)sizeof(Header) && n <= (long)LIMIT) {
        Header *h = reserve(n);
        rc = h ? transfer(fd, h, n, 0, 0, NULL) : -ENOMEM;
        if (!rc && (!equal(h->magic, "CTXPG001", 8) || h->size != (uint64_t)n ||
                    !h->generation || !h->count || h->count > h->slots ||
                    h->slots > CC_MAX_SLOTS || !h->storage ||
                    h->digest != cc_backend_digest((const Record *)h)))
            rc = -EBADMSG;
        if (rc) release(h, n);
        else *out = h;
    }
    finish(fd);
    return rc;
}

static int reopen_store(Store *s) {
    Header *h;
    int rc = read_index(s->dir, &h);
    if (rc) return rc == -ENOENT ? 0 : rc;
    rc = load_index(s, h);
    release(h, h->size);
    return rc;
}

void pc_detach(Store *s) {
    pc_drain(s);
    pc_close_io(s);
    finish(s->fd);
    finish(s->dir);
    s->dir = s->fd = -1;
    s->fault = 0;
    s->generation = 0;
    pc_clear(s);
}

uint64_t pc_bind(Store *s, uint64_t fd, uint64_t files) {
    if (s->readonly) {
        *s->status = -EROFS;
        return 0;
    }
    if (!files) {
        pc_detach(s);
        return 1;
    }
    int rc = -EINVAL;
    if (!s->stats.storage_limit || files != s->options.slots || fd > INT32_MAX) goto failed;
    rc = -EBUSY;
    if (s->dir >= 0 || s->stats.checkpoints) goto failed;

    int dir = os(__NR_openat, fd, (long)".", O_DIRECTORY | O_RDONLY | O_CLOEXEC, 0, 0, 0);
    if (dir < 0) {
        rc = dir;
        goto failed;
    }
    s->dir = dir;
    rc = os(__NR_flock, dir, LOCK_EX | LOCK_NB, 0, 0, 0, 0);
    if (!rc) rc = reopen_store(s);
    if (!rc) {
        s->fd = open_file(dir, DATA, O_RDWR | (s->generation ? 0 : O_CREAT));
        if (s->fd >= 0) {
            *s->status = 0;
            return 1;
        }
        rc = s->fd;
    }
    pc_detach(s);
failed:
    *s->status = rc;
    return 0;
}

PUBLIC int64_t cc_open_catalog(int fd, cc_catalog *info, cc_cache **reader) {
    if (!reader) return -EINVAL;
    *reader = NULL;
    if (!info || fd < 0) return -EINVAL;
    int dir = os(__NR_openat, fd, (long)".", O_DIRECTORY | O_RDONLY | O_CLOEXEC, 0, 0, 0);
    if (dir < 0) return dir;
    Header *h = NULL;
    cc_cache *c = NULL;
    int rc = os(__NR_flock, dir, LOCK_SH | LOCK_NB, 0, 0, 0, 0);
    if (!rc) rc = read_index(dir, &h);
    if (rc) goto done;
    cc_options opts = {h->slots, h->limit, h->page_bytes, 0, h->storage, CC_IO_AUTO};
    c = cc_create_paged(&opts, h->domain);
    if (!c) {
        rc = -ENOMEM;
        goto done;
    }
    Store *s = cc_backend_get(c);
    s->readonly = 1;
    s->dir = dir;
    dir = -1;
    rc = load_index(s, h);
    if (rc) goto done;
    s->fd = open_file(s->dir, DATA, O_RDONLY);
    if (s->fd < 0) {
        rc = s->fd;
        goto done;
    }
    info->options = opts;
    copy(info->domain, h->domain, CC_DOMAIN_BYTES);
    info->generation = h->generation;
    info->entries = h->count;
    *reader = c;
done:
    if (h) release(h, h->size);
    if (rc && c) cc_destroy(c);
    finish(dir);
    return rc;
}

static int write_run(Store *s, const uint8_t *src, size_t bytes, uint64_t off) {
    size_t done = 0;
    int rc = transfer(s->fd, (void *)src, bytes, off, 1, &done);
    if (rc) done &= ~(s->options.page_bytes - 1);
    s->stats.written_bytes += done;
    return rc;
}

static int write_data(Store *s, Entry **incoming, unsigned count) {
    const uint8_t *src = NULL;
    Entry *owner = NULL;
    uint64_t off = 0;
    size_t bytes = 0;
    for (unsigned i = 0; i < count; ++i) {
        Entry *e = incoming[i];
        for (uint64_t j = 0; j < e->pages; ++j) {
            Page *p = e->part[j];
            if (p->stored || !p->projected) continue;
            if (!p->resident && !p->staged) return -EIO;
            uint8_t *dst = body(s, p);
            uint64_t pos = dst - s->arena;
            const uint8_t *data = p->staged ? p->staged : dst;
            Entry *borrowed = p->staged ? e : NULL;
            if (bytes && (pos != off + bytes || owner != borrowed || data != src + bytes)) {
                int rc = write_run(s, src, bytes, off);
                if (rc) return rc;
                bytes = 0;
            }
            if (!bytes) {
                src = data;
                owner = borrowed;
                off = pos;
            }
            bytes += p->bytes;
            p->projected = 0;
        }
    }
    if (!bytes) return 0;
    int rc = write_run(s, src, bytes, off);
    return rc ? rc : os(__NR_fdatasync, s->fd, 0, 0, 0, 0, 0);
}

static int replace_index(Store *s, Header *h) {
    int dir = s->dir;
    long rc = os(__NR_unlinkat, dir, (long)NEXT, 0, 0, 0, 0);
    if (rc && rc != -ENOENT) return rc;
    int fd = open_file(dir, NEXT, O_CREAT | O_EXCL | O_WRONLY);
    if (fd < 0) return fd;
    rc = transfer(fd, h, h->size, 0, 1, NULL);
    if (!rc) rc = os(__NR_fsync, fd, 0, 0, 0, 0, 0);
    long closed = os(__NR_close, fd, 0, 0, 0, 0, 0);
    if (!rc) rc = closed;
    if (!rc) rc = os(__NR_renameat, dir, (long)NEXT, dir, (long)INDEX, 0, 0);
    if (rc) {
        os(__NR_unlinkat, dir, (long)NEXT, 0, 0, 0, 0);
        return rc;
    }
    /* Rename made the new generation visible. If directory sync fails,
       neither generation's extents can safely be recycled until reopen. */
    s->fault = os(__NR_fsync, dir, 0, 0, 0, 0, 0);
    s->generation = h->generation;
    return 0;
}

int pc_commit(Store *s, Entry **plan, Entry **incoming, unsigned count) {
    if (s->fault) return s->fault;
    if (s->generation == UINT64_MAX) return -EOVERFLOW;
    uint64_t n = sizeof(Header);
    for (unsigned i = 0; i < s->options.slots; ++i) {
        Entry *e = plan[i];
        if (e) n += key_bytes(e->count) + e->pages * sizeof(Ref);
    }
    if (n > LIMIT) return -E2BIG;
    Header *h = reserve(n);
    if (!h) return -ENOMEM;
    copy(h->magic, "CTXPG001", 8);
    h->size = n;
    h->page_bytes = s->options.page_bytes;
    copy(h->domain, s->domain, 32);
    h->slots = s->options.slots;
    h->limit = s->options.record_limit;
    h->storage = s->storage_ceiling;
    h->generation = s->generation + 1;
    uint8_t *cur = (uint8_t *)(h + 1);
    for (unsigned i = 0; i < s->options.slots; ++i) {
        Entry *e = plan[i];
        if (!e) continue;
        ++h->count;
        Key *key = (Key *)cur;
        key->count = e->count;
        key->bytes = e->bytes;
        key->last = e->last;
        copy(key->ids, tokens(e), e->count * 4);
        cur += key_bytes(e->count);
        Ref *refs = (Ref *)cur;
        for (uint64_t j = 0; j < e->pages; ++j) {
            Page *p = e->part[j];
            refs[j] = (Ref){p - s->pages, p->hash};
        }
        cur += e->pages * sizeof(Ref);
    }
    h->digest = cc_backend_digest((const Record *)h);
    int rc = write_data(s, incoming, count);
    if (!rc) rc = replace_index(s, h);
    release(h, n);
    if (!rc) {
        for (unsigned i = 0; i < count; ++i) {
            Entry *e = incoming[i];
            for (uint64_t j = 0; j < e->pages; ++j) {
                e->part[j]->stored = 1;
                e->part[j]->staged = NULL;
            }
        }
    }
    return rc;
}
