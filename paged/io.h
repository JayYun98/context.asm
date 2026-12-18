#ifndef PC_IO_H
#define PC_IO_H

#include <stdint.h>

#define PC_IO_DEPTH 16

typedef struct pc_ring pc_ring;
typedef struct { void *dst; uint64_t offset; uint32_t size; } pc_read;

/* Single owner. Keep fd and destinations live until reap finishes or close returns.
 * A rejected post leaves any previous batch outstanding. */
int pc_ring_open(pc_ring **out);
int pc_ring_post(pc_ring *, int fd, const pc_read *items, unsigned count);
/* 1 = exact reads, 0 = pending, negative errno = drained failure or no batch. */
int pc_ring_reap(pc_ring *, int wait);
void pc_ring_close(pc_ring *);

#endif
