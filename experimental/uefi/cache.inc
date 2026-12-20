; x64 EFIAPI: RCX = Block IO, RDX = bytes, R8 = length (write) or capacity (read).
; Nonnegative RAX = bytes transferred. Probe takes only RCX and returns 0.
%define CACHE_UNSAFE  -1
%define CACHE_IO      -2
%define CACHE_SIZE    -3
%define CACHE_EMPTY   -4
%define CACHE_CORRUPT -5

%define BLOCK       512
%define SLOT_A      1
%define SMALL_B     4096
%define LARGE_B     524288
%define SMALL_MAX   ((SMALL_B - 2) * BLOCK)
%define LARGE_MAX   ((LARGE_B - 2) * BLOCK)
%define SMALL_LAST  (2 * SMALL_B - 1)
%define LARGE_LAST  (2 * LARGE_B - 1)

%define IO_MEDIA    8
%define IO_READ     24
%define IO_WRITE    32
%define IO_FLUSH    40
%define MEDIA_ID    0
%define PRESENT     5
%define PARTITION   6
%define READ_ONLY   7
%define BLOCK_SIZE  12
%define IO_ALIGN    16
%define LAST_LBA    24
