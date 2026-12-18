/* Test-only interposition on the translation unit that owns catalog writes.
   Production objects keep the direct syscall implementation. */
#include "paged/platform.h"
long test_storage_syscall(long number, long a, long b, long c, long d, long e, long f);
#define os test_storage_syscall
