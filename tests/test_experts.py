"""Exercise the native expert policy at a moving KV boundary."""
import ctypes as c
from pathlib import Path
import unittest


class Slot(c.Structure):
    _fields_ = [("offset", c.c_uint64), ("size", c.c_uint32),
                ("heat", c.c_uint32), ("picks", c.c_uint64)]


lib = c.CDLL(str(Path(__file__).resolve().parents[1] / "build/libexperts.so"))
observe = lib.cc_observe
observe.argtypes = [c.POINTER(Slot), c.c_size_t, c.POINTER(c.c_float),
                    c.c_uint64, c.POINTER(c.c_uint64)]
observe.restype = c.c_uint64
swap = lib.cc_exchange
swap.argtypes = [c.POINTER(Slot), c.POINTER(Slot), c.c_uint64]
swap.restype = c.c_int


class ExpertPolicy(unittest.TestCase):
    def test_loan_and_repeated_promotions(self):
        base = 5 << 30
        slots = (Slot * 3)(Slot(base, 8), Slot(base + 8, 8), Slot(base + 16, 16))
        a, b, other = slots
        hit = c.c_uint64()
        counts = (c.c_float * 3)(1, 9, 42)
        self.assertEqual(observe(slots, 3, counts, base + 8, c.byref(hit)), 52)
        self.assertEqual(hit.value, 1)
        self.assertFalse(swap(a, other, base + 8))   # wrong size
        self.assertFalse(swap(a, b, base + 7))       # KV spans a
        self.assertFalse(swap(a, b, base + 9))       # b straddles boundary
        self.assertTrue(swap(a, b, base + 8))
        self.assertEqual((a.offset, b.offset), (base + 8, base))
        counts[:] = (1, 1, 0)
        observe(slots, 3, counts, base + 8, c.byref(hit))
        self.assertFalse(swap(b, a, base + 8))
        counts[:] = (16, 0, 0)
        observe(slots, 3, counts, base + 8, c.byref(hit))
        self.assertEqual(hit.value, 0)
        self.assertTrue(swap(b, a, base + 8))
        self.assertEqual((a.offset, a.picks, b.picks), (base, 18, 10))


if __name__ == "__main__":
    unittest.main()
