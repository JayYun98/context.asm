"""Negative checks for the benchmark's token contract. No models or GPUs."""
from copy import deepcopy
import io
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from bench import generate
from compare import parity


class TokenGate(unittest.TestCase):
    def test_last_token_after_eos(self):
        a = {"input": [0, 5], "output": [42, 1, 9, 10]}
        b = deepcopy(a)
        b["output"][-1] = 11
        self.assertEqual(parity(a, b), (3, [(4, 10, 11)]))
        b["output"].pop()
        with self.assertRaises(ValueError):
            parity(a, b)
        b["output"].append(10)
        b["input"] = [0, 6]
        with self.assertRaises(ValueError):
            parity(a, b)

    @patch("bench.read_bytes", return_value=0)
    def test_dishonest_counts_and_reuse(self, _):
        for output in ["T 7\nDONE 2 1 5 4 length 0 0 0 0 0\n",
                       "T 1\nT 7\nDONE 2 1 5 4 length 0 0 1 0 0\n"]:
            proc = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO(output), pid=0)
            with self.assertRaises(RuntimeError):
                generate(proc, "context", [0], 2)


if __name__ == "__main__":
    unittest.main()
