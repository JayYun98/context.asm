"""Run priced BEGINs against uninterrupted, independent cold Qwen4 controls."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from context_asm import Cache
from gpu_parity import run

BIN = Path("llm-asm/build/regions-prefix-fixture-qsa")
MOCK = BIN / "mock"
CHEAP = (1, 1, 10, 1, 1, 0)
A, B, LONG = b"abcdefgh?", b"QRSTUVWX?", b"abcdefghijkl!"


class Prices(unittest.TestCase):
    def replay(self, folder, prompts, cached, costs=(), *, save=True, cancel=None):
        mode = "Indexed" if save else "NoSnapshot"
        actual = run([MOCK, mode, *map(str, costs)], prompts, 4, folder,
                     allow_full=True, cancel=cancel)
        self.assertEqual([n for _, n, _ in actual], cached)
        for i, (prompt, (size, _, parts)) in enumerate(zip(prompts, actual), 1):
            cold, = run([MOCK, "Indexed"], [prompt], 4)
            expected = cold[2]
            if cancel and i in cancel:
                expected = expected[:cancel[i]]
            self.assertEqual((size, 0, parts), (*cold[:2], expected))

    def test_admission_and_resident_reuse(self):
        with tempfile.TemporaryDirectory(dir="build") as folder:
            # Eight tokens cost 80. Restoring five pages costs 5, saving costs 75.
            self.replay(folder, [A, A, B, A], [0, 9, 0, 0], (1, 1, 10, 1, 14, 1), save=False)
            self.replay(folder, [A, B, A], [0, 0, 8], (1, 1, 10, 2, 14, 1))
            self.replay(folder, [A], [8], CHEAP, save=False)
            with Cache.inspect(folder) as db:
                self.assertEqual(db.generation, 2)
                self.assertIsNotNone(db.match(A[:8], exact=True))

    def test_cancelled_prompt_survives_switch_and_restart(self):
        with tempfile.TemporaryDirectory(dir="build") as folder:
            self.replay(folder, [A, B, A], [0, 0, 8], CHEAP, cancel={1: 1, 3: 2})
            self.replay(folder, [A], [8], CHEAP, save=False)

    def test_shorter_ram_beats_longer_file(self):
        with tempfile.TemporaryDirectory(dir="build") as folder:
            self.replay(folder, [LONG], [0])
            self.replay(folder, [LONG], [0], (1, 1000, 10, 0, 0, 0), save=False)
            self.replay(folder, [A, LONG], [0, 8], (1, 1000, 10, 1, 1, 0))
            self.replay(folder, [LONG], [12], CHEAP, save=False)
            with Cache.inspect(folder) as db:
                self.assertEqual(db.generation, 2)

    def test_repair_rejected_target_only_when_profitable(self):
        with tempfile.TemporaryDirectory(dir="build") as folder:
            self.replay(folder, [A], [0], CHEAP)
            with (Path(folder) / "ctx.pages").open("r+b") as pages:
                pages.write(b"\x99")
            self.replay(folder, [A], [0], (1, 1, 10, 0, 0, 0), save=False)
            with Cache.inspect(folder) as db:
                self.assertEqual(db.generation, 1)
            self.replay(folder, [A], [0], CHEAP)
            self.replay(folder, [A], [8], CHEAP, save=False)
            with Cache.inspect(folder) as db:
                self.assertEqual(db.generation, 2)

    def test_charge_only_the_extension(self):
        with tempfile.TemporaryDirectory(dir="build") as folder:
            self.replay(folder, [A], [0], CHEAP)
            # Four more tokens save at most 40, equal to the write alone.
            self.replay(folder, [LONG], [8], (1, 1, 10, 1, 8, 0), save=False)
            with Cache.inspect(folder) as db:
                self.assertEqual(db.generation, 1)
                self.assertIsNone(db.match(LONG[:12], exact=True))
            self.replay(folder, [LONG], [8], CHEAP)
            self.replay(folder, [LONG], [12], save=False)

    def test_single_chunk_and_wide_prices(self):
        with tempfile.TemporaryDirectory(dir="build") as folder:
            high = 2**32 - 1
            costs = (1, 1, high, high, high, high)
            self.replay(folder, [A[:4]], [0], costs)
            self.replay(folder, [A[:4]], [0], costs, save=False)
            self.replay(folder, [A], [4], (1, 1, 10, 0, 0, 0), save=False)
            with Cache.inspect(folder) as db:
                self.assertEqual(db.generation, 1)

    def test_engine_options(self):
        args = [BIN / "qwen35", "-m", "/dev/null", "--serve-abi", "--no-mtp"]

        def run_engine(*flags):
            p = subprocess.run([*args, *flags], capture_output=True, timeout=10)
            self.assertNotEqual(p.returncode, 0)
            return p.stdout + p.stderr

        option = ["--context-costs", *map(str, CHEAP)]
        self.assertIn(b"GGUF", run_engine("--context-cache", *option))
        for flags in [option[:-1], option * 2, option[:-1] + ["4294967296"],
                      option[:-1] + ["-1"], option[:3] + ["0"] + option[4:]]:
            self.assertIn(b"--context-costs", run_engine("--context-cache", *flags))
        self.assertIn(b"--context-costs", run_engine(*option))
        self.assertIn(b"--context-costs", run_engine("--context-vram-only", *option))
        self.assertIn(b"GGUF", run_engine(*option, "--context-host-only"))
        args.remove("--serve-abi")
        self.assertIn(b"--context-costs", run_engine("--context-cache", *option))


if __name__ == "__main__":
    unittest.main()
