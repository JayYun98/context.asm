"""Exercise a relocated install outside the source tree, with a clean environment."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from record_v1 import LEGACY


class Install(unittest.TestCase):
    def test_consumers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prefix = root / "relocated"
            env = {"PATH": os.defpath, "LC_ALL": "C", "PYTHONNOUSERSITE": "1"}
            subprocess.run(["make", "-s", "install", "install-tools", "PREFIX=/opt/ctx",
                            f"DESTDIR={root}"], env=env, check=True)
            (root / "opt/ctx").rename(prefix)
            self.assertEqual((prefix / "share/licenses/context-asm/LICENSE").read_bytes(),
                             Path("LICENSE").read_bytes())
            (root / "build").mkdir()
            for name, lib in [("abi", "context"), ("test_paged_abi", "context-paged")]:
                shutil.copyfile(f"tests/{name}.c", root / "consumer.c")
                subprocess.run(["cc", "-std=c11", "-Werror", "consumer.c", "-o", name,
                                "-I", prefix / "include", "-L", prefix / "lib", "-l" + lib],
                               cwd=root, env=env, check=True)
                subprocess.run(["./" + name], cwd=root, check=True,
                               env={**env, "LD_LIBRARY_PATH": str(prefix / "lib")})

            def ctx(*args, ok=True):
                p = subprocess.run([prefix / "bin/ctx", *args], cwd=root, env=env, timeout=30,
                                   text=True, capture_output=True)
                if ok:
                    self.assertEqual(p.returncode, 0, p.stderr)
                    return json.loads(p.stdout)
                self.assertNotEqual(p.returncode, 0)
                self.assertFalse(p.stdout)
                self.assertNotIn("Traceback", p.stderr)

            (root / "old").mkdir()
            (root / "old/ctx-00000000").write_bytes(LEGACY)
            ctx("verify", "old", "--json")
            ctx("migrate", "old", "pages", "--to", "paged", "--json")
            self.assertTrue(ctx("verify", "pages", "--json")["verified"])
            ctx("migrate", "pages", "back", "--to", "v1", "--json")
            self.assertEqual((root / "back/ctx-00000000").read_bytes(), LEGACY)
            with (root / "pages/ctx.pages").open("r+b") as f:
                f.write(b"!")
            ctx("verify", "pages", "--json", ok=False)
            ctx("verify-sessions", "--store", "missing", ok=False)
            self.assertFalse((root / "missing").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
