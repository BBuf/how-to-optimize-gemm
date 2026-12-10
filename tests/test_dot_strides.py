"""Compile each portable AddDot tutorial and check row-major C += A @ B."""
import ctypes
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
HEADERS = ("MMult1", "MMult2", "MMult_1x4_3", "MMult_4x4_3")
FLOAT_PTR = ctypes.POINTER(ctypes.c_float)


def check_case(kernel, m, n, k, lda, ldb, ldc):
    def buffer(data):
        return (ctypes.c_float * len(data))(*data)

    a = buffer([i * k + p + 1 if p < k else -91 for i in range(m) for p in range(lda)])
    b = buffer([7 + p * n + j if j < n else 0 for p in range(k) for j in range(ldb)])
    c = buffer([3 if j < n else -97 for i in range(m) for j in range(ldc)])
    expected = list(c)
    for i in range(m):
        for j in range(n):
            expected[i * ldc + j] += sum(a[i * lda + p] * b[p * ldb + j] for p in range(k))
    kernel(m, n, k, a, lda, b, ldb, c, ldc)
    return list(c), expected


class DotStrideTest(unittest.TestCase):
    def test_tutorial_variants(self):
        with TemporaryDirectory() as tmp:
            for arch in ("x86", "armv7a", "armv8a"):
                for name in HEADERS:
                    header = ROOT / arch / "src" / (name + ".h")
                    library = Path(tmp) / f"{arch}-{name}.so"
                    subprocess.run([os.environ.get("CC", "cc"), "-x", "c", "-shared",
                                    "-fPIC", str(header), "-o", str(library)], check=True)
                    kernel = getattr(ctypes.CDLL(str(library)), "MY_" + name)
                    kernel.argtypes = [ctypes.c_int] * 3 + [FLOAT_PTR, ctypes.c_int] * 3
                    kernel.restype = None
                    cases = [(8, 4, 4, 4, 4, 4), (4, 8, 3, 5, 11, 10)]
                    if name == "MMult1":
                        cases.append((2, 2, 3, 3, 5, 2))
                    for shape in cases:
                        with self.subTest(arch=arch, name=name, shape=shape):
                            actual, expected = check_case(kernel, *shape)
                            self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
