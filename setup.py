"""Minimal setuptools build hook bundling canonical Rust/CUDA kernel sources.

Copies LF-normalized `.cu` / `.cuh` files from
`rust/flexgraph-rs/crates/fg-solver/kernels/` into `build_lib/flexgraph/kernels/`
during wheel / install builds so there is zero source duplication in git while
installed wheels can load every shared kernel via `importlib.resources`.
"""
from __future__ import annotations

from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py

_CANONICAL_KERNELS_REL = Path("rust") / "flexgraph-rs" / "crates" / "fg-solver" / "kernels"
_ALLOWED_SUFFIXES = frozenset((".cu", ".cuh"))
# Avoid literal backslash-r/backslash-n escapes because setuptools build_meta
# executes setup.py after running `.replace(r"\r\n", r"\n")` on its source text.
_CRLF = bytes((13, 10))
_CR = bytes((13,))
_LF = bytes((10,))


class _BuildPyWithCanonicalKernels(_build_py):
    def run(self) -> None:
        super().run()
        if getattr(self, "editable_mode", False):
            return
        src_dir = Path(__file__).resolve().parent / _CANONICAL_KERNELS_REL
        if not src_dir.is_dir():
            raise FileNotFoundError(
                f"Canonical shared kernel directory missing during build: {src_dir}"
            )
        dst_dir = Path(self.build_lib) / "flexgraph" / "kernels"
        dst_dir.mkdir(parents=True, exist_ok=True)
        copied = 0
        for src in sorted(src_dir.iterdir()):
            if not (src.is_file() and src.suffix in _ALLOWED_SUFFIXES):
                continue
            raw = src.read_bytes().replace(_CRLF, _LF).replace(_CR, _LF)
            (dst_dir / src.name).write_bytes(raw)
            copied += 1
        if copied == 0:
            raise RuntimeError(f"No canonical .cu/.cuh kernels found in {src_dir}")


setup(cmdclass={"build_py": _BuildPyWithCanonicalKernels})
