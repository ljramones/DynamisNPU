"""Author the tiny-mlp Core AI fixture and its reference vectors.

Run from the repository root with the pinned toolchain (see fixtures/README.md):

    .venv/bin/python -I -B fixtures/tiny-mlp/author.py fixtures/tiny-mlp/generated

The fixture is generated entirely from this file, so its licence is the
repository's licence. Weights and the probe input come from a seeded NumPy
generator. The reference outputs are computed in float64 by NumPy and are a
sanity check only: the N0 agreement test compares the Java route against the
native Swift caller, not against this reference.

    y   = tanh(x @ W1 + b1) @ W2 + b2        float32 [1, 16, 32]
    top = argmax(y, axis=-1) as int32         int32   [1, 16, 1]  (Core AI keeps the reduced axis)
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Annotated

import numpy as np

import coreai.authoring as ca
from coreai.runtime import AIModelAssetMetadata

SEED = 20261224
BATCH, TOKENS, D_IN, D_HIDDEN, D_OUT = 1, 16, 64, 64, 32
FIXTURE_ID = "tiny-mlp-v1"


def _weights() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(SEED)
    return {
        "w1": (rng.standard_normal((D_IN, D_HIDDEN)) / np.sqrt(D_IN)).astype(np.float32),
        "b1": (rng.standard_normal((D_HIDDEN,)) * 0.1).astype(np.float32),
        "w2": (rng.standard_normal((D_HIDDEN, D_OUT)) / np.sqrt(D_HIDDEN)).astype(np.float32),
        "b2": (rng.standard_normal((D_OUT,)) * 0.1).astype(np.float32),
        "x": rng.standard_normal((BATCH, TOKENS, D_IN)).astype(np.float32),
    }


def _reference(p: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    f64 = {k: v.astype(np.float64) for k, v in p.items()}
    hidden = np.tanh(f64["x"] @ f64["w1"] + f64["b1"])
    y = hidden @ f64["w2"] + f64["b2"]
    return y, np.argmax(y, axis=-1, keepdims=True).astype(np.int32)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree_digests(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): _sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def main(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = _weights()
    w1, b1, w2, b2 = p["w1"], p["b1"], p["w2"], p["b2"]

    module = ca.Module.create()
    with module:

        @ca.graph
        def main(
            x: Annotated[ca.Value, ca.TensorType((BATCH, TOKENS, D_IN), np.float32)],
        ) -> tuple[
            Annotated[ca.Value, ca.TensorType((BATCH, TOKENS, D_OUT), np.float32, name="y")],
            Annotated[ca.Value, ca.TensorType((BATCH, TOKENS, 1), np.int32, name="top")],
        ]:
            hidden = ca.tanh(ca.broadcasting_add(ca.broadcasting_batch_matmul(x, w1), b1))
            y = ca.broadcasting_add(ca.broadcasting_batch_matmul(hidden, w2), b2)
            top = ca.cast(ca.argmax(y, -1), np.int32)
            return y, top

    metadata = AIModelAssetMetadata()
    metadata.author = "DynamisNPU"
    metadata.license = "Apache-2.0"
    metadata.model_description = (
        f"{FIXTURE_ID}: seeded two-layer MLP fixture for the DynamisNPU N0 bridge proof"
    )
    asset_path = out_dir / "tiny-mlp.aimodel"
    ca.AIProgram(module).save_asset(asset_path, metadata=metadata)

    y_ref, top_ref = _reference(p)
    (out_dir / "x.f32").write_bytes(p["x"].tobytes(order="C"))
    (out_dir / "y.reference.f64").write_bytes(y_ref.tobytes(order="C"))
    (out_dir / "top.reference.i32").write_bytes(top_ref.tobytes(order="C"))

    manifest = {
        "fixture": FIXTURE_ID,
        "seed": SEED,
        "function": "main",
        "inputs": [{"name": "x", "dtype": "float32", "shape": [BATCH, TOKENS, D_IN], "file": "x.f32"}],
        "outputs": [
            {"name": "y", "dtype": "float32", "shape": [BATCH, TOKENS, D_OUT],
             "reference": "y.reference.f64", "reference_dtype": "float64"},
            {"name": "top", "dtype": "int32", "shape": [BATCH, TOKENS, 1],
             "reference": "top.reference.i32", "reference_dtype": "int32"},
        ],
        "byte_order": "little-endian, C order",
        "asset": "tiny-mlp.aimodel",
        "asset_files_sha256": _tree_digests(asset_path),
        "vector_files_sha256": {
            name: _sha256(out_dir / name) for name in ("x.f32", "y.reference.f64", "top.reference.i32")
        },
        "producer": {"python": sys.version.split()[0], "numpy": np.__version__},
    }
    (out_dir / "fixture.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: author.py <out_dir>")
    main(Path(sys.argv[1]))
