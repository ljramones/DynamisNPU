"""Author the N2 transport fixtures (F2/F7 real-asset follow-ups) with the pinned toolchain.

    .venv/bin/python -I -B fixtures/n2-transport/author.py fixtures/n2-transport/generated

Small deterministic models with no weights beyond two constants, so they carry the repository's
licence. Every model computes y = x * 2 + 1 in float32, which is exact for the small integers the
tests feed it, so outputs can be compared bit for bit.

    n2-dynamic-v1      x: float32 [1, -1, 8] (a dynamic token dimension)      F2 real asset
    n2-aligned-v1      x: float32 [1, 16, 60] with hardware alignment constraints
    n2-interleaved-v1  x: float32 [1, 16, 64] with an interleave constraint     F7 real asset

The constraint semantics are the authoring package's, not this repository's: which constraints
survive into the saved asset, and what layout Core AI then allocates, is observed later through
the bridge (CPU-only), never assumed here. Each attempt is recorded in attempts.json, including
attempts the toolchain refuses; a refusal is a result, not an error. An error that does not come from
the toolchain (a defect in this script or its environment) is recorded as "error" and the script exits
with status 1, so it can never be mistaken for a refusal.

No `from __future__ import annotations`: @ca.graph reads the signature's annotations, which must be
evaluated where they are written (they use the enclosing function's `shape`).
"""

import hashlib
import json
import sys
import traceback
from pathlib import Path
from typing import Annotated

import numpy as np

import coreai.authoring as ca
from coreai.runtime import AIModelAssetMetadata

D = 8


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): _sha256(p) for p in sorted(root.rglob("*")) if p.is_file()}


def _metadata(fixture: str, what: str) -> AIModelAssetMetadata:
    m = AIModelAssetMetadata()
    m.author = "DynamisNPU"
    m.license = "Apache-2.0"
    m.model_description = f"{fixture}: {what} (DynamisNPU N2 transport fixture)"
    return m


def _program(shape: tuple[int, ...]) -> ca.AIProgram:
    last = shape[-1]
    two = np.full((last,), 2.0, dtype=np.float32)
    one = np.full((last,), 1.0, dtype=np.float32)
    module = ca.Module.create()
    with module:

        @ca.graph
        def main(
            x: Annotated[ca.Value, ca.TensorType(shape, np.float32, name="x")],
        ) -> Annotated[ca.Value, ca.TensorType(shape, np.float32, name="y")]:
            return ca.broadcasting_add(ca.broadcasting_mul(x, two), one)

    return ca.AIProgram(module)


def _attempt(out: Path, fixture: str, what: str, shape: tuple[int, ...], constraints) -> dict:
    record: dict = {"fixture": fixture, "what": what, "declared_shape": list(shape)}
    if constraints is not None:
        record["constraints"] = str(constraints)
    try:
        program = _program(shape)
        if constraints is not None:
            program.set_hardware_constraints("main", {"x": constraints})
        asset = out / f"{fixture}.aimodel"
        program.save_asset(asset, metadata=_metadata(fixture, what))
        record["result"] = "saved"
        record["asset"] = asset.name
        record["asset_files_sha256"] = _tree(asset)
    except Exception as e:  # noqa: BLE001 - every outcome is recorded
        frames = traceback.extract_tb(e.__traceback__)
        innermost = frames[-1].filename if frames else ""
        from_toolchain = (type(e).__module__.startswith("coreai")
                          or (isinstance(e, (ValueError, NotImplementedError, RuntimeError))
                              and "/coreai/" in innermost))
        record["result"] = "refused" if from_toolchain else "error"
        record["error"] = f"{type(e).__name__}: {e}"
        record["error_origin"] = innermost
        record["traceback_tail"] = traceback.format_exc().strip().splitlines()[-3:]
    return record


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    attempts = [
        _attempt(out, "n2-dynamic-v1", "dynamic token dimension", (1, -1, D), None),
        _attempt(out, "n2-aligned-v1", "alignment constraint on x", (1, 16, 60),
                 ca.HardwareConstraints(ca.AllocationType.Heap, alignments=(1, 1, 16, 1), interleave=(1, 1, 1))),
        _attempt(out, "n2-interleaved-v1", "interleave constraint on x", (1, 16, 64),
                 ca.HardwareConstraints(ca.AllocationType.Heap, alignments=(1, 1, 1, 1), interleave=(1, 1, 2))),
    ]
    probe = np.arange(1 * 5 * D, dtype=np.float32).reshape(1, 5, D)
    (out / "probe-dynamic-x.f32").write_bytes(probe.tobytes(order="C"))
    (out / "probe-dynamic-y.f32").write_bytes((probe * 2 + 1).astype(np.float32).tobytes(order="C"))
    manifest = {
        "attempts": attempts,
        "probe": {"x": "probe-dynamic-x.f32", "y": "probe-dynamic-y.f32", "shape": [1, 5, D],
                  "byte_order": "little-endian, C order"},
        "producer": {"python": sys.version.split()[0], "numpy": np.__version__},
    }
    (out / "attempts.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    errors = [a["fixture"] for a in attempts if a["result"] == "error"]
    if errors:
        sys.exit(f"authoring errors (not toolchain refusals) in {errors}: see attempts.json")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: author.py <out_dir>")
    main(Path(sys.argv[1]))
