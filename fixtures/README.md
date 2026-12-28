# Fixtures

## tiny-mlp-v1

A seeded two-layer MLP authored with `coreai.authoring`, so it carries this repository's licence and no third-party weights.

```
y   = tanh(x @ W1 + b1) @ W2 + b2        x: float32 [1, 16, 64]  →  y: float32 [1, 16, 32]
top = argmax(y, axis=-1) as int32                                    top: int32 [1, 16, 1]
```

Core AI's `argmax` keeps the reduced axis, so `top` is `[1, 16, 1]`.

`generated/` is committed: the asset (`tiny-mlp.aimodel`), the probe input `x.f32`, float64 NumPy reference outputs, and `fixture.json` with the shapes, dtypes and SHA-256 of every file. Vectors are little-endian, C order.

### Regenerating

The pinned toolchain is Python 3.11 with `coreai-core==1.0.0` and `numpy==2.4.6`:

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install coreai-core==1.0.0 numpy==2.4.6
.venv/bin/python -I -B fixtures/tiny-mlp/author.py fixtures/tiny-mlp/generated
```

Regeneration is reproducible except in two places:

- `metadata.json` records the creation time.
- `main.mlirb` differs in 36 bytes, all inside Core AI's randomly numbered `resource_<id>` names. Weights, graph and vectors are identical.

Regeneration therefore changes the pinned asset digests. Commit a regenerated asset only together with its new `fixture.json`.

### What the reference is for

The N0 agreement test compares the Java route with the native Swift caller, and requires bitwise identity. The float64 reference is only a sanity bound: on the CPU-only arm the maximum absolute difference was 4.8 × 10⁻⁷.

## n2-transport (N2 real-asset follow-ups F2 and F7)

`n2-transport/author.py` attempts three small models, each computing `y = x * 2 + 1` in float32. That is exact for the small integers the tests feed in, so outputs compare bit for bit. They carry no weights beyond two constant vectors.

| Fixture | Input `x` | Purpose |
|---|---|---|
| `n2-dynamic-v1` | float32 `[1, -1, 8]` | F2: a real asset with a dynamic dimension |
| `n2-aligned-v1` | float32 `[1, 16, 60]`, alignment constraint | Provider-chosen padded storage, if Core AI honours the constraint |
| `n2-interleaved-v1` | float32 `[1, 16, 64]`, interleave constraint | F7: a real asset that may declare an interleaved layout |

Every attempt is recorded in `generated/attempts.json`, including any the toolchain refuses. A refusal is a result, not an error. Whatever the authoring tool produced is exercised by `RealStorageObservationTest` (CPU-only, test-hook library). A synthetic success never stands in for a refused real asset. The toolchain is the one pinned above, in a private virtual environment (see the N2 reproduction steps):

```sh
.venv/bin/python -I -B fixtures/n2-transport/author.py fixtures/n2-transport/generated
```
