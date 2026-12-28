"""Author the MiniLM sentence-encoder Core AI package used by examples/10-sentence-embeddings.

One-time step; the Java example never needs Python. Pinned toolchain (the repository's, see fixtures/README.md):

    python3.11 -m venv .venv-authoring
    .venv-authoring/bin/python -m pip install coreai-core==1.0.0 numpy==2.4.6
    .venv-authoring/bin/python -I -B examples/10-sentence-embeddings/authoring/author.py <model-dir> <out-dir>

<model-dir> holds the publisher files fetched by fetch-model.sh (verified against model.sha256). The script checks
config.json, reads model.safetensors with NumPy only (no pickle, no remote code) and writes everything the Java example
needs into <out-dir>: minilm-l6-seq128.aimodel, minilm-l6-seq128.json (provenance and digests), vocab.txt and NOTICE.txt.
It never runs the model.

The graph is the BERT encoder of sentence-transformers/all-MiniLM-L6-v2 (6 layers, hidden 384, 12 heads, exact erf GELU,
LayerNorm eps 1e-12), written with coreai.authoring operations and the checkpoint's float32 weights:

    input_ids       int32   [1, 128]   WordPiece IDs: [CLS] tokens [SEP] [PAD]...
    attention_mask  int32   [1, 128]   1 for real tokens, 0 for padding
    last_hidden_state float32 [1, 128, 384]

Documented equivalences with the publisher's BertModel (transformers):
- token_type_ids are always 0 for one sentence, so row 0 of the token-type table is added as a constant;
- position IDs are 0..127, so the first 128 rows of the position table are a constant;
- padding is masked with an additive -10000 before softmax (the original BERT value). In float32 and float16,
  exp(-10000) underflows to exactly 0, the same weights as the publisher's most-negative-float mask;
- mean pooling and L2 normalization are NOT in the graph: the Java example applies them once, using the mask.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import struct
import sys
from pathlib import Path
from typing import Annotated

import numpy as np

import coreai.authoring as ca
from coreai.runtime import AIModelAssetMetadata

SEQ, HIDDEN, HEADS, FFN, LAYERS, VOCAB = 128, 384, 12, 1536, 6, 30522
HEAD = HIDDEN // HEADS
EPS = 1e-12
MASK_BIAS = 10000.0
NAME = "minilm-l6-seq128"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
SAFETENSORS_SHA256 = "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"
VOCAB_SHA256 = "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"
CONFIG = {"model_type": "bert", "hidden_size": HIDDEN, "num_hidden_layers": LAYERS, "num_attention_heads": HEADS,
          "intermediate_size": FFN, "hidden_act": "gelu", "layer_norm_eps": EPS, "vocab_size": VOCAB,
          "max_position_embeddings": 512, "type_vocab_size": 2, "position_embedding_type": "absolute"}
NOTICE = """minilm-l6-seq128.aimodel is derived from sentence-transformers/all-MiniLM-L6-v2
(https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2, revision {rev}),
licensed under the Apache License, Version 2.0. vocab.txt is that model's unmodified vocabulary file.
The weights were converted unchanged (float32) into a Core AI graph by
examples/10-sentence-embeddings/authoring/author.py; pooling and normalization are applied by the caller.
"""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_safetensors(path: Path) -> dict[str, np.ndarray]:
    """Reads float32 tensors from a .safetensors file (8-byte header length, JSON header, raw little-endian data)."""
    raw = path.read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8:8 + n])
    tensors = {}
    for name, meta in header.items():
        if name == "__metadata__" or meta["dtype"] != "F32":
            continue
        start, end = meta["data_offsets"]
        tensors[name] = np.frombuffer(raw[8 + n + start:8 + n + end], dtype="<f4").reshape(meta["shape"]).copy()
    return tensors


def i32(*values: int) -> np.ndarray:
    return np.array(values, dtype=np.int32)


def perm(*values: int) -> np.ndarray:
    """coreai-core 1.0.0 accepts only an unsigned 32-bit transpose permutation (int32 aborts in MLIR)."""
    return np.array(values, dtype=np.uint32)


def layer_norm(x, gamma, beta):
    mean = ca.reduce_mean(x, i32(-1))
    centred = ca.broadcasting_sub(x, mean)
    var = ca.reduce_mean(ca.broadcasting_mul(centred, centred), i32(-1))
    scaled = ca.broadcasting_mul(centred, ca.rsqrt(ca.broadcasting_add(var, np.float32(EPS))))
    return ca.broadcasting_add(ca.broadcasting_mul(scaled, gamma), beta)


def linear(x, w, b):
    """PyTorch Linear: x @ w.T + b, with w stored [out, in]."""
    return ca.broadcasting_add(ca.broadcasting_batch_matmul(x, np.ascontiguousarray(w.T)), b)


def heads(x):
    """[1, SEQ, HIDDEN] -> [1, HEADS, SEQ, HEAD]."""
    return ca.transpose(ca.reshape(x, i32(1, SEQ, HEADS, HEAD)), perm(0, 2, 1, 3))


def main(model_dir: Path, out_dir: Path) -> None:
    st, vocab = model_dir / "model.safetensors", model_dir / "vocab.txt"
    if sha256(st) != SAFETENSORS_SHA256 or sha256(vocab) != VOCAB_SHA256:
        sys.exit(f"{model_dir}: model.safetensors or vocab.txt differs from the pinned revision {REVISION}")
    config = json.loads((model_dir / "config.json").read_text())
    wrong = {k: config.get(k) for k, v in CONFIG.items() if config.get(k) != v}
    if wrong:
        sys.exit(f"config.json does not describe the expected MiniLM encoder: {wrong}")
    w = load_safetensors(st)
    p = "encoder.layer.{}."
    word = w["embeddings.word_embeddings.weight"]
    position = w["embeddings.position_embeddings.weight"][:SEQ].copy()
    token_type0 = w["embeddings.token_type_embeddings.weight"][0].copy()

    module = ca.Module.create()
    with module:

        @ca.graph
        def main(
            input_ids: Annotated[ca.Value, ca.TensorType((1, SEQ), np.int32)],
            attention_mask: Annotated[ca.Value, ca.TensorType((1, SEQ), np.int32)],
        ) -> Annotated[ca.Value, ca.TensorType((1, SEQ, HIDDEN), np.float32, name="last_hidden_state")]:
            tokens = ca.gather_nd(word, ca.reshape(input_ids, i32(1, SEQ, 1)))
            h = ca.broadcasting_add(ca.broadcasting_add(tokens, token_type0), position)
            h = layer_norm(h, w["embeddings.LayerNorm.weight"], w["embeddings.LayerNorm.bias"])
            mask = ca.cast(attention_mask, np.float32)
            bias = ca.reshape(ca.broadcasting_mul(ca.broadcasting_sub(mask, np.float32(1.0)), np.float32(MASK_BIAS)),
                              i32(1, 1, 1, SEQ))
            scale = np.float32(1.0 / np.sqrt(HEAD))
            for i in range(LAYERS):
                g = lambda name: w[p.format(i) + name]
                q = heads(linear(h, g("attention.self.query.weight"), g("attention.self.query.bias")))
                k = heads(linear(h, g("attention.self.key.weight"), g("attention.self.key.bias")))
                v = heads(linear(h, g("attention.self.value.weight"), g("attention.self.value.bias")))
                scores = ca.broadcasting_mul(ca.broadcasting_batch_matmul(q, ca.transpose(k, perm(0, 1, 3, 2))), scale)
                probs = ca.softmax(ca.broadcasting_add(scores, bias), -1)
                context = ca.reshape(ca.transpose(ca.broadcasting_batch_matmul(probs, v), perm(0, 2, 1, 3)), i32(1, SEQ, HIDDEN))
                attended = linear(context, g("attention.output.dense.weight"), g("attention.output.dense.bias"))
                h = layer_norm(ca.broadcasting_add(attended, h), g("attention.output.LayerNorm.weight"), g("attention.output.LayerNorm.bias"))
                inner = ca.gelu(linear(h, g("intermediate.dense.weight"), g("intermediate.dense.bias")), approximate="none")
                out = linear(inner, g("output.dense.weight"), g("output.dense.bias"))
                h = layer_norm(ca.broadcasting_add(out, h), g("output.LayerNorm.weight"), g("output.LayerNorm.bias"))
            return h

    metadata = AIModelAssetMetadata()
    metadata.author = "DynamisNPU examples (from sentence-transformers/all-MiniLM-L6-v2)"
    metadata.license = "Apache-2.0"
    metadata.model_description = (
        f"{NAME}: BERT encoder of sentence-transformers/all-MiniLM-L6-v2 at revision {REVISION}, "
        "batch 1, sequence 128; pooling and normalization are applied by the caller"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    asset = out_dir / f"{NAME}.aimodel"
    if asset.exists():
        sys.exit(f"{asset} exists; remove it first")
    ca.AIProgram(module).save_asset(asset, metadata=metadata)
    manifest = {
        "name": NAME,
        "source": {"model": "sentence-transformers/all-MiniLM-L6-v2", "revision": REVISION,
                   "model.safetensors": SAFETENSORS_SHA256},
        "function": "main",
        "inputs": [{"name": "input_ids", "dtype": "int32", "shape": [1, SEQ]},
                   {"name": "attention_mask", "dtype": "int32", "shape": [1, SEQ]}],
        "outputs": [{"name": "last_hidden_state", "dtype": "float32", "shape": [1, SEQ, HIDDEN]}],
        "asset_files_sha256": {str(f.relative_to(asset)): sha256(f) for f in sorted(asset.rglob("*")) if f.is_file()},
        "producer": {"python": sys.version.split()[0], "numpy": np.__version__, "coreai-core": importlib.metadata.version("coreai-core")},
    }
    (out_dir / f"{NAME}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out_dir / "vocab.txt").write_bytes(vocab.read_bytes())
    (out_dir / "NOTICE.txt").write_text(NOTICE.format(rev=REVISION))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: author.py <model-dir> <out-dir>")
    main(Path(sys.argv[1]), Path(sys.argv[2]))
