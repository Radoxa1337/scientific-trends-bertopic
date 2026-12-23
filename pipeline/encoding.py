import hashlib
import os
from pathlib import Path

import numpy as np


def encode_minilm(
    texts: list[str], model_path: Path, cache_dir: Path, *, reverse: bool = False,
    max_length: int = 256,
) -> np.ndarray:
    """Encode titles and abstracts with the official CPU ONNX export of MiniLM."""
    import onnxruntime as ort
    from tokenizers import Tokenizer

    weights = model_path / "onnx" / "model_quint8_avx2.onnx"
    tokenizer_path = model_path / "tokenizer.json"
    digest = hashlib.sha256()
    if max_length != 256:
        digest.update(f"max_length={max_length}\n".encode("ascii"))
    for path in (weights, tokenizer_path):
        with path.open("rb") as source:
            digest.update(hashlib.file_digest(source, "sha256").digest())
    for text in texts:
        data = text.encode("utf-8")
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)
    folder = cache_dir / digest.hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    complete = folder / "embeddings.npy"
    if complete.is_file():
        return np.load(complete, allow_pickle=False)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 6
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(weights.resolve()), options, providers=["CPUExecutionProvider"])
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    padding = tokenizer.padding
    pad_id = padding["pad_id"] if padding else tokenizer.token_to_id("[PAD]")
    if pad_id is None:
        pad_id = tokenizer.token_to_id("<pad>")
    if pad_id is None:
        raise ValueError("MiniLM tokenizer has no padding token")
    tokenizer.no_padding()
    tokenizer.enable_truncation(max_length=max_length)
    encoded = [entry.ids for entry in tokenizer.encode_batch(texts)]
    order = sorted(range(len(encoded)), key=lambda index: len(encoded[index]))
    inputs = {value.name for value in session.get_inputs()}

    result = np.empty((len(texts), 384), dtype=np.float32)
    chunk_size = 512
    batch_size = 32
    offsets = range(0, len(order), chunk_size)
    for offset in reversed(offsets) if reverse else offsets:
        indices = order[offset:offset + chunk_size]
        chunk_path = folder / f"chunk-{offset:06}.npy"
        if chunk_path.is_file():
            result[indices] = np.load(chunk_path, allow_pickle=False)
            continue
        for start in range(0, len(indices), batch_size):
            rows = indices[start:start + batch_size]
            width = max(len(encoded[index]) for index in rows)
            ids = np.full((len(rows), width), pad_id, dtype=np.int64)
            mask = np.zeros_like(ids)
            for row, index in enumerate(rows):
                tokens = encoded[index]
                ids[row, :len(tokens)] = tokens
                mask[row, :len(tokens)] = 1
            values = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
            tokens = session.run(None, {name: values[name] for name in inputs})[0]
            result[rows] = np.einsum("btd,bt->bd", tokens, mask.astype(np.float32)) / mask.sum(1, keepdims=True)
        _save_array(chunk_path, result[indices])
        print(f"MiniLM: {min(offset + chunk_size, len(order)):,}/{len(order):,}", flush=True)

    _save_array(complete, result)
    return result


def _save_array(path: Path, values: np.ndarray) -> None:
    temporary = path.with_suffix(f".{os.getpid()}.part")
    with temporary.open("wb") as target:
        np.save(target, values, allow_pickle=False)
    temporary.replace(path)
