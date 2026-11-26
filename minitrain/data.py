import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(directory):
    path = Path(directory) / "manifest.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    if meta["format"] != 1 or meta["dtype"] != "<u2":
        raise ValueError(f"Unsupported token dataset format: {path}")
    if sha256(path.parent / "tokenizer.json") != meta["tokenizer_sha256"]:
        raise ValueError("Tokenizer does not match the dataset manifest")
    return meta, sha256(path)


class PackedTokens:
    def __init__(self, directory, split, manifest, sequence_length):
        path = Path(directory) / f"{split}.bin"
        count = manifest["splits"][split]["tokens"]
        if path.stat().st_size != 2 * count or count <= sequence_length:
            raise ValueError(f"Invalid token stream size: {path}")
        self.tokens = np.memmap(path, mode="r", dtype="<u2", shape=(count,))
        self.length = sequence_length
        self.blocks = (count - 1) // sequence_length
        self.offsets = np.arange(sequence_length + 1)

    def batch(self, blocks, device):
        indices = blocks[:, None] * self.length + self.offsets
        rows = torch.from_numpy(self.tokens[indices].astype(np.int64))
        if device.type == "cuda":
            rows = rows.pin_memory().to(device, non_blocking=True)
        return rows[:, :-1], rows[:, 1:]


class BatchOrder:
    """Build one global permutation per epoch and slice it by microstep and rank."""

    def __init__(self, blocks, global_batch, seed, *, shuffle=True):
        self.blocks = blocks
        self.global_batch = global_batch
        self.seed = seed
        self.shuffle = shuffle
        self.steps_per_epoch = blocks // global_batch
        if not self.steps_per_epoch:
            raise ValueError("The dataset split is smaller than one global batch")
        self.epoch = -1
        self.order = None

    def step(self, index):
        epoch, offset = divmod(index, self.steps_per_epoch)
        if epoch != self.epoch:
            if self.shuffle:
                rng = np.random.default_rng(np.random.SeedSequence([self.seed, epoch]))
                self.order = rng.permutation(self.blocks)
            else:
                self.order = np.arange(self.blocks)
            self.epoch = epoch
        start = offset * self.global_batch
        return self.order[start:start + self.global_batch]


def rank_batches(blocks, micro_batch, rank, world_size):
    return blocks.reshape(-1, world_size, micro_batch)[:, rank, :]
