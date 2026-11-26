"""Train a byte-level BPE tokenizer and pack Parquet stories into token streams."""

import argparse
import hashlib
import itertools
import json
import os
import re
import tempfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .data import sha256

EOS = "<|endoftext|>"


def story_batches(paths):
    for path in paths:
        if path.suffix == ".txt":
            book = path.read_text(encoding="utf-8-sig")
            start = re.search(r"^\*\*\* START OF .+ \*\*\*\s*$", book, re.MULTILINE)
            end = re.search(r"^\*\*\* END OF .+ \*\*\*\s*$", book, re.MULTILINE)
            if start and end and start.end() < end.start():
                book = book[start.end():end.start()]
            if book.strip():
                yield [book.strip()]
            continue
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=1024, columns=["text"]):
            yield [story.strip() for story in batch.column(0).to_pylist() if story and story.strip()]


def pack(paths, tokenizer, destination, limit):
    eos_id = tokenizer.token_to_id(EOS)
    digest = hashlib.sha256()
    stories = tokens = 0
    with destination.open("wb") as stream:
        for batch in story_batches(paths):
            if limit is not None:
                batch = batch[:limit - stories]
            encodings = tokenizer.encode_batch(batch, add_special_tokens=False)
            ids = itertools.chain.from_iterable((*encoding.ids, eos_id) for encoding in encodings)
            packed = np.fromiter(ids, dtype="<u2").tobytes()
            stream.write(packed)
            digest.update(packed)
            stories += len(batch)
            tokens += len(packed) // 2
            if stories == limit:
                break
    if not stories:
        raise ValueError(f"No stories available for {destination.name}")
    return {"stories": stories, "tokens": tokens, "sha256": digest.hexdigest(),
            "inputs": [{"name": path.name, "sha256": sha256(path)} for path in paths]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="+", type=Path, required=True)
    parser.add_argument("--valid", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", required=True, help="Dataset name and revision")
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--tokenizer-stories", type=int, default=50_000)
    parser.add_argument("--train-limit", type=int)
    args = parser.parse_args()
    if not 257 <= args.vocab_size <= 65536 or args.tokenizer_stories <= 0:
        parser.error("Use a vocabulary of 257–65536 tokens and a positive tokenizer sample count")
    if args.train_limit is not None and args.train_limit <= 0:
        parser.error("--train-limit must be positive")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if set(path.resolve() for path in args.train) & set(path.resolve() for path in args.valid):
        parser.error("Training and validation files must be disjoint")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=args.vocab_size, min_frequency=2,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  special_tokens=[EOS], show_progress=False)
    count = min(args.tokenizer_stories, args.train_limit or args.tokenizer_stories)
    stories = itertools.chain.from_iterable(story_batches(args.train))
    tokenizer.train_from_iterator(itertools.islice(stories, count), trainer=trainer)

    with tempfile.TemporaryDirectory(prefix="prepare-", dir=args.output.parent) as work:
        staging = Path(work) / "packed"
        staging.mkdir()
        tokenizer_path = staging / "tokenizer.json"
        tokenizer.save(str(tokenizer_path))
        manifest = {"format": 1, "source": args.source, "dtype": "<u2",
                    "vocab_size": tokenizer.get_vocab_size(), "eos_id": tokenizer.token_to_id(EOS),
                    "tokenizer_sha256": sha256(tokenizer_path), "splits": {}}
        for split, paths, limit in [("train", args.train, args.train_limit), ("valid", args.valid, None)]:
            info = pack(paths, tokenizer, staging / f"{split}.bin", limit)
            manifest["splits"][split] = info
            print(f"{split}: {info['stories']:,} stories, {info['tokens']:,} tokens", flush=True)
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.rename(staging, args.output)


if __name__ == "__main__":
    main()
