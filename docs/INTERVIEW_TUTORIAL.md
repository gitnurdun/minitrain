# MiniTrain distributed LLM training interview tutorial

MiniTrain takes raw English stories through tokenization, next-token pretraining, distributed optimization, checkpoint recovery, and generation. The project gives you an end-to-end system to explain in an AI infrastructure interview. The strongest answers connect a mathematical invariant, the code that preserves it, and the experiment that would catch a mistake.

The main run trained a **13,767,552-parameter** decoder from scratch on two NVIDIA Tesla T4s. The larger experiments exercised five layouts, measured scaling on up to four T4s, and tested FSDP2 checkpoint migration in both directions between two and four workers. For every excerpt below, the source link identifies the exact implementation in the server project. The excerpts preserve its original indentation, including when they start inside a function.

- Use the [interview Q&A manual](INTERVIEW_QA.md) to rehearse the explanations aloud.
- Use the [two-GPU training results](../results/RESULTS.md) and the [four-GPU scaling study](../results/hybrid/RESULTS.md) for the observed values.
- Use the [project README](../README.md) for the full command reference. The repository fingerprint appears at the end of this tutorial.

### Reading map

| Chapters | Start here |
| --- | --- |
| 1–2 | [System diagram](#1-the-system-in-one-whiteboard-diagram) and [server launch](#2-get-oriented-on-the-actual-server) |
| 3–5 | [Tokenization](#3-raw-data-tokenizer-and-the-packed-format), [batch placement](#4-data-order-reproducibility-and-effective-batches), and [decoder code](#5-decoder-internals-and-tensor-shapes) |
| 6–11 | [Optimizer step](#6-follow-one-optimization-step-from-python-to-cuda), [collectives](#7-data-parallelism-and-collective-communication), and the parallel layouts |
| 12–14 | [Checkpointing and recovery](#12-checkpointing-as-a-recoverable-state-transition), [generation](#13-evaluation-and-autoregressive-generation), and [correctness tests](#14-correctness-tests-worth-explaining-line-by-line) |
| 15–18 | [Measurements](#15-measure-throughput-peak-memory-and-overlap), [engineering decisions](#16-read-the-experiments-as-engineering-decisions), and [debugging drills](#17-debugging-drills-and-strong-interview-answers) |

## 1. The system in one whiteboard diagram

```text
Raw documents ──► byte-level BPE ──► tokenizer.json + train.bin + valid.bin
                                        │
                               manifest with hashes
                                        │
                          global block list for update k
                                        │
                           dispatch to DP replicas
                                        │
                 decoder fwd / causal cross-entropy / backward
                                        │
                 collective communication + clipping + AdamW
                                        │
              validation / journal / committed checkpoint / generation
```

A **worker** is a Python process. A **GPU** is the device it uses. A **rank** is a process identifier within a communication group. A **data replica** is a logical executor for a slice of the global batch. A single DDP rank is one replica. A TP group is also one replica because all its ranks operate on the same examples. A two-stage pipeline collectively processes one replica’s examples. These definitions make it possible to count tokens, shards, and learning signals correctly.

For a global batch of `B` sequences, sequence length `L`, local microbatch `b`, and `D` data replicas, MiniTrain processes `B × L` supervised target positions per update attempt. Each replica executes `B / (D × b)` microbatches. In the default matched runs `B=64`, `L=256`, and `b=8`. Two-GPU DDP has `D=2`, four microbatches per rank, and 16,384 targets per update. Two-GPU TP has `D=1`, eight microbatches seen by both ranks, and the same 16,384 unique targets. Four-GPU hybrid with the same microbatch has two TP pairs and `D=2`, so each rank performs four microbatches. The 91M study separately used `b=4`.

| Layout | Examples per logical replica | Parameter ownership | Main communication |
| --- | --- | --- | --- |
| DDP | One disjoint slice per rank | Full model on every rank | Gradient all-reduce |
| TP | Same slice on every rank in the group | Heads and feed-forward projections split within each layer | Partial-output and backward reductions |
| PP | One global slice streamed through pipeline stages | Contiguous blocks assigned to stages | Point-to-point activations and activation gradients |
| FSDP2 | One disjoint slice per rank | Persistent parameter, gradient, and optimizer shards | Group all-gather and reduce-scatter |
| Hybrid | One disjoint slice per TP pair | TP splits compute inside a layer and FSDP2 shards state across pairs | Two distinct group axes |

An optimizer **update boundary** is the point after gradient handling, `scaler.step`, and `scaler.update`. The schedule, data position, journal, and checkpoints use update attempts as the clock. In FP16 a nonfinite gradient can make the scaler skip AdamW while the clock and data advance. That distinction matters when interpreting `tokens_seen`, `skipped_updates`, and recovery progress.

### Source map

| Open this file | Trace this responsibility |
| --- | --- |
| [`tools/fetch_gutenberg.py`](../tools/fetch_gutenberg.py) | Check raw corpus identity |
| [`minitrain/prepare.py`](../minitrain/prepare.py) | Train BPE, append document boundaries, publish packed splits |
| [`minitrain/data.py`](../minitrain/data.py) | Read typed token storage, shift labels, shuffle and dispatch blocks |
| [`minitrain/model.py`](../minitrain/model.py) | Decoder, attention, normalization, and pipeline stage ownership |
| [`minitrain/parallel.py`](../minitrain/parallel.py) | World setup, parallel placement, loss accounting, and clipping |
| [`minitrain/train.py`](../minitrain/train.py) | Startup, optimizer, accumulation boundaries, evaluation, and metrics |
| [`minitrain/checkpoint.py`](../minitrain/checkpoint.py) | Commit protocol, resharding, and canonical weight export |
| [`minitrain/sample.py`](../minitrain/sample.py) | Check a DDP checkpoint by generating a continuation |
| [`tools/verify.py`](../tools/verify.py) | Causality, batch placement, one-update equivalence, and fault drills |
| [`tools/benchmark.py`](../tools/benchmark.py), [`tools/scale_study.py`](../tools/scale_study.py) | Repeatable throughput, memory, rank placement, and fit experiments |
| [`tools/trace_summary.py`](../tools/trace_summary.py) | Identify collectives and measure their overlap with GPU kernels |

## 2. Get oriented on the actual server

The project is `/home/nuerdun/minitrain`. Its verified environment is Python 3.10, PyTorch `2.7.1+cu118`, NumPy, Hugging Face Tokenizers, and PyArrow. GPU indices in the examples are illustrative allocations from the experiments. Check current occupancy and topology before launching work on this shared machine. `CUDA_VISIBLE_DEVICES=4,5` exposes physical devices in order as local CUDA ordinal `0` and `1` in that worker group.

```bash
cd "$HOME/minitrain"
export PYTHON_BIN="$HOME/miniconda3/envs/pytorch_env/bin/python"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv
nvidia-smi topo -m
"$PYTHON_BIN" -m minitrain.train --help
```

`torchrun` starts the worker group, sets the distributed environment variables, and can replace failed workers. `minitrain.train` parses arguments separately in each child. Each worker constructs an `Environment`, checks the requested layout, initializes or restores a model, and makes collective calls in the same order as its peers. The journal is written by rank 0. Launch flags such as `--parallel hybrid`, `--pipeline-schedule`, `--resume`, and `--precision` affect real branches in the code.

[Implementation in `minitrain/parallel.py`, lines 21–40](../minitrain/parallel.py#L21-L40)

```python
    def __init__(self, device):
        self.rank = int(os.environ.get("RANK", "0"))
        self.world = int(os.environ.get("WORLD_SIZE", "1"))
        local = int(os.environ.get("LOCAL_RANK", "0"))
        self.device = torch.device("cuda", local) if device == "cuda" else torch.device("cpu")
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        if self.world > 1:
            if self.device.type == "cuda":
                # This engine is single-node. Keep NCCL's socket bootstrap local.
                os.environ.setdefault("NCCL_SOCKET_IFNAME", "lo")
            timeout = timedelta(minutes=2)
            store, _, _ = next(dist.rendezvous("env://", rank=self.rank, world_size=self.world, timeout=timeout))
            # torchrun keeps its store alive when replacing a failed worker group.
            # New ranks must not read NCCL bootstrap keys from the previous group.
            attempt = os.environ.get("TORCHELASTIC_RESTART_COUNT", "0")
            store = dist.PrefixStore(f"minitrain-attempt-{attempt}", store)
            dist.init_process_group("nccl" if device == "cuda" else "gloo",
                                    store=store, rank=self.rank, world_size=self.world, timeout=timeout,
                                    device_id=self.device if device == "cuda" else None)
```

`RANK` is the worker's rank in the world, `WORLD_SIZE` is the number of workers, and `LOCAL_RANK` is its ordinal on this machine. Default values support a one-process reference. CUDA workers use NCCL. CPU distributed references use Gloo. `torch.cuda.set_device` selects the device before communicator creation. `env://` supplies rendezvous settings from the launcher. Inside the rendezvous store, `minitrain-attempt-<n>` creates a fresh key namespace when `torchrun` replaces the group. Keeping the keys fresh was required for the real worker-failure test on this server.

The two-minute timeout bounds an individual process-group operation. Socket bootstrap defaults to `lo` for the one-server setup. NCCL device communication can still use hardware paths selected for the colocated GPUs. A network interface for control bootstrap and a GPU-to-GPU data path are separate concerns. [PyTorch elastic launch](https://docs.pytorch.org/docs/stable/elastic/run.html)

[Implementation in `minitrain/train.py`, lines 340–367](../minitrain/train.py#L340-L367)

```python
def main():
    args = arguments()
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
    env = Environment(args.device)
    try:
        validate(args, env)
        if env.rank == 0:
            import fcntl

            args.output.mkdir(parents=True, exist_ok=True)
            with (args.output / ".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                log = args.output / "metrics.jsonl"
                if log.exists() and args.resume == "none":
                    raise FileExistsError(f"Use a fresh output directory: {args.output}")
                with log.open("a", encoding="utf-8") as stream:
                    env.barrier()
                    run(args, env, Journal(stream, env))
        else:
            env.barrier()
            run(args, env, Journal(None, env))
    finally:
        env.close()
```

Rank 0 creates the run directory and acquires a nonblocking Linux file lock. A second writer to that run directory fails at the lock. A default fresh launch fails if a metrics journal already exists. Once rank 0 is ready, the barrier lets the other workers enter the run with the output directory in place. `finally` asks the environment to destroy an initialized group. In `--deterministic` verification, the trainer selects deterministic algorithms and turns off the Flash, memory-efficient, and cuDNN SDPA backends, leaving the math implementation available. Those settings belong to the correctness runs. The measured performance runs use the ordinary kernel-selection path.

### Launch the known training configuration

```bash
CUDA_VISIBLE_DEVICES=4,5 bash tools/train_gutenberg.sh data/gutenberg runs/gutenberg-interview-demo
```

[Implementation in `tools/train_gutenberg.sh`, lines 11–22](../tools/train_gutenberg.sh#L11-L22)

```bash
updates_per_epoch=$("$python_bin" -c 'import json, sys; count = json.load(open(sys.argv[1]))["splits"]["train"]["tokens"]; print((count - 1) // (64 * 256))' "$data/manifest.json")
if (( updates_per_epoch < 2 )); then
    echo 'The training split is too small for the Gutenberg preset.' >&2
    exit 1
fi
steps=$((8 * updates_per_epoch))
warmup=$((steps / 20))

exec "$python_bin" -m torch.distributed.run --standalone --nproc-per-node=2 --max-restarts=1 -m minitrain.train \
    --data "$data" --output "$run" --parallel ddp --precision fp16 --resume auto \
    --steps "$steps" --warmup "$warmup" --wall-minutes 75 \
    --eval-every "$updates_per_epoch" --checkpoint-every "$updates_per_epoch"
```

The shell script derives the epoch length from the packed token count. It runs eight full epochs with a warmup of one twentieth of the configured updates, uses two-rank FP16 DDP, and validates and checkpoints once per epoch. `--max-restarts=1` gives the group one replacement attempt. `--resume auto` works for a new run and for a restarted process group. `--wall-minutes 75` checks elapsed time at trainer report boundaries. It is a cooperative save-and-stop policy for the current attempt, and an external scheduler can enforce a stricter wall-clock budget if required. The archived run used 368 updates and finished in 47.2 seconds because the eight epochs were short.

## 3. Raw data, tokenizer, and the packed format

### 3.1 Dataset boundaries and identity

The real experiment used Andrew Lang fairy-book volumes from the GITenberg mirror. Five books were used for training and the Grey and Lilac books were held out in full. Direct TinyStories downloads timed out at the time of the run. The pipeline also understands TinyStories-style Parquet with a `text` column. The synthetic fixture follows the same Parquet and tokenizer path and serves as controlled test input for numerical equivalence and restart checks. Whole-book holdout gives a clear file-level boundary. Closely related tales, styles, or editions may still be correlated across volumes. [Source inventory](../gutenberg-sources.json) · [Packed data manifest](../results/data-manifest.json) · [TinyStories dataset card](https://huggingface.co/datasets/roneneldan/TinyStories)

[Implementation in `tools/fetch_gutenberg.py`, lines 11–12](../tools/fetch_gutenberg.py#L11-L12)

```python
def git_blob_sha1(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
```

The expected Git blob ID hashes the byte sequence `blob <byte length>\0<contents>`. The header is part of the Git object identity. A plain SHA-1 of the file would produce a different value. The fetch tool checks the declared GitHub host, downloads raw bytes if needed, verifies against the manifest, and promotes a temporary file only after verification. It prints a SHA-256 of the verified file for provenance. The packed manifest independently records hashes after tokenization.

[Implementation in `minitrain/prepare.py`, lines 21–34](../minitrain/prepare.py#L21-L34)

```python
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
```

Plain-text files use `utf-8-sig` so an optional BOM can be consumed. The regex locates the Gutenberg start and end markers when both appear in a valid order. The retained text is one document per book. Parquet is read in row batches and only the `text` column is requested. Empty or missing text is discarded. In the benchmark preparation reports, `stories` is the implementation's name for the document count, so five Gutenberg stories in the manifest means five included book documents.

### 3.2 Byte-level BPE and end of document

Byte-pair encoding learns frequent merges over an initial byte alphabet. At training time the pre-tokenizer supplies byte-level units, the BPE merges reduce common sequences into tokens, and the decoder maps the chosen token sequence back to text. Starting from the full byte alphabet gives a fallback representation for previously unseen word pieces. Vocabulary size affects compression and model cost. A larger vocabulary often shortens encoded text and also makes the input embedding and output projection larger. With untied embeddings, each additional vocabulary entry adds `2d` learned scalars at model width `d`.

[Implementation in `minitrain/prepare.py`, lines 80–88](../minitrain/prepare.py#L80-L88)

```python
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=args.vocab_size, min_frequency=2,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  special_tokens=[EOS], show_progress=False)
    count = min(args.tokenizer_stories, args.train_limit or args.tokenizer_stories)
    stories = itertools.chain.from_iterable(story_batches(args.train))
    tokenizer.train_from_iterator(itertools.islice(stories, count), trainer=trainer)
```

Only `args.train` feeds the BPE trainer. `min_frequency=2` gates merges by observed frequency, and the special end-of-document token is reserved during training. The document sample is bounded by `--tokenizer-stories` and `--train-limit`. At the default target of 4,096 entries, the recorded vocabulary size is the actual value returned by the trained tokenizer. On a tiny fixture a tokenizer could learn fewer merges, so the model reads the stored value. Validation uses the saved tokenizer learned on training documents, preserving a common distribution over token IDs across splits and preventing tokenizer adaptation to held-out text. [Hugging Face Tokenizers BPE API](https://huggingface.co/docs/tokenizers/api/trainers#tokenizers.trainers.BpeTrainer)

[Implementation in `minitrain/prepare.py`, lines 37–57](../minitrain/prepare.py#L37-L57)

```python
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
```

`encode_batch` produces lists of token IDs. The inner generator appends one EOS ID per document. `np.fromiter(..., dtype="<u2")` writes little-endian unsigned 16-bit values and consumes two bytes per token. Up to 65,536 distinct IDs fit because the largest representable ID is 65,535. The binary stream contains consecutive IDs and EOS markers. Window construction can cross document boundaries, with EOS available to the model as a separator. An experiment that requires document-isolated attention would change the packing and masking rules together.

Hashing the same packed bytes that go to disk binds the recorded token count to an actual byte sequence. Distinguish the raw input checksum, packed binary checksum, tokenizer checksum, and manifest checksum. Raw identity answers what text was acquired. Packed identity binds exactly which IDs were trained on. The tokenizer checksum binds ID-to-text meaning and the saved vocabulary. The checkpoint stores the manifest SHA-256, which ties a resumed model to the same corpus and tokenizer metadata.

[Implementation in `minitrain/prepare.py`, lines 90–103](../minitrain/prepare.py#L90-L103)

```python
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
```

The preparation process writes under a temporary directory in the destination parent, then renames the staged directory into place. This gives the trainer a complete dataset directory at publication time. The CLI rejects a destination that already exists and rejects identical resolved file paths across train and validation. It checks path disjointness at ingestion. Content overlap between distinct editions would need a separate corpus deduplication pass.

### 3.3 Reader and host-to-device data path

[Implementation in `minitrain/data.py`, lines 17–24](../minitrain/data.py#L17-L24)

```python
def read_manifest(directory):
    path = Path(directory) / "manifest.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    if meta["format"] != 1 or meta["dtype"] != "<u2":
        raise ValueError(f"Unsupported token dataset format: {path}")
    if sha256(path.parent / "tokenizer.json") != meta["tokenizer_sha256"]:
        raise ValueError("Tokenizer does not match the dataset manifest")
    return meta, sha256(path)
```

The slice reader verifies manifest format, endianness, and the tokenizer hash. At trainer startup, rank 0 also checks the SHA-256 of each packed split before the group starts. The per-process reader validates the byte count against `2 × token_count` and maps the split read-only. A memory map maps file-backed pages into virtual memory. Access faults pages into the OS page cache as needed, allowing workers reading the same file to benefit from shared page cache. Each fetched batch still performs NumPy indexing, integer conversion, and a tensor transfer, so the data path has real CPU and memory bandwidth costs.

[Implementation in `minitrain/data.py`, lines 27–43](../minitrain/data.py#L27-L43)

```python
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
```

Start with token IDs `[11, 24, 36, 67, 9]` and choose `L=4`. A fetched row holds `L+1=5` IDs. `x` is `[11, 24, 36, 67]`, and `y` is `[24, 36, 67, 9]`. At the last position, the correct prediction is `9`. A block window begins at `block_index × L`. Adjacent windows share one raw token as one block's final label and the next block's first input. The number of complete windows is `floor((N−1)/L)`, with `N` the token count. The last input-label pair therefore always has a valid target.

During batch creation, the advanced indexing operation gathers only the required rows and casts to signed `int64`, the integer type used by embeddings and class targets here. `pin_memory()` creates a page-locked host buffer. `to(..., non_blocking=True)` permits asynchronous host-to-device transfer subject to runtime and stream ordering. The training thread issues that copy and the forward consumes its result. To measure overlap with computation, inspect the transfer and kernel lanes. A dedicated prefetch stream and ready-batch queue would give you two concrete designs to compare.

## 4. Data order, reproducibility, and effective batches

[Implementation in `minitrain/data.py`, lines 46–70](../minitrain/data.py#L46-L70)

```python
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
```

`steps_per_epoch` is the number of complete global batches. Every rank uses the same `seed` and epoch number to reproduce a permutation of block IDs. Only a new epoch triggers a new permutation. Evaluation sets `shuffle=False`, so it takes the same order at every evaluation. Ranks independently build this order from deterministic inputs, keeping the hot path free of a broadcast of every block list. The design duplicates the permutation in host memory per process. For much larger corpora, a shard-aware sampler or a stateless permutation would reduce that host memory cost.

The zero-based update `index` decomposes into `epoch, offset = divmod(index, steps_per_epoch)`. The exact next batch after checkpointing 46 completed updates is batch index 46, which is the first batch of epoch index 1 for the real corpus. Incomplete tail windows and incomplete global batches are left out of a particular pass. Training reshuffles the block order at every epoch, so dropped full blocks can differ across epochs. Validation uses the same selected complete batches for comparable timing and loss.

[Implementation in `minitrain/data.py`, lines 73–74](../minitrain/data.py#L73-L74)

```python
def rank_batches(blocks, micro_batch, rank, world_size):
    return blocks.reshape(-1, world_size, micro_batch)[:, rank, :]
```

Given a global list `[0, 1, 2, 3, 4, 5, 6, 7]`, data degree `D=2`, and local `b=2`, the reshape is `[2 microsteps, 2 data replicas, 2 sequences]`. Replica 0 gets `[0, 1]` then `[4, 5]`. Replica 1 gets `[2, 3]` then `[6, 7]`. In a hybrid with mesh rows `[0, 1]` and `[2, 3]`, ranks 0 and 1 both receive replica 0’s slice. Ranks 2 and 3 both receive replica 1’s slice. Token throughput counts eight unique sequences from this toy global list even though the physical TP ranks consume copies of their pair’s inputs.

The argument named `world_size` in `rank_batches` is supplied with `self.dp_size` by `ParallelModel`. Here the array axis is data-replica count. This is a useful source-reading question. If you pass the process count to the hybrid path, peers in one TP pair can see different tokens while exchanging mathematically incompatible partial activations. The training job might continue with valid tensor shapes and silently optimize a different calculation. Use the one-update comparison and a controlled rank-order test to catch it.

### Real token arithmetic

The packed training stream contained 769,362 token IDs, so at length 256 the engine has `floor((769362−1)/256) = 3005` usable blocks. A global batch of 64 gives `floor(3005/64) = 46` update attempts per epoch. Eight passes produce 368 updates and `368 × 64 × 256 = 6,029,312` target positions. That is total work across epochs. The unique corpus size remains 769,362 IDs. Validation holds 306,324 packed IDs and samples 16 complete batches, or `16 × 64 × 256 = 262,144` target positions, for each reported loss. [Training data manifest](../results/data-manifest.json) · [Run results](../results/RESULTS.md)

## 5. Decoder internals and tensor shapes

### 5.1 Configuration, weights, and parameter count

[Implementation in `minitrain/model.py`, lines 10–28](../minitrain/model.py#L10-L28)

```python
@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    sequence_length: int = 256
    layers: int = 6
    width: int = 384
    heads: int = 6
    hidden: int = 1024
    dropout: float = 0.0

    def __post_init__(self):
        dimensions = (self.vocab_size, self.sequence_length, self.layers,
                      self.width, self.heads, self.hidden)
        if any(value <= 0 for value in dimensions):
            raise ValueError("Model dimensions must be positive")
        if self.width % self.heads or (self.width // self.heads) % 2:
            raise ValueError("Each attention head must have an even width")
        if not 0 <= self.dropout < 1:
            raise ValueError("Dropout must be in [0, 1)")
```

The default dimensions are `V=4096`, `L=256`, six layers, width `d=384`, six heads, and MLP width `h=1024`. Head width is `d/H=64`. RoPE mixes pairs of dimensions and requires even head width. The code validates both width divisibility and even head width. All projection matrices are bias-free. Embedding and LM head use distinct parameters. Keeping these two matrices untied simplifies separate ownership for the pipeline stages.

For one decoder block, Q, K, V and output projections contribute `4d²`. SwiGLU has gate, up, and down matrices contributing `3dh`. Two RMSNorm scale vectors contribute `2d`. The token embedding, vocabulary head, and final norm contribute `2Vd+d`. The parameter count is therefore:

```text
N(d,h,V,layers) = layers × (4d² + 3dh + 2d) + 2Vd + d
13,767,552     = 6 × (4 × 384² + 3 × 384 × 1024 + 2 × 384)
                 + 2 × 4096 × 384 + 384
```

Changing sequence length leaves this scalar count unchanged because the RoPE tables are derived buffers. Compute and activation memory still grow with the sequence length. The verification fixture uses a narrower model so dozens of numerical comparisons finish quickly. The 91M throughput preset uses 12 layers, `d=768`, `h=2048`, and 12 heads. The 214M capacity preset uses 16 layers, `d=1024`, `h=2816`, and 16 heads. [Preset definitions](../tools/scale_study.py)

[Implementation in `minitrain/model.py`, lines 90–111](../minitrain/model.py#L90-L111)

```python
    def __init__(self, config, activation_checkpointing=False):
        super().__init__()
        self.config = config
        self.activation_checkpointing = activation_checkpointing
        self.embedding = nn.Embedding(config.vocab_size, config.width)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = RMSNorm(config.width)
        self.head = nn.Linear(config.width, config.vocab_size, bias=False)

        half_head = config.width // config.heads // 2
        frequencies = 10_000 ** (-torch.arange(half_head).float() / half_head)
        angles = torch.outer(torch.arange(config.sequence_length).float(), frequencies)
        self.register_buffer("cosine", angles.cos(), persistent=False)
        self.register_buffer("sine", angles.sin(), persistent=False)

        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        residual_std = 0.02 / math.sqrt(2 * config.layers)
        for block in self.blocks:
            nn.init.normal_(block.attention.out.weight, std=residual_std)
            nn.init.normal_(block.down.weight, std=residual_std)
```

`nn.Embedding(V,d)` maps each ID to one row. The stack is a registered `ModuleList` so PyTorch sees every layer parameter. The final `nn.Linear(d,V)` produces vocabulary logits. PyTorch stores linear weights as `[out_features, in_features]` and computes `x Wᵀ`. Input tensors of shape `[batch, time]` become `[batch, time, width]` after the embedding. All six blocks preserve this shape. `normal_(std=0.02)` initializes matrix weights. The attention output and MLP down projections use `0.02 / sqrt(2 × layers)` because these are the two branches added to the residual stream per block. Lowering the residual branch scale controls initial residual magnitudes as depth increases. The code makes this initialization explicit so the one-GPU and distributed runs can start from the same model.

### 5.2 RMSNorm and residuals

[Implementation in `minitrain/model.py`, lines 31–39](../minitrain/model.py#L31-L39)

```python
class RMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        full = x.float()
        inverse_rms = torch.rsqrt(full.square().mean(dim=-1, keepdim=True) + 1e-5)
        return (full * inverse_rms * self.weight).to(x.dtype)
```

RMSNorm forms `r = sqrt(mean(x²) + ε)` per token across the hidden axis. It scales `x / r` by a learned vector. The calculation has a scale statistic and a learned gain. LayerNorm additionally centers by subtracting the mean and traditionally includes a learned offset. Here `x.float()` explicitly computes the statistic in FP32, which helps with small and large activation magnitudes under mixed precision. The normalized result is then cast back to `x.dtype`. `keepdim=True` gives a shape like `[B, L, 1]`, allowing the scalar per token to broadcast across `d` features. [RMSNorm paper](https://arxiv.org/abs/1910.07467)

[Implementation in `minitrain/model.py`, lines 73–86](../minitrain/model.py#L73-L86)

```python
class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention_norm = RMSNorm(config.width)
        self.attention = Attention(config)
        self.mlp_norm = RMSNorm(config.width)
        self.gate = nn.Linear(config.width, config.hidden, bias=False)
        self.up = nn.Linear(config.width, config.hidden, bias=False)
        self.down = nn.Linear(config.hidden, config.width, bias=False)

    def forward(self, x, cosine, sine):
        x = x + self.attention(self.attention_norm(x), cosine, sine)
        h = self.mlp_norm(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))
```

Each block first normalizes, applies attention, and adds its output to the input. It normalizes the resulting stream and applies the feed-forward branch. This is **pre-norm**, meaning normalization is applied at the entrance to each residual branch. The identity residual path gives a direct path for a gradient through many layers. `F.silu(gate(h)) * up(h)` is the SwiGLU gating operation. Both projections map from `d` to MLP width `h`, multiply feature by feature, and `down` maps the resulting vector back to `d` so the residual addition is valid. In TP, the gate and up projections shard the same intermediate channels. The multiplication remains local. The row-wise down projection then recombines contributions. [GLU variants paper](https://arxiv.org/abs/2002.05202)

### 5.3 RoPE and causal attention

[Implementation in `minitrain/model.py`, lines 42–45](../minitrain/model.py#L42-L45)

```python
def rotate(x, cosine, sine):
    first, second = x.chunk(2, dim=-1)
    return torch.cat((first * cosine - second * sine,
                      second * cosine + first * sine), dim=-1)
```

RoPE gives a token position an angle for each pair of query or key features. For a pair `(u,v)` and angle `θ`, the rotation maps it to `(u cos θ − v sin θ, v cos θ + u sin θ)`. This code obtains the pair members from corresponding channels in the first and second halves. The frequencies use base 10,000 and geometric exponents. The outer product between token positions and frequencies forms an angle table of shape `[L, head_width/2]`. `cosine` and `sine` are buffers. They move with the module and are recreated from configuration when a model loads because the buffers are registered with `persistent=False`. Values are passed through unchanged. Rotating queries and keys makes their inner product depend on the relative angle between positions. [RoFormer and RoPE](https://arxiv.org/abs/2104.09864)

[Implementation in `minitrain/model.py`, lines 59–70](../minitrain/model.py#L59-L70)

```python
    def forward(self, x, cosine, sine):
        batch, length, _ = x.shape
        shape = (batch, length, self.heads, self.head_width)
        query = self.query(x).reshape(shape).transpose(1, 2)
        key = self.key(x).reshape(shape).transpose(1, 2)
        value = self.value(x).reshape(shape).transpose(1, 2)
        cosine, sine = cosine.to(query.dtype), sine.to(query.dtype)
        h = F.scaled_dot_product_attention(
            rotate(query, cosine, sine), rotate(key, cosine, sine), value,
            is_causal=True, dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out(h.transpose(1, 2).reshape(batch, length, -1))
```

The dense query, key, and value maps are reshaped to `[B,L,H,head_width]` and transposed to `[B,H,L,head_width]`. The sine and cosine arrays are cast to the query dtype and broadcast along batch and head axes. PyTorch SDPA forms scaled dot products, applies the causal visibility rule, normalizes each row, and computes weighted values. For ordinary causal self-attention, position `i` can see positions `0…i`, including itself. The shifted `y` labels provide the next-token objective. Including position `i` in the input attention is compatible with predicting the next ID, since that next ID appears one position ahead in the input stream. `dropout_p` becomes zero in evaluation. This matters because SDPA applies the dropout probability it receives. The output is restored to time-major-within-batch layout, flattened across local heads, and projected back into the residual width. [PyTorch scaled dot-product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)

SDPA delegates backend selection to PyTorch. A T4, operand dtype, and tensor layout determine the usable implementations. Calling this API establishes the attention equation and masking, while hardware profiling establishes which kernels ran. Conceptually, each head has `O(L²)` score work. A fused or memory-efficient implementation can improve memory traffic without changing that causal visibility rule. RoPE introduces additional pointwise operations around the projections. In a profile the attention backend, RoPE, projections, loss, and collectives can have very different costs.

### 5.4 Forward, activation recomputation, and loss shapes

[Implementation in `minitrain/model.py`, lines 113–126](../minitrain/model.py#L113-L126)

```python
    def forward(self, tokens, *, last_token_only=False):
        length = tokens.shape[1]
        if not 0 < length <= self.config.sequence_length:
            raise ValueError("Input length must fit the model context")
        x = self.embedding(tokens)
        cosine, sine = self.cosine[:length], self.sine[:length]
        for block in self.blocks:
            if self.activation_checkpointing and self.training:
                x = checkpoint(block, x, cosine, sine, use_reentrant=False)
            else:
                x = block(x, cosine, sine)
        if last_token_only:
            x = x[:, -1:]
        return self.head(self.norm(x))
```

`forward` checks that the input fits the context, embeds token IDs, and slices the rotary buffers for the observed length. In training with activation checkpointing selected, PyTorch uses non-reentrant recomputation per block. During backward it reruns needed forward operations to recover activations. That trades more computation for fewer saved intermediate tensors. Model and optimizer checkpointing is the separate disk protocol in a later chapter. `last_token_only=True` slices the final hidden sequence before projecting to vocabulary logits. That saves head work in the sampler while the preceding blocks still process the context. [PyTorch activation checkpointing](https://docs.pytorch.org/docs/stable/checkpoint.html)

[Implementation in `minitrain/parallel.py`, lines 60–61](../minitrain/parallel.py#L60-L61)

```python
def cross_entropy(logits, target):
    return F.cross_entropy(logits.flatten(0, 1).float(), target.reshape(-1))
```

The objective at a position is `logsumexp(logits) − logits[target]`. Flattening the first two dimensions gives `[B×L,V]`, and reshaping labels gives `[B×L]`. The loss is the mean across supervised tokens. The explicit `.float()` makes the logits supplied to the loss FP32. `F.cross_entropy` takes unnormalized logits and applies stable log softmax internally. In the throughput configuration, a microbatch with `b=8`, `L=256`, and `V=4096` has `8×256×4096 = 8,388,608` logits. FP32 materialization alone represents 32 MiB. This is why vocabulary projection and loss are worth checking in a memory trace even for a small decoder.

## 6. Follow one optimization step from Python to CUDA

### 6.1 Initialization and seeded execution

[Implementation in `minitrain/train.py`, lines 210–231](../minitrain/train.py#L210-L231)

```python
def run(args, env, journal):
    manifest, digest = read_manifest(args.data)
    if env.rank == 0:
        for split, item in manifest["splits"].items():
            if sha256(args.data / f"{split}.bin") != item["sha256"]:
                raise ValueError(f"Packed {split} data differs from its manifest")
    env.barrier()
    config = ModelConfig(manifest["vocab_size"], args.sequence_length, args.layers,
                         args.width, args.heads, args.hidden, args.dropout)
    train_set = PackedTokens(args.data, "train", manifest, args.sequence_length)
    valid_set = PackedTokens(args.data, "valid", manifest, args.sequence_length)
    training_order = BatchOrder(train_set.blocks, args.global_batch, args.seed)
    validation_order = BatchOrder(valid_set.blocks, args.global_batch, args.seed, shuffle=False)

    torch.manual_seed(args.seed)
    model = Transformer(config, args.activation_checkpointing)
    parameters = sum(p.numel() for p in model.parameters())
    runner = ParallelModel(model, args, env)
    del model
    optim = optimizer_for(runner.module, args)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024, enabled=args.precision == "fp16")
    torch.manual_seed(args.seed + 1 + env.rank)
```

The model is initialized before `ParallelModel` applies a distributed layout. All ranks call `torch.manual_seed(args.seed)` before construction. That gives same-shaped ranks the same starting tensors and allows single-rank tests to compare equivalent starting states. The optimizer is built from `runner.module` after wrapping and sharding because those operations can change the parameter objects. The seed `seed+1+rank` then creates a rank-specific stream for execution. The batch shuffle derives from NumPy `SeedSequence([seed, epoch])`, independently of that PyTorch random stream. Checkpoint restore can replace the runtime RNG after setup without disturbing the reconstructed global order.

Activation recomputation is a model option. `--deterministic` is a verification option that can affect the kernel path. `--precision fp16` enables the CUDA autocast and scale logic. Layout and numerical settings are deliberately explicit arguments so the run configuration makes it possible to tell what was measured.

### 6.2 Mean-reduction math and accumulation

Within a microbatch, each scalar loss is the mean of `b×L` token losses. If there are `M` microbatches per replica and `D` data replicas, the desired gradient is:

```text
g = (1/D) × sum over replicas [ (1/M) × sum over microbatches
                                [ (1/(bL)) × sum over tokens ∇ loss ] ]
```

Because all microbatches carry the same number of tokens, dividing the microbatch mean loss by `M` and averaging over data replicas yields the global token mean gradient. A variable-length or masked workload would need to count valid tokens and normalize by the actual total. Dividing by the number of batches would give every batch equal weight even if it contained a different number of targets.

[Implementation in `minitrain/parallel.py`, lines 186–212](../minitrain/parallel.py#L186-L212)

```python
    def batch_step(self, blocks, tokens, scaler, training):
        env = self.env
        self.forward_model.train(training)
        if self.mode == "pp":
            with record_function("pipeline/train" if training else "pipeline/validate"):
                return self.pipeline_step(blocks, tokens, training)

        batches = rank_batches(blocks, self.args.micro_batch, self.dp_rank, self.dp_size)
        loss_sum = torch.zeros((), device=env.device)
        for i, batch in enumerate(batches):
            x, y = tokens.batch(batch, env.device)
            delay = (training and self.mode == "ddp" and env.world > 1
                     and i < len(batches) - 1 and not self.args.sync_every_microbatch)
            sync = self.forward_model.no_sync() if delay else nullcontext()
            with sync:
                with record_function("forward"), torch.autocast(
                    env.device.type, dtype=torch.float16, enabled=self.args.precision == "fp16"
                ):
                    net = self.forward_model if training else self.module
                    loss = cross_entropy(net(x), y) / len(batches)
                if training:
                    with record_function("backward"):
                        scaler.scale(loss).backward()
            loss_sum += loss.detach()
        if self.tp_rank != 0:
            loss_sum.zero_()
        return loss_sum
```

`train(training)` changes module behavior such as dropout. The pipeline branch delegates its full batch to the schedule because first- and last-stage tensors and communications differ. Other modes get local microbatches from `rank_batches`. The `sync` block covers both forward and backward. In multiworker DDP, earlier microbatches can run with `no_sync()` so that the reducer sees the accumulated gradient on the last backward. `--sync-every-microbatch` exercises the eager-reduction baseline. The TP ranks still do all layer collectives on every forward and backward because they jointly compute each layer. The FSDP2 branch also retains its ordinary sharded gradient synchronization on each backward. At the end, TP nonleader ranks contribute zero to the reported loss. The loss is detached for telemetry before it is added to `loss_sum`.

Putting only the backward call in `no_sync()` is a common bug. DDP uses state prepared during forward to decide whether a backward should synchronize. A test can show that both versions converge while only the correctly scoped version reduces the number of communications. Use the sync ablation and rank traces to observe this. [PyTorch DistributedDataParallel and `no_sync`](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html)

### 6.3 AMP, overflow, clipping, and parameter update

[Implementation in `minitrain/train.py`, lines 196–207](../minitrain/train.py#L196-L207)

```python
def train_update(runner, optim, scaler, train_set, batch, rate):
    for group in optim.param_groups:
        group["lr"] = rate
    optim.zero_grad(set_to_none=True)
    loss = runner.batch_step(batch, train_set, scaler, training=True)
    with torch.profiler.record_function("optimizer"):
        scaler.unscale_(optim)
        norm = clip_gradients(runner, runner.args.grad_clip)
        old_scale = scaler.get_scale()
        scaler.step(optim)
        scaler.update()
    return loss, norm, scaler.get_scale() < old_scale
```

Walk through the order exactly:

1. Set the learning rate on each AdamW group for this update index.
2. Set gradients to `None` to end the previous accumulation and let autograd populate new gradients.
3. Run the batch. Each microbatch uses FP16 autocast when configured, while selected operations and explicitly cast values remain FP32. The model is built with ordinary FP32 parameters and autocast manages operation inputs.
4. In the FP16 path the scaler multiplies the loss before backward. The same scale is used throughout the accumulation. This reduces the risk of small gradients underflowing to zero during low-precision computation.
5. `unscale_` acts once on the accumulated gradients. Norm clipping then sees gradients in their real units.
6. `scaler.step` uses the finite check and can skip AdamW if gradients contain nonfinite values. `scaler.update` adjusts the scale. This code uses a drop in the scale as the overflow indicator.

Clipping after scaling would change the effective threshold by the scale factor. Unscaling after each accumulated microbatch would mix scaled and unscaled gradients in the same buffer. Updating the scale between microbatches would give those microbatches different numerical weight. The code places all three boundaries after the accumulation. With the scaler disabled in FP32, the same call structure delegates to the ordinary optimizer and uses scale 1. The main FP16 run recorded zero skipped updates. [PyTorch AMP accumulation and clipping examples](https://docs.pytorch.org/docs/stable/notes/amp_examples.html)

Autocast selects a dtype for each eligible operation. The model retains FP32 parameter storage. FP16 dynamic range motivates loss scaling. BF16 has a wider exponent range with fewer mantissa bits and is useful on appropriate hardware. For this T4 deployment the demonstrated mixed-precision path is FP16 DDP. The matched parallelism study held precision at FP32 while changing placement.

### 6.4 AdamW and warmup plus cosine decay

[Implementation in `minitrain/train.py`, lines 116–122](../minitrain/train.py#L116-L122)

```python
def optimizer_for(model, args):
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    return torch.optim.AdamW([
        {"params": decay, "weight_decay": args.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=args.learning_rate, betas=(0.9, 0.95), foreach=False)
```

AdamW assigns first- and second-moment tensors to trainable parameters. The first moment smooths gradients, and the second smooths their squares. Bias correction adjusts the early estimates. Weight decay is decoupled from the adaptive gradient transformation, so a matrix is multiplied by a factor that depends on `lr × weight_decay` alongside the adaptive update. In the code `ndim >= 2` selects matrices such as embeddings and projections, and `ndim < 2` selects vectors such as RMSNorm gains for zero weight decay. The betas are `(0.9,0.95)`. The benchmark keeps `foreach=False` across modes, reducing a potential implementation difference in temporary memory use. [PyTorch AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html)

[Implementation in `minitrain/train.py`, lines 109–113](../minitrain/train.py#L109-L113)

```python
def learning_rate(step, count, warmup, peak, floor):
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, count - warmup - 1)
    return peak * (floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2)
```

The first warmup update uses `peak/warmup`. Warmup rises linearly to the peak. The cosine portion decays toward `min_lr_ratio × peak`. The denominator ensures the final update reaches the floor when the decay has at least two update positions. An update count of one still has a well-defined peak value because of the guard. The whole schedule is a deterministic function of the zero-based index and configured `--steps`. The checkpoint stores enough metadata to reconstruct it. A deliberate `--stop-after 2` stops a five-update test without changing its five-update LR schedule. If you changed `--steps` to 2 in the first segment, its decay phase and checkpoint signature would differ from an uninterrupted five-update run.

## 7. Data parallelism and collective communication

### 7.1 DDP model replicas and the reducer

[Implementation in `minitrain/parallel.py`, lines 139–144](../minitrain/parallel.py#L139-L144)

```python
        self.forward_model = self.module
        if self.mode == "ddp" and env.world > 1:
            devices = [env.device.index] if env.device.type == "cuda" else None
            self.forward_model = DistributedDataParallel(self.module, device_ids=devices,
                                                         broadcast_buffers=False,
                                                         gradient_as_bucket_view=True)
```

Each DDP rank runs a complete model on a disjoint slice of the global batch. In backward, PyTorch’s reducer hooks collect parameter gradients into buckets. Gradients are averaged across ranks so that each rank sees the same logical update. Bucketing amortizes collective launch overhead and can overlap ready reductions with computation for earlier layers. `gradient_as_bucket_view=True` gives gradients a view into the communication buckets once those views are established, reducing separate storage and copies. `broadcast_buffers=False` disables the usual buffer broadcast in this implementation. RoPE buffers are deterministically generated from configuration, and the decoder has no running batch-normalization statistics that require broadcasting. [PyTorch DDP design note](https://docs.pytorch.org/docs/stable/notes/ddp.html)

Why each rank can run its own AdamW: the ranks begin with the same model, use the same optimizer hyperparameters, and get the same averaged gradient. They therefore maintain equivalent replicated weights and optimizer state. The data cursor reflects disjoint examples across the replicas. The RNG is still rank-specific, so rank-local RNG sidecars are required for exact replay even though DDP stores one model and optimizer copy. In validation, the forward can use the underlying module and avoid DDP reducer activity. This distinction is visible in `net = self.forward_model if training else self.module`.

### 7.2 All-reduce, all-gather, reduce-scatter, and send/receive

| Primitive | Input ownership | Output ownership | MiniTrain use |
| --- | --- | --- | --- |
| All-reduce | Each rank supplies a tensor of equal shape | Each rank receives the combined tensor | DDP gradients, TP partial outputs, scalar statistics and gradient norms |
| All-gather | Each rank supplies one shard | Each rank materializes all shards | FSDP2 forms the usable parameter group before computation |
| Reduce-scatter | Each rank contributes to the reduction across the tensor | Each rank receives one shard of the reduced result | FSDP2 produces local optimizer-ready gradients |
| Point-to-point send/receive | One sender supplies data to one receiver | The receiver gets the expected tensor | PP moves hidden state forward and its gradient backward |

A ring all-reduce can be understood as reduce-scatter followed by all-gather. That model lets you estimate traffic. For equal-sized tensors with byte size `S` and `P` ranks, a ring sends roughly `2 × (P−1)/P × S` bytes per rank per all-reduce. A real NCCL trace depends on selected algorithms, chunks, streams, and topology. Small collectives can be dominated by latency. Larger messages can make link bandwidth or overlap the main limit. A scalar all-reduce used for clipping differs in purpose and byte count from a reducer bucket even when both appear under the same operation label in a trace. [NVIDIA NCCL collective operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)

### 7.3 Clipping a complete model across shards

[Implementation in `minitrain/parallel.py`, lines 76–107](../minitrain/parallel.py#L76-L107)

```python
def clip_gradients(runner, limit):
    model, mode, env = runner.module, runner.mode, runner.env
    if mode == "ddp":
        return nn.utils.clip_grad_norm_(model.parameters(), limit)

    gradients = []
    unique = []
    for parameter in model.parameters():
        if parameter.grad is None:
            continue
        gradient = parameter.grad
        if isinstance(gradient, DTensor):
            mesh = gradient.device_mesh
            coordinate = mesh.get_coordinate()
            local = gradient.to_local()
            owned = all(not placement.is_replicate() or index == 0
                        for placement, index in zip(gradient.placements, coordinate))
            # Hybrid FSDP can shard a replicated TP weight over the DP submesh only.
            if "tp" not in (mesh.mesh_dim_names or ()) and runner.tp_rank != 0:
                owned = False
        else:
            local = gradient
            owned = runner.tp_rank == 0
        gradients.append(local)
        if owned:
            unique.append(local)
    squares = (torch.stack(torch._foreach_norm(unique)).float().square().sum() if unique
               else torch.zeros((), device=env.device))
    norm = env.reduce(squares).sqrt()
    coefficient = (limit / (norm + 1e-6)).clamp(max=1.0)
    torch._foreach_mul_(gradients, coefficient)
    return norm
```

The desired norm is `sqrt(sum(gᵢ²))` across each logical parameter element once. DDP already holds an averaged, complete gradient on each rank, so PyTorch's normal model-wide clipping applies locally. A pure pipeline has disjoint layer gradients, so every stage adds its locally owned gradients to the global norm. Pure TP has both sharded matrices and replicated weights. Hybrid can have a gradient on a two-dimensional mesh or a gradient sharded only on the DP submesh with another physical copy on the TP axis.

For a `DTensor`, `to_local()` obtains the physical shard. The `owned` rule counts each replicated dimension only when its rank coordinate is zero. A gradient defined only on the DP submesh can have one copy per TP coordinate. The special test for the `tp` mesh dimension then counts only the `tp_rank==0` copy. Plain gradients in a TP group follow the same leader rule. Every local gradient is added to `gradients` for scaling, and only unique contributions are added to `unique` for the norm. This gives the whole world one scalar coefficient `min(1, limit/(norm+1e-6))` while applying it to every local instance, including replicas kept for subsequent optimizer logic.

For a numerical example, suppose two TP ranks split one matrix gradient whose local norm is 3 and 4, and both hold a replicated bias-gradient vector with norm 12. The correct squared norm is `3²+4²+12²=169`, so the global norm is 13. Including the bias twice would give `sqrt(313)≈17.7` and clip too aggressively. Giving each rank an independent local norm would instead apply unequal coefficients and move the replicas apart. The four-worker equivalence tests use `--grad-clip 0.05` so the clipping path matters in the reference comparison. [Verification harness](../tools/verify.py)

## 8. Tensor parallelism inside a layer

[Implementation in `minitrain/parallel.py`, lines 64–73](../minitrain/parallel.py#L64-L73)

```python
def tensor_parallel(model, mesh):
    from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

    for block in model.blocks:
        parallelize_module(block, mesh, {
            "attention.query": ColwiseParallel(), "attention.key": ColwiseParallel(),
            "attention.value": ColwiseParallel(), "attention.out": RowwiseParallel(),
            "gate": ColwiseParallel(), "up": ColwiseParallel(), "down": RowwiseParallel(),
        })
        block.attention.heads //= mesh.size()
```

The implementation applies a tensor placement plan to named linear layers in each block. Column-wise placement shards output features of Q, K, V, gate, and up. In PyTorch linear storage `[out,in]`, this corresponds to partitioning the output-feature dimension. Given an input `X` replicated in the TP group, rank 0 can compute `X W₀ᵀ` and rank 1 can compute `X W₁ᵀ` with distinct output features. Q, K, and V use the same head assignment, which lets each rank evaluate attention on complete local heads. Two-way TP turns the default six-head layer into three local heads while preserving a head width of 64 and a common residual width of 384.

For attention output and the MLP down projection, the input is sharded along the last dimension. A row-wise split of the mathematical output computation gives `Y = X₀ W₀ᵀ + X₁ W₁ᵀ`. Each rank computes one term and the result is combined, yielding the replicated residual update. The tensor-parallel styles manage that redistribution and the necessary backward adjustment. The `head` and input embedding stay replicated across TP peers in this project. A vocabulary-parallel output head would shard the largest logits dimension and require a separate loss implementation that combines global normalization and the selected target contribution. [PyTorch tensor parallelism tutorial](https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html)

```text
Both TP ranks read the same token subsequence and share a residual width d.

Rank 0: replicated X → Q/K/V heads 0…2 → local attention → partial output Y0
Rank 1: replicated X → Q/K/V heads 3…5 → local attention → partial output Y1
                                  both receive Y0 + Y1

Rank 0: local gate/up channels → local SwiGLU → partial down projection
Rank 1: other gate/up channels → local SwiGLU → partial down projection
                                  both receive the sum
```

Why the input data matters: a TP partial result is meaningful only alongside other partials of the same examples. For the next layer, both peers must also receive consistent residual inputs. Why the output reshape in `Attention.forward` uses `-1`: the attention output has `local_heads × head_width`, which is smaller than the global hidden width under TP. The row-wise output projection consumes that local shard and returns the full residual-width result. If the reshape forced global `d` before the row-wise linear, the product of dimensions would be wrong. If the code split each head in the middle of its channels instead, it would need a different attention and RoPE design.

DDP communication has a different placement in the critical path. Delayed reductions can wait until the last accumulation backward, and bucketed reductions can overlap other layers. TP's row-wise output is needed for the residual update before the next layer. This gives small messages and reduced per-rank GEMM size a greater chance to dominate on PCIe-connected T4s. On the 13.8M FP32 two-GPU run, TP reached about 28.1k tokens/s and 0.50 GiB peak, while DDP reached about 69.2k and 0.75 GiB peak. That experiment shows a trade between memory and throughput at this tested size. [Two-GPU matched measurements](../results/RESULTS.md)

## 9. Pipeline parallelism across layers

### 9.1 Stage ownership and shape contracts

[Implementation in `minitrain/model.py`, lines 129–151](../minitrain/model.py#L129-L151)

```python
class Stage(nn.Module):
    """A pipeline stage with the same parameter names as the full model."""

    def __init__(self, model, index, count):
        super().__init__()
        per_stage = len(model.blocks) // count
        start = index * per_stage
        self.blocks = nn.ModuleDict({str(i): model.blocks[i] for i in range(start, start + per_stage)})
        self.embedding = model.embedding if index == 0 else None
        self.norm = model.norm if index == count - 1 else None
        self.head = model.head if index == count - 1 else None
        self.register_buffer("cosine", model.cosine, persistent=False)
        self.register_buffer("sine", model.sine, persistent=False)

    def forward(self, x):
        if self.embedding is not None:
            x = self.embedding(x)
        length = x.shape[1]
        for block in self.blocks.values():
            x = block(x, self.cosine[:length], self.sine[:length])
        if self.head is not None:
            x = self.head(self.norm(x))
        return x
```

For six layers and two stages, stage 0 keeps the embedding and blocks 0–2. Stage 1 keeps blocks 3–5, the final norm, and the vocabulary head. The `ModuleDict` keeps original block indices as keys so that an exported stage parameter such as `blocks.3.…` can match a name in the full model. Stage selection occurs before moving the resolved module to the GPU. Only the owning stage moves that module to its device. Each stage uses the same deterministic RoPE tables for positions within its input. The code constructs the full model on the host before selecting a stage, so the device peak and host startup footprint are different numbers.

[Implementation in `minitrain/parallel.py`, lines 153–169](../minitrain/parallel.py#L153-L169)

```python
    def make_pipeline(self, config):
        from torch.distributed.pipelining import PipelineStage, Schedule1F1B, ScheduleGPipe

        env = self.env
        sample = (self.args.micro_batch, config.sequence_length)
        hidden = (*sample, config.width)
        first, last = env.rank == 0, env.rank == env.world - 1
        inputs = torch.empty(sample if first else hidden, device=env.device,
                             dtype=torch.long if first else torch.float32)
        outputs = torch.empty((*sample, config.vocab_size) if last else hidden, device=env.device)
        count = self.args.global_batch // self.args.micro_batch
        stage = PipelineStage(self.module, env.rank, env.world, env.device, inputs, outputs)
        schedule = Schedule1F1B if self.args.pipeline_schedule == "1f1b" else ScheduleGPipe
        self.training_schedule = schedule(stage, count, loss_fn=cross_entropy, scale_grads=True)
        # Keep forward-only stage buffers separate from buffers used for backward.
        eval_stage = PipelineStage(self.module, env.rank, env.world, env.device, inputs, outputs)
        self.validation_schedule = ScheduleGPipe(eval_stage, count)
```

`PipelineStage` gets example tensors with the exact communication shapes. On the first stage, input IDs are `torch.long` with shape `[b,L]`. Stage-to-stage hidden values are FP32 with shape `[b,L,d]`. The final stage emits logits `[b,L,V]`. The implementation uses fixed microbatch shapes and two stages with evenly divisible layer counts. With `b=8`, `L=256`, `d=384`, one FP32 hidden payload is `8×256×384×4 = 3,145,728` bytes, or 3 MiB. A corresponding hidden-gradient message has the same nominal size in this FP32 implementation. Each final-stage microbatch can materialize 32 MiB of logits. Those outputs and their gradient lifetimes help explain why a schedule changes peak memory.

### 9.2 Scheduling, gradients, and validation

[Implementation in `minitrain/parallel.py`, lines 171–184](../minitrain/parallel.py#L171-L184)

```python
    def pipeline_step(self, blocks, tokens, training):
        x, y = tokens.batch(blocks, self.env.device)
        first, last = self.env.rank == 0, self.env.rank == self.env.world - 1
        inputs = (x.contiguous(),) if first else ()
        if training:
            losses = []
            self.training_schedule.step(*inputs, target=y.contiguous() if last else None, losses=losses)
            if last:
                return torch.stack(losses).detach().mean()
        else:
            logits = self.validation_schedule.step(*inputs)
            if last:
                return cross_entropy(logits, y)
        return torch.zeros((), device=self.env.device)
```

All ranks reconstruct the same global block list. Stage 0 passes the full local input matrix to `schedule.step`, with the schedule cutting it into `global_batch/micro_batch` pieces. The last stage supplies targets in the same ordering. The other calls give the schedule only the arguments needed by their role. Only the final stage returns a nonzero loss for reporting. `scale_grads=True` makes the accumulated stage gradients reflect the mean over equal-size microbatches. Accumulating stage-local backward passes then performing one AdamW update matches that logical training step. A separate forward-only schedule with separate pipeline buffers runs validation, and the final stage computes cross-entropy on its returned logits.

GPipe has a fill phase, a set of forwards, and then the backwards in a drain phase. In 1F1B, after enough forwards to fill the pipeline, stages alternate forward and backward when dependencies allow. Under typical activation retention, earlier backwards release some activation memory before every forward has accumulated live intermediates. A **pipeline bubble** is idle stage time while the next activation or gradient is unavailable. A simple model of a balanced pipeline with `P` stages and `M` microbatches gives an idealized filling/draining fraction on the order of `(P−1)/(M+P−1)` for one stream of operations. A measured run also includes imbalanced embedding/head work, actual communication, scheduling, and forward/backward duration differences. [PyTorch pipeline parallelism and schedules](https://docs.pytorch.org/tutorials/intermediate/pipelining_tutorial.html)

With equal batch and precision in this server experiment, 1F1B and GPipe had similar throughput, about 58.3k and 58.1k tokens/s. Maximum peak allocated memory was 0.75 GiB for 1F1B and 2.26 GiB for GPipe. This demonstrates the schedule's effect on activation lifetime for the tested model. If a later experiment sees throughput diverge, inspect stage timelines and the time each stage waits for its neighbor. [Two-GPU pipeline comparison](../results/RESULTS.md)

## 10. Fully sharded data parallel and the memory budget

[Implementation in `minitrain/parallel.py`, lines 146–151](../minitrain/parallel.py#L146-L151)

```python
    def shard_model(self, mesh):
        from torch.distributed.fsdp import fully_shard

        for block in self.module.blocks:
            fully_shard(block, mesh=mesh, reshard_after_forward=True)
        fully_shard(self.module, mesh=mesh, reshard_after_forward=False)
```

FSDP2 is data parallel in its mapping of examples. Each worker computes its own input shard. It shards the persistent weights, gradients, and AdamW tensor state across the data group. `fully_shard` is applied bottom-up, first to each transformer block, then to the remaining root group. Each block-sized group gathers the parameters required for computation. With `reshard_after_forward=True` it can release their unsharded representation after forward and re-gather what backward needs. Backward reduce-scatter combines the gradients across the data replicas and returns each worker the part that corresponds to its weight shard. The root group uses `reshard_after_forward=False` in MiniTrain, letting its gathered weights remain through the forward-to-backward transition. The instrumentation counts the resulting per-rank physical tensors. [PyTorch FSDP2 tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)

For a full FP32 AdamW replica with `P` parameters, a simple persistent state budget is `4P` bytes for weights, `4P` for gradients when populated, and `8P` for two moments. That is `16P` before activations, CUDA context, NCCL workspaces, allocator fragmentation, and reduced-precision or cast copies. For `P=91,245,312` this yields about 348.1 MiB weights, 348.1 MiB gradients, and 696.1 MiB AdamW tensors. One DDP rank held all three. The two-way FSDP2 test measured about 174.0, 174.0, and 348.1 MiB on rank 0, which matches the sharding prediction. Observed peak allocated memory was 2.54 GiB with DDP and 1.58 GiB with two-way FSDP2. The difference between persistent sums and peak covers temporary allocation and activation lifetimes. [Stress-preset memory breakdown](../results/RESULTS.md)

Wrapping every block lets the release and acquisition of parameter groups happen at finer granularity than wrapping the whole model as a single group. It trades the size and number of collectives and gives room for library scheduling and prefetching. More wrapping boundaries can increase launch overhead. Fewer boundaries may require a larger temporary unsharded footprint. The project uses the library’s core FSDP2 primitives with per-block groups. The optimization decision is empirical: at four devices the 91M model ran faster in DDP, while four-way FSDP2 reduced its peak from 2.54 to 1.23 GiB per GPU. [Four-GPU memory and throughput](../results/hybrid/RESULTS.md)

## 11. The 2×2 hybrid mesh and rank placement

[Implementation in `minitrain/parallel.py`, lines 111–144](../minitrain/parallel.py#L111-L144)

```python
    def __init__(self, model, args, env):
        self.env = env
        self.args = args
        self.mode = args.parallel
        self.dp_rank = env.rank if self.mode in ("ddp", "fsdp") else 0
        self.dp_size = env.world if self.mode in ("ddp", "fsdp") else 1
        self.tp_rank = 0
        self.tp_size = env.world if self.mode == "tp" else 1
        self.training_schedule = self.validation_schedule = None
        module = Stage(model, env.rank, env.world) if self.mode == "pp" else model
        self.module = module.to(env.device)

        if self.mode == "hybrid":
            mesh = init_device_mesh(env.device.type, (2, 2), mesh_dim_names=("dp", "tp"))
            self.dp_size, self.tp_size = mesh.shape
            self.dp_rank, self.tp_rank = mesh.get_coordinate()
            tensor_parallel(self.module, mesh["tp"])
            self.shard_model(mesh["dp"])
        elif self.mode == "tp":
            mesh = init_device_mesh(env.device.type, (env.world,), mesh_dim_names=("tp",))
            self.tp_rank = mesh.get_local_rank()
            tensor_parallel(self.module, mesh)
        elif self.mode == "fsdp":
            mesh = init_device_mesh(env.device.type, (env.world,), mesh_dim_names=("dp",))
            self.shard_model(mesh)
        elif self.mode == "pp":
            self.make_pipeline(model.config)

        self.forward_model = self.module
        if self.mode == "ddp" and env.world > 1:
            devices = [env.device.index] if env.device.type == "cuda" else None
            self.forward_model = DistributedDataParallel(self.module, device_ids=devices,
                                                         broadcast_buffers=False,
                                                         gradient_as_bucket_view=True)
```

The two-dimensional mesh has named axes `("dp", "tp")`, each of degree two. With the default row-major mapping, the data- and tensor-rank coordinates are:

```text
                          Tensor coordinate
                          tp=0        tp=1
Data coordinate dp=0     rank 0      rank 1     same examples in this row
                dp=1     rank 2      rank 3     different examples from row 0

TP groups   (0,1) and (2,3)    Communicate between local layer partitions.
DP groups   (0,2) and (1,3)    Shard and reduce a corresponding TP partition.
```

The model is first tensor-parallelized along `mesh["tp"]`. FSDP2 then shards the resulting parameter pieces across `mesh["dp"]`. Ranks 0 and 2 have the same TP coordinate and process disjoint batches. For a TP-sharded projection they are paired FSDP shards of the corresponding tensor-parallel partition. Ranks 0 and 1 receive identical inputs and cooperate on that layer. Some weights such as the vocabulary head are replicated across TP peers. FSDP2 still shards those weights within each data-axis group. Such a weight can be present on two data submeshes with equivalent logical values, which is why `clip_gradients` checks TP ownership when the gradient's mesh lacks a `tp` axis.

There are three separate reductions an interviewer may ask you to distinguish. First, TP combines partial layer outputs so each residual stream remains consistent. Second, FSDP2 combines gradients of corresponding TP slices across different examples, returning each persistent shard. Third, metrics and the model-wide gradient norm have global reductions. For the loss, one leader from each TP row contributes. The sum is divided by `dp_size`, the number of unique replica inputs. For the norm, each distinct gradient element contributes exactly once. A full four-rank loss average would undercount when nonleaders have already been zeroed. [PyTorch guide to TP and FSDP on a 2D mesh](https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html#combine-tensor-parallel-with-fully-sharded-data-parallel-together)

### 11.1 Layout validation is a correctness feature

[Implementation in `minitrain/train.py`, lines 65–92](../minitrain/train.py#L65-L92)

```python
def validate(args, env):
    data_replicas = {"ddp": env.world, "fsdp": env.world, "hybrid": 2}.get(args.parallel, 1)
    positive = (args.global_batch, args.micro_batch, args.steps, args.log_every,
                args.eval_batches, args.eval_every, args.checkpoint_every)
    if min(positive) <= 0 or args.global_batch % (args.micro_batch * data_replicas):
        raise ValueError("Counts must be positive and global batch must divide into equal microbatches per replica")
    if not 0 <= args.warmup < args.steps or args.seed < 0:
        raise ValueError("Warmup must be shorter than training and the seed must be nonnegative")
    if args.parallel != "ddp" and (args.device != "cuda" or args.precision != "fp32"):
        raise ValueError("TP, PP, FSDP and hybrid require CUDA and FP32")
    workers = {"tp": (2, 4), "pp": (2,), "fsdp": (2, 4), "hybrid": (4,)}
    if args.parallel in workers and env.world not in workers[args.parallel]:
        expected = " or ".join(map(str, workers[args.parallel]))
        raise ValueError(f"{args.parallel} requires {expected} CUDA workers")
    if args.precision == "fp16" and args.device != "cuda":
        raise ValueError("FP16 requires CUDA")
    tp_degree = env.world if args.parallel == "tp" else 2 if args.parallel == "hybrid" else 1
    if args.heads % tp_degree or args.hidden % tp_degree:
        raise ValueError("Attention heads and SwiGLU hidden width must divide evenly across TP ranks")
    if args.parallel == "pp" and (args.layers % env.world or args.global_batch // args.micro_batch < env.world):
        raise ValueError("PP requires evenly divisible layers and at least one microbatch per stage")
    if args.parallel != "ddp" and (args.activation_checkpointing or args.sync_every_microbatch):
        raise ValueError("Activation recomputation and the synchronization ablation are DDP options")
    if args.reshard_fsdp:
        if args.parallel != "fsdp" or args.dropout != 0 or args.resume in ("none", "auto", "latest"):
            raise ValueError("Resharding needs FSDP, zero dropout, and an explicit source checkpoint")
        if Path(args.resume).resolve().parent == args.output.resolve():
            raise ValueError("Reshard into a fresh output directory")
```

`validate()` enforces equal-sized microbatches, layout degrees, precision, model geometry, and the explicit reshard contract. For pure TP the default six-head model works on two ranks. Four-way TP can use a head count divisible by four, as in the verification fixture. PP requires two ranks and evenly divisible layer ranges. Hybrid requires four workers and a two-way TP geometry. These limits are part of the tested interface. They prevent failures that would otherwise show up later as mismatched collectives or invalid tensor reshapes.

At `B=64`, `L=256`, and `b=4` in the 91M study, DDP4 and FSDP2-4 each have four data replicas and four microbatches per rank. The hybrid has two data replicas and eight microbatches on each TP rank. Both process 16,384 unique target positions. Equal global work preserves the scaling comparison. Equal local microbatch size still leaves important differences in the number of accumulations and collective calls. This is a useful reason to report both global and local shapes.

### 11.2 Physical rank ordering matters

[Implementation in `tools/scale_study.py`, lines 134–150](../tools/scale_study.py#L134-L150)

```python
    if args.phase == "placement" and not report.get("placement"):
        paired = devices
        interleaved = [devices[index] for index in (0, 2, 1, 3)]
        report["placement"] = {}
        # Alternate orders so a warm server does not favor a single mapping.
        runs = {"paired": [], "interleaved": []}
        layouts = (("paired", paired), ("interleaved", interleaved))
        for repeat in (1, 2):
            for name, order in layouts if repeat == 1 else reversed(layouts):
                idle(devices)
                child_env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(order)}
                result = run_configuration(args.data, next_run(args.output, f"{name}-r{repeat}"), 4, "hybrid", MATCHED,
                                           warmup=4, timed=10, child_env=child_env)
                runs[name].append(result)
        for name, order in (("paired", paired), ("interleaved", interleaved)):
            report["placement"][name] = {"physical_rank_order": order, **summarize(runs[name])}
        write_report(path, report)
```

When the launcher exports `CUDA_VISIBLE_DEVICES=0,1,4,5`, consecutive rank pairs `(0,1)` and `(2,3)` correspond to physical same-switch pairs `(0,1)` and `(4,5)`. The data-axis pairs cross the switches on this topology. In the interleaved order `0,4,1,5`, TP crosses switches while the data-axis groups become same-switch pairs. In the actual placement test, PyTorch settings, the four physical GPUs, and the workload stayed fixed while physical rank order changed. The run order was paired, interleaved, interleaved, paired to balance some time effects. The medians were 9,787 and 10,061 tokens/s. The repeat ranges overlapped. That small difference is evidence about the net effect of exchanging the two group axes' paths on this workload. A more focused causality test could hold one axis constant while changing the other on hardware with additional topology options, and compare collective timings by group. [Placement results and topology](../results/hybrid/RESULTS.md)

## 12. Checkpointing as a recoverable state transition

### 12.1 What constitutes training state

An exact continuation needs enough information to reproduce the next update. For MiniTrain that includes weights, optimizer moments and counters, the loss scaler on FP16 DDP, a committed update count, a run configuration that identifies the schedule and dataset, and per-rank CPU and CUDA RNG. The batch schedule is a pure function of the seed, epoch, and completed update count, so the code can reconstruct it. The cosine schedule is also derived from the configured counts and current update index. CUDA events, temporary activations, and buffers from the previous microbatch have completed at the checkpoint boundary and are outside the recovery state.

[Implementation in `minitrain/train.py`, lines 125–130](../minitrain/train.py#L125-L130)

```python
def signature(args, env, model, digest):
    keys = ("parallel", "precision", "pipeline_schedule", "activation_checkpointing", "sync_every_microbatch",
            "deterministic", "device", "steps", "warmup", "seed", "global_batch", "micro_batch",
            "learning_rate", "min_lr_ratio", "weight_decay", "grad_clip")
    return {"model": asdict(model), "data_sha256": digest, "world_size": env.world,
            **{key: getattr(args, key) for key in keys}}
```

The signature checks model geometry, manifest hash, world size, parallelism, numerical settings, and optimization settings. A checkpoint from a differently tokenized corpus can contain tensors with compatible shapes while learning the wrong mapping from token IDs to text. That is why digest validation accompanies shape and mode validation. Using the same `--steps` helps preserve the cosine schedule across a controlled stop and resume. Evaluation cadence and logging cadence are operational flags and can change without entering the optimizer trajectory signature.

[Implementation in `minitrain/checkpoint.py`, lines 37–39](../minitrain/checkpoint.py#L37-L39)

```python
def rng_state(env):
    return {"cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(env.device) if env.device.type == "cuda" else None}
```

The stop/resume harness uses dropout at 0.1 in the FP16 DDP case. Saving RNG makes the test exercise more than reloading matrices. The optimizer step counter and moments must also match because even the same weights at a boundary can lead to different future updates with a fresh AdamW. Training verification compares both model state and optimizer state. DDP writes one shared model-and-optimizer file because its averaged weights are replicated, plus one RNG sidecar per rank. PP writes one model-and-optimizer piece per owning stage. TP, FSDP2, and hybrid use `torch.distributed.checkpoint` for canonical distributed state plus rank-local RNG files.

### 12.2 Atomic publication and `latest`

[Implementation in `minitrain/checkpoint.py`, lines 48–88](../minitrain/checkpoint.py#L48-L88)

```python
def save(directory, step, signature, runner, optimizer, scaler):
    env, mode = runner.env, runner.mode
    target = directory / f"step-{step:08d}"
    staging = directory / f".step-{step:08d}.partial"
    if env.rank == 0:
        if target.exists():
            raise FileExistsError(target)
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir()
    env.barrier()

    rng = rng_state(env)
    save_file(staging / f"rng-{env.rank:02d}.pt", rng)
    if mode in ("fsdp", "tp", "hybrid"):
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import get_state_dict

        model, optim = get_state_dict(runner.module, optimizer)
        dcp.save({"model": model, "optimizer": optim}, checkpoint_id=staging / "shards")
    elif mode == "pp" or env.rank == 0:
        save_file(staging / f"rank-{env.rank:02d}.pt", {
            "model": runner.module.state_dict(), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
        })

    env.barrier()
    if env.rank == 0:
        info = {"format": 1, "completed_updates": step, "signature": signature}
        with (staging / "commit.json").open("w", encoding="utf-8") as stream:
            json.dump(info, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        sync_dir(staging)
        os.replace(staging, target)
        sync_dir(directory)
    env.barrier()
    # Checkpoint I/O is transparent to the uninterrupted RNG stream.
    restore_rng(rng, env)
    return target
```

The save logic follows a small commit protocol.

1. Rank 0 checks for an existing final name, clears a stale staging directory for the same step if present, and creates `.step-XXXXXXXX.partial`.
2. The first barrier gives the group a shared staging path. Each rank captures RNG and writes a sidecar. The relevant ranks write native state, or all ranks participate in Distributed Checkpoint writes.
3. The next barrier puts the publication point after writers have completed. Rank 0 writes and syncs `commit.json` inside staging. It syncs the staging directory, renames it to `step-XXXXXXXX` on the same filesystem, and syncs the parent directory.
4. The last barrier returns control to all workers after publication. The saved RNG is restored in memory so the checkpoint operation itself leaves the continued RNG stream in the state it captured.

[Implementation in `minitrain/checkpoint.py`, lines 12–15](../minitrain/checkpoint.py#L12-L15)

```python
def latest(directory):
    candidates = sorted(directory.glob("step-[0-9]" + "[0-9]" * 7))
    complete = [p for p in candidates if (p / "commit.json").is_file()]
    return complete[-1] if complete else None
```

`latest()` selects the last lexicographically sorted eight-digit step directory with a commit marker. Fixed zero padding gives numeric order for the supported range. A partial staging directory has a different name and is outside the result set. The file lock in `train.main` serializes job writers in the same run directory. The protocol gives atomic visibility of committed directories on the project's shared filesystem. The durability assumptions depend on the filesystem and its `fsync` and rename semantics. A production object store would need its own manifest and commit strategy. This code assumes trusted, intact checkpoints. `latest()` tests marker existence, while the subsequent load validates config and reads the required data. Recovery from payload corruption would need integrity checking and selection of an older verified commit.

### 12.3 Load and deliberate worker-count migration

[Implementation in `minitrain/checkpoint.py`, lines 91–119](../minitrain/checkpoint.py#L91-L119)

```python
def load(path, signature, runner, optimizer, scaler, *, allow_fsdp_reshard=False):
    env, mode = runner.env, runner.mode
    info = json.loads((path / "commit.json").read_text(encoding="utf-8"))
    previous = info["signature"]
    changed = previous != signature
    can_reshard = (allow_fsdp_reshard and mode == "fsdp" and signature["model"]["dropout"] == 0
                   and {previous["world_size"], env.world} == {2, 4}
                   and {**previous, "world_size": env.world} == signature)
    if info["format"] != 1 or (changed and not can_reshard):
        raise ValueError("Checkpoint is incompatible with this run's model, data, schedule or topology")

    if mode in ("fsdp", "tp", "hybrid"):
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

        model, optim = get_state_dict(runner.module, optimizer)
        state = {"model": model, "optimizer": optim}
        dcp.load(state, checkpoint_id=path / "shards")
        set_state_dict(runner.module, optimizer,
                       model_state_dict=state["model"], optim_state_dict=state["optimizer"])
    else:
        rank = env.rank if mode == "pp" else 0
        state = load_file(path / f"rank-{rank:02d}.pt")
        runner.module.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
    if not changed:
        restore_rng(load_file(path / f"rng-{env.rank:02d}.pt"), env)
    return info["completed_updates"], previous["world_size"] if changed else None
```

The normal path expects the exact signature. DDP and PP load the appropriate `.pt` file. `map_location="cpu"` gives the load a device-independent staging point. The `.pt` loader uses `weights_only=True` and then explicitly copies the state into built module and optimizer objects. In a sharded mode, the target model and optimizer are created with the desired layout. `get_state_dict` supplies the receiving tensor structures. `dcp.load` fills them from the checkpoint, and `set_state_dict` installs them. The stable parameter names and global tensor descriptions make a topology migration possible. [PyTorch Distributed Checkpoint](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)

`--reshard-fsdp` is an explicit branch with a narrow contract. The source and destination are both FSDP2. The worker counts are two and four in either order. The checkpoint is named explicitly, the output is a fresh directory, dropout is zero, and the remaining signature fields match. The new group accepts its newly seeded per-rank RNG since physical rank-local streams have changed. With dropout disabled, the tested training path has no dropout draws to align. The same update index reconstructs the same global block list even though a different set of ranks divides the work. Distributed sum order can change, so this test uses a numerical tolerance for reference comparison. The verified maximum weight errors were `1.49e−08` for 2→4 and `3.31e−08` for 4→2. AdamW state matched within tolerance in both directions. The hybrid same-layout resume reproduced the fixture weights exactly. [Verification data](../results/hybrid/verification.json)

An explicit reshard from a checkpoint at update 12 should resume with the original configured `--steps` and warmup. After it commits a checkpoint with the new worker count, the usual `--resume latest` is appropriate for future same-layout restarts. A general migration across arbitrary TP/PP axes or stochastic duplicate streams is a separate design problem. The demonstrated migration is FSDP2 world-size change with matching logical configuration.

### 12.4 Recovery from a real worker exit

[Implementation in `minitrain/train.py`, lines 287–298](../minitrain/train.py#L287-L298)

```python
            rate = learning_rate(index, args.steps, args.warmup, args.learning_rate, args.min_lr_ratio)
            loss, norm, overflow = train_update(runner, optim, scaler, train_set, training_order.step(index), rate)
            window_loss += loss
            skipped += int(overflow)
            completed = index + 1
            if profiler:
                profiler.step()
            if completed == args.test_crash_at and journal.attempt == 0:
                journal.write("crash_injected", step=completed, rank=1)
                env.barrier()
                if env.rank == 1:
                    os.kill(os.getpid(), signal.SIGKILL)
```

The fault test uses a controlled failure in this trainer's own worker group. It commits after update 4, lets updates 5 and 6 run, then has rank 1 exit with `SIGKILL` after the crash event is recorded. The barrier puts all ranks through the decision point. `journal.attempt == 0` limits failure injection to the original attempt. With one allowed launcher restart, the agent replaces the entire group. The new group uses the fresh store prefix and `--resume auto` to discover update 4. Updates 5 and 6 are replayed in the right global input order. By update 9, the weights match the uninterrupted reference. [PyTorch elastic worker failure model](https://docs.pytorch.org/docs/stable/elastic/run.html#failure-modes)

[Implementation in `tools/verify.py`, lines 133–143](../tools/verify.py#L133-L143)

```python
    if args.crash_only or (not args.skip_crash and not args.reshard_only):
        plain = execute("crash-reference", 2, "ddp", 9, "--checkpoint-every", "4")
        recovered = execute("crash-recovered", 2, "ddp", 9, "--checkpoint-every", "4",
                            "--resume", "auto", "--test-crash-at", "6", elastic=True)
        events = [json.loads(line) for line in (recovered / "metrics.jsonl").read_text().splitlines()]
        restart = next(event for event in events if event["event"] == "start" and event["attempt"] == 1)
        failed_at = next(event for event in events if event["event"] == "crash_injected")
        assert restart["step"] == 4 and failed_at["step"] == 6
        report["crash_drill"] = {"failed_after_update": 6, "restored_update": 4, "replayed_updates": 2,
                                 "recovery_seconds": restart["unix_time"] - failed_at["unix_time"],
                                 "max_abs_difference": verify_state(plain, recovered)}
```

Recovery time is `new attempt start event unix_time − crash event unix_time`. The journal writes `start` after the replacement group is initialized and has loaded its checkpoint. This interval includes launcher detection, process startup, rendezvous, group initialization, and checkpoint load. Replay happens afterward. The v2 regression measured about 5.36 seconds to that restored-start point, then replayed two attempted updates. File I/O latency is a component of this measurement, and the complete interval is the useful operational result. The two failed early experiments traced to replacement workers encountering stale bootstrap information. Namespacing keys by elastic attempt fixed that problem in the tested server environment. [Four-GPU verification and regression](../results/hybrid/RESULTS.md)

### 12.5 Stop paths and journal interpretation

[Implementation in `minitrain/train.py`, lines 300–337](../minitrain/train.py#L300-L337)

```python
            final = completed == end
            checkpoint_due = not benchmark and completed % args.checkpoint_every == 0
            eval_due = not benchmark and completed % args.eval_every == 0
            report = final or (not benchmark and (checkpoint_due or eval_due or completed % args.log_every == 0))
            if not report:
                continue
            env.synchronize()
            time_spent = torch.tensor(time.monotonic() - window_start, device=env.device)
            seconds = float(env.reduce(time_spent, dist.ReduceOp.MAX))
            updates = completed - window_step
            mean_loss = float(env.reduce(window_loss)) / (runner.dp_size * updates)
            grad_norm = float(norm)
            journal.write("benchmark" if benchmark else "train", step=completed, updates=updates,
                          tokens=updates * batch_tokens, tokens_seen=completed * batch_tokens,
                          loss=mean_loss, grad_norm=grad_norm if math.isfinite(grad_norm) else None,
                          lr=rate, skipped_updates=skipped, loss_scale=scaler.get_scale(),
                          tokens_per_second=updates * batch_tokens / seconds, seconds_per_step=seconds / updates,
                          memory_bytes=memory_by_rank(runner, optim))
            timed_out = args.wall_minutes and time.monotonic() - start >= 60 * args.wall_minutes
            stop = bool(int(env.reduce(torch.tensor(int(bool(signaled or timed_out)), device=env.device),
                                       dist.ReduceOp.MAX)))
            if not benchmark and (eval_due or final or stop):
                evaluate(runner, valid_set, validation_order, scaler, args, journal, completed)
            if not benchmark and (checkpoint_due or final or stop):
                before = time.monotonic()
                target = checkpoint.save(args.output, completed, spec, runner, optim, scaler)
                journal.write("checkpoint", step=completed, path=str(target), seconds=time.monotonic() - before)
            if final or stop:
                reason = "requested stop or wall budget" if stop or end < args.steps else "planned updates complete"
                break
            window_loss.zero_()
            skipped = 0
            env.synchronize()
            window_start, window_step = time.monotonic(), completed

    if args.emit_weights:
        checkpoint.save_portable_model(args.output / "weights.pt", runner)
    journal.write("end", step=completed, reason=reason, seconds=time.monotonic() - start)
```

Reports occur at configured logging, validation, checkpoint, and final boundaries. A signal handler sets a local boolean for `SIGUSR1`. At a reporting boundary an all-reduce with `MAX` lets any signaled or timed-out rank request a coordinated stop. The group validates and publishes the last completed checkpoint before exiting the loop. This differs operationally from the crash injection, which tests a sudden worker loss and requires rollback to the previous published checkpoint. After stopping or finishing, `--emit-weights` can gather a portable weight snapshot for test comparison. `metrics.jsonl` can contain events from multiple attempts. Use both `attempt` and `step` to reconstruct the chronology. Step numbers can repeat after replay, which is expected.

## 13. Evaluation and autoregressive generation

[Implementation in `minitrain/train.py`, lines 185–193](../minitrain/train.py#L185-L193)

```python
@torch.no_grad()
def evaluate(runner, tokens, order, scaler, args, journal, completed):
    count = min(args.eval_batches, order.steps_per_epoch)
    total = torch.zeros((), device=runner.env.device)
    for step in range(count):
        total += runner.batch_step(order.step(step), tokens, scaler, training=False)
    loss = float(runner.env.reduce(total)) / (runner.dp_size * count)
    journal.write("validation", step=completed, loss=loss, perplexity=math.exp(loss) if loss < 709 else None,
                  tokens=count * args.global_batch * args.sequence_length)
```

Validation runs under `@torch.no_grad()` and processes the first `min(eval_batches, complete_validation_steps)` global batches in the deterministic validation order. `batch_step(..., training=False)` toggles model evaluation behavior. Since every included batch has the same number of target positions, averaging mean batches gives a mean per token. First sum the appropriate local losses across the worker world, then divide by the number of unique data replicas and validation batches. The PP path gives only the final stage nonzero loss. TP gives only its leader nonzero contribution. Hybrid gives one nonzero contribution per TP row. `perplexity=exp(loss)` turns mean cross-entropy in nats into a geometric mean inverse probability. The guard avoids formatting an exponent that would overflow.

The real run's validation cross-entropy moved from 8.371 to 4.397, and perplexity from 4,320.1 to 81.2 on the same 262,144 target positions. A uniformly distributed 4,096-entry vocabulary has cross-entropy `ln(4096)≈8.318`, a useful comparison for the initial random model. A post-training score that falls on the same held-out set is evidence of learning under this setup. Perplexity comparability depends on the corpus, tokenizer, and averaging definition. Generated passages are qualitative evidence and the saved samples include grammar and coherence errors. [Run results](../results/RESULTS.md) · [Saved generations](../results/generations.txt)

[Implementation in `minitrain/sample.py`, lines 30–57](../minitrain/sample.py#L30-L57)

```python
    spec = json.loads((args.checkpoint / "commit.json").read_text(encoding="utf-8"))["signature"]
    if spec["parallel"] != "ddp":
        parser.error("Sampling expects a DDP checkpoint")
    manifest, digest = read_manifest(args.data)
    if digest != spec["data_sha256"]:
        parser.error("The data and tokenizer must match the training checkpoint")
    config = ModelConfig(**spec["model"])
    tokenizer = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    device = torch.device(args.device)
    model = Transformer(config).to(device).eval()
    model.load_state_dict(load_file(args.checkpoint / "rank-00.pt")["model"])
    random = torch.Generator(device=device).manual_seed(args.seed)

    eos = manifest["eos_id"]
    ids = tokenizer.encode(args.prompt, add_special_tokens=False).ids or [eos]
    for _ in range(args.new_tokens):
        context = torch.tensor([ids[-config.sequence_length:]], device=device)
        logits = model(context, last_token_only=True)[0, 0]
        if args.temperature == 0:
            token = int(logits.argmax())
        else:
            values, choices = logits.topk(min(args.top_k, config.vocab_size))
            index = torch.multinomial((values / args.temperature).softmax(dim=0), 1, generator=random)
            token = int(choices[index].item())
        if token == eos:
            break
        ids.append(token)
    print(tokenizer.decode(ids))
```

Sampling rebuilds `ModelConfig` from the commit, reads the matching tokenizer, loads rank 0's DDP model weights, and runs the model in eval and inference mode. `ids[-context_length:]` gives a rolling window. At each iteration the model uses the last position's logits to choose one new token. Temperature zero uses argmax. For positive temperature, top-k filters vocabulary candidates, temperature rescales the retained logits, then a seeded `torch.Generator` feeds multinomial sampling. The sampled index refers to the top-k subset and is mapped back to the original vocabulary ID. EOS ends generation. The call recomputes transformer activations for the current context at each step. The `last_token_only` path is a vocabulary-head optimization. An inference engine that caches K/V vectors per layer would address the remaining redundant attention and projection work.

```bash
"$PYTHON_BIN" -m minitrain.sample --data data/gutenberg \
  --checkpoint runs/gutenberg-ddp/step-00000368 \
  --prompt 'Once upon a time, in a forest far from the kingdom,' \
  --new-tokens 90 --seed 17
```

## 14. Correctness tests worth explaining line by line

[Implementation in `tools/verify.py`, lines 17–30](../tools/verify.py#L17-L30)

```python
def local_tests():
    torch.manual_seed(2)
    model = Transformer(ModelConfig(128, 16, 2, 48, 4, 96)).eval()
    original = torch.randint(128, (2, 16))
    changed = original.clone()
    changed[:, 9:] = (changed[:, 9:] + 1) % 128
    torch.testing.assert_close(model(original)[:, :9], model(changed)[:, :9])
    ordering = BatchOrder(100, 8, 17)
    first_epoch = np.concatenate([ordering.step(i) for i in range(ordering.steps_per_epoch)])
    assert len(np.unique(first_epoch)) == 96
    batches = ordering.step(14)
    np.testing.assert_array_equal(batches, BatchOrder(100, 8, 17).step(14))
    rank0, rank1 = (rank_batches(batches, 2, rank, 2) for rank in range(2))
    np.testing.assert_array_equal(np.stack((rank0, rank1), axis=1).ravel(), batches)
```

The causal test alters the suffix and compares earlier logits. If any earlier positions change beyond tolerance, the attention computation may have future-token leakage. Equal prefix logits demonstrate the expected behavior of the full decoder in this test. The batch test checks that the first epoch uses the expected number of unique blocks after truncating its incomplete tail. It replays a later update from a fresh `BatchOrder`, then checks that concatenating rank microbatches in their interleaved order reconstructs the global slice.

[Implementation in `tools/verify.py`, lines 120–131](../tools/verify.py#L120-L131)

```python
    report = {"causality_and_batch_order": "passed", "update_max_abs_difference": {}, "resume_max_abs_difference": {}}
    if not args.crash_only and not args.reshard_only:
        clipping = ("--grad-clip", "0.05") if args.workers == 4 else ()
        reference = execute("reference", 1, "ddp", 1, *clipping)
        for mode in modes:
            compared = execute(f"{mode}-update", args.workers, mode, 1, *clipping)
            report["update_max_abs_difference"][mode] = compare_weights(reference, compared, update=True)
            precision = ("--precision", "fp16", "--dropout", "0.1") if mode == "ddp" else ()
            straight = execute(f"{mode}-straight", args.workers, mode, 5, *precision, *clipping)
            execute(f"{mode}-resumed", args.workers, mode, 5, *precision, *clipping, "--stop-after", "2")
            resumed = execute(f"{mode}-resumed", args.workers, mode, 5, *precision, *clipping, "--resume", "latest")
            report["resume_max_abs_difference"][mode] = verify_state(straight, resumed)
```

The single-GPU reference uses the same model configuration, input and schedule as each distributed case. Comparing weights after one optimizer step catches gradient averaging, batch placement, sharding, and clipping bugs that a falling loss can hide. The four-worker comparison uses a small clipping threshold to exercise cross-shard norm accounting. For continuation, the harness separately trains five updates and trains two plus three updates from a checkpoint. Both segments retain the five-update schedule. It then compares their model state, optimizer state, format/signature metadata, and RNG. For DDP the recovery run also has FP16 and dropout enabled. TP, pure FSDP2, and hybrid showed exactly equal same-layout weights in the four-GPU fixture. Four-GPU DDP differed by about `1.86e−09` and passed its tolerance. Two-worker PP passed the regression with equal weights.

[Implementation in `tools/verify.py`, lines 55–59](../tools/verify.py#L55-L59)

```python
def compare_weights(left, right, *, update=False):
    first, second = (load_file(path / "weights.pt") for path in (left, right))
    atol, rtol = (5e-6, 5e-4) if update else (1e-7, 1e-6)
    torch.testing.assert_close(first, second, atol=atol, rtol=rtol)
    return max(float((first[name] - second[name]).abs().max()) for name in first)
```

For a controlled numerical test, report the exact tolerance and the largest measured error. The one-update comparison allows `atol=5e−6` and `rtol=5e−4`. The same-layout resume weight comparison uses `atol=1e−7` and `rtol=1e−6`. An absolute maximum alone helps summarize. The tensor-wise tolerance checks the full comparison. The fixture's largest first-step discrepancy across the four-worker modes was about `1.07e−06` in TP. Hybrid was about `8.01e−07`. These figures qualify the equivalence claim and keep bitwise equality separate from tolerance-based equivalence. [Verification data](../results/hybrid/verification.json)

[Implementation in `tools/verify.py`, lines 145–162](../tools/verify.py#L145-L162)

```python
    if args.reshard_only or (args.workers == 4 and "fsdp" in modes and not args.crash_only):
        report["fsdp_reshard"] = {}
        for old, new in ((2, 4), (4, 2)):
            tag = f"{old}-to-{new}"
            reference = execute(f"reshard-{tag}-reference", new, "fsdp", 5, "--grad-clip", "0.05")
            source = execute(f"reshard-{tag}-source", old, "fsdp", 5, "--grad-clip", "0.05", "--stop-after", "2")
            resumed = execute(f"reshard-{tag}-resumed", new, "fsdp", 5, "--grad-clip", "0.05",
                              "--resume", str(latest(source)), "--reshard-fsdp")
            distance = compare_weights(reference, resumed, update=True)
            expected = checkpoint_state(reference)["sharded"]
            actual = checkpoint_state(resumed)["sharded"]
            compare_state(expected, actual, atol=5e-6, rtol=5e-4)
            events = (json.loads(row) for row in (resumed / "metrics.jsonl").read_text().splitlines())
            start = next(row for row in events if row["event"] == "start")
            assert start["step"] == 2 and start["resharded_from_workers"] == old
            report["fsdp_reshard"][tag] = {"restored_update": start["step"],
                                            "largest_weight_difference": distance,
                                            "optimizer_state": "within tolerance"}
```

For cross-layout FSDP2 migration the reference uses the target worker count from the beginning. The source executes two updates on the other worker count. The harness resumes it through update five and checks the canonical model and optimizer state against the target-count reference. It also checks the `start` event to prove that it restored update 2 and recognized the source worker count. That last check would catch a fresh run that happens to reach similar final weights. Canonical export through Distributed Checkpoint gathers sharded state for verification. The small fixture makes this cost affordable. Production training can typically retain sharded state and run separate, lighter correctness probes.

## 15. Measure throughput, peak memory, and overlap

### 15.1 The timing boundary is part of the result

[Implementation in `minitrain/train.py`, lines 277–291](../minitrain/train.py#L277-L291)

```python
    with make_profiler(args, env) as profiler:
        for index in range(completed, end):
            if benchmark and index == args.benchmark_warmup:
                env.synchronize()
                env.barrier()
                if env.device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(env.device)
                window_start, window_step = time.monotonic(), index
                window_loss.zero_()
                skipped = 0
            rate = learning_rate(index, args.steps, args.warmup, args.learning_rate, args.min_lr_ratio)
            loss, norm, overflow = train_update(runner, optim, scaler, train_set, training_order.step(index), rate)
            window_loss += loss
            skipped += int(overflow)
            completed = index + 1
```

GPU execution is asynchronous with respect to Python. Measuring how quickly Python returns from launching a kernel can miss the kernel's actual execution. The benchmark performs warmup steps, synchronizes the device and group at the transition, resets the CUDA allocation peak, and begins the measurement window. At the end the device synchronizes again. Each rank computes its elapsed time and the code uses the maximum, because a distributed update is gated by the slowest participant. The throughput numerator is the number of update attempts in the measured window times the fixed unique targets per attempt. Group startup, evaluation, and checkpoint writes sit outside the timed benchmark window. Train-step compute, input transfer, backward, communication, and optimizer work remain inside. Separate measurement runs enable profiling so trace export and instrumentation overhead stay outside throughput numbers.

[Implementation in `minitrain/train.py`, lines 300–317](../minitrain/train.py#L300-L317)

```python
            final = completed == end
            checkpoint_due = not benchmark and completed % args.checkpoint_every == 0
            eval_due = not benchmark and completed % args.eval_every == 0
            report = final or (not benchmark and (checkpoint_due or eval_due or completed % args.log_every == 0))
            if not report:
                continue
            env.synchronize()
            time_spent = torch.tensor(time.monotonic() - window_start, device=env.device)
            seconds = float(env.reduce(time_spent, dist.ReduceOp.MAX))
            updates = completed - window_step
            mean_loss = float(env.reduce(window_loss)) / (runner.dp_size * updates)
            grad_norm = float(norm)
            journal.write("benchmark" if benchmark else "train", step=completed, updates=updates,
                          tokens=updates * batch_tokens, tokens_seen=completed * batch_tokens,
                          loss=mean_loss, grad_norm=grad_norm if math.isfinite(grad_norm) else None,
                          lr=rate, skipped_updates=skipped, loss_scale=scaler.get_scale(),
                          tokens_per_second=updates * batch_tokens / seconds, seconds_per_step=seconds / updates,
                          memory_bytes=memory_by_rank(runner, optim))
```

This reporting code also logs `skipped_updates`. Work is still counted if an FP16 attempt skips AdamW, so a fair speed comparison needs both throughput and numerical success. The tests use fixed windows and the same global batch. A performance result always needs its axes: model geometry, context length, total batch, local microbatch, dtype, GPU count, topology, warmup, number of repeats, and what the timed window includes. The `Journal` lines encode that information through `start` and per-window entries. A training report combines the speed with validation and observed skip counts.

[Implementation in `tools/benchmark.py`, lines 72–77](../tools/benchmark.py#L72-L77)

```python
def summarize(runs):
    return {"parameters": runs[0]["parameters"], "dataset": runs[0]["dataset"],
            "tokens_per_second": statistics.median(run["tokens_per_second"] for run in runs),
            "seconds_per_step": statistics.median(run["seconds_per_step"] for run in runs),
            "peak_allocated_bytes": max(memory["peak_allocated"] for run in runs for memory in run["memory_bytes"]),
            "runs": runs}
```

The repeat aggregator reports median throughput, median time per step, and the largest peak allocated memory across ranks and repeats. The raw measurements remain in the report. With two repeats, the median is their mean. An apparent 2–3% difference near overlapping repeat ranges deserves a conditional interpretation. Report individual repeats or extend the run count when deciding whether a small improvement is stable. [Matched runs and repeat ranges](../results/hybrid/RESULTS.md)

### 15.2 Resident tensors and allocator observations

[Implementation in `minitrain/train.py`, lines 161–182](../minitrain/train.py#L161-L182)

```python
def local_bytes(tensor):
    tensor = tensor.to_local() if isinstance(tensor, DTensor) else tensor
    return tensor.numel() * tensor.element_size()


def memory_by_rank(runner, optimizer):
    env = runner.env
    parameters = list(runner.module.parameters())
    values = torch.tensor([
        torch.cuda.max_memory_allocated(env.device) if env.device.type == "cuda" else 0,
        sum(local_bytes(p) for p in parameters),
        sum(local_bytes(p.grad) for p in parameters if p.grad is not None),
        sum(local_bytes(value) for state in optimizer.state.values() for value in state.values()
            if isinstance(value, torch.Tensor) and value.device.type == env.device.type),
    ], device=env.device, dtype=torch.int64)
    collected = [torch.empty_like(values) for _ in range(env.world)]
    if env.world > 1:
        dist.all_gather(collected, values)
    else:
        collected[0] = values
    keys = ("peak_allocated", "parameters", "gradients", "optimizer_state")
    return [dict(zip(keys, value.tolist())) for value in collected]
```

`local_bytes` first takes a local view of a `DTensor`. Using a distributed tensor's global `numel()` would overcount persistent storage on a sharded device. `memory_by_rank` collects peak allocation, parameter bytes, gradient bytes, and optimizer tensor bytes for every rank. Optimizer values on the selected device type contribute. CUDA scalar step counters or host metadata outside the GPU tensor path have a different footprint. The sum of logical component bytes is an accounting view. For DDP the bucket-as-view setting matters when asking whether counts refer to distinct allocations. The CUDA allocated peak counts live tensors through PyTorch's allocator. Reserved allocator memory and the total shown by `nvidia-smi` can also contain cached blocks, context, communication library buffers, or another process. These are different questions with different tools. [PyTorch CUDA memory management](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management)

### 15.3 Profiler timeline and the overlap calculation

[Implementation in `minitrain/train.py`, lines 148–158](../minitrain/train.py#L148-L158)

```python
def make_profiler(args, env):
    if not args.profile:
        return nullcontext(None)
    from torch import profiler

    activities = [profiler.ProfilerActivity.CPU]
    if env.device.type == "cuda" and profiler.ProfilerActivity.CUDA in profiler.supported_activities():
        activities.append(profiler.ProfilerActivity.CUDA)
    return profiler.profile(activities=activities, schedule=profiler.schedule(wait=1, warmup=2, active=3),
                            on_trace_ready=lambda trace: trace.export_chrome_trace(
                                str(args.output / f"trace-rank-{env.rank}.json")))
```

The profiler always requests CPU events and adds CUDA activities when supported. The schedule waits one step, warms up for two steps, and captures three active steps. The separate profiling tool uses six steps and writes one Chrome trace per rank for opening in Perfetto. `record_function` labels forward, backward, optimizer work, and pipeline phases in the CPU timeline. CUDA events let you examine queued operations and kernels relative to those labels. When collecting a trace using a longer custom run, the fixed `trace-rank-N.json` filename can be reused across cycles. Use the six-step profiling configuration to match the saved evidence.

[Implementation in `tools/trace_summary.py`, lines 33–53](../tools/trace_summary.py#L33-L53)

```python
def summary(path):
    trace = json.loads(path.read_text(encoding="utf-8"))
    compute, comm = [], []
    collectives = Counter()
    for event in trace["traceEvents"]:
        if event.get("cat") != "kernel" or "dur" not in event:
            continue
        name = event["name"].casefold()
        interval = (event["ts"], event["ts"] + event["dur"])
        if "nccl" in name:
            comm.append(interval)
            kind = next((key for key in ("allreduce", "allgather", "reducescatter", "sendrecv") if key in name), "other")
            collectives[kind] += 1
        else:
            compute.append(interval)
    compute, comm = union(compute), union(comm)
    total_comm = sum(end - start for start, end in comm)
    return {"gpu_kernels_present": bool(compute or comm), "collective_kernel_counts": dict(collectives),
            "communication_ms": total_comm / 1000,
            "overlap_ms": intersection(compute, comm) / 1000,
            "overlap_fraction": intersection(compute, comm) / total_comm if total_comm else None}
```

The trace summarizer classifies CUDA kernel events whose names include `nccl` as communication. It uses names to distinguish all-reduce, all-gather, reduce-scatter, and send/receive where possible. Non-NCCL GPU kernels provide an approximate compute lane that can include other framework GPU work. It unions intervals per lane before taking intersections. For example, two communication kernels spanning `[0,4]` and `[2,6]` occupy six units of union time. If compute occupies `[3,5]`, the intersection has length two and the overlap fraction is `2/6`. Counting both communication durations without merging would double-count time. When reading the table, the fraction is the share of identified communication time overlapping another kernel on that rank. It is neither a cross-rank utilization measure nor a measure of how many bytes the link moved. Use collective sizes, rank grouping, and stream dependencies for stronger causal conclusions.

Rank 0 in the hybrid trace recorded 2,028 all-reduce, 600 all-gather, and 315 reduce-scatter kernels in the active window. The identified communication time overlapped other GPU kernels for 15.2% of its duration. That trace was collected in a separate run on physical GPUs 2, 4, 5, and 6. Read the illustrated excerpt as a short example of both communication axes. An all-reduce lane can include TP and trainer-wide reductions. To identify the group for a specific event, correlate its placement with additional per-group instrumentation. [Annotated hybrid trace](../results/hybrid/hybrid-trace.png) · [PyTorch Profiler](https://docs.pytorch.org/docs/stable/profiler.html)

## 16. Read the experiments as engineering decisions

### 16.1 Scaling from two to four GPUs

The 91.2M run held the corpus, model, dtype, 16,384 targets per update, and local microbatch of four sequences steady. It used same-switch Tesla T4s, four warmup updates, ten timed updates, and two repetitions per layout. The two-worker baselines used the first two selected GPUs. The observed medians and peak memory were:

| Layout | Median tokens/s | Peak allocated GiB per GPU |
| --- | ---: | ---: |
| DDP on two GPUs | 11,570 | 2.54 |
| FSDP2 on two GPUs | 9,659 | 1.58 |
| DDP on four GPUs | 22,354 | 2.54 |
| FSDP2 on four GPUs | 18,956 | 1.23 |
| FSDP2 × TP on four GPUs | 10,948 | 0.96 |

Strong scaling fixes the global work and changes resources. From two to four GPUs, DDP speedup is `22,354/11,570≈1.93` and efficiency relative to doubling is about 96.6%. For FSDP2, the analogous speedup is about 1.96 and efficiency about 98.1%. Weak scaling would hold local work steady as workers increase, raising global batch or target count. If you change the global batch, you also change optimization dynamics. A follow-up study can explicitly choose whether the goal is fixed-work throughput or time to a target validation loss. [Matched run table and chart](../results/hybrid/RESULTS.md)

DDP was the throughput choice for the 91M shape on this hardware. Hybrid had the smallest allocated peak. It reached about 58% of FSDP2-4 throughput, with 0.96 versus 1.23 GiB peak. The design pushes additional communication into individual layers and operates two logical data replicas instead of four. These differences give plausible mechanisms. The timing and memory table establishes the observed tradeoff. A measured per-group critical path would be needed to attribute an exact percentage of the throughput loss to any one collective or link.

### 16.2 Accumulation, precision, and recomputation ablations

In the original 13.8M two-GPU experiment, two-GPU DDP gave 1.93× the single-GPU FP32 throughput and 1.81× the single-GPU FP16 throughput. On two GPUs, FP16 gave approximately 2.19× the FP32 throughput. Delaying gradient synchronization improved FP16 throughput from roughly 133.7k to 151.3k tokens/s, at the same global batch. Turning on activation recomputation reduced the allocated peak from 0.65 to 0.40 GiB, with throughput about 73% of the baseline. These numbers are useful as a set: lower precision, lower synchronization frequency, and recomputation act on different costs. The tool records the full case settings so you can explain why each pair is a fair comparison. [Two-GPU ablation table](../results/RESULTS.md)

### 16.3 Fit a larger model shape and handle a driver failure

[Implementation in `tools/scale_study.py`, lines 46–69](../tools/scale_study.py#L46-L69)

```python
def measure_capacity(data, output, mode, devices):
    attempts = []
    candidates = (32, 16, 8, 4, 2, 1) if mode == "hybrid" else (16, 8, 4, 2, 1)
    for batch in candidates:
        idle(devices)
        tag = next_run(output, f"capacity-{mode}-b{batch}")
        try:
            run = run_configuration(data, tag, 4, mode, (*CAPACITY, "--micro-batch", str(batch)),
                                    warmup=1, timed=2)
        except TrainingRunError as error:
            log = error.console.read_text(encoding="utf-8", errors="replace")
            if "CUDA out of memory" in log or "torch.OutOfMemoryError" in log:
                status = "cuda_oom"
            elif ("undefined symbol: nvmlDeviceGetNvLinkRemoteDeviceType" in log
                  and (tag / "metrics.jsonl").is_file()):
                # Older drivers can fail during PyTorch's OOM diagnostics.
                status = "nvml_allocator_error"
            else:
                raise
            attempts.append({"microbatch": batch, "status": status})
            continue
        attempts.append({"microbatch": batch, "status": "fit", "measurement": run})
        break
    return attempts
```

The 213,943,296-parameter probe fixed a context length of 768 and a global batch of 64 sequences, or 49,152 tokens per update. It tested the largest legal power-of-two local microbatch and halved after a memory-related failure. Each successful case had to complete one warmup and two measured updates. Four-rank DDP and FSDP2 have four data replicas, so the largest legal local batch is 16. The hybrid has two replicas, so 32 is the top candidate. DDP and FSDP2 successfully fit eight. Hybrid successfully fit 16 per TP pair. This doubles the tested per-replica microbatch with the same 64 global examples. At the fitting configurations, DDP and FSDP2 have `4×8=32` unique sequences per microstep globally, and the hybrid also has `2×16=32`.

The larger unsuccessful candidates returned a legacy NVML missing-symbol diagnostic while PyTorch was reporting a failing allocation. The probe records `nvml_allocator_error` separately from a direct CUDA OOM and keeps the console log. General exceptions are re-raised. All fit modes were measured on the same selected four-device set for that capacity phase. The tested result speaks to these context, batch-shape, dtype, and hardware constraints. The search only identifies the largest successful size in its legal power-of-two grid, so an intermediate size outside the grid could behave differently under another global batch. [Capacity measurements and driver evidence](../results/hybrid/RESULTS.md)

### 16.4 Resume a study when a shared GPU becomes busy

[Implementation in `tools/scale_study.py`, lines 94–123](../tools/scale_study.py#L94-L123)

```python
def study(args, devices):
    path = args.output / "scale-study.json"
    digest = hashlib.sha256((args.data / "manifest.json").read_bytes()).hexdigest()
    if args.resume_study:
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["visible_devices"] != devices or report["data_sha256"] != digest:
            raise ValueError("Resume requires the original physical GPU order and packed dataset")
    else:
        report = {"visible_devices": devices, "data_sha256": digest, "throughput": {}, "capacity": {}, "profiles": []}
        write_report(path, report)

    if args.phase in ("all", "throughput"):
        for workers, mode in LAYOUTS:
            case = f"{mode}-{workers}"
            if case in report["throughput"]:
                continue
            runs = []
            for repeat in (1, 2):
                idle(devices[:workers])
                runs.append(run_configuration(args.data, next_run(args.output, f"{case}-r{repeat}"), workers, mode,
                                              MATCHED, warmup=4, timed=10))
            report["throughput"][case] = summarize(runs)
            write_report(path, report)

    if args.phase in ("all", "capacity"):
        for mode in ("ddp", "fsdp", "hybrid"):
            if mode in report["capacity"]:
                continue
            report["capacity"][mode] = measure_capacity(args.data, args.output, mode, devices)
            write_report(path, report)
```

The study fingerprints `manifest.json` and stores the physical GPU order. A resumed file must match both. Successful throughput cases and capacity results are reused while unfinished cases can run again. Writes use a temporary file and replacement. The CLI acquires `.study.lock` to keep concurrent drivers from writing the same study. Fresh case directories and console logs preserve earlier attempts. GPU occupancy is checked before each launch. The short repeated check accounts for utilization telemetry lag after a previous process exits. This makes a real difference on a shared server, where a measurement can finish just before somebody else starts work on one of its devices. [Study invocation](../README.md)

## 17. Debugging drills and strong interview answers

### The loss is plausible but the four-rank update disagrees

Keep data and dtype fixed. First compare the canonical initial weights or their checksums. Print a small global block list and each logical replica's slices. For hybrid, assert that TP peers get the same list and data rows get disjoint lists. Compare unscaled gradients before clipping, and log the unique local squared-norm contribution. The changes in norm and optimizer update identify whether the issue is loss division, wrong communicator, duplicated shards, or a resume mismatch. Use `--deterministic` with a small sequence length. First-step equivalence sharply limits the number of places an error can enter.

### `torchrun` hangs and a rank is silent

Collect each child’s console and look for the first error or branch divergence. Group collectives need matching participation and order. Check that the pipeline stages agree about microbatch count, shape, dtype, and schedule. Check device visibility and logical rank mapping. During a restart, inspect `attempt` and `start` events and verify that the process group is using fresh bootstrap keys. A Python exception in one worker can leave peers waiting in a collective until the launcher terminates the group or the process-group timeout expires. [Trainer environment](../minitrain/parallel.py#L21-L57)

### A larger context crosses the memory boundary

Separate how much memory is persistently owned by parameters and AdamW from activations, logits, gradient buckets, and temporary gathers. Inspect per-rank maxima and the stage that owns the head. Test a smaller local microbatch with more accumulation at the same global batch. Compare activation recomputation and FSDP grouping as separate knobs. Capture the first allocator failure before secondary worker-group shutdown messages. On this server the distinctive NVML symbol error needed its own capacity classification. Compare fit on a fresh job with the same GPU set and visible memory. `nvidia-smi` total use and `torch.cuda.max_memory_allocated()` quantify different layers of the memory stack.

### A resumed run produces the wrong next update

Check that `commit.json` is present in the selected final directory and that the expected update count is restored. Read the `start` event. Compare the checkpoint signature with the requested run, then reconstruct `training_order.step(completed)`. Confirm the scheduler still has the same planned update count and learning rate. Compare weights, optimizer moments, AdamW counters, and FP16 scaler. For dropout follow the device-specific RNG sidecar. For FSDP2 worker-count migration, ensure the target constructs its new layout before DCP loads and compare across topologies at an explicit tolerance. [Checkpoint and compatibility logic](../minitrain/checkpoint.py#L91-L119)

### The benchmark improves when the kernel trace is removed

That is plausible because instrumentation and trace writing add overhead. Use ordinary runs for the throughput comparison, synchronize at warmup and window boundaries, record raw repeated trials, and collect isolated profile windows to explain behavior. Keep visibility and rank placement controlled. For a tiny batch, check CPU scheduling, Python loop overhead, host-to-device transfers, and launch gaps before attributing everything to GPU compute. For a larger model, compare forward and backward GEMM lanes with the timing and size of communication. [Benchmark and trace tools](../tools/benchmark.py)

### Which mode should a teammate start with?

Start with DDP when model, optimizer, and desired activations fit and throughput is the priority. Use the measured 91M DDP rate as the specific reference. Try FSDP2 when full training state is constraining memory and the next target can use more headroom. Add TP when per-layer compute or activations need partitioning, and measure its placement overhead. Use pipeline when whole layer ranges are a natural partition, then account for stage balance and bubbles. Hybrid is valuable when both sharded state and intra-layer partitioning are needed, with a measured increase in per-replica capacity on the 214M workload and a measured throughput cost on the 91M workload. These decisions depend on the next model shape and system topology.

## 18. Practical rehearsal and answer structure

### A 45-second project introduction

“I built a distributed PyTorch trainer for a small decoder-only language model. The pipeline starts at raw stories and ends at held-out loss, resumable checkpoints, and sampled continuations. The engine can place the same model under DDP, tensor parallelism, pipeline parallelism, FSDP2, and a four-GPU hybrid. I used one-update reference tests to catch placement and normalization bugs, including an active clipping test. I also killed a worker in a controlled run and verified that the restarted group replayed two updates and recovered the same weights. On the scaling workload, DDP was fastest, while the hybrid fit a larger per-replica microbatch on the memory-stress model.”

### A five-minute system walkthrough

1. Draw the packed corpus, one global block list, and a trainer rank. Show the one-position target shift and what makes the order reconstructible after a checkpoint.
2. Draw a decoder block. Write the residual dimensions and the Q/K/V layout. Explain why the vocabulary head has a distinct parameter matrix and why that helps pipeline ownership.
3. Draw the effective batch equation and mean gradient, then map the same batch to DDP and the 2×2 mesh. Label which groups see the same examples. Show where gradients are reduced and when a global norm counts replicas once.
4. Sketch the checkpoint staging directory and publication barriers. Distinguish a deliberate stop from abrupt worker failure. Show the update 4 → worker death at 6 → replay to 9 timeline.
5. Finish with one throughput number, one memory or capacity number, and one reproducibility condition. Use the recorded scope of a shared single server, T4s, small models, and matched batch measurements.

### Interview exercises you can run

| Exercise | Observation to predict | Evidence to read afterward |
| --- | --- | --- |
| Compute global and local batch sizes by hand for one and two DP replicas | The unique token count stays fixed and the number of accumulation microbatches changes | `start.parallel_shape` and `benchmark.tokens` in the logs |
| Compare DDP delayed reduction and synchronization every microbatch | Both follow the same effective objective and collective launch behavior differs | The FP16 sync ablation and CUDA trace |
| Run a controlled stop with a fixed five- or 32-step schedule | The first committed update becomes the resumed `start.step` and the next LR still follows the original schedule | `commit.json` and `metrics.jsonl` |
| Draw a 2×2 mesh using a different physical order | TP and FSDP group membership in logical ranks stays the same and physical links change | `nvidia-smi topo -m` plus the paired / interleaved measurements |
| Follow one layer's squared gradient norm under hybrid | Shards count once, while replicas all apply the same coefficient | `clip_gradients` and the four-rank one-update result |
| Compare PP GPipe and 1F1B at one global batch | Shifted activation lifetimes change peak memory | The relevant cases and exported timeline |

### Tested scope and useful extensions

Single-node T4 runs, fixed-length pretraining, local file-backed datasets, and update-boundary checkpointing define the evidence here. A production extension could add cross-node groups, explicit host data prefetch, broader storage-failure testing, asynchronous checkpoint I/O, token-weighted evaluation for ragged inputs, or full long-run model-quality evaluations. Each extension has a different proof obligation. Cross-node scaling needs more than a topology diagram. An asynchronous checkpoint needs a consistent staged state while computation continues. A new precision mode needs stability checks and synchronized overflow decisions. Begin with a controlled reference and add one measured change at a time.

## Source snapshot

Implementation excerpts are anchored to the server source snapshot identified by SHA-256 `6e69a552c1e424a9620fce7519c3d27bbc1114a9d092b5e01aba590558d8a4b0`. The fingerprint combines the verified Python and launcher file hashes in filename order. The [Q&A manual](INTERVIEW_QA.md) uses the same source snapshot.
