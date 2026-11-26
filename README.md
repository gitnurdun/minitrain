# MiniTrain

MiniTrain pretrains a decoder-only language model with PyTorch. One entry point supports DDP, tensor parallelism, pipeline parallelism, FSDP2, and a four-GPU 2×2 FSDP2 × TP layout. The model, dataset, and effective batch are shared across modes so the experiments can isolate where each one places data and training state.

## Project walkthroughs and results

- [Interview tutorial](docs/INTERVIEW_TUTORIAL.md) walks through the implementation and experiments.
- [Interview Q&A](docs/INTERVIEW_QA.md) has 110 questions with detailed answers and mock rounds.
- [Two-GPU results](results/RESULTS.md) report pretraining, correctness checks, and the first benchmarks.
- [Four-GPU study](results/hybrid/RESULTS.md) covers hybrid parallelism, checkpoint migration, and memory fit.

## Run on the server

From a terminal on the server, use the existing environment directly. The commands below use GPUs `0,1` as an example. Check `nvidia-smi` for an idle pair on the same PCIe switch before choosing the IDs.

```bash
cd "$HOME/minitrain"
export PYTHON_BIN="$HOME/miniconda3/envs/pytorch_env/bin/python"
export CUDA_VISIBLE_DEVICES=0,1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

The verified server runtime is Python 3.10, PyTorch `2.7.1+cu118`, PyArrow `25.0.1`, and Tokenizers `0.23.3`. NumPy is used for the memory-mapped token files. The server launch is single-node, with NCCL bootstrap on the loopback interface.

### Prepare data

Use the staged Gutenberg files on the server. The download command is available for machines with access to GitHub raw files. The source manifest records the exact Git blob checksum for each volume.

```bash
"$PYTHON_BIN" -m tools.fetch_gutenberg raw/gutenberg --verify-only

"$PYTHON_BIN" -m minitrain.prepare \
  --train raw/gutenberg/{503,641,2435,3282,5615}.txt \
  --valid raw/gutenberg/{6746,28096}.txt \
  --output data/gutenberg \
  --source gitenberg-lang-five-train-two-held-out
```

For TinyStories, pass the downloaded training and validation Parquet files to `minitrain.prepare` in the same way. For engine tests, generate a fixture with `python -m tools.fixture raw/fixture`, then prepare `raw/fixture/train.parquet` and `raw/fixture/valid.parquet` with `--source generated-engine-fixture`.

The preparation command fits BPE on training documents, appends an end-of-document token, and writes the train and validation streams as little-endian `uint16`. A manifest records tokenizer and stream hashes. The trainer derives batches from a seeded permutation of fixed-length blocks each epoch. The optimizer-update number is sufficient to reconstruct the data position on resume.

### Train, resume, and sample

```bash
bash tools/train_gutenberg.sh data/gutenberg runs/gutenberg-ddp
```

The script computes eight full epochs at 64 sequences × 256 tokens per update, uses FP16 autocast with dynamic loss scaling, and validates and checkpoints at each epoch. The same command resumes the most recent committed update. A 75-minute limit is checked at reporting boundaries.

Use the generic entry point for a short run in another mode. For TP, PP, or FSDP2, change `--parallel ddp` below. Use `--pipeline-schedule gpipe` to exercise the alternate PP schedule. Use a different output directory for each experiment.

```bash
"$PYTHON_BIN" -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m minitrain.train --data data/gutenberg --output runs/example-ddp \
  --parallel ddp --steps 32 --warmup 8 --resume auto
```

`--resume latest` requires a committed checkpoint in the output directory. To pause at an update boundary and preserve the learning-rate schedule, use `--stop-after N` on the first launch and omit it on resume. A running worker also supports `SIGUSR1` for a clean checkpoint at the next reporting boundary. `--help` lists model and trainer options.

```bash
"$PYTHON_BIN" -m minitrain.sample --data data/gutenberg \
  --checkpoint runs/gutenberg-ddp/step-00000368 \
  --prompt 'Once upon a time, in a forest far from the kingdom,' \
  --new-tokens 90 --seed 17
```

The sampler runs on CPU by default. It can use the bundled tokenizer and data manifest with a copied DDP checkpoint. It uses top-k sampling and stops at the end-of-document token.

### Run hybrid FSDP2 × TP

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 "$PYTHON_BIN" -m torch.distributed.run --standalone --nproc-per-node=4 \
  -m minitrain.train --data data/gutenberg --output runs/example-hybrid \
  --parallel hybrid --steps 32 --warmup 8 --resume auto
```

The 2×2 mesh uses TP within the physical pairs `(4,5)` and `(6,7)` and FSDP2 across `(4,6)` and `(5,7)` for that ordering. Both ranks in a TP pair consume identical examples. The two pairs consume disjoint batches, and the loss counts each pair once. The global clipping norm counts each gradient shard once, including weights replicated across the TP axis such as the output head.

Four-worker DDP, TP, and FSDP2 are also supported. Use a head count divisible by the TP degree for pure TP. Pipeline runs continue to use two workers.

### Resume FSDP2 with a different worker count

Start from a new run and checkpoint after 12 of the 32 scheduled updates. Then change the worker count and keep the same model, dataset, seeds, schedule, and global and microbatch sizes.

```bash
CUDA_VISIBLE_DEVICES=4,5 "$PYTHON_BIN" -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m minitrain.train --data data/gutenberg --output runs/fsdp-two \
  --parallel fsdp --steps 32 --warmup 8 --stop-after 12

CUDA_VISIBLE_DEVICES=4,5,6,7 "$PYTHON_BIN" -m torch.distributed.run --standalone --nproc-per-node=4 \
  -m minitrain.train --data data/gutenberg --output runs/fsdp-four \
  --parallel fsdp --steps 32 --warmup 8 --reshard-fsdp \
  --resume runs/fsdp-two/step-00000012
```

`--reshard-fsdp` accepts an explicit FSDP2 checkpoint with two or four workers and writes to a fresh output directory. It requires dropout to be zero. Distributed Checkpoint loads weights and AdamW state into the new shard layout. The next update keeps the same global batch order. After a new-layout checkpoint exists, use normal `--resume latest` for restarts on that layout.

## Verify and measure

```bash
"$PYTHON_BIN" -m tools.verify --data data/fixture --output runs/verification-rerun
"$PYTHON_BIN" -m tools.benchmark --data data/gutenberg --output runs/benchmarks-rerun
"$PYTHON_BIN" -m tools.trace_summary runs/benchmarks-rerun
```

The verification suite checks causal masking, batch placement, one-update agreement with a single-GPU run, full-state resume in all four modes, and automatic worker-crash recovery. The benchmark uses eight warmup and 24 timed updates per repetition for the main model, four warmup and ten timed updates for the memory preset, and two repetitions. Profiling uses separate launches. Per-rank JSON traces open in Perfetto.

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 "$PYTHON_BIN" -m tools.verify \
  --data data/fixture --output runs/verify-four --workers 4

CUDA_VISIBLE_DEVICES=4,5,6,7 "$PYTHON_BIN" -m tools.scale_study \
  --data data/gutenberg --output runs/scaling-rerun

CUDA_VISIBLE_DEVICES=0,1,4,5 "$PYTHON_BIN" -m tools.scale_study \
  --data data/gutenberg --output runs/placement-rerun --phase placement
```

The four-GPU study measures matched throughput, probes for the largest fitting power-of-two microbatch on a longer-context workload, and captures a hybrid trace. The capacity probe records CUDA OOM and the legacy-driver NVML diagnostic failure separately. If another job takes a GPU between cases, rerun with `--resume-study` and the same GPU order, output directory, and packed data to retain finished measurements. The `placement` phase compares two layouts using the same four GPUs. Order the original list as two same-switch pairs and confirm it with `nvidia-smi topo -m`. Read [the four-GPU results](results/hybrid/RESULTS.md) for the benchmark settings and outcomes.

## Where to read the code

- `model.py` defines the decoder and the layer ranges owned by pipeline stages.
- `data.py` covers contiguous token storage, the shifted targets, and per-rank views of a global batch.
- `parallel.py` covers who owns data and parameters, forward/backward execution, and gradient clipping across shards.
- `train.py` and `checkpoint.py` cover the update lifecycle, metrics, and restart state.

Read [the interview guide](INTERVIEW.md) alongside the measured results in the `results` directory.
