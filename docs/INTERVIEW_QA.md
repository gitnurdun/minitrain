# MiniTrain AI infrastructure interview Q&A manual

This manual prepares you to defend MiniTrain in a code review, a distributed training discussion, or a systems design interview. Read the question aloud, answer for 45–90 seconds, then use the written answer to check the details. For a deeper round, open the code and derive the invariant on a whiteboard. The [code walkthrough](INTERVIEW_TUTORIAL.md) contains the complete explanations and exact source excerpts for each system component.

| Questions | Interview round |
| --- | --- |
| 1–10 | [Project screen and engineering judgment](#project-overview-and-engineering-judgment) |
| 11–22 | [Data ingestion and batching](#data-ingestion-tokenization-and-batch-placement) |
| 23–36 | [Decoder and loss](#decoder-architecture-and-loss) |
| 37–47 | [Optimization and mixed precision](#optimization-and-mixed-precision) |
| 48–58 | [DDP and tensor parallelism](#ddp-and-tensor-parallelism) |
| 59–73 | [Pipeline, FSDP2, and hybrid](#pipeline-fsdp2-and-the-hybrid-mesh) |
| 74–88 | [Checkpointing and fault recovery](#checkpoint-state-resharding-and-fault-recovery) |
| 89–110 | [Benchmarking and operational debugging](#benchmarking-and-operational-debugging) |

Carry exact numbers and hardware scope from the [original run](../results/RESULTS.md) and the [four-GPU study](../results/hybrid/RESULTS.md). The [mock interviews](#mock-interviews-and-self-checks) at the end specify what to draw, read, and measure under time pressure.

## Project overview and engineering judgment

### Q01. What did you build?

I built a distributed PyTorch engine for decoder-only pretraining. It takes raw text through BPE and packed token batches, trains a transformer, evaluates held-out loss, saves resumable state, and samples from the final checkpoint. The same training entry point runs DDP, TP, PP, FSDP2, and a 2×2 hybrid. I compared them at the same global token count, tested their updates against a single-GPU reference, and injected a real worker failure to test replay. The core result is an engine with measured behavior and a way to verify its correctness under configuration changes. [Project code map](INTERVIEW_TUTORIAL.md#source-map)

### Q02. What part did you implement and what part did PyTorch provide?

The project's code owns data ordering, model architecture, module placement, loss accounting, gradient clipping across shards, optimizer scheduling, checkpoint publication, recovery rules, benchmarking, and test design. PyTorch provides autograd, CUDA kernels, NCCL access, DDP, DTensor, pipeline schedules, FSDP2, and Distributed Checkpoint's storage machinery. I used those building blocks and implemented how they compose into one trainer. A strong answer points to `ParallelModel`, `train_update`, and `checkpoint.save`, then shows an actual correctness test for the composition. [Parallel implementation](../minitrain/parallel.py) · [Trainer](../minitrain/train.py)

### Q03. What were the main axes of parallelism?

DDP and FSDP2 divide examples across data replicas. DDP replicates the persistent training state, while FSDP2 shards that state and gathers it temporarily for computation. Tensor parallelism splits work inside a layer across ranks that see the same examples. Pipeline parallelism splits whole layer ranges into stages that send hidden values and their gradients. The hybrid combines TP within a group and FSDP2 across groups. For each mode, I can name what one rank owns, what data it sees, and what it exchanges. That distinction is the clearest way to explain why their memory and speed differ. [Whiteboard map](INTERVIEW_TUTORIAL.md#1-the-system-in-one-whiteboard-diagram)

### Q04. How do you distinguish one process, one GPU, and one replica?

`torchrun` launches processes. Each CUDA process selects one visible device and gets a rank. A data replica is a logical executor for independent examples. In DDP, rank count and replica count coincide. In hybrid, four ranks form two TP pairs and give two data replicas. Pure two-GPU TP has one replica, and a two-stage pipeline has one replica. This distinction matters wherever you divide a loss, choose data, compute accumulation steps, or count tokens. The trainer records the three degrees as `parallel_shape` at each `start` event. [Runtime placement](../minitrain/parallel.py#L110-L144)

### Q05. Give me one correctness result and one performance result.

The hybrid's first clipped update differed from the single-GPU reference by about `8.01e−07` at worst, and its same-layout checkpoint resume reproduced the uninterrupted weights exactly on the fixture. On the 91M throughput preset, four-GPU DDP processed 22,354 tokens/s after warmup while processing the same 16,384 unique targets per step as the two-GPU baseline. That gives 1.93× throughput from two to four T4s. I present the correctness and performance results as separate measurements because the small deterministic tests use a different purpose and kernel setting. [Four-GPU evidence](../results/hybrid/RESULTS.md)

### Q06. What was the most interesting tradeoff?

On the 91M matched workload, four-GPU DDP was fastest, four-GPU FSDP2 used much less peak memory, and the hybrid used the least memory but ran slower. On the 214M model at context 768, hybrid fit 16 sequences per data replica and DDP or FSDP2 fit eight. The global batch stayed 64. I would choose DDP for the tested throughput workload, then consider FSDP2 or hybrid when a larger shape runs into a memory constraint. [Capacity and throughput comparison](../results/hybrid/RESULTS.md)

### Q07. What would you tell an interviewer in 30 seconds?

“MiniTrain is a distributed training engine I built with PyTorch. I wrote the decoder, deterministic batching, layout-specific loss and clipping, and a checkpoint protocol. I verified one-step equivalence across the parallel layouts, tested a worker crash with automatic replay, and measured throughput and memory at a fixed global batch on up to four Tesla T4s. DDP nearly doubled throughput from two to four GPUs on our matched preset. The hybrid used less peak memory and fit a larger local microbatch on the bigger model.” If they ask for more, start with the batch-placement diagram and a real measurement.

### Q08. Why do the pretraining and throughput experiments use different model sizes?

The end-to-end pretraining goal was a complete, reproducible run on accessible text, so a 13.8M model made preparation, validation, checkpointing, and sampling quick. The 91M preset makes the compute and persistent training-state comparisons more informative. The roughly 214M preset with a longer context stresses allocation and fit. A tiny synthetic fixture gives fast, controlled correctness tests. These are different questions. A system can pass a carefully controlled numerical test on a small fixture and still have an interesting performance bottleneck on a larger workload. [Preset definitions](../tools/scale_study.py#L15-L19)

### Q09. What can you put on a résumé with confidence?

I can say I built and benchmarked a distributed PyTorch trainer on up to four Tesla T4s and measured 1.93× DDP throughput from two to four GPUs at fixed work. I can say that I verified hybrid same-layout resume and FSDP2 checkpoint migration in both directions. The worker-crash number was about 5.4 seconds to restore and restart, with exact final weights in that drill. I would state the single-server scope and keep training performance, general language quality, and deployment capacity as distinct claims. [Published experiment results](../results/hybrid/RESULTS.md)

### Q10. How would you make the project production-ready?

I would prioritize reliable multi-node job orchestration, authenticated and versioned run configuration, dataset sharding with stronger provenance, and a storage protocol that fits the actual checkpoint backend. Then I would add per-rank health metrics, detection of collective stalls, a scalable profiler sampling strategy, and tests for storage failure during a checkpoint write. A stronger system-level test would restart a node and verify data replay and time to recovery. A separate model evaluation would measure time to quality on a larger, deduplicated corpus. Each change should have an explicit metric and a reproducible failure scenario. [Rehearsal and extensions](INTERVIEW_TUTORIAL.md#tested-scope-and-useful-extensions)

## Data ingestion, tokenization, and batch placement

### Q11. What is the real data source and how did you handle holdout?

The actual run used five Andrew Lang fairy-book volumes for training and held the Grey and Lilac volumes out in full. TinyStories was the initial option and the packing program can read its Parquet format, but the real run used Gutenberg after network access to TinyStories timed out. Train and validation are packed separately using one tokenizer fitted on training documents. The manifest records input identities, packed checksums, tokenizer hash, and token counts. Whole-volume holdout is a concrete split rule. Related tales or editions can still overlap at the content level, which calls for additional deduplication if model generalization is the main question. [Corpus manifest](../results/data-manifest.json)

### Q12. Why did you use byte-level BPE and which lines fit it?

Byte-level BPE gives an initial representation for arbitrary text bytes and learns frequently occurring merges. It is a useful design for a small English corpus because one can train a compact vocabulary while retaining a byte-level fallback. In `prepare.py`, the `ByteLevel` pre-tokenizer and decoder are paired with a BPE model and `BpeTrainer`. The iterator reaches only `story_batches(args.train)`. The trainer reserves EOS, uses a minimum merge frequency of two, and saves the resulting actual vocabulary size. That last value, as opposed to merely the requested size, determines the model's embedding and output dimensions.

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

### Q13. Why train the tokenizer only on the training split?

BPE merges learn corpus statistics. Including validation would feed information from the holdout into the feature representation, even if the model optimizer never sees those documents. The same learned tokenizer then encodes both splits and lets the probability measurements refer to a common token definition. In code the tokenizer iterator is built from `args.train`, the trained tokenizer is reused by both `pack` calls, and manifest identity is checked at model load. Perplexity figures also inherit this tokenizer dependency. Comparing two systems with different tokenization would require a common evaluation unit such as bytes or one shared tokenizer. [Tokenizer and split production](../minitrain/prepare.py#L80-L103)

### Q14. Why append EOS and are windows aligned to documents?

`pack` appends the EOS ID after each encoded document. EOS tells the model where one document ends and gives the sampler a termination token. The stored stream is contiguous. A fixed window can cross that boundary, with EOS present as a learned separator. The current loader uses fixed-length block offsets and the attention uses causal masking. Document isolation would require carrying boundary metadata into the mask or building each batch out of document-local slices. Either change can affect packing efficiency, token counts, and backend eligibility. [Packing function](../minitrain/prepare.py#L37-L57) · [Window reader](../minitrain/data.py#L27-L43)

### Q15. Why is the packed dtype `'<u2'` if the model consumes `int64` IDs?

`<u2` is a portable on-disk choice for two-byte, little-endian, unsigned IDs. It represents the vocabulary sizes accepted by the CLI up to 65,536 entries. The reader validates exactly `2×token_count` bytes, maps the file read-only, and casts the selected batch to `int64` before passing it to PyTorch. This saves disk, page-cache, and host bandwidth relative to storing every item in eight bytes. The conversion is local to the fetched rows. It is a storage-versus-runtime type distinction that preserves the exact ID values. [Packed storage](../minitrain/prepare.py#L37-L57) · [Reader](../minitrain/data.py#L28-L43)

### Q16. How can you explain next-token prediction without abstract language?

Take four IDs `[12, 24, 82, 95]` and a context of length three. The model input is `[12, 24, 82]` and targets are `[24, 82, 95]`. At the final position the model sees `82` in its context and learns to predict `95`. That is why `PackedTokens` fetches `L+1` IDs for an `L`-position training example and returns the two shifted views. `is_causal=True` prevents an early position from seeing future input positions. The extra last target is outside the input entirely.

[Implementation in `minitrain/data.py`, lines 38–43](../minitrain/data.py#L38-L43)

```python
    def batch(self, blocks, device):
        indices = blocks[:, None] * self.length + self.offsets
        rows = torch.from_numpy(self.tokens[indices].astype(np.int64))
        if device.type == "cuda":
            rows = rows.pin_memory().to(device, non_blocking=True)
        return rows[:, :-1], rows[:, 1:]
```

### Q17. What does memory mapping buy you and where is the copy?

The split maps read-only file pages into virtual memory. The OS loads accessed pages on demand and can share cached file-backed pages across processes. The NumPy advanced indexing and cast still materialize the current batch. On CUDA the batch is copied into pinned host memory and transferred with `non_blocking=True`. That lets the host enqueue the transfer without always waiting for its completion. The model still consumes the tensor in the proper stream order. The current Python loop stages data on demand. Proving copy/compute overlap would require a timeline and a prefetch or dedicated stream design. [Mapped reader](../minitrain/data.py#L27-L43)

### Q18. Does adjacent-block overlap duplicate supervised labels?

Consider `L=4`. Block 0 reads positions 0 through 4, inputs 0–3 and labels 1–4. Block 1 reads positions 4 through 8, inputs 4–7 and labels 5–8. The raw token at position 4 appears in both loaded windows, as a label in the first and an input in the second. The *label sets* are disjoint across those adjacent full blocks. `blocks=(N−1)//L` guarantees a label after every input. `steps_per_epoch=blocks//global_batch` then retains complete global batches. This is an easy way to catch an off-by-one mistake on a whiteboard. [Block construction](../minitrain/data.py#L27-L70)

### Q19. How can training resume without saving a sampler cursor file?

`BatchOrder.step(i)` derives the epoch and offset with `divmod(i, steps_per_epoch)`. The shuffle seeds NumPy from the run seed and the epoch and generates the same permutation if rebuilt. The checkpoint stores completed update count, and the next call to `step(completed)` returns the next global block slice. A topology change can repartition those same IDs across replicas when the effective subdivision remains valid. That property is why MiniTrain can check FSDP2 migration without saving per-rank data iterators. Reproduction still depends on the same data fingerprint, sequence geometry, and sampler implementation. [Batch order](../minitrain/data.py#L46-L74)

### Q20. Show how a global list is dispatched to the four hybrid ranks.

With `B=8`, `b=2`, and two data replicas, reshape the list `[0,1,2,3,4,5,6,7]` into `[microstep,dp,local]`. Data row 0 gets `[0,1]` then `[4,5]`, and data row 1 gets `[2,3]` then `[6,7]`. TP peers are the columns within each row, so ranks 0 and 1 both receive row 0's data. Ranks 2 and 3 both receive row 1's data. This placement lets TP add partial projections of the same examples and lets FSDP2 combine gradients computed on different examples. Metrics count eight unique sequences.

[Implementation in `minitrain/data.py`, lines 73–74](../minitrain/data.py#L73-L74)

```python
def rank_batches(blocks, micro_batch, rank, world_size):
    return blocks.reshape(-1, world_size, micro_batch)[:, rank, :]
```

### Q21. What did the real run count as an epoch and a token?

It used a packed stream of 769,362 token IDs, context 256, and a global batch of 64 sequences. `floor((769362−1)/256)` gives 3,005 usable blocks. Complete global batches give 46 update attempts per epoch, and the real run completed 368 over eight epochs. Each attempt covers 16,384 target positions, so the run processed 6,029,312 positions across repeated passes. That figure is distinct from unique corpus tokens. Reordered batches revisit documents in later epochs. Validation reports loss on the same 262,144 within-split target positions at each evaluation. [Original training measurements](../results/RESULTS.md)

### Q22. How would you catch corruption or train/validation leakage?

Inspect source provenance, check that full train and validation file paths are disjoint, and preserve a tokenizer trained on training text only. The trainer checks the tokenizer and packed stream hashes and the reader checks file shape. A stronger leakage check would normalize and fingerprint documents or passages across files to catch reused tales under different editions. I would separately validate tokenizer provenance and evaluate fixed held-out examples. The fixture's causal test is another leakage check at the modeling level because it perturbs future tokens and verifies that earlier logits stay unchanged. [Manifest validation](../minitrain/train.py#L210-L222) · [Local tests](../tools/verify.py#L17-L30)

## Decoder architecture and loss

### Q23. Describe one decoder block, including dimensions.

`Block.forward` takes `[B,L,d]`. It applies RMSNorm and attention, then adds the attention output to the same residual shape. It normalizes again and sends the tensor through the SwiGLU branch. `gate` and `up` map to `[B,L,h]`. An elementwise gated product goes through `down` to `[B,L,d]` and is added to the residual stream. Pre-norm places normalization at the start of each branch, preserving the identity component between blocks. The default `d=384` and `h=1024` determine matrix size and activation cost. [Decoder block](../minitrain/model.py#L73-L86)

### Q24. Why is this a decoder-only language model?

A sequence of token IDs goes through embeddings, stacked causal self-attention blocks, and a vocabulary projection. Each position predicts the next token from its prefix. There is a single input sequence and no separate encoder or cross-attention path. In code the behavior follows from the shifted targets and `scaled_dot_product_attention(..., is_causal=True)`. At generation time, the sampled token becomes part of the next input. A classification head or a bidirectional objective would change both the loss and visibility rules. [Attention and decoder forward](../minitrain/model.py#L59-L71)

### Q25. How many parameters does the base model have and how do you derive it?

With model width `d`, feed-forward width `h`, vocabulary `V`, and `N` blocks, each block contains `4d²` attention parameters, `3dh` MLP parameters, and two length-`d` norm vectors. Outside blocks, independent embedding and output matrices contribute `2Vd`, and the final norm adds `d`. The base model uses `d=384`, `h=1024`, `V=4096`, `N=6`, yielding 13,767,552 parameters. Context length changes compute and activation size. The formula stays the same because the context-dependent RoPE tables are derived buffers. [Model construction](../minitrain/model.py#L89-L111)

### Q26. Why use RMSNorm and what exactly is cast to FP32?

`RMSNorm.forward` casts input activations with `x.float()`, squares and averages across the feature dimension, adds `1e-5`, and uses reciprocal square root to normalize. The learned gain scales the normalized vector, and the result is returned to the input dtype. RMSNorm uses a scale statistic without mean centering. LayerNorm generally includes centering as another calculation. Explicit FP32 for the statistic protects the sum or mean of squares under mixed precision. The output can still participate in subsequent operations governed by autocast.

[Implementation in `minitrain/model.py`, lines 36–39](../minitrain/model.py#L36-L39)

```python
    def forward(self, x):
        full = x.float()
        inverse_rms = torch.rsqrt(full.square().mean(dim=-1, keepdim=True) + 1e-5)
        return (full * inverse_rms * self.weight).to(x.dtype)
```

### Q27. How does RoPE work in this particular implementation?

The constructor builds geometric frequencies and takes an outer product with sequence positions. It registers sine and cosine buffers generated from those angles. `rotate` chunks a head's channels into two halves and pairs corresponding features. Given a pair `(u,v)`, it returns the usual two-dimensional rotation. Q and K are rotated before scaled dot products, making their interaction position-dependent. V passes through unchanged. Rotary tables broadcast across batch and heads and are rebuilt from config on load. In TP each GPU gets complete heads, so RoPE is still a local operation. [RoPE code](../minitrain/model.py#L42-L71) · [RoFormer paper](https://arxiv.org/abs/2104.09864)

### Q28. What are the Q, K, V shapes and what changes under TP?

The input is `[B,L,d]`. Three linears project it, reshape with `heads` and `head_width`, and transpose into `[B,H,L,d/H]`. When a TP plan splits output features of Q, K and V, `block.attention.heads` is divided by the TP degree and head width remains the same. The local SDPA dimension is `[B,H_local,L,head_width]`. The code then flattens local heads with `-1` so the row-wise output projection consumes exactly the intended local features. That projection combines partial results and returns the full residual-width output. [TP plan](../minitrain/parallel.py#L64-L73) · [Attention forward](../minitrain/model.py#L59-L71)

### Q29. Why use SwiGLU and how does it map to TP?

SwiGLU first learns a gate with the SiLU activation, `silu(gate(h))`, and multiplies it feature-wise by `up(h)`. It uses two projections into the intermediate width, then a down projection back to the model width. The gate can modulate each intermediate feature based on the input. In this implementation, both the gate and up matrices use the same column-wise sharding. Corresponding features are local, so their multiplication has no communication. The down projection is row-parallel and recombines the partial outputs. TP works here because the activation dependency follows the sharded feature axis. [SwiGLU block](../minitrain/model.py#L73-L86)

### Q30. Does using SDPA prove FlashAttention ran?

I would say the engine calls PyTorch's SDPA interface and lets the runtime select an eligible implementation. Hardware generation, dtype, layout, and configuration affect the backend. The deterministic checks explicitly disable the Flash, memory-efficient, and cuDNN backends to make the test path easier to compare. The performance experiments run the normal selection path. To substantiate a claim about a specific fused kernel, I would inspect the CUDA timeline and kernel names for that actual run. This is an important distinction between implementing attention semantics and choosing a hardware backend. [SDPA documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)

### Q31. Why is dropout passed as zero in eval?

The functional SDPA call receives `dropout_p` and can apply dropout according to that argument. Merely putting the enclosing module in eval mode changes `self.training`, which must then be used to choose the probability. The implementation passes `self.dropout if self.training else 0.0`. Validation uses `batch_step(..., training=False)`, which changes module mode, so held-out loss is computed with a stable dropout policy. The DDP restart fixture enables dropout in training. Saving and restoring RNG is therefore observable even though the main run uses the default zero dropout. [Attention dropout expression](../minitrain/model.py#L65-L70)

### Q32. Explain the cross-entropy computation and why the float cast matters.

The decoder emits `[B,L,V]` raw logits. The helper flattens the token axes and the target IDs so the loss sees a matrix of distributions and a vector of class indices. For an individual token the loss is `logsumexp(z)−z[target]`, and `F.cross_entropy` averages across the positions supplied. Explicit FP32 logits keep the probability normalization and numerical reduction in a wider dtype. If you called softmax before `cross_entropy`, you would change the values treated as logits and the gradient. The vocabulary logits are also an activation memory cost worth measuring.

[Implementation in `minitrain/parallel.py`, lines 60–61](../minitrain/parallel.py#L60-L61)

```python
def cross_entropy(logits, target):
    return F.cross_entropy(logits.flatten(0, 1).float(), target.reshape(-1))
```

### Q33. Why are the embedding weights and output head untied?

The pipeline can assign the input embedding to the first stage and the vocabulary head to the last stage as distinct parameters. Tying weights would reduce parameter count and can alter the model's inductive bias. It would also require deliberate shared-parameter handling across those stages, including gradient combination and one consistent optimizer update. This model uses `nn.Embedding` and an independent `nn.Linear` head. Their separate ownership is visible in `Stage.__init__`, and the parameter formula includes both `V×d` matrices. [Decoder matrices](../minitrain/model.py#L90-L100) · [Stage ownership](../minitrain/model.py#L129-L150)

### Q34. Why does the activation checkpoint path use `use_reentrant=False`?

The code applies PyTorch's non-reentrant activation checkpointing per decoder block when training and the flag is set. PyTorch can recompute forward operations during backward to recover intermediate activations. The non-reentrant variant is the explicit project choice and supports ordinary autograd patterns documented by the library. In the measured FP16 DDP run, recomputation reduced peak allocation from 0.65 to 0.40 GiB, with throughput about 73% of baseline. I would contrast its compute/memory effect with the separate disk-checkpoint protocol if asked the difference between the two meanings of checkpointing. [Forward branch](../minitrain/model.py#L113-L126) · [PyTorch activation checkpointing](https://docs.pytorch.org/docs/stable/checkpoint.html)

### Q35. What is `last_token_only` and how far does it optimize generation?

The transformer still embeds and processes the active context through every layer. Before the vocabulary projection, it slices `x[:, -1:]` so the head emits logits only at the newest position. This avoids multiplying the head by every context position. The next sampling iteration still runs the context again, and `ids[-sequence_length:]` applies a rolling context window. A K/V cache could avoid repeating earlier positions' key and value calculations. That is an inference design extension with its own position indexing, memory policy, and equivalence tests. [Model forward](../minitrain/model.py#L113-L126) · [Generation loop](../minitrain/sample.py#L43-L57)

### Q36. How did you prove the model learned something?

The held-out evaluation uses the same tokenizer, validation split, sampled target positions, and mean-loss definition throughout the run. Cross-entropy fell from 8.371 to 4.397 and perplexity from 4,320.1 to 81.2 on 262,144 validation targets. I also generated continuations from the committed checkpoint to check that the end-to-end sampler worked and that the model picked up some fairy-tale phrasing. Those samples still contain grammar and coherence errors. The held-out improvement is a measured learning signal at the scope of this corpus and model. [Training and sampling evidence](../results/RESULTS.md)

## Optimization and mixed precision

### Q37. How do you compute gradient accumulation steps?

Let `B` be global sequences per update, `D` unique data replicas, and `b` local sequences per microbatch. Then `M=B/(D×b)`, which must be integral for this implementation. For `B=64` and `b=8`, two-GPU DDP has four local microbatches per rank. Pure two-GPU TP has eight because it represents one data replica. Four-GPU hybrid also has four per rank at that shape because it represents two replicas. All still process `64×L` unique targets per attempted update. If changing GPU count while holding the global batch fixed, recompute the accumulation before interpreting step speed. [Batch partition](../minitrain/parallel.py#L186-L212)

### Q38. Derive the gradient of one fixed global batch.

Each local microbatch has `b×L` supervised positions. Its `cross_entropy` is a mean. The loop divides by `M` before backward, so adding `M` gradients gives the mean for the replica's full token slice. DDP or FSDP2 combines equivalent replica contributions over `D` equal-sized slices. That yields the global token average. TP peers cooperate on each slice and the pipeline schedule handles its own microbatch gradient scaling. If I remove the `/len(batches)` division, an accumulation factor of four multiplies the gradient by four before clipping and changes the update. A one-step comparison tests this directly. [Accumulation code](../minitrain/parallel.py#L193-L208)

### Q39. How would this calculation change with padding or variable-length microbatches?

I would sum the loss of all valid targets, count those targets, and normalize by the global count. A mean over microbatch means weights each microbatch equally, which weights individual tokens differently if the microbatches have unequal valid counts. With a data-parallel reducer that averages over `D` replicas, I would scale each rank's summed loss contribution to account for that division as well. The trainer must use the same denominator convention in training and validation, with a defined policy for zero valid targets. MiniTrain's equal fixed-length samples make the simpler average correct for the implemented workload.

### Q40. Why zero gradients at the effective-batch boundary and why `set_to_none=True`?

Autograd adds new contributions to existing gradients. Zeroing once at the start of the update lets all microbatches contribute to one accumulated gradient. Clearing after every backward would keep only the last contribution. `set_to_none=True` releases previous grad references and lets autograd allocate or populate gradients as needed. This can save a zero fill and distinguishes parameters that received no gradient in an optimizer step. After all backward passes, `train_update` unscales, clips, steps the optimizer, and updates the scaler. The surrounding loop advances the attempted update once.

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

### Q41. Explain AdamW and which parameters receive decay here.

AdamW tracks a smoothed gradient and a smoothed squared gradient and uses them for adaptive per-parameter scaling. It applies weight decay separately from that transformation. The code puts axes with two or more dimensions in the decayed group and scalar or vector parameters in the zero-decay group. Concretely, projection and embedding matrices receive the configured decay, while RMSNorm gains are vectors and receive zero. All modes use `(0.9,0.95)` betas and `foreach=False` in the current benchmark path. The two moment tensors also explain why optimizer state occupies roughly twice the FP32 parameter bytes after initialization. [Optimizer groups](../minitrain/train.py#L116-L123)

### Q42. How do you reproduce the learning rate after restarting?

`learning_rate` is a function of zero-based update index, total planned steps, warmup length, peak, and floor ratio. The signature requires these values to match. There is no separately advanced scheduler object to restore. For a run configured for 100 updates, `--stop-after 40` keeps the 100-update decay schedule. Resuming the checkpoint from update 40 computes the learning rate for step index 40. If I change the `--steps` argument from 100 to 40 for the first segment, the cosine curve changes and the resume signature rejects the mismatch. That is why the verification harness uses a stop boundary in the same planned schedule. [Schedule implementation](../minitrain/train.py#L109-L130)

### Q43. What does FP16 autocast change and what stays in FP32?

The implementation creates ordinary FP32 model parameters and executes selected CUDA forward ops under `torch.autocast(..., dtype=torch.float16)`. Autocast picks an eligible dtype by operation. Some math remains wider, and the project explicitly casts normalization statistics and cross-entropy logits to FP32. AdamW still operates on the original FP32 parameters and its tensor state follows that storage. The result is mixed precision with low-precision compute where appropriate and stable storage or reductions where the code calls for it. On this server the FP16 DDP median throughput was about 2.19× FP32 for the matched two-GPU case. [Autocast and loss path](../minitrain/parallel.py#L193-L208) · [Measured precision ablation](../results/RESULTS.md)

### Q44. Why scale the loss and unscale before clipping?

Small FP16 gradients can underflow during backward. Multiplying the loss by a scale increases their magnitude during computation. The scaler is constant across the accumulated microbatches. After the last backward, `unscale_` restores the real gradient units and checks finiteness. Norm clipping must then use those unscaled units. If the clipping threshold is one and gradients are scaled by 1,024, clipping scaled grads at one gives a very different effective operation. The correct order in `train_update` is unscale, clip, optimizer step through the scaler, then update the scale. [AMP examples](https://docs.pytorch.org/docs/stable/notes/amp_examples.html)

### Q45. What happens if GradScaler skips the optimizer step?

The trainer has still loaded the batch and executed its forward and backward. The scaler skips the actual AdamW update when its nonfinite check requires it, and its scale drops. MiniTrain counts that drop as `skipped_updates` but increments the attempted step index, so the deterministic data and LR schedule continue to the next position. That behavior belongs in the metric definition. The measured Gutenberg run logged zero skipped updates. A counter for successful optimizer updates or a retry policy would be a deliberate algorithm change, and would need compatible data-cursor and scheduler semantics. [Step and reporting code](../minitrain/train.py#L196-L207) · [Timed loop](../minitrain/train.py#L278-L317)

### Q46. Would BF16 or FP8 be a drop-in next step?

I would choose the precision after checking hardware, kernel support, and numerical behavior. BF16 has a wider exponent range than FP16 and commonly needs less explicit loss scaling on suitable accelerators. FP8 also requires scaling policies and careful kernel support. The tested T4 path is FP16 DDP, and the parallel layout comparison uses FP32. A new precision path should specify weight, activation, collective, accumulator, and optimizer dtypes. I would verify update stability, overflow behavior, held-out loss, memory, and throughput separately. [Precision validation](../minitrain/train.py#L65-L92)

### Q47. Why log loss scale and grad norm alongside throughput?

These metrics catch regimes where a speed number hides failed optimization. The norm shows the scale of the accumulated real gradient before clipping. The loss scale reports how the FP16 stability controller adapts. The skip count shows how many attempted updates did no AdamW work. In the report, gradient norms with nonfinite values are recorded as `None` so the JSON stays valid. An unexpectedly large change in loss, norm, or skip rate at faster throughput is a signal to investigate. A strong comparison combines performance with learning behavior and the same metric definitions. [Journal and update metrics](../minitrain/train.py#L300-L317)

## DDP and tensor parallelism

### Q48. What does DDP synchronize and when?

One rank owns a full model replica and a unique data slice. DDP’s reducer organizes gradients into buckets, which are reduced across ranks during backward. The averaged gradient lets each replica run the same AdamW update and remain equivalent. In MiniTrain the early accumulation microbatches use `no_sync()` by default. The final backward reduces the accumulated gradients. DDP initialization, wrapping, and buffers are distinct from the per-step gradient path. The project turns off its routine forward buffer broadcast because the rotary tables are deterministically derived. [DDP wrapping](../minitrain/parallel.py#L139-L144) · [PyTorch DDP design](https://docs.pytorch.org/docs/stable/notes/ddp.html)

### Q49. Why must `no_sync()` include the forward call?

DDP prepares backward synchronization based on the forward that produced the graph. If only the backward call enters `no_sync()`, gradients can still synchronize through state set during forward. The code creates a context for earlier microbatches and places both the autocast forward and the scaler backward inside it. The last microbatch selects `nullcontext` and reduces normally. In the FP16 DDP ablation, delaying synchronization moved throughput from about 133.7k to 151.3k tokens/s at matched effective batch. This is a good example of a change that preserves the numerical objective and changes communication cost. [Exact DDP accumulation](../minitrain/parallel.py#L193-L208)

### Q50. How do DDP bucket views change memory accounting?

`gradient_as_bucket_view=True` lets gradients point into reducer buckets after the view setup. That can reduce a separate copy or allocation of the entire gradient footprint. If you add the sizes of every grad view and every bucket as if they were disjoint storage, you can overcount. MiniTrain reports a logical component breakdown and PyTorch’s peak allocated memory separately. Memory values from `nvidia-smi` can be larger because they also include process context, cached allocator slabs, and other allocations. For an investigation, inspect which quantity the code or dashboard is actually tracking. [DDP option](../minitrain/parallel.py#L139-L144) · [Memory counters](../minitrain/train.py#L161-L182)

### Q51. Estimate the communication of a ring all-reduce.

For `P` ranks and a buffer of `S` bytes, the common ring reduce-scatter phase sends about `(P−1)/P×S` bytes per rank. All-gather sends another `(P−1)/P×S`, giving `2(P−1)/P×S` per rank, with a corresponding receive amount. This estimate assumes equal peers and a ring, and runtime algorithms and link routes can differ. The shape of the application's critical path also depends on message size, launch frequency, topology, and overlap with backward. I would use the formula for intuition and profile the actual kernel sequence before diagnosing the measured run. [NCCL collectives](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)

### Q52. Why does a single process serve as the reference?

The one-process DDP option uses the same model, data pipeline, schedule, and optimizer loop with the communication operations bypassed by world size one. It executes all microbatches for the entire global batch. This avoids comparing two separately implemented training systems. The reference uses deterministic settings and an intentionally small fixture. When the exact same global batch is redistributed among ranks, a correct distributed update should be close. If it differs, isolate the model or RNG initialization, input selection, reduction normalization, clipping, and optimizer state in that order. [Worker defaults and reduction helper](../minitrain/parallel.py#L21-L57) · [Reference test](../tools/verify.py#L120-L131)

### Q53. In TP, which dimension is column-wise for a linear layer?

At the math level, column-parallel output means each worker produces a subset of output features. PyTorch stores `nn.Linear.weight` as `[out_features,in_features]`, so that output partition is along the first stored axis. The replicated input is multiplied by the local output rows. The row-wise plan divides input features and produces one partial result for each full output coordinate. An addition across ranks reconstructs the result. In the code, `attention.query`, `key`, `value`, `gate`, and `up` use `ColwiseParallel`. `attention.out` and `down` use `RowwiseParallel`. I would draw both tensor shapes to make the partition axis explicit.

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

### Q54. Why does the tensor-parallel layer keep a full residual width?

The attention and feed-forward interiors can produce local features. The residual merge still adds a tensor of width `d` to the previous activation. The row-parallel out or down projection forms a partial width-`d` result on each rank and combines the group partials to reconstruct the same output on each peer. Therefore the next block starts from a replicated residual stream in this implementation. Length, batch size, and head width are separate geometry. A sequence-parallel redesign could shard the residual stream along a different axis and would change which layers require layout conversion. [Attention output shape](../minitrain/model.py#L59-L71)

### Q55. What is the most dangerous same-shape data-placement bug in TP?

Feeding different examples to peers in the same TP group can preserve all tensor sizes. The partial sums then combine pieces of different examples, so the resulting activations are mathematically meaningless even though NCCL completes. `rank_batches` therefore receives a data coordinate, which is shared by all tensor ranks in the same replica. For hybrid I would print a short batch hash per rank and assert TP peers match, then check disjoint examples across data coordinates. The one-update test provides an end-to-end numerical backstop for this bug. [Batch placement](../minitrain/parallel.py#L111-L128) · [Dispatch](../minitrain/parallel.py#L193-L212)

### Q56. Why do TP ranks duplicate loss computation but only one contributes to reporting?

Each TP peer gets the same logical batch and the replicated vocabulary projection in this implementation. Backward must occur on every peer so the distributed layer can participate in its required collective operations and update its local parameters. For metrics, those replicas correspond to the same examples. After computing the gradients, `loss_sum.zero_()` on nonzero TP ranks prevents duplicate accounting. A global reduction followed by division by `dp_size` gives the mean over unique data replicas. In pure TP this divisor is one. In a four-rank hybrid it is two. Dropping backward on nonleaders would break the training computation. [Backwards and metric contribution](../minitrain/parallel.py#L193-L212)

### Q57. Why can TP lose to single-GPU or DDP throughput on a small model?

TP introduces layer-level communication on the critical path and reduces the local matrix work. When matrices are small, launch latency, local kernel efficiency, or PCIe communication can dominate. DDP can accumulate several microbatches and overlap bucketed gradients during backward. On the small FP32 model, TP used around 0.50 GiB peak and achieved 28.1k tokens/s on two T4s. Single GPU achieved 35.9k tokens/s and two-GPU DDP achieved 69.2k. The evidence supports a memory/throughput tradeoff for that model shape. I would profile collective frequency, actual links, and how much communication overlaps other work. [Two-GPU comparison](../results/RESULTS.md)

### Q58. How does a pure TP launch fail fast with an incompatible head count?

The geometry validation computes TP degree from worker count. It requires the model's number of heads and intermediate MLP width to divide evenly along that axis. The model additionally requires `width % heads == 0` and an even width per head for RoPE. The default six heads divide across two ranks. Four-way pure TP needs another head count, such as the four-head verification fixture. In hybrid the TP degree is two even though the world size is four. Confusing those values would reject valid layouts or give invalid local head counts. [Geometry validation](../minitrain/train.py#L65-L92)

## Pipeline, FSDP2, and the hybrid mesh

### Q59. Draw the PP stage boundary and give the transferred tensor size.

With two stages and six transformer blocks, rank 0 owns embeddings and blocks 0–2. Rank 1 owns blocks 3–5, the final norm, and the LM head. At `b=8`, `L=256`, and `d=384`, stage 0 sends a FP32 `[8,256,384]` activation, or 3 MiB, per microbatch. Backward sends its gradient in the opposite direction with the same nominal shape. Head logits remain on the last stage and need care in that stage's memory budget. The example input and output tensors in `make_pipeline` explicitly capture these dtypes and shapes. [Pipeline buffers](../minitrain/parallel.py#L153-L169)

### Q60. What are GPipe, 1F1B, and a pipeline bubble?

GPipe drives the forward microbatches through the stages and then schedules backward. 1F1B starts backward as dependencies permit and alternates forward and backward during steady state. A bubble is idle stage time during fill, drain, or waiting for a neighbor. Larger microbatch count can reduce the fractional bubble but also change the kernel shapes and scheduling overhead. The biggest measured difference here was activation memory. Roughly 58.3k versus 58.1k tokens/s was similar throughput, while peak allocated memory was 0.75 GiB for 1F1B versus 2.26 GiB for GPipe. [Measured schedules](../results/RESULTS.md) · [PyTorch pipeline tutorial](https://docs.pytorch.org/tutorials/intermediate/pipelining_tutorial.html)

### Q61. Who owns targets and where does PP average gradients?

All ranks reconstruct the same global block list. The first rank passes inputs, and the last rank passes targets into the schedule. The schedule chunks them along the leading dimension in the common microbatch order. The last stage computes per-microbatch cross-entropy. `scale_grads=True` tells the PyTorch schedule to apply microbatch gradient averaging. The final stage contributes the detached average of its losses for metrics, and the other rank contributes zero. The trainer then steps each local optimizer once. Dividing the loss manually and having the schedule average again would reduce the effective gradient by another accumulation factor. [Pipeline invocation and loss](../minitrain/parallel.py#L163-L184)

### Q62. Why does PP use separate training and validation stages?

The two schedules share the same owning module but have separate `PipelineStage` buffer objects. Training needs backward scheduling and received activation-gradient state. Validation uses a forward-only GPipe instance and evaluates the full returned logits on the last rank. `@torch.no_grad()` disables gradient recording and the runner switches modules into eval mode. This separates buffer lifecycle from model ownership. When validating shape changes, the first and last ranks still need to agree on microbatch count and fixed transfer shapes. A mismatch can present as a communication error. [Separate schedules](../minitrain/parallel.py#L153-L184)

### Q63. What memory problem does FSDP2 solve?

Data parallelism replicates model weights, gradient storage, and AdamW moment tensors. FSDP2 shards persistent versions of those tensors across data workers. Each worker still processes independent examples. It temporarily all-gathers the active parameter group to compute a layer, then reduce-scatters the gradients so each worker updates only its owned shard. This reduces resident memory and can let a larger shape fit. It introduces communication and temporary unsharded buffers. The measured 91M four-GPU comparison shows this difference, with 1.23 GiB peak allocated for FSDP2 versus 2.54 GiB for DDP. [FSDP2 implementation](../minitrain/parallel.py#L146-L151) · [Measured memory](../results/hybrid/RESULTS.md)

### Q64. Why wrap each block with FSDP2 before the root module?

Calling `fully_shard` on each block defines a block-sized parameter communication group. In forward the block gathers what it needs and can reshard after the block finishes, trading memory for a potential backward re-gather. Applying `fully_shard` to the root afterward handles still-unassigned parameters, such as the model head and embedding group. MiniTrain sets `reshard_after_forward=False` for that root group. Different grouping policies change how long gathered weights live and how large each communication is. I would compare memory and profile group timing to choose the best boundaries for a new model.

[Implementation in `minitrain/parallel.py`, lines 146–151](../minitrain/parallel.py#L146-L151)

```python
    def shard_model(self, mesh):
        from torch.distributed.fsdp import fully_shard

        for block in self.module.blocks:
            fully_shard(block, mesh=mesh, reshard_after_forward=True)
        fully_shard(self.module, mesh=mesh, reshard_after_forward=False)
```

### Q65. Estimate persistent training-state memory for 91M FP32 parameters.

Use four bytes per scalar. A DDP replica has about 348.1 MiB of weights and 348.1 MiB of populated gradients. AdamW holds two FP32 moments, about 696.1 MiB. The simple estimate is `16 × 91,245,312` bytes, about 1.36 GiB, before activation and temporary memory. Two-way FSDP2 measured roughly half each persistent component on rank 0. Peak allocated was still about 1.58 GiB because activations, logits, and parameter gathers contribute additional memory. I would distinguish the measured allocator peak from the logical sum of parameter-state sizes. [Measured state breakdown](../results/RESULTS.md)

### Q66. How does the hybrid use a 2×2 DeviceMesh?

`mesh=(dp=2,tp=2)` maps rows `[0,1]` and `[2,3]`. The code applies TP on each row, so the pair uses the same examples and splits work within a layer. FSDP2 then operates along columns `[0,2]` and `[1,3]`, whose ranks hold corresponding TP slices and process different examples. The resulting gradient reflects both the model computation within an example and the averaging across data replicas. The named mesh dimensions also let the clipping logic distinguish a duplicated value along the TP axis from a unique shard. Both axes can issue collectives during one update. [Hybrid layout construction](../minitrain/parallel.py#L123-L135)

### Q67. How do you compute the correct clipping coefficient across shards?

The global L2 norm is the square root of the sum of each logical gradient element squared. On a rank, take local DTensor shards and sum their squared norms. Include replicated gradients only once across the contributing axes. All-reduce the squared scalar globally and apply `min(1, limit/(norm+epsilon))` to every physical local gradient. Applying independent coefficients to each shard gives a different update. Summing replicated copies increases the apparent norm and clips too strongly. For DDP the already-averaged whole gradient is present on each rank, so the ordinary local `clip_grad_norm_` matches the global model norm. [Gradient clipping](../minitrain/parallel.py#L76-L107)

### Q68. Give an example of a subtle duplicated tensor in the hybrid norm.

The input embedding or final head may remain replicated across TP peers. FSDP2 can still shard it over the data submesh. The rank-local gradient then describes a DP mesh without a `tp` dimension even though another TP coordinate holds an equivalent DP shard. Counting every such rank would count the embedding or head twice. The code examines placement coordinates for explicit replicated axes and also excludes a DP-only copy when `tp_rank != 0`. It applies the final norm coefficient to both copies. The four-rank tests force a low clip limit to make this error visible in the weight update.

[Implementation in `minitrain/parallel.py`, lines 87–107](../minitrain/parallel.py#L87-L107)

```python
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

### Q69. Which collectives appear together in a hybrid profile?

Layer-level output combines TP partial results with reductions. FSDP2 gathers the parameter group needed for compute and scatters reduced gradients at backward. Trainer-wide loss, stopping, timing, and clipping can add their own scalar or vector collectives. In the actual rank-0 profile there were 2,028 all-reduce, 600 all-gather, and 315 reduce-scatter GPU kernels identified in the capture window. Roughly 15.2% of communication kernel time overlapped other GPU kernels on that rank. Names indicate operation type but can represent multiple process groups, so I would inspect rank and stream usage before attributing a kernel to one specific axis. [Annotated trace and raw captures](../results/hybrid/RESULTS.md)

### Q70. How did you test physical rank placement?

I used the same physical GPUs and training arguments in both orders. Mapping visible devices as `0,1,4,5` keeps each TP pair on one switch and places FSDP2 links across switches. The interleaved `0,4,1,5` order reverses which axis crosses those links. The runner alternated both orders across two repetitions. Reported medians were 9,787 and 10,061 tokens/s and the repeat ranges overlapped. I treat that result as the net influence of these two layouts on this hardware. A stronger study with repeated trials and group-specific trace sizes would be needed to isolate which communication dominated. [Paired and interleaved measurements](../results/hybrid/RESULTS.md)

### Q71. Why did the hybrid fit 16 when the other modes fit eight?

On the 214M, context-768 workload, TP splits per-layer features and attention heads, while FSDP2 reduces persistent state. That combination offered more local headroom. In the measured power-of-two probe, the hybrid fit 16 sequences for each of its two data replicas. DDP and FSDP2 fit eight sequences for each of their four replicas. At the fitting sizes all three had 32 unique sequences per global microstep and 64 per optimizer update. The improvement is in the number of sequences held by one replica in this configuration. [Capacity measurements](../results/hybrid/RESULTS.md)

### Q72. What would improve pipeline balance beyond splitting layers evenly?

Measure actual forward and backward times on each stage. Equal numbers of transformer blocks can yield different workloads because one side owns embeddings and the other owns final norm, vocabulary projection, and cross-entropy. I would include activation transfer time and temporary head memory, then try unequal layer partitions while keeping a shape-compatible boundary. A follow-up could search stage boundaries and microbatch sizes jointly with the schedule. I would compare end-to-end step time and peak memory for each stage before accepting any assignment. [Current stage ownership](../minitrain/model.py#L129-L150)

### Q73. How would you pick a mode for a new model?

Estimate persistent parameter, gradient, and optimizer memory first, then profile or probe activations for the desired context and microbatch. Start with DDP if one replica fits and throughput is the priority. Use FSDP2 when persistent state is the dominant memory cost. Consider TP when a single layer or its activations need to be split and there is suitable communication bandwidth. Pipeline distributes entire layer ranges and requires balancing stages and managing bubbles. A hybrid can address both persistent state and per-layer capacity. I would verify correctness and collect results under the actual topology before selecting the layout for a full run. [Measured selection tradeoffs](../results/hybrid/RESULTS.md)

## Checkpoint state, resharding, and fault recovery

### Q74. What has to be in a resumable training checkpoint?

Weights are only one part. AdamW has moment estimates and step information, and FP16 has scaler state. The saved update count must identify the next batch and the right point on the LR schedule. For stochastic execution, restore each rank's CPU and CUDA RNG. The signature binds the state to model shape, packed dataset identity, topology, and numerical options. MiniTrain saves these at update boundaries where the previous accumulation has finished. Its sampler and scheduler are mathematically determined from the committed index and configuration. That lets the checkpoint capture the logical cursor without serializing an iterator or a scheduler object. [Signature](../minitrain/train.py#L125-L130) · [Checkpoint save](../minitrain/checkpoint.py#L48-L88)

### Q75. How does `latest()` avoid selecting a half-written checkpoint?

A writer first uses a hidden `.step-XXXXXXXX.partial` directory. Each rank writes its part and participates in the barrier. Rank 0 then writes and syncs `commit.json`, syncs staging, renames the directory to its final padded step name, and syncs the parent. `latest()` scans the final naming pattern, requires a commit marker, and selects the lexicographically last entry. Fixed padding makes that equivalent to numerical step order over the supported range. The `flock` in the trainer adds a separate guarantee that one job owns the run directory at a time. [Publication and discovery](../minitrain/checkpoint.py#L12-L30)

[Implementation in `minitrain/checkpoint.py`, lines 74–88](../minitrain/checkpoint.py#L74-L88)

```python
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

### Q76. Why do you need both barriers and an atomic rename?

The barriers coordinate participants. Before publication, rank 0 needs to know that the other ranks finished their writes. The rename changes how readers see the directory on the shared filesystem. Without a group completion barrier, a well-formed final directory could still lack a shard. Without staging and rename, a reader scanning during a write could see an incomplete checkpoint. The final barrier makes publication precede the workers continuing training. Directory and file `fsync` calls address filesystem persistence boundaries in addition to group order. In a real storage design these are separate correctness mechanisms. [Commit protocol](../minitrain/checkpoint.py#L48-L88)

### Q77. Who writes which files for each layout?

Every rank writes an RNG sidecar. DDP stores model, optimizer, and scaler through rank 0 since they are replicated. PP writes those pieces per stage because stages own different modules. TP, FSDP2, and hybrid pass their canonical model and optimizer state dictionaries to PyTorch Distributed Checkpoint and publish its shard directory alongside the sidecars. The checkpoint reader uses the mode to select the appropriate path. This arrangement avoids a mandatory full-weight gather for the sharded save. A separate portable export gathers model tensors for numerical verification when requested, making that overhead explicit. [Rank-specific writers](../minitrain/checkpoint.py#L60-L72) · [Portable export](../minitrain/checkpoint.py#L122-L138)

### Q78. How do you restore the optimizer as well as parameters under FSDP2?

The target run first constructs its model, applies FSDP2 for the desired group, and creates AdamW from the resulting parameters. `get_state_dict` obtains model and optimizer state structures using canonical names. `dcp.load` populates the target layout from the saved state. `set_state_dict` then applies the recovered values to the module and optimizer. Initializing receiving shards first is what lets the loader fill the correct regions for the target worker count. The verification converts the final checkpoint into a canonical view and compares it against the reference optimizer state, covering moment tensors as well as weights. [PyTorch Distributed Checkpoint](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)

[Implementation in `minitrain/checkpoint.py`, lines 102–110](../minitrain/checkpoint.py#L102-L110)

```python
    if mode in ("fsdp", "tp", "hybrid"):
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

        model, optim = get_state_dict(runner.module, optimizer)
        state = {"model": model, "optimizer": optim}
        dcp.load(state, checkpoint_id=path / "shards")
        set_state_dict(runner.module, optimizer,
                       model_state_dict=state["model"], optim_state_dict=state["optimizer"])
```

### Q79. Why allow worker-count changes only in a narrow case?

The verified migration is explicitly requested, uses FSDP2 at both endpoints, uses two and four workers, and keeps the dataset, global batch, local microbatch, schedule, and model configuration fixed. Dropout is zero. This isolates placement and reduction ordering from stochastic execution. A new topology changes which workers consume random draws and how their RNG streams map to examples. Extending migration to stochastic training would require an explicit RNG mapping for newly created ranks, such as a deterministic per-sample or logical-coordinate scheme. [Migration checks](../minitrain/checkpoint.py#L91-L119)

### Q80. How did you prove you had really migrated a checkpoint?

For 2→4, the test trains a two-rank source through update 2, loads it into a four-rank target, and runs to update 5. The reference uses four ranks throughout. The reverse test swaps the worker counts. I check the journal's `start.step` and `resharded_from_workers`, then compare the final canonical weights and optimizer state. The maximum absolute errors were `1.49e−08` and `3.31e−08`, and AdamW state passed the tolerance in both directions. Checking the journal would detect a fresh target run that reaches a similar loss by coincidence. [Reshard test](../tools/verify.py#L145-L162) · [Measured errors](../results/hybrid/verification.json)

### Q81. Walk through the worker-crash drill.

I launched two DDP workers with one allowed elastic restart. The job commits at update 4. Rank 1 exits abruptly after update 6 in the project's controlled test branch. The launcher replaces the group and `--resume auto` finds update 4. The group reruns updates 5 and 6 using the same data order and proceeds to update 9. I compare the completed checkpoint to an uninterrupted reference and inspect the restart event. The v2 regression measured 5.36 seconds to restored startup, then replayed two updates. The final weights were identical. [Failure drill code](../tools/verify.py#L133-L143) · [Regression results](../results/hybrid/verification.json)

### Q82. What did the 5.36 seconds measure?

The harness subtracts `crash_injected.unix_time` from the replacement group's `start.unix_time`. The trainer emits its `start` event after joining the worker group, initializing the model state, and loading the checkpoint. The difference includes failure detection, launcher overhead, process startup, rendezvous, group initialization, and state load. The two replayed updates take place after that measurement. A storage performance measurement would isolate load time. A job recovery SLO would also include how quickly useful training throughput returns after replay. I describe the reported value as time to restored startup. [Timing calculation](../tools/verify.py#L133-L143)

### Q83. Why did you add a prefix to the rendezvous store?

An early real restart hit a connection error when replacement workers encountered stale NCCL bootstrap information associated with the previous group. `torchrun` can keep a rendezvous store alive across attempts. `Environment.__init__` wraps the store with `PrefixStore` keyed by `TORCHELASTIC_RESTART_COUNT`. The workers in the new attempt share a fresh key namespace, so they exchange their current bootstrap data. The checkpoint directory and logical run stay the same. I would show this as an example of separating communication-group lifetime from training-run lifetime. The regression verifies the replacement actually resumes. [Store initialization](../minitrain/parallel.py#L28-L40)

### Q84. What are the resume modes and what can make a restore fail?

`--resume latest` requires a committed checkpoint in the output directory. `--resume auto` accepts a fresh run and resumes the newest commit when available. An explicit path loads a chosen source into a new output directory or agrees with the current run's newest commit. The trainer rejects attempts to write an existing run from older state. It also checks the signature and protects the directory with `flock`. A missing marker, incompatible manifest, different schedule, unexpected topology, or unreadable shard can fail restore. Ordinary same-layout resume restores CPU and CUDA RNG. The explicit migration path has its own scope. [Resume resolution](../minitrain/train.py#L233-L257)

### Q85. What if a worker dies during checkpoint write?

Before atomic publication, the hidden staging directory is outside `latest()` selection. The next attempt resumes from the previous visible commit and may replay work since then. A later save at the same step can replace the stale staging attempt after acquiring run ownership. If failure occurs after a fully published checkpoint, the commit can be selected and the loader verifies the saved metadata. The injected crash in this project occurs after training updates and between commits. A stronger fault suite would inject failures at each point in the publication sequence, validate payload integrity, and measure recovery from partial or corrupt storage writes. [Atomic publication](../minitrain/checkpoint.py#L48-L88)

### Q86. How does a graceful stop differ from an elastic restart?

A `SIGUSR1` handler records a local stop request. At a reporting boundary the group combines requests with a `MAX` reduction, evaluates, and commits the last completed state before exit. The wall-minutes option uses the same coordinated stop path at reporting boundaries. An abrupt worker exit can end the group before it writes the latest state. The launcher then restores a previous commit and replays missing updates. The same journal can contain repeated step numbers across attempts, so I inspect the pair `(attempt,step)` and the checkpoint event. I use graceful stop in maintenance and the abrupt drill to prove automated recovery. [Stop and commit loop](../minitrain/train.py#L300-L337)

### Q87. Are training checkpoints and activation checkpoints related?

They serve different storage lifetimes. Activation checkpointing is a within-update GPU memory tradeoff. It recomputes forward activations during backward. Training checkpoints write sufficient model, optimizer, schedule, data position, and RNG state to resume after an interruption. The project switches activation recomputation inside `Transformer.forward` and calls the persistent save protocol after completed updates. In an interview I explicitly name which resource and time horizon I'm describing. It is possible to use both in one DDP job because their concerns are independent. [Activation path](../minitrain/model.py#L113-L126) · [Persistent save](../minitrain/checkpoint.py#L48-L88)

### Q88. How would you choose checkpoint frequency on a longer run?

I would measure synchronous save duration and size, then set a target for maximum replay and total I/O overhead. A checkpoint every `K` updates bounds lost progress by roughly `K−1` completed attempts when conditions are ideal and publishing succeeds. Shorter intervals reduce replay but increase periodic stalls and storage writes. The elastic recovery time to resume also depends on the storage bandwidth and launcher. For a higher-scale implementation I would compare synchronous and asynchronous saves while checking that buffered tensors remain consistent. Measure time to return to steady-state training, which includes resumed initialization and replay. [Observed checkpoint times in training log](../results/training.jsonl)

## Benchmarking and operational debugging

### Q89. How does MiniTrain measure distributed throughput correctly?

Warmup happens before the timed window. The code synchronizes CUDA and the process group before starting, then synchronizes again before reading the end time. It takes the maximum elapsed time across ranks because the slowest rank determines the usable update time. The numerator is `measured_updates × global_batch × sequence_length`, so repeated TP copies are excluded. The benchmark skips validation and disk checkpoints, and profiler traces come from separate launches. I can reproduce the calculation from `metrics.jsonl`: total target positions divided by the measured slowest-rank wall time. [Timing implementation](../minitrain/train.py#L277-L317)

### Q90. Is going from two GPUs to four strong or weak scaling here?

It is strong scaling because the global work per attempted update stays fixed. The 91M preset uses 16,384 tokens per update for both GPU counts. DDP moved from 11,570 to 22,354 tokens/s, a ratio of about 1.93× and about 96.6% scaling efficiency relative to a 2× ideal. FSDP2 improved from 9,659 to 18,956 tokens/s, about 1.96×. Weak scaling would keep work per data replica approximately fixed and increase the global batch as replicas increase. Either choice changes how you interpret throughput and possibly changes time to target quality. [Four-GPU comparison](../results/hybrid/RESULTS.md)

### Q91. Why does a fair comparison need both global and local batch sizes?

Global batch fixes total targets and the optimizer objective. Local microbatch controls activation peak, GEMM shapes, accumulation count, and the number of parameter gathers or transfers. The 91M study holds local microbatch at four. Pure four-rank data parallelism has four replicas and four microbatches on each. Four-rank hybrid has two replicas and eight microbatches on each TP worker. That difference is part of executing the same logical batch with a different layout. Reporting both shapes prevents an interviewer from assuming that every mode does the same number of local forward calls. [Study arguments](../tools/scale_study.py#L15-L19) · [Parallel degrees](../minitrain/parallel.py#L111-L135)

### Q92. What makes the memory fit probe a valid controlled experiment?

The three modes share four physical GPUs, the same checkpoint-free benchmark path, a 214M model, context length 768, and a global batch of 64. The runner starts from the largest legal power of two for each layout and halves after a recognized memory-related failure. A fit completes one warmup and two timed updates, which exercises AdamW state and backward. The results specify both the local fit and unchanged global batch. The fit boundary applies to the tested grid, context, and driver. [Fit protocol and logs](../results/hybrid/RESULTS.md)

### Q93. What happened with the old NVIDIA driver during the capacity tests?

At larger candidate batches, PyTorch tried to format a failing allocation and hit an unavailable NVML symbol on the server's driver. The console showed an internal diagnostic error with the missing symbol. The capacity tool records that specific failure as `nvml_allocator_error` if a run has entered training, and keeps a separate `cuda_oom` classification for explicit CUDA OOM. Other errors are raised. Smaller candidate runs then gave real successful fit measurements. I would present the logged failures and tested fits without treating every driver error as an OOM. [Capacity handling](../tools/scale_study.py#L46-L69) · [PyTorch allocator path](https://github.com/pytorch/pytorch/blob/v2.7.1/c10/cuda/CUDACachingAllocator.cpp#L1177)

### Q94. How do allocated, reserved, and device-used memory differ?

Allocated memory measures live memory tracked by PyTorch's CUDA allocator. Reserved memory is what the allocator holds from the CUDA runtime, including cached blocks ready for reuse. Device-used memory from `nvidia-smi` has a broader scope and may include context, NCCL buffers, library allocations, and other processes. The peak in MiniTrain resets after warmup and reports `max_memory_allocated` for each rank. The persistent model, grad, and optimizer breakdown is a different accounting view. To diagnose OOM I would inspect all three quantities plus device occupancy and the rank that fails first. [Memory metrics implementation](../minitrain/train.py#L161-L182)

### Q95. Where are the profiler regions set and how would you read a trace?

`make_profiler` attaches CPU and, when available, CUDA activities. The trainer calls `profiler.step()` once per attempted update. The source creates `record_function` scopes for forward, backward, optimizer, and pipeline phases. In Perfetto I would find an active update, inspect the rank's CPU launch lanes and CUDA streams, then identify collectives relative to computation. I would separate synchronization waits from launch times and check stage imbalance in PP. The separate hybrid trace illustrates both communication axes. When reporting speed, use the unprofiled measurement runs and refer to the timeline for mechanisms. [Profiler setup](../minitrain/train.py#L148-L158) · [Annotated timeline](../results/hybrid/hybrid-trace.png)

### Q96. How is overlap measured and why union intervals?

The summarizer groups GPU kernel intervals into NCCL communication and other GPU work. It merges overlapping intervals within each lane so concurrency inside one lane is counted once. It calculates the intersection duration and divides by total communication union duration. For communication `[0,4]` and `[2,6]`, union length is six. Compute `[3,5]` overlaps two, so the fraction is one third. The result is timing overlap on the observed rank. A stronger analysis would add transfer sizes, actual process groups, link metrics, and dependencies on the update's critical path. [Trace interval math](../tools/trace_summary.py#L9-L53)

### Q97. How would you interpret the PCIe ordering experiment in a skeptical interview?

It compares the same four physical GPUs in two logical orders. By interleaving, I change both axes' link paths. The medians differed by less than 3% and repeat ranges overlap. I would describe this as a small observed layout difference whose sign could vary across repeats or workloads. It provides a working method for testing topology. To make a stronger claim about TP specifically I would isolate the TP-link effect, increase repeats, record GPU clocks and background load, and examine per-group timing. The same-device experiment controls hardware set but still has the limits of a shared one-node environment. [Placement study and repeat ranges](../results/hybrid/RESULTS.md)

### Q98. How can a long benchmark continue after a GPU becomes occupied?

`tools.scale_study` checks residency and current utilization before launches, with a short retry window for telemetry lag. It stores complete cases in an atomically replaced JSON report. `--resume-study` requires the same ordered devices and data manifest checksum, then skips finished throughput and fit cases. `.study.lock` keeps concurrent runners from updating the same report. New case directory names avoid silently reusing a failed case's outputs. The result is a restartable measurement workflow for a shared server. Command failures stay visible in the console logs for diagnosis. [Study resume logic](../tools/scale_study.py#L72-L123)

### Q99. Which process would you examine first if the others appear stuck in NCCL?

I would find the first rank that emitted an exception or stopped reaching a known boundary. Peers blocked in a collective are often waiting on that rank after its real failure. I would capture all per-rank console output, then verify rank counts, selected devices, rendezvous identity, process-group order, and expected tensor shapes. In PP, a shape or dtype mismatch can affect matching sends and receives. In hybrid, membership or branch changes can mismatch the collective path within an axis. If the issue happens after restart, I would compare elastic attempt prefixes and confirm the restored `start` event. [Process-group initialization](../minitrain/parallel.py#L21-L57)

### Q100. How would you debug a four-GPU run that gets a good loss but drifts from reference?

Use a fixed batch or known block list, deterministic settings, identical initial weights, and strict shape logging. Verify that TP peers get exactly the same IDs and DP replicas get disjoint IDs. Compare logits before backward, compare gradients before clip, then compare unique squared-norm contributions and the applied coefficient. If those match, compare AdamW initial state, decay groups, and LR. Test with an active clip threshold to catch duplicate shards. For repeated steps, examine RNG and optimizer state. A plausible aggregated loss is compatible with a placement or objective error, which makes the one-step tensor comparison valuable. [Verification comparisons](../tools/verify.py#L55-L96)

### Q101. Why might increasing the GPU count reduce throughput on this engine?

More ranks can reduce matrix sizes and computation per rank while adding launch, synchronization, and communication overhead. TP needs layer-level collective results before every downstream layer. FSDP2 creates parameter gather and reduction work. A small model may already fit well under DDP and get little benefit from additional sharding or from a larger communicator. To diagnose a regression I would control work, compare local batch sizes, inspect per-rank traces and GPU clocks, and identify whether CPU launch overhead, link traffic, or compute dominates. The 91M hybrid's extra headroom came with a lower measured token rate than the pure four-worker baselines. [Measured tradeoff](../results/hybrid/RESULTS.md)

### Q102. Explain what an MFU estimate would add to the benchmark.

Model FLOP utilization estimates achieved model FLOPs per second divided by peak hardware FLOPs for the relevant dtype and devices. A rough dense-transformer estimate for training is around `6P` FLOPs per token from forward and backward matrix multiplication. That approximation skips several costs, including attention's sequence-dependent terms, and treats some parameters as if they were used in dense matrix multiplies. I would specify the FLOP model, precision, number of devices, measured throughput window, and official peak figure. MiniTrain currently reports measured tokens per second and memory. MFU would be an additional modeled metric with explicit assumptions.

### Q103. How could you improve input throughput if the CPU path becomes the bottleneck?

I would first measure time spent gathering memmapped rows, casting, pinning, and moving them to the GPU. Then I could preallocate reusable pinned buffers, use a producer queue or dedicated transfer stream, and double-buffer the device input. I would preserve deterministic global order across ranks and avoid reusing a pinned buffer before its asynchronous copy completes. On a multi-node cluster, I would also consider data locality, shard assignment, and local caching. A fair before/after comparison would keep model, batch geometry, dataset order, and GPU topology fixed while recording CPU and GPU timelines. [Current input path](../minitrain/data.py#L27-L43)

### Q104. How would you implement an asynchronous checkpoint safely?

I would stage a consistent snapshot at an update boundary and ensure the storage writer owns stable bytes or completed device-to-host copies. Then the trainer can continue while a separate task writes the shards. The design needs bounded in-flight snapshots, worker failure handling, and a commit marker only after all pieces finish. I would measure save duration, additional CPU or pinned memory, pause time, and replay risk. Test a crash while the background writer is active and confirm that `latest` still selects the last complete state. MiniTrain's synchronous staging protocol gives a clear starting invariant. [Current publication protocol](../minitrain/checkpoint.py#L48-L88)

### Q105. How would you expand the test suite beyond the current fixture?

I would add tests for a failure inside checkpoint staging, missing payloads, and restart after a real node outage. For math I would compare loss, gradients, and optimizer updates across several model shapes and precisions, including dropout and uneven-length cases if supported. For pipeline I would check multiple legal boundaries and both schedules. For performance I would increase repetition count, record clocks and topology, and evaluate changes against the observed spread across repeats. The current fixture is quick and detects important invariants. Broader tests would expand the evidence on shape, storage, and cluster behavior. [Existing verifier](../tools/verify.py)

### Q106. How would you extend the four-GPU trainer to multiple nodes?

I would specify process placement, network interfaces, rendezvous, and the checkpoint backend first. The current loopback bootstrap is chosen for one server. Across hosts I would choose an accessible rendezvous and network path and collect host and GPU topology before assigning mesh dimensions. Keep latency-sensitive TP groups on fast links where possible, then measure the tradeoffs for data groups across hosts. I would add rank-local logging, shared data visibility, restart-in-place and node-loss tests, and a scale study with matched work. One-node measurements can validate implementation choices while cross-node communication and failures require their own evidence. [Single-node environment](../minitrain/parallel.py#L21-L40)

### Q107. How do you know a timing improvement translates into a better training run?

I would track useful optimizer updates, held-out loss, and time to reach a fixed validation threshold. Tokens per second can increase while instability, loss-scale skips, or a changed global batch alter convergence. A controlled throughput study isolates system execution under a shared objective. A time-to-quality study validates a complete training choice. I would use the same tokenizer, validation targets, model initialization protocol, and evaluation cadence when comparing methods. Report both resource throughput and quality trajectory. In MiniTrain the real pretraining experiment supplies a held-out curve, while the scale study isolates execution speed. [Training loss and matched benchmarks](../results/RESULTS.md)

### Q108. If you wanted a larger vocabulary, where would you look for a bottleneck?

The embedding and independent head both grow with `V×d`, and logits grow with `B×L×V`. I would inspect the final stage on PP and the replicated head on TP. The explicit FP32 cast at the loss can make the vocabulary allocation even more visible. Options include a vocab-parallel head, a fused loss, or a different tokenization tradeoff. An exact vocab-parallel cross-entropy must compute the global log-sum-exp across vocabulary shards and recover the target score from the owning shard. It would need a single-GPU equivalence check before benchmarking. [Current head and loss](../minitrain/model.py#L90-L100)

### Q109. What would improve the 91M hybrid's throughput?

I would profile group-specific communications, local GEMM efficiency, and overlap. Then change one factor at a time, such as local microbatch size, FSDP wrap granularity, or rank placement. Some improvements reduce launches, some increase compute per rank, and others retain more gathered weights to save communication at a memory cost. A larger workload can amortize TP overhead differently. I would keep the effective batch fixed for the systems comparison and report the resulting peak memory alongside throughput. The short current runs already show that the fastest layout and the lowest-memory layout can differ. [Measured throughput and memory](../results/hybrid/RESULTS.md)

### Q110. What is the most convincing way to close the interview story?

I would state the decision and the evidence. “I chose DDP for the fast matched workload because it delivered 22.4k tokens/s on four T4s. The hybrid reduced the peak and fit a larger per-replica microbatch on the memory-stress model. I could trust those runs because I checked updates against a single-GPU reference and tested resume and worker failure.” Then show the benchmark report or one annotated trace. If asked what comes next, pick one measurable extension such as cross-node scale, asynchronous checkpointing, or time to validation quality, and describe the test that would make you trust it. [Benchmark report](../results/hybrid/RESULTS.md)

## Mock interviews and self-checks

### Round 1. Project screen in five minutes

- Answer Q01 in 35 seconds. Frame one concrete systems problem and the measured result.
- Answer Q03 on a whiteboard. For each layout identify rank-local ownership, example ownership, and the collective.
- Answer Q06 and close with a decision for the 91M versus the 214M workload.
- Answer Q09 by giving the hardware and experimental scope with the résumé statement.

### Round 2. Code review in 20 minutes

Open `PackedTokens.batch`, `ParallelModel.batch_step`, `clip_gradients`, and `checkpoint.save` in that order. For each function, identify its inputs and outputs, explain the correctness invariant, give a concrete failure mode, and name one test. Then draw the hybrid mesh and derive the loss weighting for a global batch of 64. The interviewer should be able to trace the same batch through data placement, backward, optimizer step, and checkpoint publication without relying on names alone.

### Round 3. On-call investigation in 20 minutes

Start from a report that a resumed run shows duplicate step numbers and below-expected GPU utilization. Separate the worker-restart question from performance. Read attempt numbers, checkpoint marker, loaded update, and original LR schedule first. Establish whether replay is expected. Next inspect one CUDA trace at rank level, then check local microbatch, communication groups, and device visibility. Give a hypothesis and a discriminating measurement for each plausible cause. Finish with a rollback or next diagnostic that stays within the run directory and preserves evidence.

### Score your answer

| Level | What the answer contains |
| --- | --- |
| Basic | A correct definition and the name of the relevant mode or file |
| Solid | A concrete shape or state invariant and the exact method or line range implementing it |
| Strong | An experiment that could falsify the claim, the measured value, and the condition under which it applies |
| Excellent | A failure mode, a concrete diagnostic, and an engineering decision supported by the result |

## Source snapshot

The implementation excerpts and line references use the server source snapshot with combined SHA-256 `6e69a552c1e424a9620fce7519c3d27bbc1114a9d092b5e01aba590558d8a4b0`. Use the [tutorial](INTERVIEW_TUTORIAL.md) for a linear code walkthrough and the [four-GPU study](../results/hybrid/RESULTS.md) for results and raw logs.
