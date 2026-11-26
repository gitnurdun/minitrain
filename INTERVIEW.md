# Explaining MiniTrain in an AI infrastructure interview

Start with what you built and what you measured. MiniTrain starts from a randomly initialized decoder, fits a tokenizer on the training split, and executes the same next-token objective through four placements. The throughput comparisons use a fixed 16,384 tokens per update, and the main model trains on five books with two held-out volumes. Use `results/RESULTS.md` for the measured numbers.

## What crosses the GPUs

| Mode | Rank ownership | Rank inputs | Communication |
| --- | --- | --- | --- |
| DDP | Full weights, gradients, and optimizer on each GPU | Different examples | Gradient all-reduce. With accumulation, synchronization happens on the last backward. |
| TP | A subset of the attention heads and MLP channels. Embedding, head, and norms are replicated. | Same examples | Column-wise projections produce local activations. Row-wise projections add the partial output across ranks. Backward also communicates gradients. |
| PP | Embedding and blocks 0–2 on rank 0. Blocks 3–5, norm, and output head on rank 1. | Successive microbatches of the same global batch | Hidden activations move forward and their gradients move backward. The final stage computes the loss. |
| FSDP2 | Shards of parameters, gradients, and optimizer state | Different examples | All-gather temporarily materializes each parameter group for computation. Reduce-scatter averages gradients and returns each rank its shard. |

There are two kinds of microbatching in this project. DDP splits an effective batch into repeated local forwards and backwards to control memory, then averages gradients across ranks. PP uses microbatches to keep both stages busy on different examples. GPipe executes forwards before backwards. 1F1B interleaves one forward with one backward during the steady portion, subject to warmup and drain bubbles.

## Follow a single update

1. The trainer selects global blocks from the seed, epoch, and update number. Each block supplies `L + 1` tokens so that inputs and labels are shifted by one.
2. It assigns different slices to data-parallel replicas. TP ranks operate on the same examples, with projection shards computing different partial results. PP ranks use the same microbatch boundaries while operating on different layers.
3. The loss is averaged across target tokens. Each microbatch contributes its share of the accumulated gradient. DDP's all-reduce averages rank gradients once. The PP schedule applies the microbatch averaging for the pipeline.
4. The update applies a global clipping coefficient. A sharded norm counts each weight shard once. FP16 unscales accumulated gradients before clipping and skips the optimizer update if the scaler detects overflow. AdamW applies decay to matrix weights and uses a warmup plus cosine learning-rate schedule.
5. Checkpointing happens between updates. On restart, the next update number reconstructs the input order, and restored per-rank RNG state restores dropout and other random draws. The model, optimizer, and scaler restore the same numerical state for the tested topology.

## Discuss the measurements

- **Scaling.** Divide one-GPU step time by two-GPU step time at fixed total tokens. Divide that speedup by two for efficiency. Explain why reducing compute per GPU can expose communication and CPU scheduling costs.
- **Memory.** Compare actual local parameter, gradient, and optimizer bytes with the allocator peak. The peak includes temporary tensors such as logits, activations, gathered parameters, and workspaces. The larger memory preset makes persistent training-state savings easier to separate from activation peaks.
- **Communication.** Open the per-rank trace and find NCCL collectives or sends on the GPU lanes. In DDP, look for reductions overlapping backward. In FSDP2, look for all-gather before computation and reduce-scatter afterward. Use the PP trace to identify the fill and drain sections. Workloads, timings, and profile collection are logged separately.
- **Recovery.** A worker exits abruptly after update 6. The launcher restarts both workers and the training command loads the checkpoint at update 4. Updates 5 and 6 are replayed. The test checks the final model, optimizer, and RNG against the uninterrupted reference. At this checkpoint interval, recovery cost includes restart latency and two repeated updates.

## Keep claims tied to the experiment

The server has a single node and uses two PCIe-connected Tesla T4s for the matched runs. The benchmark does not establish multi-node scaling. Model size, microbatch shape, topology, and numerical precision affect which mode runs fastest. Perplexity is measured on the held-out text and the fitted tokenizer. A few sampled continuations illustrate behavior but provide no general language-quality measure.

## Four-GPU follow-up

The hybrid mode gives you two communication groups per rank. Tensor-parallel peers compute different pieces of the same layer for the same examples. FSDP2 peers see different examples and exchange shards of the same parameter group. A good correctness check is the clipped update against one GPU. An incorrectly duplicated norm or a different input on TP peers changes that update even when the distributed job runs successfully.

Use [the scaling and placement study](results/hybrid/RESULTS.md) to explain what happens when the model grows or TP peers move across the PCIe topology. For checkpoint portability, describe how both worker counts address the same logical weights and AdamW tensors by name. Distributed Checkpoint reconstructs the new local shards and the update number recovers the next global batch. Distributed reductions can change floating-point addition order when the worker count changes, so the portability test compares against a numerical tolerance.
