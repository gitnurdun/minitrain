# MiniTrain four-GPU study

The main study used Tesla T4s 4, 5, 6, 7 on the same PCIe switch. All layouts used the same packed Gutenberg corpus, model, FP32 optimizer settings, and global batch. Checkpoint tests used the smaller engine fixture.

## Matched throughput

The 91,245,312-parameter decoder processed 16,384 tokens per update. Each measurement used four warmup updates and ten timed updates, with two repetitions. Peak memory is the maximum allocated on any rank across both runs.

| Layout | Median tokens/s | Repeat range | Median s/update | Peak GiB/GPU |
| --- | ---: | ---: | ---: | ---: |
| DDP · 2 GPUs | 11,570 | 11,504–11,635 | 1.416 | 2.54 |
| FSDP2 · 2 GPUs | 9,659 | 9,614–9,704 | 1.696 | 1.58 |
| DDP · 4 GPUs | 22,354 | 22,252–22,456 | 0.733 | 2.54 |
| FSDP2 · 4 GPUs | 18,956 | 18,921–18,990 | 0.864 | 1.23 |
| FSDP2 × TP · 4 GPUs | 10,948 | 10,755–11,142 | 1.497 | 0.96 |

DDP scaled **1.93×** from two to four GPUs. FSDP2 scaled **1.96×**. The hybrid layout reached **58%** of four-GPU FSDP2 throughput and used **0.96 GiB** peak per GPU. [Scaling chart](scaling-comparison.png)

## Capacity probe

The longer-context workload used GPUs 2, 4, 5, 6 and processed 49,152 tokens per update at context length 768. The runner started at the largest legal power-of-two microbatch and halved it after a memory-related failure. A fit had to complete a warmup and two measured updates. Local microbatch size counts sequences per data replica. In the hybrid mode a TP pair is one replica.

| Layout | Failed microbatches | Largest fitting local microbatch | Peak GiB/GPU | Tokens/s at fit |
| --- | ---: | ---: | ---: | ---: |
| DDP | 16 (NVML diagnostic) | 8 | 12.31 | 10,182 |
| FSDP2 | 16 (NVML diagnostic) | 8 | 9.11 | 10,164 |
| FSDP2 × TP | 32 (NVML diagnostic) | 16 | 11.75 | 7,660 |

The capacity preset has **213,943,296 parameters**. The hybrid fit 16 sequences per replica while DDP and FSDP2 fit eight. Each configuration still processes 64 sequences per update. The server’s older driver lacks an NVML symbol used when PyTorch formats a failing allocation. These cases retain the distinct `nvml_allocator_error` status and their original console logs. [PyTorch 2.7.1 allocator code](https://github.com/pytorch/pytorch/blob/v2.7.1/c10/cuda/CUDACachingAllocator.cpp#L1177)

## PCIe rank placement

The placement experiment used the same physical GPUs in both layouts. The paired order keeps the TP peers on the same PCIe switch. The interleaved order sends TP collectives between switches within the same NUMA node. FSDP2 peers swap paths at the same time. Run order was paired, interleaved, interleaved, paired.

| Layout | Physical rank order | Median tokens/s | Repeat range |
| --- | --- | ---: | ---: |
| Paired | `0, 1, 4, 5` | 9,787 | 9,672–9,902 |
| Interleaved | `0, 4, 1, 5` | 10,061 | 9,644–10,478 |

Paired throughput was **2.7% lower** in these runs. The repeat ranges overlap. The experiment measures the net effect of exchanging the two axes’ link paths. [GPU topology](gpu-topology.txt)

## Updates and checkpoint portability

The four-GPU tests compare a clipped update with a single-GPU reference. Same-layout resume checks weights, AdamW state, and RNG state. The two-GPU pipeline regression also passed.

| Layout | Max absolute error after one update | Max absolute weight error after resume |
| --- | ---: | ---: |
| DDP · 4 GPUs | 1.68e-07 | 1.86e-09 |
| TP · 4 GPUs | 1.07e-06 | 0 |
| FSDP · 4 GPUs | 1.68e-07 | 0 |
| HYBRID · 4 GPUs | 8.01e-07 | 0 |
| PP · 2 GPUs | 0 | 0 |

FSDP2 loaded an update-2 checkpoint into both target worker counts, then finished with the same global example order. AdamW state matched the reference within numerical tolerance in both directions.

| Worker count change | Final max absolute weight error |
| --- | ---: |
| 2 → 4 | 1.49e-08 |
| 4 → 2 | 3.31e-08 |

The original worker-crash regression also passed in 5.36 seconds with identical final weights.

## GPU trace

The separate profiling run used GPUs 2, 4, 5, 6. Rank 0 recorded 2,028 all-reduce kernels, 600 all-gather kernels and 315 reduce-scatter kernels. Identified NCCL kernels overlapped other GPU kernels for 15.2% of their time on that rank. The annotated excerpt shows both communication axes within one short window.

[Annotated trace](hybrid-trace.png) · [Trace generation commands](../../README.md#verify-and-measure)

[Run logs](hybrid-logs.tar.gz)
