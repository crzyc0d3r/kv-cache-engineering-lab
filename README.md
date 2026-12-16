# KV cache engineering

Twelve small, runnable demonstrations of the techniques used to control KV cache
memory and read cost when serving large language models.

## Why

Model weights stay roughly fixed during inference; the KV cache does not. It grows
with every generated token, and each active sequence needs its own copy — for
Llama 3.1 70B, a single 128K-token sequence needs about 40 GiB of BF16 KV cache.
That creates two distinct costs: the cache **occupies GPU memory**, and attention
layers must **repeatedly read it**. For a standard attention layer stack, the per-sequence cache in bytes is

```math
B_{\mathrm{KV}} = 2 L H_{\mathrm{KV}} T d b
```

The factor of two accounts for keys and values. The remaining factors are
layers $`L`$, KV heads $`H_{\mathrm{KV}}`$, tokens $`T`$, head size $`d`$ and bytes per value $`b`$.

Each demo isolates one technique with a few dozen lines of plain Python, so you can
see exactly which term it shrinks (or, for read-side techniques, why memory stays
the same while traffic drops).

## Technique map

![KV cache engineering · Architecture and data flow](docs/architecture.svg)

## Code map

| File | Technique | What it shows |
| --- | --- | --- |
| [`demos/demo_01_gqa_mqa.py`](demos/demo_01_gqa_mqa.py) | GQA / MQA | Query-to-KV head mappings and cached-scalar counts for MHA vs GQA vs MQA |
| [`demos/demo_02_cross_layer_attention.py`](demos/demo_02_cross_layer_attention.py) | Cross-layer attention | Two layers pointing at one shared cache object → half the unique layer caches |
| [`demos/demo_03_sliding_window.py`](demos/demo_03_sliding_window.py) | Sliding windows | A fixed-size window whose retained range shifts while allocation stays constant |
| [`demos/demo_04_mla.py`](demos/demo_04_mla.py) | Multi-head latent attention | Per-token storage of full K/V vs a compressed latent + rotary key |
| [`demos/demo_05_hybrid_recurrent.py`](demos/demo_05_hybrid_recurrent.py) | Hybrid recurrent layers | Attention cache growth vs a fixed-size recurrent state across sequence lengths |
| [`demos/demo_06_compressed_sparse.py`](demos/demo_06_compressed_sparse.py) | Compressed sparse attention | Group-compress stored entries, then read only a selected subset |
| [`demos/demo_07_quest_sparse_reads.py`](demos/demo_07_quest_sparse_reads.py) | Query-aware sparse reads | Page min/max summaries scored per query; top pages loaded, all stay resident |
| [`demos/demo_08_quantization.py`](demos/demo_08_quantization.py) | Quantization | 4-bit scale/code round trip and the bit-payload reduction |
| [`demos/demo_09_eviction.py`](demos/demo_09_eviction.py) | Eviction | Fixed budget of recent tokens + attention heavy hitters |
| [`demos/demo_10_paging.py`](demos/demo_10_paging.py) | Paging | Block-pool allocation with non-contiguous blocks reused across requests |
| [`demos/demo_11_prefix_reuse.py`](demos/demo_11_prefix_reuse.py) | Prefix reuse | Chained block keys giving cache hits on shared prompt prefixes |
| [`demos/demo_12_offloading.py`](demos/demo_12_offloading.py) | Cache offloading | KV blocks migrating GPU→CPU and back on demand |
| [`run_all.py`](run_all.py) | — | Runs every demo in order with a banner between each |

The demos are independent — each is a standalone script with no shared state — and
`run_all.py` simply imports and runs them in numeric order.

## Combining techniques

Techniques compose when they cut different terms: starting from a 40 GB GQA cache,
cross-layer sharing (÷2 layers) → 20 GB, FP8 (÷2 bytes) → 10 GB, a 50% token
budget → 5 GB. The multiplication is useful for capacity planning, but it hides
model-quality and kernel-support constraints: head/layer/latent changes must be
trained in, quantization adds error, eviction discards context, and the serving
engine must support the layout.

## Run

```bash
pip install -r requirements.txt
python run_all.py            # everything
python demos/demo_10_paging.py   # or any single demo
```

Only NumPy is required (demos 7 and 8); the rest is standard library.

## References

- [vLLM](https://github.com/vllm-project/vllm) — PagedAttention, prefix caching, FP8 KV cache, offloading flags
- [Quest](https://github.com/mit-han-lab/Quest) — query-aware KV cache sparsity
- [KIVI](https://github.com/jy-yuan/KIVI) — 2-bit KV cache quantization
- [SnapKV](https://github.com/FasterDecoding/SnapKV) — observation-window eviction
- [H2O](https://github.com/FMInference/H2O) — heavy-hitter oracle eviction
