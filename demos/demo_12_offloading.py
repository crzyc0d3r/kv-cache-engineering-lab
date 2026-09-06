"""Cache offloading: move idle KV blocks to CPU memory and back on demand.

Offloading frees GPU memory without deleting data; the total byte count
across GPU + CPU is unchanged and the trade-off is transfer time when a
sequence resumes. Engines expose it at runtime, e.g.:

    vllm serve "$MODEL_ID" --kv-offloading-size 16 --kv-offloading-backend native
"""


def main() -> None:
    gpu_cache = ["cache-a", "cache-b"]
    cpu_cache = []

    # Cache C needs GPU space, so cache A moves to CPU memory.
    cpu_cache.append(gpu_cache.pop(0))
    gpu_cache.append("cache-c")

    print("GPU after cache C arrives:", gpu_cache)
    print("CPU after cache C arrives:", cpu_cache)

    # Cache A is needed again, so it returns to the GPU.
    cpu_cache.remove("cache-a")
    cpu_cache.append(gpu_cache.pop(0))
    gpu_cache.append("cache-a")

    print("GPU after cache A returns:", gpu_cache)
    print("CPU after cache A returns:", cpu_cache)


if __name__ == "__main__":
    main()
