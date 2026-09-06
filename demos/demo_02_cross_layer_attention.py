"""Cross-layer attention (CLA): share one KV cache across adjacent layers.

With a sharing factor of two, two layers point at the same cached KV set,
halving the number of unique layer caches. Compounds with GQA/MQA because it
reduces a different term of the cache formula. Requires training, not a flag.
"""

tokens = 32
kv_heads = 2
head_size = 8


def main() -> None:
    one_layer_cache = 2 * tokens * kv_heads * head_size
    shared_cache = {"stored_scalars": one_layer_cache}
    layer_caches = [shared_cache, shared_cache]

    separate_total = 2 * one_layer_cache
    shared_total = shared_cache["stored_scalars"]

    print("layers point to same cache:", layer_caches[0] is layer_caches[1])
    print("two separate layer caches:", separate_total, "scalars")
    print("one shared layer cache:", shared_total, "scalars")


if __name__ == "__main__":
    main()
