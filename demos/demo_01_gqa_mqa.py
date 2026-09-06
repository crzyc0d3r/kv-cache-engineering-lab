"""Grouped-query and multi-query attention: cache fewer KV heads.

MHA gives each query head its own KV head; GQA groups query heads so each
group shares one KV pair; MQA shares a single KV pair across all query heads.
Cached scalars per layer = 2 (K and V) * kv_heads * tokens * head_size.
"""

query_heads = 8
tokens = 6
head_size = 8


def main() -> None:
    for name, kv_heads in [("MHA", 8), ("GQA", 2), ("MQA", 1)]:
        queries_per_kv_head = query_heads // kv_heads
        mapping = [head // queries_per_kv_head for head in range(query_heads)]
        cached_scalars = 2 * kv_heads * tokens * head_size

        print(name, "mapping:", mapping)
        print(name, "cached scalars:", cached_scalars)


if __name__ == "__main__":
    main()
