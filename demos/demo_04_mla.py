"""Multi-head latent attention (MLA): cache a compressed latent per token.

Instead of full per-head keys and values, the hidden state is projected to a
small latent vector (plus a rotary key component) and cached; learned
projections recover what attention needs at decode time. Introduced by
DeepSeek-V2 (93.3% reported KV cache reduction). Requires training.
"""

kv_heads = 4
head_size = 8


def main() -> None:
    standard_keys = kv_heads * head_size
    standard_values = kv_heads * head_size
    standard_total = standard_keys + standard_values

    mla_latent = 8
    mla_rotary_key = 4
    mla_total = mla_latent + mla_rotary_key

    print("standard cache:", standard_keys, "key +", standard_values, "value")
    print("MLA cache:", mla_latent, "latent +", mla_rotary_key, "rotary key")
    print("stored scalars per token:", standard_total, "->", mla_total)
    print(f"example reduction: {standard_total / mla_total:.2f}x")


if __name__ == "__main__":
    main()
