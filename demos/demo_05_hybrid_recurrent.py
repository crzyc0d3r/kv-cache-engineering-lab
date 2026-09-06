"""Hybrid recurrent layers: replace a growing KV cache with fixed-size state.

Recurrent linear-attention layers (Mamba-style, Gated DeltaNet) keep a
fixed-size state matrix regardless of sequence length, while full-attention
layers grow per token. Hybrids interleave the two (e.g. Qwen3-Next's 3:1
recurrent-to-attention blocks, Jamba's 7:1) so only a fraction of layers
grow a KV cache.
"""

width = 64
bytes_per_value = 4


def main() -> None:
    attention_values_per_token = 2 * width
    recurrent_state_values = width * width

    for tokens in [128, 4096]:
        attention_kb = tokens * attention_values_per_token * bytes_per_value // 1024
        recurrent_kb = recurrent_state_values * bytes_per_value // 1024

        print(f"{tokens} tokens")
        print("  attention KV:", attention_kb, "KB")
        print("  recurrent state:", recurrent_kb, "KB")


if __name__ == "__main__":
    main()
