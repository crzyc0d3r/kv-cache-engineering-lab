"""Compressed sparse attention: store compressed groups, read a selection.

Neighbouring token entries are combined into one compressed entry (factor m
cuts storage to n/m); a selector then reads only the top-k compressed
entries per query, with a small sliding window preserving recent detail.
Used by DeepSeek V4. Must be built into the model and its training.
"""

full_token_entries = 32
tokens_per_group = 4
selected_entries = 2


def main() -> None:
    compressed_entries = full_token_entries // tokens_per_group

    print("full token entries:", full_token_entries)
    print("compressed entries stored:", compressed_entries)
    print("compressed entries read:", selected_entries)
    print("storage reduction:", f"{full_token_entries / compressed_entries:.0f}x")


if __name__ == "__main__":
    main()
