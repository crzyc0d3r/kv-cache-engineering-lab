"""Sliding-window attention: local layers retain only the latest W tokens.

The cache for a local layer is a fixed-size ring buffer; the retained range
shifts forward as tokens arrive while the allocation stays constant. Models
mix local and global layers (e.g. a repeating five-local + one-global block
with a 1,024-token local window and full-context global layers).
"""

window_size = 4


def main() -> None:
    retained_positions = []

    for position in range(10):
        retained_positions.append(position)

        if len(retained_positions) > window_size:
            retained_positions.pop(0)

        print(f"after token {position}: {retained_positions}")

    print("maximum retained positions:", window_size)


if __name__ == "__main__":
    main()
