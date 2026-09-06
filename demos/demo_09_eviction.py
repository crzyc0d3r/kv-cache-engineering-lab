"""Eviction: keep a fixed token budget of recent tokens plus heavy hitters.

H2O-style eviction retains the most recent positions plus older positions
with the highest accumulated attention scores, discarding the rest. Related
schemes pick prompt positions from an observation window (SnapKV) or give
lower layers larger budgets (PyramidKV). Importance shifts across turns, so
evaluate with realistic multi-turn traces, not just needle-in-a-haystack.
"""

scores = [9.0, 0.2, 4.0, 0.1, 0.3, 6.0, 0.2, 0.4, 0.1, 0.2]
budget = 6
recent_count = 2


def main() -> None:
    positions = list(range(len(scores)))
    recent = positions[-recent_count:]
    older = positions[:-recent_count]

    heavy_hitter_count = budget - recent_count
    heavy_hitters = sorted(
        older,
        key=lambda position: scores[position],
        reverse=True,
    )[:heavy_hitter_count]

    retained = sorted(heavy_hitters + recent)

    print("heavy hitters:", sorted(heavy_hitters))
    print("recent positions:", recent)
    print("retained positions:", retained)
    print("cache entries:", len(retained), "of", len(scores))


if __name__ == "__main__":
    main()
