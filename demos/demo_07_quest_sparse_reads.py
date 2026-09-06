"""Query-aware sparse reads (Quest): read fewer pages, keep everything stored.

The cache is divided into pages; each page stores element-wise min and max of
its keys. For each query, page summaries are scored with an upper bound on
attainable attention weight and only the top-scoring pages are loaded. The
full cache stays resident: this cuts cache traffic and attention work, not
memory footprint. See https://github.com/mit-han-lab/Quest for the original
system (up to 7.03x lower self-attention latency reported).
"""

import numpy as np


def main() -> None:
    pages = np.array([
        [[1, 0], [2, 1]],
        [[5, 1], [4, 2]],
        [[0, 6], [1, 5]],
        [[-2, -1], [-1, 0]],
    ])
    query = np.array([1.0, 0.5])

    page_min = pages.min(axis=1)
    page_max = pages.max(axis=1)
    page_scores = np.maximum(query * page_min, query * page_max).sum(axis=1)
    selected_pages = np.argsort(page_scores)[-2:]

    for page, score in enumerate(page_scores):
        print(f"page {page} score: {score:.1f}")

    print("selected pages:", np.sort(selected_pages).tolist())
    print("KV entries read:", len(selected_pages) * 2, "of", pages.size // 2)
    print("KV entries still stored:", pages.size // 2)


if __name__ == "__main__":
    main()
