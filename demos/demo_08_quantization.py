"""KV cache quantization: same entries, fewer bits per stored number.

A scale maps float values to small integer codes (4-bit here); dequantizing
multiplies codes by the scale. Outliers widen the shared scale and cost
precision for everything else, which is why schemes like KIVI group keys
per-channel and values per-token. Engines expose this at runtime, e.g.:

    vllm serve "$MODEL_ID" --kv-cache-dtype fp8
"""

import numpy as np


def main() -> None:
    values = np.array([-1.0, -0.55, -0.10, 0.25, 0.60, 1.0])
    bits = 4
    largest_code = 2 ** (bits - 1) - 1
    scale = np.max(np.abs(values)) / largest_code

    codes = np.rint(values / scale)
    codes = np.clip(codes, -largest_code, largest_code).astype(np.int8)
    restored = codes * scale

    print("original values:", values.tolist())
    print("4-bit codes:", codes.tolist())
    print("restored values:", np.round(restored, 3).tolist())
    print("raw payload:", len(values) * 16, "bits ->", len(values) * 4, "bits")


if __name__ == "__main__":
    main()
