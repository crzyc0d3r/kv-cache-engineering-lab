"""Paging (PagedAttention): allocate the cache in fixed-size blocks.

The GPU cache is divided into equal blocks holding a fixed number of tokens;
a request maps its logical sequence onto non-contiguous blocks drawn from a
shared pool and returns them on completion, driving allocation waste to near
zero (the approach behind vLLM, https://github.com/vllm-project/vllm).
"""


def main() -> None:
    free_blocks = [0, 1, 2, 3, 4, 5]

    request_a = free_blocks[:3]
    free_blocks = free_blocks[3:]

    request_b = free_blocks[:2]
    free_blocks = free_blocks[2:]

    free_blocks.extend(request_a)
    free_after_a = free_blocks.copy()
    request_c = free_blocks[:2]
    free_blocks = free_blocks[2:]

    print("request A blocks:", request_a)
    print("request B blocks:", request_b)
    print("free after A finishes:", free_after_a)
    print("request C blocks:", request_c)


if __name__ == "__main__":
    main()
