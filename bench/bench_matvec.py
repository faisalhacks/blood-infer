"""Pure Python 3 baseline for 512x512 FP32 and Q8_0 matvec (NumPy not installed).

Usage:
    python3 bench/bench_matvec.py
"""

from __future__ import annotations

import time

BLOCK_SIZE = 32
ROWS = 512
COLS = 512
ITERS = 25


def main() -> None:
    w = [
        [((r * 7 + c * 3 + 11) % 31 - 15) * 0.05 for c in range(COLS)]
        for r in range(ROWS)
    ]
    x = [((c * 5 + 3) % 19 - 9) * 0.1 for c in range(COLS)]

    # Pure Python FP32 matvec (row dot products).
    checksum_fp32 = 0.0
    t0 = time.perf_counter_ns()
    for _ in range(ITERS):
        first = 0.0
        last = 0.0
        for r in range(ROWS):
            row = w[r]
            acc = 0.0
            for c in range(COLS):
                acc += row[c] * x[c]
            if r == 0:
                first = acc
            elif r == ROWS - 1:
                last = acc
        checksum_fp32 += first + last
    ns_fp32 = time.perf_counter_ns() - t0
    ms_fp32_total = ns_fp32 / 1e6
    ms_fp32_op = ms_fp32_total / ITERS
    m_elems_fp32 = (ROWS * COLS * ITERS) / (ns_fp32 / 1e3)

    print(
        f"python3_fp32_512x512 iters={ITERS} total_ms={ms_fp32_total:.3f} "
        f"ms_per_op={ms_fp32_op:.6f} M_elems_per_s={m_elems_fp32:.2f} "
        f"checksum={checksum_fp32:.6f}"
    )


if __name__ == "__main__":
    main()
