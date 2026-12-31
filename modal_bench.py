"""Optional Modal.com GPU comparison benchmark template for blood-infer.

This file is a standalone reference script. It is NOT executed by `blood test`,
`blood check`, or `blood lint`, and requires no Modal account unless you
choose to run a GPU comparison yourself.

Usage (optional, requires your own Modal.com account):
    pip install modal
    modal setup
    modal run modal_bench.py --rows 1024 --cols 1024 --iters 50
"""

from __future__ import annotations

import time

try:
    import modal
except ImportError:
    modal = None


if modal is not None:
    app = modal.App("blood-infer-gpu-bench")
    image = modal.Image.debian_slim().pip_install("torch")

    @app.function(gpu="T4", image=image)
    def bench_fp16_matvec(rows: int = 1024, cols: int = 1024, iters: int = 50) -> dict:
        import torch

        device = "cuda"
        w = torch.randn((rows, cols), device=device, dtype=torch.float16)
        x = torch.randn((cols,), device=device, dtype=torch.float16)

        # Warmup
        for _ in range(10):
            _ = torch.mv(w, x)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(iters):
            _ = torch.mv(w, x)
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / iters

        return {
            "device": torch.cuda.get_device_name(0),
            "shape": [rows, cols],
            "dtype": "fp16",
            "avg_ms": round(elapsed_ms, 4),
        }

    @app.local_entrypoint()
    def main(rows: int = 1024, cols: int = 1024, iters: int = 50) -> None:
        result = bench_fp16_matvec.remote(rows=rows, cols=cols, iters=iters)
        print("Modal GPU reference result:", result)
else:

    def main() -> None:
        print(
            "Optional GPU benchmark template: install modal (`pip install modal`), "
            "run `modal setup`, then `modal run modal_bench.py`."
        )


if __name__ == "__main__":
    main()
