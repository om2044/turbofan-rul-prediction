"""Run a numerical PyTorch check on the RTX 4060."""

import json
import platform
from pathlib import Path

import torch


def main():
    available = torch.cuda.is_available()
    if not available:
        raise SystemExit("torch.cuda.is_available() returned False")
    device = torch.device("cuda:0")
    name = torch.cuda.get_device_name(device)
    if "RTX 4060" not in name:
        raise SystemExit(f"Expected the RTX 4060, found {name}")
    torch.cuda.reset_peak_memory_stats(device)
    left = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32).to(device)
    right = torch.tensor([[5, 6], [7, 8]], dtype=torch.float32).to(device)
    product = left @ right
    torch.cuda.synchronize(device)
    expected = torch.tensor([[19, 22], [43, 50]], dtype=torch.float32)
    torch.testing.assert_close(product.cpu(), expected, rtol=0, atol=0)
    free, total = torch.cuda.mem_get_info(device)
    result = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torch_cuda": torch.version.cuda,
        "available": available,
        "gpu": name,
        "device": str(product.device),
        "result": product.cpu().tolist(),
        "expected": expected.tolist(),
        "free_bytes": free,
        "total_bytes": total,
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "reserved_bytes": torch.cuda.memory_reserved(device),
    }
    output = Path("reports/lot2/cuda.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    report = json.dumps(result, indent=2)
    output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
