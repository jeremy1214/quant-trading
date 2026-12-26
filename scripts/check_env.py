from __future__ import annotations

import sys


def main() -> int:
    ok = True
    ver = sys.version_info
    print(f"Python: {ver.major}.{ver.minor}.{ver.micro} ({sys.executable})")
    if ver < (3, 12):
        print("  [FAIL] Python >= 3.12 required")
        ok = False
    else:
        print("  [OK] Python >= 3.12")

    try:
        import huggingface_hub

        print(f"huggingface_hub: {huggingface_hub.__version__} [OK]")
    except ImportError as exc:
        print(f"huggingface_hub: [FAIL] {exc}")
        ok = False

    try:
        import torch
    except ImportError as exc:
        print(f"PyTorch: [FAIL] {exc}")
        print("  Install PyTorch with CUDA 12.8+ for RTX 5060 Blackwell (sm_120).")
        return 1

    print(f"PyTorch: {torch.__version__}, CUDA built={torch.version.cuda}")
    if not torch.cuda.is_available():
        print("  [FAIL] torch.cuda.is_available() is False")
        return 1

    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    print(f"GPU[0]: {name} (compute capability sm_{major}{minor})")
    if (major, minor) < (12, 0):
        print(f"  [WARN] Expected Blackwell sm_120+, got sm_{major}{minor}")

    try:
        a = torch.randn((256, 256), device="cuda", dtype=torch.float16)
        b = torch.randn((256, 256), device="cuda", dtype=torch.float16)
        c = a @ b
        torch.cuda.synchronize()
        print(f"CUDA fp16 matmul: [OK] shape={tuple(c.shape)}")
    except Exception as exc:
        print(f"CUDA fp16 matmul: [FAIL] {exc}")
        ok = False

    try:
        from model.kronos import (
            Kronos,
            KronosTokenizer,
            auto_regressive_inference,
            calc_time_stamps,
        )

        print("shiyu-coder/Kronos (model.kronos): [OK]")
    except Exception as exc:
        print(f"shiyu-coder/Kronos (model.kronos): [FAIL] {exc}")
        ok = False

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
