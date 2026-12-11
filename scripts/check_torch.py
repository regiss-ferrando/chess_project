
#!/usr/bin/env python
from __future__ import annotations

import sys


def main() -> int:
    try:
        import torch
    except ModuleNotFoundError:
        print("torch is not installed in this environment.", file=sys.stderr)
        print("Install a PyTorch build suitable for this runtime first.", file=sys.stderr)
        print("For a managed notebook, use the provider's PyTorch environment or installation instructions.", file=sys.stderr)
        print("For local setup, use python scripts/setup_env.py --profile cpu (or a GPU profile).", file=sys.stderr)
        return 1

    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    print(f"torch version: {torch.__version__}")
    print(f"torch CUDA version: {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        device_index = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(device_index)

        print(f"GPU index: {device_index}")
        print(f"GPU name: {props.name}")
        print(f"compute capability: {props.major}.{props.minor}")
    else:
        print("GPU name: None")
        print("compute capability: None")

    arch_list = None

    if hasattr(torch.cuda, "get_arch_list"):
        try:
            arch_list = torch.cuda.get_arch_list()
        except Exception as exc:  # pragma: no cover
            arch_list = f"unavailable ({type(exc).__name__}: {exc})"

    print(f"compiled CUDA architectures: {arch_list}")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    result = torch.ones((2, 2), device=device) @ torch.ones((2, 2), device=device)
    assert torch.allclose(result.cpu(), torch.full((2, 2), 2.0))
    print(f"Tensor computation: OK ({device})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
