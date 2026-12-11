
#!/usr/bin/env python
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
GENERATED_DIR = REPO_ROOT / "generated"
TORCH_REQUIREMENTS = GENERATED_DIR / "torch-requirements.txt"
REQUIREMENTS = GENERATED_DIR / "requirements.txt"


def run(command: list[str], *, cwd: Path = REPO_ROOT, env: dict | None = None) -> None:
    print()
    print("+ " + " ".join(command))
    subprocess.run(command, cwd=cwd, env=env, check=True)


def ensure_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Expected file was not created: {path}")


def venv_python(venv_path: Path) -> Path:
    if os.name == "nt":
        return venv_path / "Scripts" / "python.exe"
    return venv_path / "bin" / "python"


def venv_activate_command(venv_path: Path) -> str:
    if os.name == "nt":
        return str(venv_path / "Scripts" / "activate")
    return f"source {venv_path}/bin/activate"


def conda_exists() -> bool:
    return shutil.which("conda") is not None


def create_or_reuse_venv(venv_path: Path, python_executable: str) -> Path:
    py = venv_python(venv_path)

    if py.exists():
        print(f"Reusing existing virtual environment: {venv_path}")
        return py

    run([python_executable, "-m", "venv", str(venv_path)])
    return py


def conda_env_exists(name: str) -> bool:
    result = subprocess.run(
        ["conda", "env", "list"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    if result.returncode != 0:
        return False

    for line in result.stdout.splitlines():
        parts = line.split()
        if parts and parts[0] == name:
            return True

    return False


def create_or_reuse_conda(name: str, python_version: str) -> None:
    if conda_env_exists(name):
        print(f"Reusing existing conda environment: {name}")
        return

    run(["conda", "create", "-n", name, f"python={python_version}", "-y"])


def conda_python_command(name: str) -> list[str]:
    return ["conda", "run", "-n", name, "python"]


def install_with_python(python_cmd: list[str]) -> None:
    run([*python_cmd, "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])
    run([*python_cmd, "-m", "pip", "install", "-r", str(TORCH_REQUIREMENTS)])
    run([*python_cmd, "-m", "pip", "install", "-r", str(REQUIREMENTS)])
    run([*python_cmd, "-m", "pip", "install", "-e", ".[notebook]"])


def install_kernel(python_cmd: list[str], kernel_name: str, display_name: str) -> None:
    run(
        [
            *python_cmd,
            "-m",
            "ipykernel",
            "install",
            "--user",
            "--name",
            kernel_name,
            "--display-name",
            display_name,
        ]
    )


def check_torch(python_cmd: list[str]) -> None:
    run([*python_cmd, "scripts/check_torch.py"])


def render_requirements(profile: str) -> None:
    run([sys.executable, "scripts/render_env.py", profile])
    ensure_file(TORCH_REQUIREMENTS)
    ensure_file(REQUIREMENTS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Set up the Chess Foundation Labs Python environment."
    )
    parser.add_argument(
        "--manager",
        choices=["venv", "conda", "current"],
        default="venv",
        help="Use venv/conda locally, or current for an existing JupyterHub/Colab kernel.",
    )
    parser.add_argument(
        "--profile",
        choices=["auto", "cpu", "old-gpu-gtx1080", "recent-gpu"],
        default="auto",
        help="PyTorch hardware profile. Default: auto.",
    )
    parser.add_argument(
        "--venv",
        default=".venv",
        help="Virtual environment path for --manager venv. Default: .venv.",
    )
    parser.add_argument(
        "--name",
        default="chessfm",
        help="Conda environment name or Jupyter kernel name. Default: chessfm.",
    )
    parser.add_argument(
        "--python",
        default="3.11",
        help="Python version for conda environments. Default: 3.11.",
    )
    parser.add_argument(
        "--python-executable",
        default=sys.executable,
        help="Python executable used to create a venv. Default: current Python.",
    )
    parser.add_argument(
        "--skip-kernel",
        action="store_true",
        help="Do not register a Jupyter kernel.",
    )
    parser.add_argument(
        "--skip-check",
        action="store_true",
        help="Do not run scripts/check_torch.py at the end.",
    )

    args = parser.parse_args(argv)

    if args.manager == "current":
        if args.profile != "auto":
            parser.error('--manager current reuses installed PyTorch; omit --profile')
        print(f"Installing into the current interpreter: {sys.executable}")
        # Hosted runtimes own their PyTorch/CUDA build. Do not select a hardware
        # profile, upgrade pip, create an environment, or register another kernel.
        if not args.skip_check:
            check_torch([sys.executable])
        run([sys.executable, "-m", "pip", "install", "-e", str(REPO_ROOT)])
        print("Use the existing notebook kernel. Restart it if already-imported dependencies changed.")
        return 0

    render_requirements(args.profile)

    if args.manager == "venv":
        venv_path = Path(args.venv)
        python_path = create_or_reuse_venv(venv_path, args.python_executable)
        python_cmd = [str(python_path)]

        install_with_python(python_cmd)

        if not args.skip_kernel:
            install_kernel(
                python_cmd,
                kernel_name=args.name,
                display_name=f"Python ({args.name})",
            )

        if not args.skip_check:
            check_torch(python_cmd)

        print()
        print("Environment ready.")
        print()
        print("Activate it with:")
        print(f"  {venv_activate_command(venv_path)}")
        print()
        print("Then start Jupyter with:")
        print("  python -m jupyter lab")
        print()
        print(f"Use kernel: Python ({args.name})")

    elif args.manager == "conda":
        if not conda_exists():
            raise RuntimeError("conda was not found on PATH.")

        create_or_reuse_conda(args.name, args.python)
        python_cmd = conda_python_command(args.name)

        install_with_python(python_cmd)

        if not args.skip_kernel:
            install_kernel(
                python_cmd,
                kernel_name=args.name,
                display_name=f"Python ({args.name})",
            )

        if not args.skip_check:
            check_torch(python_cmd)

        print()
        print("Environment ready.")
        print()
        print("Activate it with:")
        print(f"  conda activate {args.name}")
        print()
        print("Then start Jupyter with:")
        print("  python -m jupyter lab")
        print()
        print(f"Use kernel: Python ({args.name})")

    else:
        raise ValueError(f"Unsupported manager: {args.manager}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
