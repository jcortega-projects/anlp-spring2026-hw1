#!/usr/bin/env python3
import re
import sys
import platform
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError

SETUP_PATH = Path("setup.sh")

# map conda package names in setup.sh -> python distribution names
CONDA_TO_PYDIST = {
    "pytorch": "torch",
    "torchvision": "torchvision",
    "torchaudio": "torchaudio",
}

def get_installed(pkg: str):
    try:
        return version(pkg)
    except PackageNotFoundError:
        return None

def parse_setup(path: Path):
    txt = path.read_text()

    expected = {}
    expected_cuda = None
    expected_python = None

    # conda create -n <env> python=3.11.4
    m = re.search(r"^\s*conda\s+create\s+.*\bpython=([0-9]+\.[0-9]+\.[0-9]+)\b", txt, flags=re.M)
    if m:
        expected_python = m.group(1)

    # pip lines: pip install pkg==ver
    for m in re.finditer(r"^\s*pip\s+install\s+([A-Za-z0-9_.\-]+)==([^\s]+)\s*$", txt, flags=re.M):
        pkg, ver = m.group(1), m.group(2)
        expected[pkg] = ver

    # conda line: conda install pytorch==... torchvision==... torchaudio==... pytorch-cuda==...
    for m in re.finditer(r"^\s*conda\s+install\s+(.+)$", txt, flags=re.M):
        line = m.group(1)
        # strip channels/options portion
        line = re.split(r"\s+-c\s+|\s+--", line)[0]
        for tok in line.split():
            if "==" not in tok:
                continue
            pkg, ver = tok.split("==", 1)
            if pkg == "pytorch-cuda":
                expected_cuda = ver
            elif pkg in CONDA_TO_PYDIST:
                expected[CONDA_TO_PYDIST[pkg]] = ver

    return expected, expected_cuda, expected_python

def main():
    setup = Path(sys.argv[1]) if len(sys.argv) > 1 else SETUP_PATH
    if not setup.exists():
        print(f"ERROR: {setup} not found")
        sys.exit(2)

    expected, expected_cuda, expected_python = parse_setup(setup)

    bad = 0
    print(f"Checking versions from: {setup}\n")
    current_python = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    print(f"Python runtime: {current_python} on {platform.system()} ({sys.platform})")
    if expected_python is not None:
        if current_python != expected_python:
            print(f"[MISMATCH] python: expected {expected_python}, installed {current_python}")
            bad += 1
        else:
            print(f"[OK] python: {current_python}")
    print("")

    for pkg, want in sorted(expected.items()):
        have = get_installed(pkg)
        if have is None:
            print(f"[MISSING] {pkg}: expected {want}, installed <not found>")
            bad += 1
        elif have != want:
            print(f"[MISMATCH] {pkg}: expected {want}, installed {have}")
            bad += 1
        else:
            print(f"[OK] {pkg}: {have}")

    if expected_cuda is not None:
        try:
            import torch
            have_cuda = torch.version.cuda
        except Exception:
            have_cuda = None

        if have_cuda is None:
            print(f"[MISSING] CUDA runtime in torch: expected {expected_cuda}, installed <none>")
            bad += 1
        elif not str(have_cuda).startswith(str(expected_cuda)):
            print(f"[MISMATCH] CUDA runtime in torch: expected {expected_cuda}, installed {have_cuda}")
            bad += 1
        else:
            print(f"[OK] CUDA runtime in torch: {have_cuda}")

    print("\nResult:", "PASS" if bad == 0 else f"FAIL ({bad} issue(s))")
    sys.exit(0 if bad == 0 else 1)

if __name__ == "__main__":
    main()
