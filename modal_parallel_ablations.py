"""
Run all addition ablations in parallel on Modal.

Usage:
  modal run modal_parallel_ablations.py

Outputs are persisted in a Modal Volume mounted at:
  /root/anlp-spring2026-hw1/addition_models
so each run writes to:
  addition_models/ablation_i
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import modal


APP_NAME = "anlp-addition-parallel-ablations"
WORKDIR = "/root/anlp-spring2026-hw1"
OUTPUT_DIR = f"{WORKDIR}/addition_models"


@dataclass(frozen=True)
class AblationConfig:
    name: str
    dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    epochs: int
    batch_size: int


ABLATIONS = [
    AblationConfig("ablation_1", dim=64, n_layers=4, n_heads=4, n_kv_heads=4, epochs=1, batch_size=256),
    AblationConfig("ablation_2", dim=128, n_layers=4, n_heads=4, n_kv_heads=4, epochs=1, batch_size=256),
    AblationConfig("ablation_3", dim=128, n_layers=8, n_heads=4, n_kv_heads=4, epochs=1, batch_size=512),
    AblationConfig("ablation_4", dim=256, n_layers=2, n_heads=8, n_kv_heads=8, epochs=1, batch_size=512),
    AblationConfig("ablation_5", dim=256, n_layers=6, n_heads=8, n_kv_heads=2, epochs=1, batch_size=512),
    AblationConfig("ablation_6", dim=256, n_layers=6, n_heads=8, n_kv_heads=1, epochs=1, batch_size=512),
    AblationConfig("ablation_7", dim=512, n_layers=6, n_heads=8, n_kv_heads=4, epochs=1, batch_size=1024),
    AblationConfig("ablation_8", dim=384, n_layers=6, n_heads=6, n_kv_heads=2, epochs=1, batch_size=1024),
]


app = modal.App(APP_NAME)

volume = modal.Volume.from_name("anlp-addition-models", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .add_local_dir(".", remote_path=WORKDIR)
    .run_commands(
        "python -m pip install --upgrade pip",
        # Match setup.sh PyTorch/CUDA versions.
        "python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121",
        # Minimal set used by addition_run.py and project imports, including numpy==2.4.1.
        "python -m pip install tqdm==4.66.1 requests==2.32.5 importlib-metadata==3.7.0 filelock==3.0.12 numpy==2.4.1 tokenizers==0.13.3 sentencepiece==0.1.99 matplotlib==3.10.8",
    )
)


@app.function(
    image=image,
    gpu="A100",
    timeout=60 * 60 * 8,
    volumes={OUTPUT_DIR: volume},
)
def run_ablation(config: dict) -> dict:
    import pathlib
    import subprocess

    os.chdir(WORKDIR)
    pathlib.Path("addition_models").mkdir(parents=True, exist_ok=True)

    save_dir = f"addition_models/{config['name']}"
    pathlib.Path(save_dir).mkdir(parents=True, exist_ok=True)

    cmd = [
        "python",
        "-u",
        "addition_run.py",
        "train",
        "--use_gpu",
        "--capacity",
        "5808844800000",
        "--dim",
        str(config["dim"]),
        "--n_layers",
        str(config["n_layers"]),
        "--n_heads",
        str(config["n_heads"]),
        "--n_kv_heads",
        str(config["n_kv_heads"]),
        "--epochs",
        str(config["epochs"]),
        "--batch_size",
        str(config["batch_size"]),
        "--save_dir",
        save_dir,
    ]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    stdout = proc.stdout or ""
    stderr = proc.stderr or ""

    log_path = pathlib.Path(save_dir) / "modal_train.log"
    log_path.write_text(
        f"$ {' '.join(cmd)}\n\n=== STDOUT ===\n{stdout}\n\n=== STDERR ===\n{stderr}\n"
    )

    try:
        volume.commit()
    except Exception:
        pass

    tail_lines = (stdout.strip().splitlines() + stderr.strip().splitlines())[-40:]
    return {
        "name": config["name"],
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "save_dir": save_dir,
        "log_path": str(log_path),
        "tail": "\n".join(tail_lines),
    }


@app.local_entrypoint()
def main():
    configs = [cfg.__dict__ for cfg in ABLATIONS]

    print(f"Launching {len(configs)} ablations in parallel on Modal...")
    results = list(run_ablation.map(configs))

    print("\n=== Summary ===")
    failed = 0
    for result in results:
        status = "OK" if result["ok"] else "FAILED"
        print(f"[{status}] {result['name']} -> {result['save_dir']} ({result['log_path']})")
        print(result["tail"])
        print("-" * 80)
        if not result["ok"]:
            failed += 1

    if failed:
        raise RuntimeError(f"{failed} ablation run(s) failed. Check modal_train.log files.")

