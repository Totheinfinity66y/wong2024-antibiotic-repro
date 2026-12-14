"""00 · Environment check.

Prints the versions that matter for reproducing Wong et al. 2024 and runs one
forward pass through the official S. aureus checkpoint so that a broken stack
fails here rather than after hours of training.

Usage:
    python code/00_env_check.py [--checkpoint_dir PATH]
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint_dir", default=str(config.CHECKPOINTS_STAPH))
    args = ap.parse_args()

    import numpy as np
    import pandas as pd
    import torch
    import rdkit
    from rdkit import Chem

    import chemprop
    from chemprop.args import PredictArgs
    from chemprop.train import predict

    lines = []
    lines.append(f"date: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"python: {sys.version.split()[0]} ({sys.executable})")
    lines.append(f"torch: {torch.__version__}")
    lines.append(f"cuda_available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        lines.append(f"cuda_device: {torch.cuda.get_device_name(0)}")
        lines.append(f"cuda_version: {torch.version.cuda}")
        lines.append(f"cudnn: {torch.backends.cudnn.version()}")
    lines.append(f"rdkit: {rdkit.__version__}")
    lines.append(f"numpy: {np.__version__}")
    lines.append(f"pandas: {pd.__version__}")
    try:
        import sklearn
        lines.append(f"scikit-learn: {sklearn.__version__}")
    except Exception as exc:  # pragma: no cover
        lines.append(f"scikit-learn: MISSING ({exc})")
    try:
        import descriptastorus
        lines.append(f"descriptastorus: {getattr(descriptastorus, '__version__', 'unknown')}")
    except Exception as exc:  # pragma: no cover
        lines.append(f"descriptastorus: MISSING ({exc})")
    lines.append(f"chemprop: {getattr(chemprop, '__version__', 'unknown')}")
    lines.append(f"chemprop_module: {Path(chemprop.__file__).parent}")

    ckpt_dir = Path(args.checkpoint_dir)
    ckpts = sorted(ckpt_dir.glob("model_*.pt"))
    lines.append(f"checkpoints: {len(ckpts)} in {ckpt_dir}")

    head = "\n".join(lines)
    print(head)

    if ckpts:
        t0 = time.time()
        pred_args = PredictArgs().parse_args([
            "--test_path", str(config.HIT_CSV),
            "--checkpoint_dir", str(ckpt_dir),
            "--preds_path", str(config.LOGS / "env_check_preds.csv"),
            "--features_generator", "rdkit_2d_normalized",
            "--no_features_scaling",
        ])
        from chemprop.data import get_data_from_smiles
        from chemprop.utils import load_checkpoint, load_scalers

        smiles = [["CC1N(C2C=CC(F)=C(Cl)C=2)N=NC=1C(NCC1(C(=O)O)CCOCC1)=O"]]
        data = get_data_from_smiles(smiles=smiles, skip_invalid_smiles=False,
                                    features_generator=["rdkit_2d_normalized"])
        scaler, feat_scaler, _, _ = load_scalers(str(ckpts[0]))
        if feat_scaler is not None:
            data.normalize_features(feat_scaler)
        from chemprop.data import MoleculeDataLoader
        loader = MoleculeDataLoader(dataset=data, batch_size=1)
        model = load_checkpoint(str(ckpts[0]), device=pred_args.device)
        preds = predict(model=model, data_loader=loader, scaler=scaler,
                        disable_progress_bar=True)
        lines.append(f"single_model_pred_hit: {preds[0][0]:.6f}")
        lines.append(f"forward_pass_seconds: {time.time() - t0:.2f}")
        head = "\n".join(lines)
        print(lines[-2], lines[-1])

    out = config.LOGS / "env.txt"
    out.write_text(head + "\n", encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
