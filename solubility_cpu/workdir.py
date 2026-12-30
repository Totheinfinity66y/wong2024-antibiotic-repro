"""Keep generated files outside the published CPU experiment."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = {5: "cpu_20261214_210601", 50: "cpu_20261214_215243"}


def workdir():
    root = Path(os.environ.get("SOLUBILITY_WORKDIR", HERE.parent / "runs/solubility_cpu")).resolve()
    if root == HERE or HERE in root.parents:
        raise ValueError("Use a work directory outside the published CPU archive")
    return root


def plot_font():
    from matplotlib.font_manager import fontManager

    installed = {face.name for face in fontManager.ttflist}
    for face in ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans CJK JP", "PingFang SC", "SimHei"):
        if face in installed:
            return face
    raise RuntimeError("Install Noto Sans CJK or another supported Chinese font before plotting")
