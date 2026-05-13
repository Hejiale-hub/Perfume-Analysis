"""
可视化模块
==========

集中管理图表风格、配色与保存目录，保证报告里所有图风格一致。
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib as mpl

# 必须在 import pyplot 之前设置非交互式后端，避免在 Windows / 无显示环境下挂死。
# 若已设置环境变量 MPLBACKEND 则尊重用户选择（例如 Notebook 里 inline）。
if "MPLBACKEND" not in os.environ:
    mpl.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

from .data_loader import PROJECT_ROOT  # noqa: E402

FIG_DIR = PROJECT_ROOT / "output" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# 性别配色：男士冷色 / 女士暖色
GENDER_PALETTE = {"Men": "#2E86AB", "Women": "#E63946"}
CAT_PALETTE = "Set2"


def _pick_cjk_font() -> str:
    """根据系统已安装字体，挑一个支持 CJK 的字体作为默认 sans-serif。"""
    from matplotlib import font_manager as fm

    preferred = [
        "Microsoft YaHei",      # Windows 中文默认
        "Source Han Sans CN",   # 思源黑体
        "Noto Sans CJK SC",     # Linux 常见
        "PingFang SC",          # macOS 默认
        "Heiti SC",
        "SimHei",
        "DengXian",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in preferred:
        if name in available:
            return name
    return "DejaVu Sans"


def set_style() -> None:
    """全局图表风格——在所有绘图前调用一次。"""
    sns.set_theme(style="whitegrid", context="notebook")
    cjk = _pick_cjk_font()
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            # 同时指定中英文字体，保证中英文混排都正常
            "font.family": "sans-serif",
            "font.sans-serif": [cjk, "DejaVu Sans", "Arial"],
            "axes.unicode_minus": False,
        }
    )


def save_fig(fig: plt.Figure, name: str) -> Path:
    """保存图表到 ``output/figures/``，返回路径。"""
    out = FIG_DIR / f"{name}.png"
    fig.savefig(out)
    return out


__all__ = ["set_style", "save_fig", "FIG_DIR", "GENDER_PALETTE", "CAT_PALETTE"]
