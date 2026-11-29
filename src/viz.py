"""Style bieu do dung chung (mau, co chu, cach ghi nhan).

Cach dung:
    from src.viz import *
    thiet_lap_style()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ...
    luu(fig, "03_doanh_thu_theo_nam")
"""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path

from .config import FIGURES_DIR

# Mau phan loai (toi da 3 nhom)
MAU_1 = "#2a78d6"   # xanh duong
MAU_2 = "#eb6834"   # cam
MAU_3 = "#1baf7a"   # xanh ngoc

# Mau doi cuc cho lai / lo
MAU_DUONG = "#2a78d6"
MAU_AM = "#e34948"
MAU_TRUNG_TINH = "#f0efec"

# Mau don sac
MAU_DON = "#2a78d6"
MAU_DON_NHAT = "#9ec5f4"

# Muc do canh bao (luon dung kem nhan chu)
MAU_TOT = "#0ca30c"
MAU_XAU = "#d03b3b"

# Muc chu va khung
MUC_CHINH = "#0b0b0b"      # chu chinh
MUC_PHU = "#52514e"        # chu phu
MUC_MO = "#898781"         # nhan truc
LUOI = "#e1e0d9"           # duong luoi
TRUC = "#c3c2b7"           # duong truc
NEN = "#ffffff"            # nen bieu do (trang - de dan vao Word)


def thiet_lap_style() -> None:
    """Ap dung style chuan cho moi bieu do sau do."""
    plt.rcParams.update({
        "figure.facecolor": NEN,
        "axes.facecolor": NEN,
        "savefig.facecolor": NEN,

        "font.family": "DejaVu Sans",     # ho tro day du tieng Viet co dau
        "font.size": 10,
        "axes.titlesize": 12.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5,

        "text.color": MUC_CHINH,
        "axes.labelcolor": MUC_PHU,
        "xtick.color": MUC_MO,
        "ytick.color": MUC_MO,

        # luoi va truc de mau nhat
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": LUOI,
        "grid.linewidth": 0.8,
        "grid.alpha": 1.0,
        "axes.axisbelow": True,

        "axes.edgecolor": TRUC,
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,

        "lines.linewidth": 2.0,
        "lines.markersize": 6,

        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })


def luu(fig, ten: str, in_duong_dan: bool = True) -> Path:
    """Luu bieu do vao reports/figures/."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    p = FIGURES_DIR / f"{ten}.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    if in_duong_dan:
        print(f"[LUU BIEU DO] {p.name}")
    return p


def dinh_dang_tien(ax, truc: str = "y", chia: float = 1000, don_vi: str = "K") -> None:
    """Rut gon so tren truc cho de doc: 1500000 -> 1,500K."""
    f = mticker.FuncFormatter(lambda x, _: f"{x/chia:,.0f}{don_vi}")
    (ax.yaxis if truc == "y" else ax.xaxis).set_major_formatter(f)


def dinh_dang_phan_tram(ax, truc: str = "y") -> None:
    f = mticker.FuncFormatter(lambda x, _: f"{x:.0f}%")
    (ax.yaxis if truc == "y" else ax.xaxis).set_major_formatter(f)


def nhan_cot(ax, cot, dinh_dang="{:,.0f}", khoang_cach: float = 3,
             co_chu: float = 9, mau: str | None = None) -> None:
    """Ghi gia tri len dau cot."""
    ax.bar_label(cot, fmt=dinh_dang, padding=khoang_cach,
                 fontsize=co_chu, color=mau or MUC_PHU)


def tieu_de(ax, chinh: str, phu: str | None = None) -> None:
    """Dat tieu de chinh va dong mo ta phu ben duoi.

    Dong mo ta dat theo don vi points de khong de len tieu de o bieu do cao.
    """
    if phu:
        ax.set_title(chinh, loc="left", pad=26,
                     fontsize=12.5, fontweight="bold", color=MUC_CHINH)
        ax.annotate(phu, xy=(0, 1), xycoords="axes fraction",
                    xytext=(0, 7), textcoords="offset points",
                    ha="left", va="bottom", fontsize=9.5, color=MUC_PHU)
    else:
        ax.set_title(chinh, loc="left", pad=10,
                     fontsize=12.5, fontweight="bold", color=MUC_CHINH)


def mau_theo_dau(gia_tri) -> list[str]:
    """Chon mau theo dau cua gia tri: duong = xanh, am = do."""
    return [MAU_AM if v < 0 else MAU_DUONG for v in gia_tri]
