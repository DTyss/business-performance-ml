"""Du bao doanh thu theo thang: cac cach du bao va danh gia cuon chieu nhieu moc.

Danh gia mot lan tren nam 2014 chi co 12 diem. Danh gia cuon chieu dat moc du bao lan luot o cuoi
moi thang tu thang thu 24 tro di: moi moc hoc lai tren toan bo du lieu den moc do roi du bao toi
da 12 thang tiep theo con du lieu thuc te de so. Notebook 09 va dashboard dung chung cac ham nay.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def hw_log(tr: pd.Series, h: int) -> np.ndarray:
    """Holt-Winters xu huong cong, mua vu cong tren thang log (dang chon o notebook 09)."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = ExponentialSmoothing(np.log(tr), trend="add", seasonal="add", seasonal_periods=12).fit()
    return np.exp(m.forecast(h).values)


def cung_thang_tang_truong(tr: pd.Series, h: int) -> np.ndarray:
    """Cung thang nam truoc nhan muc tang cua 12 thang gan nhat so voi 12 thang truoc do."""
    return (tr.iloc[-12:].values * (tr.iloc[-12:].sum() / tr.iloc[-24:-12].sum()))[:h]


def cung_thang_nam_truoc(tr: pd.Series, h: int) -> np.ndarray:
    return tr.iloc[-12:].values[:h]


CACH_DU_BAO = {
    "Holt-Winters cộng trên log": hw_log,
    "Cùng tháng nhân tăng trưởng": cung_thang_tang_truong,
    "Cùng tháng năm trước": cung_thang_nam_truoc,
}


def danh_gia_cuon_chieu(chuoi: pd.Series, cac_cach: dict | None = None, so_thang_dau: int = 24,
                        tam_xa: int = 12) -> pd.DataFrame:
    """Moi dong la mot lan du bao: moc (thang cuoi duoc hoc), tam (so thang phia truoc), cach, sai so %."""
    cac_cach = cac_cach or CACH_DU_BAO
    dong = []
    for goc in range(so_thang_dau, len(chuoi)):
        tr = chuoi.iloc[:goc]
        h = min(tam_xa, len(chuoi) - goc)
        thuc = chuoi.iloc[goc:goc + h].values
        for ten, f in cac_cach.items():
            p = f(tr, h)
            for k in range(h):
                dong.append({"moc": chuoi.index[goc - 1], "tam": k + 1, "thang": chuoi.index[goc + k],
                             "cach": ten, "thuc_te": thuc[k], "du_bao": p[k],
                             "sai_so_pt": abs(thuc[k] - p[k]) / thuc[k] * 100})
    return pd.DataFrame(dong)


def chenh_lech_bootstrap(bang: pd.DataFrame, a: str, b: str, lan: int = 2000,
                         seed: int = 42) -> tuple[float, float, float]:
    """MAPE cua a tru MAPE cua b, kem khoang tin cay 95% khi boc lai cac moc (giu nguyen cac
    lan du bao cua cung mot moc vi chung lien quan voi nhau)."""
    rong = bang.pivot_table(index=["moc", "tam"], columns="cach", values="sai_so_pt")
    hieu = (rong[a] - rong[b]).groupby(level="moc")
    tong, dem = hieu.sum().values, hieu.size().values
    rng = np.random.default_rng(seed)
    chon = rng.integers(0, len(tong), size=(lan, len(tong)))
    mau = tong[chon].sum(axis=1) / dem[chon].sum(axis=1)
    return float(tong.sum() / dem.sum()), float(np.percentile(mau, 2.5)), float(np.percentile(mau, 97.5))


def ty_le_thang(bang: pd.DataFrame, a: str, b: str) -> float:
    """Ty le so lan du bao a sai it hon b."""
    rong = bang.pivot_table(index=["moc", "tam"], columns="cach", values="sai_so_pt")
    return float((rong[a] < rong[b]).mean())
