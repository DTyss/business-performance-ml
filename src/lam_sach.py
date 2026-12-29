"""Lam sach du lieu ban hang tho: cung cac buoc voi notebook 02, gom thanh ham de dung lai.

Notebook 02 trinh bay tung buoc va ly do; ham o day lap lai dung cac buoc do de cong cu cap nhat
(tools/cap_nhat_du_lieu.py) lam sach du lieu moi y het du lieu ban dau. Notebook 02 co mot o so
ket qua cua ham voi ket qua tung buoc, nen hai noi khong the lech nhau.
"""

from __future__ import annotations

import pandas as pd

# 24 cot cua tep goc Global Superstore; tep moi phai co du cac cot nay
COT_THO = [
    "Row ID", "Order ID", "Order Date", "Ship Date", "Ship Mode", "Customer ID", "Customer Name",
    "Segment", "City", "State", "Country", "Postal Code", "Market", "Region", "Product ID",
    "Category", "Sub-Category", "Product Name", "Sales", "Quantity", "Discount", "Profit",
    "Shipping Cost", "Order Priority",
]
DINH_DANG_NGAY = "%d-%m-%Y"


def doc_tep_tho(duong_dan) -> pd.DataFrame:
    """Doc tep CSV tho. Tep goc ma hoa latin-1; tep moi co the la UTF-8."""
    try:
        return pd.read_csv(duong_dan, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(duong_dan, encoding="latin-1")


def thieu_cot(df_tho: pd.DataFrame) -> list[str]:
    """Cac cot bat buoc ma tep tho con thieu."""
    return [c for c in COT_THO if c not in df_tho.columns]


def lam_sach(df_tho: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Lam sach du lieu tho. Tra ve (du lieu sach, nhat ky cac thao tac).

    Cac buoc giong notebook 02: doc ngay theo %d-%m-%Y, bo cot Postal Code, bo dong trung hoan
    toan, cat khoang trang thua o cot chu, them 6 dac trung thoi gian va 3 dac trung nghiep vu.
    """
    thieu = thieu_cot(df_tho)
    if thieu:
        raise ValueError(f"Tep thieu cot: {', '.join(thieu)}")
    df = df_tho[COT_THO].copy()
    nhat_ky = []

    def ghi(thao_tac, so_dong):
        nhat_ky.append({"thao_tac": thao_tac, "so_dong": int(so_dong)})

    df["Order Date"] = pd.to_datetime(df["Order Date"], format=DINH_DANG_NGAY)
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], format=DINH_DANG_NGAY)
    ghi("Doc ngay theo dinh dang %d-%m-%Y", len(df))

    ghi("Bo cot Postal Code", df["Postal Code"].isna().sum())
    df = df.drop(columns=["Postal Code"])

    trung = int(df.duplicated().sum())
    if trung:
        df = df.drop_duplicates()
    ghi("Bo dong trung hoan toan", trung)

    tong_sua = 0
    for c in df.select_dtypes(include="object").columns:
        truoc = df[c].astype(str)
        sau = truoc.str.strip()
        n = int((truoc != sau).sum())
        if n:
            df[c] = sau
            tong_sua += n
    ghi("Cat khoang trang thua", tong_sua)

    od = df["Order Date"]
    df["Year"] = od.dt.year
    df["Month"] = od.dt.month
    df["Quarter"] = od.dt.quarter
    df["DayOfWeek"] = od.dt.dayofweek
    df["WeekOfYear"] = od.dt.isocalendar().week.astype(int)
    df["YearMonth"] = od.dt.to_period("M").astype(str)

    df["Delivery Days"] = (df["Ship Date"] - df["Order Date"]).dt.days
    df["Profit Margin"] = df["Profit"] / df["Sales"]
    df["Is Profitable"] = (df["Profit"] > 0).astype(int)
    ghi("Them 9 dac trung thoi gian va nghiep vu", len(df))
    return df, nhat_ky


def dong_hop_le(df: pd.DataFrame) -> pd.Series:
    """Dong dat cac dieu kien chat luong cua notebook 02 (True = hop le)."""
    return ((df["Sales"] > 0) & (df["Quantity"] > 0) & (df["Shipping Cost"] >= 0)
            & df["Discount"].between(0, 1) & (df["Delivery Days"] >= 0)
            & df.notna().all(axis=1))
