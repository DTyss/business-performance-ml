"""Thiet ke bai toan hoc may (bien muc tieu, tap dac trung, cach chia du lieu).

Cac notebook mo hinh deu dung chung module nay de moi mo hinh duoc so sanh tren cung
mot tap dac trung. Cac lua chon duoi day dua tren ket qua cua notebook 05.
"""

from __future__ import annotations

import pandas as pd
import numpy as np

from .config import RANDOM_STATE, TEST_SIZE

# Bien muc tieu: hoi quy tren Profit Margin, phan loai tren Is Profitable
TARGET_HOI_QUY = "Profit Margin"
TARGET_PHAN_LOAI = "Is Profitable"

# Cot bi loai vi ro ri du lieu
COT_RO_RI = [
    "Profit",          # tu so cua bien muc tieu
    "Profit Margin",
    "Is Profitable",
    "Sales",           # mau so cua bien muc tieu
    "Shipping Cost",   # ro ri gian tiep qua Sales
]

# Cot dinh danh, khong dung lam dac trung
COT_DINH_DANH = [
    "Row ID", "Order ID", "Customer ID", "Customer Name",
    "Product ID", "Product Name", "City", "State",
    "Order Date", "Ship Date", "YearMonth",
]

# Segment, Ship Mode, Order Priority va cac cot thoi gian da duoc thu va loai bo
# vi khong lam tang R2 (xem notebook 05)
DAC_TRUNG_SO = ["Discount", "Quantity"]

DAC_TRUNG_PHAN_LOAI = ["Category", "Sub-Category", "Region", "Market"]

# Bien goc cua san pham: ty le lai truoc chiet khau, lay tu lich su ban hang cua tap train.
# Country da duoc thu va loai vi gan nhu khong dong gop (xem notebook 05)
COT_BIEN_GOC = "Bien_goc_SP"


def bien_goc_dong(df: pd.DataFrame) -> pd.Series:
    """Bien goc cua tung dong: 1 - (1 - bien loi nhuan) x (1 - chiet khau)."""
    return 1 - (1 - df["Profit Margin"]) * (1 - df["Discount"])


def tao_bang_bien_goc(df: pd.DataFrame) -> dict:
    """Bang tra bien goc theo ma, ten, nhom san pham va trung binh chung."""
    m = bien_goc_dong(df)
    return {
        "ma": m.groupby(df["Product ID"]).mean(),
        "ten": m.groupby(df["Product Name"]).mean(),
        "nhom": m.groupby(df["Sub-Category"]).mean(),
        "chung": float(m.mean()),
    }


def tra_bien_goc(df: pd.DataFrame, bang: dict) -> pd.Series:
    """Tra bien goc theo thu tu ma, ten, nhom san pham; san pham moi lay trung binh chung."""
    rong = pd.Series(np.nan, index=df.index, dtype=float)
    ma = df["Product ID"].map(bang["ma"]) if "Product ID" in df else rong
    ten = df["Product Name"].map(bang["ten"]) if "Product Name" in df else rong
    return ma.fillna(ten).fillna(df["Sub-Category"].map(bang["nhom"])).fillna(bang["chung"])


def bien_goc_ngoai_mau(df: pd.DataFrame) -> pd.Series:
    """Bien goc cho tap train: moi dong lay tu cac phan con lai de khong nhin dap an cua chinh no."""
    from sklearn.model_selection import KFold

    ra = pd.Series(np.nan, index=df.index, dtype=float)
    for hoc, doan in KFold(5, shuffle=True, random_state=RANDOM_STATE).split(df):
        ra.iloc[doan] = tra_bien_goc(df.iloc[doan], tao_bang_bien_goc(df.iloc[hoc])).values
    return ra


def du_doan_cong_thuc(df: pd.DataFrame, bang: dict) -> pd.Series:
    """Bien loi nhuan tinh bang cong thuc ke toan, khong dung hoc may."""
    return 1 - (1 - tra_bien_goc(df, bang)) / (1 - df["Discount"])


def tao_dac_trung(df: pd.DataFrame, bang_bien_goc: dict | None = None
                  ) -> tuple[pd.DataFrame, dict]:
    """Tao ma tran dac trung X. Tra ve (X, bang_bien_goc).

    Khong truyen bang_bien_goc: df la tap train, dung bien goc ngoai mau va tao bang tu df.
    Truyen bang_bien_goc: df la tap test, tra bien goc tu bang cua tap train.
    """
    phan = [df[DAC_TRUNG_SO].reset_index(drop=True)]

    onehot = pd.get_dummies(df[DAC_TRUNG_PHAN_LOAI], drop_first=True)
    phan.append(onehot.reset_index(drop=True))

    if bang_bien_goc is None:
        bien_goc = bien_goc_ngoai_mau(df)
        bang_bien_goc = tao_bang_bien_goc(df)
    else:
        bien_goc = tra_bien_goc(df, bang_bien_goc)
    phan.append(bien_goc.rename(COT_BIEN_GOC).reset_index(drop=True))

    X = pd.concat(phan, axis=1)
    return X, bang_bien_goc


def tao_dac_trung_du_doan(df_moi: pd.DataFrame, cot_dac_trung: list[str],
                          bang_bien_goc: dict) -> pd.DataFrame:
    """Tao dac trung cho du lieu moi (vd mot don hang nhap tren dashboard).

    Khong dung lai tao_dac_trung vi get_dummies(drop_first=True) tren mot dong don le
    se khong sinh ra cot nao. O day dung danh sach cot luc huan luyen va bat cot
    tuong ung len 1; nhom tham chieu thi de tat ca bang 0.
    """
    X = pd.DataFrame(0, index=range(len(df_moi)), columns=cot_dac_trung, dtype=float)

    for cot in DAC_TRUNG_SO:
        if cot in df_moi.columns and cot in X.columns:
            X[cot] = df_moi[cot].values

    for cot in DAC_TRUNG_PHAN_LOAI:
        if cot not in df_moi.columns:
            continue
        for i, gia_tri in enumerate(df_moi[cot].values):
            ten_cot = f"{cot}_{gia_tri}"
            if ten_cot in X.columns:
                X.loc[i, ten_cot] = 1.0

    if COT_BIEN_GOC in X.columns:
        X[COT_BIEN_GOC] = tra_bien_goc(df_moi.reset_index(drop=True), bang_bien_goc).values

    return X


def chia_train_test(df: pd.DataFrame, target: str = TARGET_HOI_QUY,
                    test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE):
    """Chia ngau nhien 80/20 voi seed co dinh; bien goc san pham chi tinh tu tap train."""
    from sklearn.model_selection import train_test_split

    y = df[target]
    idx_tr, idx_te = train_test_split(
        df.index, test_size=test_size, random_state=random_state
    )
    df_tr, df_te = df.loc[idx_tr], df.loc[idx_te]

    X_tr, bang = tao_dac_trung(df_tr)
    X_te, _ = tao_dac_trung(df_te, bang_bien_goc=bang)

    X_te = X_te.reindex(columns=X_tr.columns, fill_value=0)

    return X_tr, X_te, y.loc[idx_tr].reset_index(drop=True), y.loc[idx_te].reset_index(drop=True)


def bo_chi_so(y_that, y_du_doan) -> dict:
    """R2, MAE, RMSE cho bai toan hoi quy."""
    from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

    return {
        "R2": r2_score(y_that, y_du_doan),
        "MAE": mean_absolute_error(y_that, y_du_doan),
        "RMSE": np.sqrt(mean_squared_error(y_that, y_du_doan)),
    }


def mo_ta_thiet_ke() -> str:
    """Tom tat thiet ke bai toan de in ra trong notebook."""
    return f"""
THIET KE BAI TOAN MACHINE LEARNING (chot o notebook 05)
{'=' * 70}
Bien muc tieu chinh : {TARGET_HOI_QUY}  (hoi quy)
Bien muc tieu phu   : {TARGET_PHAN_LOAI}  (phan loai lai/lo)

Dac trung so        : {', '.join(DAC_TRUNG_SO)}
Dac trung phan loai : {', '.join(DAC_TRUNG_PHAN_LOAI)}  (one-hot)
Bien goc san pham   : {COT_BIEN_GOC}, tinh tu lich su tap train

LOAI vi ro ri       : {', '.join(COT_RO_RI)}
LOAI vi khong dong gop: Segment, Ship Mode, Order Priority, Country, Month, Quarter, DayOfWeek

Chia du lieu        : ngau nhien {int((1-TEST_SIZE)*100)}/{int(TEST_SIZE*100)}, seed = {RANDOM_STATE}
Chi so danh gia     : R2, MAE, RMSE
{'=' * 70}"""
