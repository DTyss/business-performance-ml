"""Tinh lai cac con so chinh tu du lieu goc va mo hinh da luu, roi so voi gia tri da cong bo.

Ngoai ra kiem tra README.md va DATASET.md khong con dung cac so cu da duoc sua.

Chay:
    python tools/doi_chieu_so_lieu.py
"""

from __future__ import annotations

import hashlib
import sys
import warnings
from pathlib import Path

GOC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GOC))
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from src.config import DATA_RAW, DATA_PROCESSED, MODELS_DIR, RANDOM_STATE, TEST_SIZE
from src.features import bien_goc_dong, chia_train_test, du_doan_cong_thuc, tao_bang_bien_goc

def so_viet(x: float, chu_so: int) -> str:
    """0.7589 -> '0,7589'."""
    return f"{x:.{chu_so}f}".replace(".", ",")


class DoiChieu:
    def __init__(self) -> None:
        self.dong: list[tuple[str, str, str, str]] = []
        self.hong = 0

    def kiem(self, muc, mo_ta, tinh_lai, trong_tai_lieu, chu_so=4,
             sai_so=None, chuoi_tai_lieu=None, bo_qua_tai_lieu=False):
        sai_so = sai_so if sai_so is not None else 0.5 * 10 ** (-chu_so)
        khop_so = abs(float(tinh_lai) - float(trong_tai_lieu)) <= sai_so
        if bo_qua_tai_lieu:
            if not khop_so:
                self.hong += 1
            self.dong.append((muc, mo_ta, f"{int(tinh_lai)} lan thieu ghi chú",
                              "OK" if khop_so else "HONG - THIEU GHI CHU DINH CHINH"))
            return
        # chuoi_tai_lieu: cach viet con so khi cong bo, chi dung de bao loi
        cong_bo = chuoi_tai_lieu or so_viet(trong_tai_lieu, chu_so)
        if not khop_so:
            self.hong += 1
        ghi_chu = "OK" if khop_so else f"HONG - LECH SO (gia tri cong bo {cong_bo})"
        self.dong.append((muc, mo_ta, f"{float(tinh_lai):.{chu_so}f}", ghi_chu))

    def bao_cao(self):
        rong = max(len(d[1]) for d in self.dong)
        muc_hien = None
        for muc, mo_ta, gt, tt in self.dong:
            if muc != muc_hien:
                print(f"\n--- {muc} ---")
                muc_hien = muc
            print(f"  {mo_ta:<{rong}}  tinh lai = {gt:>12}   {tt}")
        print()
        print("=" * 78)
        tong = len(self.dong)
        if self.hong:
            print(f"KET QUA: {tong - self.hong}/{tong} DAT - CO {self.hong} SO LIEU KHONG KHOP.")
            print("=" * 78)
            raise SystemExit(1)
        print(f"KET QUA: {tong}/{tong} DAT - moi so lieu cong bo deu tinh lai duoc.")
        print("=" * 78)


# Cac so cu da duoc sua. Moi lan con xuat hien trong tai lieu phai nam gan mot
# tu khoa dinh chinh (trong pham vi KHOANG_CACH ky tu).
SO_DA_THAY_THE = [
    ("0,1774", "0,3841", "mức rò rỉ của Profit (đo lại ở notebook 05)"),
    ("73.473", "73.425", "sai số dự báo 6 tháng cuối 2014"),
    ("+919", "+966", "sai số dự báo 6 tháng đầu 2014"),
    ("1,05s", None, "tiêu chí tốc độ đã bị loại khỏi căn cứ chọn mô hình"),
    ("1,19s", None, "tiêu chí tốc độ đã bị loại khỏi căn cứ chọn mô hình"),
    ("80,0%", "78,6%", "Recall khi ngưỡng còn chọn sai trên tập test"),
    ("25.728", "25.754", "số đơn hàng - con số cũ là lỗi chép số"),
    ("0,0248", "0,0176", "p-value chọn mô hình phân loại - bản cũ đo nhầm lớp"),
    ("0,9819", "0,9237", "PR-AUC kiểm định chéo - bản cũ đo nhầm lớp có lãi"),
    ("2,05 dòng", "1,99 dòng", "số dòng mỗi đơn - bản cũ chia cho số mã Order ID"),
    ("0,8328", "0,9829", "R2 mô hình cũ, trước khi có biên gốc sản phẩm"),
    ("9,95%", "6,15%", "MAPE dạng cộng, dạng được chọn là cộng trên log"),
]

TU_KHOA_DINH_CHINH = (
    "đính chính", "Đính chính", "ĐÍNH CHÍNH", "số liệu cũ", "Số liệu cũ",
    "tài liệu ghi", "Tài liệu ghi", "bản trước ghi", "không được dùng",
    "thấp hơn thực tế", "Lần đo đầu", "lần đo đầu", "ghi nhận đúng những gì",
    "em ghi", "sau đó", "đã bị loại", "chép sai", "Lần 1",
    "Số sai", "số sai", "đã bị thay thế",
    "Bản đầu", "thổi phồng", "không có thật", "Sửa lại cho đúng",
    "con số thật", "đã sửa", "Đã sửa",
)

KHOANG_CACH = 700
TEP_KIEM_TRA = ("README.md", "data/raw/DATASET.md")


def canh_gac_so_cu(dc) -> None:
    """Moi so cu con trong tai lieu phai di kem ghi chu dinh chinh."""
    for ten_tep in TEP_KIEM_TRA:
        duong_dan = GOC / ten_tep
        if not duong_dan.exists():
            continue
        noi_dung = duong_dan.read_text(encoding="utf-8")
        for so_cu, so_dung, mo_ta in SO_DA_THAY_THE:
            vi_tri, thieu_ghi_chu = 0, 0
            while (i := noi_dung.find(so_cu, vi_tri)) != -1:
                lan_can = noi_dung[max(0, i - KHOANG_CACH): i + KHOANG_CACH]
                if not any(k in lan_can for k in TU_KHOA_DINH_CHINH):
                    thieu_ghi_chu += 1
                vi_tri = i + len(so_cu)
            dc.kiem("0. So lieu da thay the",
                    f"{ten_tep} - '{so_cu}' ({mo_ta[:34]})",
                    thieu_ghi_chu, 0, chu_so=0,
                    chuoi_tai_lieu=so_dung,
                    bo_qua_tai_lieu=True)


def main() -> None:
    dc = DoiChieu()

    # nhom 0: so lieu da bi thay the
    canh_gac_so_cu(dc)

    # nhom 1: du lieu goc
    tho = DATA_RAW / "Global_Superstore2.csv"
    md5_tho = hashlib.md5(tho.read_bytes()).hexdigest().upper()
    assert md5_tho == "62CA5333AC0D45318433C72C2469C783", "Du lieu tho da bi thay doi!"
    print("MD5 du lieu tho:", md5_tho, "- dung ban goc ghi trong DATASET.md")

    df_tho = pd.read_csv(tho, encoding="latin-1")
    df = pd.read_csv(DATA_PROCESSED / "superstore_clean.csv",
                     parse_dates=["Order Date", "Ship Date"])

    dc.kiem("1. Du lieu", "So dong du lieu tho", len(df_tho), 51290, chu_so=0,
            chuoi_tai_lieu="51.290")
    dc.kiem("1. Du lieu", "So dong sau tien xu ly (khong mat dong)", len(df), 51290,
            chu_so=0, chuoi_tai_lieu="51.290")

    # ngay thang doc dung thi thoi gian giao tang theo hang van chuyen
    ngay = df.groupby("Ship Mode")["Delivery Days"].mean()
    for hang, mong_doi in [("Same Day", 0.04), ("First Class", 2.18),
                           ("Second Class", 3.23), ("Standard Class", 5.00)]:
        dc.kiem("1. Du lieu", f"Ngay giao TB - {hang}", ngay[hang], mong_doi, chu_so=2)
    # tai lieu dung ca hai cach dem
    dc.kiem("1. Du lieu", "Ty le dong thuc su LO (Profit < 0, %)",
            (df["Profit"] < 0).mean() * 100, 24.46, chu_so=2, chuoi_tai_lieu="24,46%")
    dc.kiem("1. Du lieu", "Ty le dong KHONG CO LAI (Profit <= 0, %)",
            (1 - df["Is Profitable"].mean()) * 100, 25.76, chu_so=2,
            chuoi_tai_lieu="25,76%")
    dc.kiem("1. Du lieu", "So dong hoa von (Profit == 0)",
            int((df["Profit"] == 0).sum()), 668, chu_so=0, chuoi_tai_lieu="668")

    dc.kiem("1. Du lieu", "So dong co ngay giao AM", int((df["Delivery Days"] < 0).sum()),
            0, chu_so=0,
            chuoi_tai_lieu="không còn dòng nào có thời gian giao âm")

    # so don hang khac so ma Order ID vi co ma bi dung lai cho don khac
    dc.kiem("1. Du lieu", "So don hang (Order ID + Customer ID + Order Date)",
            len(df_tho.groupby(["Order ID", "Customer ID", "Order Date"])), 25754,
            chu_so=0, chuoi_tai_lieu="25.754")
    dc.kiem("1. Du lieu", "So ma Order ID khac nhau", df_tho["Order ID"].nunique(),
            25035, chu_so=0, chuoi_tai_lieu="25.035")
    dc.kiem("1. Du lieu", "So ma Order ID bi dung lai",
            int((df_tho.groupby("Order ID")["Order Date"].nunique() > 1).sum()), 659,
            chu_so=0, chuoi_tai_lieu="659")
    dc.kiem("1. Du lieu", "So ten san pham khac nhau", df_tho["Product Name"].nunique(),
            3788, chu_so=0, chuoi_tai_lieu="3.788")
    dc.kiem("1. Du lieu", "So ma Product ID", df_tho["Product ID"].nunique(), 10292,
            chu_so=0, chuoi_tai_lieu="10.292")
    dc.kiem("1. Du lieu", "So ma Product ID bi dung lai",
            int((df_tho.groupby("Product ID")["Product Name"].nunique() > 1).sum()), 457,
            chu_so=0, chuoi_tai_lieu="457")
    dc.kiem("1. Du lieu", "So khach hang (Customer ID khong bi dung lai)",
            df_tho["Customer ID"].nunique(), 1590, chu_so=0, chuoi_tai_lieu="1.590")

    # nhom 2: phan tich yeu to
    def eta2(cot_nhom, cot_gt="Profit Margin"):
        nhom = [g[cot_gt].values for _, g in df.groupby(cot_nhom, observed=True)]
        nhom = [g for g in nhom if len(g) >= 2]
        toan_bo = df[cot_gt]
        ss_giua = sum(len(g) * (g.mean() - toan_bo.mean()) ** 2 for g in nhom)
        return ss_giua / ((toan_bo - toan_bo.mean()) ** 2).sum()

    nhom_ck = pd.cut(df["Discount"], [-0.001, 0, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0])
    dc.kiem("2. Yeu to anh huong", "eta^2 cua Chiet khau (7 nhom)", eta2(nhom_ck), 0.7589)
    dc.kiem("2. Yeu to anh huong", "eta^2 cua Quoc gia (147 nhom)", eta2("Country"), 0.5161)
    dc.kiem("2. Yeu to anh huong", "Tuong quan Pearson Chiet khau <-> Bien LN",
            df["Discount"].corr(df["Profit Margin"]), -0.8474)

    # nhom 3: ro ri du lieu (R2 khi co va khong co Sales)
    X_cat = pd.get_dummies(df[["Category", "Sub-Category", "Region", "Market",
                               "Segment", "Ship Mode", "Order Priority"]], drop_first=True)

    def muc_ro_ri(muc_tieu):
        r2 = {}
        for nhan, cols in [("co", ["Sales", "Discount", "Quantity"]),
                           ("khong", ["Discount", "Quantity"])]:
            X = pd.concat([df[cols], X_cat], axis=1)
            Xtr, Xte, ytr, yte = train_test_split(X, muc_tieu, test_size=TEST_SIZE,
                                                  random_state=RANDOM_STATE)
            m = RandomForestRegressor(n_estimators=60, random_state=RANDOM_STATE, n_jobs=-1)
            m.fit(Xtr, ytr)
            r2[nhan] = r2_score(yte, m.predict(Xte))
        return r2["co"] - r2["khong"]

    dc.kiem("3. Ro ri du lieu", "Muc ro ri khi muc tieu = Profit",
            muc_ro_ri(df["Profit"]), 0.3841)
    dc.kiem("3. Ro ri du lieu", "Muc ro ri khi muc tieu = Profit Margin",
            muc_ro_ri(df["Profit Margin"]), 0.0339)

    # nhom 4: mo hinh hoi quy
    goi = joblib.load(MODELS_DIR / "07_mo_hinh_cuoi_cung.joblib")
    mo_hinh, cot = goi["mo_hinh"], goi["cot_dac_trung"]
    X_tr, X_te, y_tr, y_te = chia_train_test(df)
    du_doan = mo_hinh.predict(X_te[cot])

    dc.kiem("4. Mo hinh", "R2 tren tap kiem tra", r2_score(y_te, du_doan), 0.9829)
    dc.kiem("4. Mo hinh", "MAE tren tap kiem tra",
            mean_absolute_error(y_te, du_doan), 0.0225)
    dc.kiem("4. Mo hinh", "Do qua khop (R2 train - R2 test)",
            r2_score(y_tr, mo_hinh.predict(X_tr[cot])) - r2_score(y_te, du_doan), -0.0041)
    dc.kiem("4. Mo hinh", "So dac trung dau vao", len(cot), 39, chu_so=0,
            chuoi_tai_lieu="39")

    fi = pd.Series(mo_hinh.feature_importances_, index=cot)
    dc.kiem("4. Mo hinh", "Ty trong feature_importances_ cua Chiet khau (%)",
            fi["Discount"] / fi.sum() * 100, 83.6, chu_so=1, sai_so=0.05)

    # sai so theo nhom chiet khau
    sai_so = np.abs(y_te.values - du_doan)
    nhom_te = pd.cut(X_te["Discount"], [-0.001, 0, 0.2, 0.4, 0.6, 1.0])
    mae_nhom = pd.Series(sai_so, index=X_te.index).groupby(nhom_te, observed=True).mean()
    dc.kiem("4. Mo hinh", "MAE o nhom chiet khau > 60%", mae_nhom.iloc[-1], 0.0458)
    dc.kiem("4. Mo hinh", "Ty le MAE (>60%) / (0%)",
            mae_nhom.iloc[-1] / mae_nhom.iloc[0], 3.23, chu_so=2)

    # cong thuc ke toan, khong dung hoc may
    m0 = bien_goc_dong(df)
    dc.kiem("4. Mo hinh", "Ty le dong co bien goc trong [0; 0,5] (%)",
            m0.between(-0.0005, 0.5005).mean() * 100, 100.0, chu_so=2)
    dc.kiem("4. Mo hinh", "Bien goc trung binh", m0.mean(), 0.2673)
    idx_a, idx_b = train_test_split(df.index, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    dc.kiem("4. Mo hinh", "R2 cua cong thuc ke toan",
            r2_score(df.loc[idx_b, "Profit Margin"],
                     du_doan_cong_thuc(df.loc[idx_b], tao_bang_bien_goc(df.loc[idx_a]))), 0.9830)

    # nhom 5: SHAP
    import shap
    sv = shap.TreeExplainer(mo_hinh).shap_values(X_te[cot])
    qt = pd.Series(np.abs(sv).mean(axis=0), index=cot)
    nhom_yt = {
        "Chiet khau": ["Discount"], "So luong": ["Quantity"],
        "Nhom san pham": [c for c in cot if c.startswith("Sub-Category")],
        "Danh muc": [c for c in cot if c.startswith("Category")],
        "Khu vuc": [c for c in cot if c.startswith("Region")],
        "Thi truong": [c for c in cot if c.startswith("Market")],
        "Bien goc san pham": ["Bien_goc_SP"],
    }
    tong = pd.Series({t: qt[[c for c in cs if c in qt.index]].sum()
                      for t, cs in nhom_yt.items()})
    dc.kiem("5. SHAP", "Ty trong dong gop SHAP cua Chiet khau (%)",
            tong["Chiet khau"] / tong.sum() * 100, 62.8, chu_so=1, sai_so=0.05)
    dc.kiem("5. SHAP", "Ty trong dong gop SHAP cua Bien goc (%)",
            tong["Bien goc san pham"] / tong.sum() * 100, 32.8, chu_so=1, sai_so=0.05)

    # nhom 6: du bao
    chuoi = df.set_index("Order Date").resample("MS")["Sales"].sum()
    train, test = chuoi[:"2013-12-01"], chuoi["2014-01-01":]
    hw = ExponentialSmoothing(np.log(train), trend="add", seasonal="add",
                              seasonal_periods=12).fit()
    db = np.exp(hw.forecast(len(test)).values)
    mape = float(np.mean(np.abs((test.values - db) / test.values)) * 100)
    dc.kiem("6. Du bao", "MAPE cua Holt-Winters cong tren log (%)", mape, 6.15, chu_so=2)

    lech = test.values - db                      # duong = du bao thap hon thuc te
    dc.kiem("6. Du bao", "So thang du bao THIEU / 12", int((lech > 0).sum()), 7,
            chu_so=0, chuoi_tai_lieu="7/12")
    dc.kiem("6. Du bao", "Sai so TB 6 thang cuoi 2014", lech[6:].mean(), 5869,
            chu_so=0, sai_so=1.0, chuoi_tai_lieu="+5.869")
    dc.kiem("6. Du bao", "Sai so TB 6 thang dau 2014", lech[:6].mean(), -4980,
            chu_so=0, sai_so=1.0, chuoi_tai_lieu="-4.980")


    # nhom 7: san pham va phan khuc
    theo_sp = df.groupby("Product Name").agg(
        Doanh_thu=("Sales", "sum"), Loi_nhuan=("Profit", "sum"))
    sp_lo = theo_sp[theo_sp["Loi_nhuan"] < 0]
    sx = theo_sp.sort_values("Doanh_thu", ascending=False)
    luy_ke = sx["Doanh_thu"].cumsum() / sx["Doanh_thu"].sum()

    dc.kiem("7. San pham & phan khuc", "Tong so san pham (theo ten)",
            len(theo_sp), 3788, chu_so=0, chuoi_tai_lieu="3.788")
    dc.kiem("7. San pham & phan khuc", "So san pham bi lo",
            len(sp_lo), 678, chu_so=0, chuoi_tai_lieu="678")
    dc.kiem("7. San pham & phan khuc", "Tong lo tu cac san pham lo",
            abs(sp_lo["Loi_nhuan"].sum()), 247843, chu_so=0, sai_so=1.0,
            chuoi_tai_lieu="247.843")
    dc.kiem("7. San pham & phan khuc", "Ty le lo so voi tong loi nhuan (%)",
            abs(sp_lo["Loi_nhuan"].sum()) / df["Profit"].sum() * 100, 16.9,
            chu_so=1, sai_so=0.05, chuoi_tai_lieu="16,9%")
    dc.kiem("7. San pham & phan khuc", "So san pham tao 80% doanh thu",
            int((luy_ke < 0.8).sum()) + 1, 1066, chu_so=0, chuoi_tai_lieu="1.066")

    theo_pk = df.groupby("Segment").agg(
        Doanh_thu=("Sales", "sum"), Loi_nhuan=("Profit", "sum"))
    bien_pk = theo_pk["Loi_nhuan"] / theo_pk["Doanh_thu"] * 100
    lo_pk = df.groupby("Segment")["Is Profitable"].apply(lambda s: (1 - s.mean()) * 100)
    dc.kiem("7. San pham & phan khuc", "Chenh lech bien LN giua cac phan khuc (diem %)",
            bien_pk.max() - bien_pk.min(), 0.48, chu_so=2, chuoi_tai_lieu="0,48")
    dc.kiem("7. San pham & phan khuc", "Chenh lech ty le don lo giua cac phan khuc",
            lo_pk.max() - lo_pk.min(), 0.58, chu_so=2, chuoi_tai_lieu="0,58")

    # nhom 8: mo hinh phan loai
    goi_pl = joblib.load(MODELS_DIR / "10_mo_hinh_phan_loai.joblib")
    X_tr2, X_te2, y_tr2, y_te2 = chia_train_test(df, target="Is Profitable")
    xs_lo = 1 - goi_pl["mo_hinh"].predict_proba(X_te2[goi_pl["cot_dac_trung"]])[:, 1]
    y_lo = 1 - y_te2
    nguong = float(goi_pl["nguong_canh_bao"])

    dc.kiem("8. Mo hinh phan loai", "Nguong canh bao da chon", nguong, 0.215,
            chu_so=3, chuoi_tai_lieu="0,215")
    dc.kiem("8. Mo hinh phan loai", "Don lo bi bo sot o nguong 0,50",
            int(((xs_lo < 0.5) & (y_lo == 1)).sum()), 58, chu_so=0,
            chuoi_tai_lieu="58")
    dc.kiem("8. Mo hinh phan loai", "Don lo bi bo sot o nguong da chon",
            int(((xs_lo < nguong) & (y_lo == 1)).sum()), 52, chu_so=0,
            chuoi_tai_lieu="52")
    dc.kiem("8. Mo hinh phan loai", "Ty le giam so don lo bo sot (%)",
            (1 - ((xs_lo < nguong) & (y_lo == 1)).sum()
             / ((xs_lo < 0.5) & (y_lo == 1)).sum()) * 100, 10, chu_so=0,
            sai_so=0.5, chuoi_tai_lieu="10%")
    dc.kiem("8. Mo hinh phan loai", "Recall tai nguong da chon (%)",
            ((xs_lo >= nguong) & (y_lo == 1)).sum() / y_lo.sum() * 100, 98.1,
            chu_so=1, sai_so=0.05, chuoi_tai_lieu="98,1%")

    dc.bao_cao()


if __name__ == "__main__":
    main()
