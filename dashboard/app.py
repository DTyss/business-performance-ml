"""Dashboard phan tich va du bao hieu qua kinh doanh.

Chay bang:
    streamlit run dashboard/app.py

Giao dien la mot trang cuon: phan mo dau giai thich do an lam gi, roi 6 muc, moi
muc bat dau bang mot cau hoi. Mau va cac khoi dung chung nam o giao_dien.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

GOC_DU_AN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GOC_DU_AN))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import DATA_PROCESSED, MODELS_DIR
from src.features import (bien_goc_dong, bien_goc_ngoai_mau, du_doan_cong_thuc,
                          tao_bang_bien_goc, tao_dac_trung, tao_dac_trung_du_doan)

import giao_dien as gd

# Giao dien sang hay toi: nho trong phien va tren dia chi trang (?giao_dien=toi), nen tai lai
# trang van giu. Phai chon truoc khi lay ten mau ben duoi.
if "giao_dien_toi" not in st.session_state:
    st.session_state["giao_dien_toi"] = st.query_params.get("giao_dien") == "toi"
gd.dat_che_do(st.session_state["giao_dien_toi"])

from giao_dien import (DU_BAO, GIAY, KE, LAI, LO, MUC, MUC_MO, MUC_NHAN, RANH,  # noqa: E402
                       so_dau, so_tien, so_viet)

st.set_page_config(
    page_title="Hiệu quả kinh doanh: phân tích và dự báo",
    page_icon="◧",
    layout="wide",
)
gd.nap_css()


# ---------------------------------------------------------------------------
# HANG SO (chi gom gia tri thuan, kiem_tra_app.py doc truc tiep bang ast)
# ---------------------------------------------------------------------------
# So co dinh lay tu ket qua cac notebook. Phan mo dau chi dung cac so nay de trang
# hien ngay ma chua phai nap mo hinh; kiem_tra_app.py doi chieu tung so voi tinh lai.
SO_CO_DINH = {
    "eta2_chiet_khau": 0.759,             # notebook 04
    "r2_mo_hinh": 0.9829,                 # notebook 07, XGBoost tinh chinh
    "r2_cong_thuc": 0.9830,               # cong thuc ke toan tren tap kiem tra
    "mae_mo_hinh": 2.25,                  # diem %
    "mae_cong_thuc": 1.51,                # diem %
    "nguong_canh_bao": 0.215,             # notebook 10
    "recall_canh_bao": 0.981,
    "bo_sot_nguong": 52,
    "bao_nham_nguong": 114,
    "bo_sot_mo_hinh_05": 58,              # mo hinh canh bao o nguong 0,5
    "bao_nham_mo_hinh_05": 66,
    "bo_sot_quy_tac": 86,                 # quy tac chiet khau >= bien goc
    "bao_nham_quy_tac": 56,
    "recall_quy_tac": 0.9681,
    "bao_nham_quy_tac_noi": 347,          # quy tac noi them de bat khoang 98%
    "mape_2014": 6.15,                    # notebook 09
    "mape_don_gian_2014": 10.20,
    "mape_2013_mo_hinh": 11.47,
    "mape_2013_don_gian": 11.38,
    "mape_khoang": (6, 11.5),             # lam tron cua 6,15 va 11,47
    "khoang_tin_cay_mape": (4.15, 7.97),
    "p_xgb_lgbm": 0.2830,                 # notebook 07
    "r2_hoi_quy_tuyen_tinh": 0.8804,
    "qua_khop_rf": (0.0166, 0.0047),      # mac dinh, tinh chinh
    "qua_khop_sach": (0.0026, 0.0034),    # XGBoost, LightGBM, chi dung tap huan luyen
    "shap_chiet_khau": 62.8,              # notebook 08
    "shap_bien_goc": 32.8,
    "so_dac_trung": 39,
}

# "diem %" luon di lien, khong bi ngat dong giua so va dau %
DIEM = "điểm\u00a0%"

# Mot cau hoi cho moi muc, dung chung cho ban do o phan mo dau va tieu de muc
CAC_MUC = [
    ("Mở đầu", "Mục tiêu và kết quả chính", "m0"),
    ("01", "Tổng quan", "m1"),
    ("02", "Lãi lỗ theo từng nhóm", "m2"),
    ("03", "Chiết khấu và biên gốc", "m3"),
    ("04", "Mô hình học máy", "m4"),
    ("05", "Dự đoán một dòng hàng", "m5"),
    ("06", "Dự báo doanh thu", "m6"),
]

NHOM_MUC = {"m1": "Chẩn đoán", "m4": "Dự đoán và cảnh báo", "m6": "Dự báo"}

# Ba vi du o muc 05: cung mot san pham, chi khac muc chiet khau
VI_DU = {
    "Ví dụ 1: không giảm giá": {
        "dh_danh_muc": "Office Supplies", "dh_nhom": "Binders",
        "dh_san_pham": "3M Organizer Strips", "dh_thi_truong": "US", "dh_khu_vuc": "East",
        "dh_so_luong": 3, "dh_chiet_khau": 0},
    "Ví dụ 2: giảm 45%, sát hòa vốn": {
        "dh_danh_muc": "Office Supplies", "dh_nhom": "Binders",
        "dh_san_pham": "3M Organizer Strips", "dh_thi_truong": "US", "dh_khu_vuc": "East",
        "dh_so_luong": 3, "dh_chiet_khau": 45},
    "Ví dụ 3: giảm 60%": {
        "dh_danh_muc": "Office Supplies", "dh_nhom": "Binders",
        "dh_san_pham": "3M Organizer Strips", "dh_thi_truong": "US", "dh_khu_vuc": "East",
        "dh_so_luong": 3, "dh_chiet_khau": 60},
}
VI_DU_MAC_DINH = "Ví dụ 1: không giảm giá"


# ---------------------------------------------------------------------------
# NAP DU LIEU VA MO HINH (co bo nho dem)
# ---------------------------------------------------------------------------
@st.cache_resource
def _joblib_load(p):
    import joblib
    return joblib.load(p)


@st.cache_data(show_spinner="Đang nạp dữ liệu...")
def nap_du_lieu() -> pd.DataFrame:
    return pd.read_csv(DATA_PROCESSED / "superstore_clean.csv",
                       parse_dates=["Order Date", "Ship Date"])


@st.cache_resource(show_spinner="Đang nạp mô hình...")
def nap_mo_hinh():
    return _joblib_load(MODELS_DIR / "07_mo_hinh_cuoi_cung.joblib")


@st.cache_resource(show_spinner="Đang nạp mô hình cảnh báo...")
def nap_mo_hinh_phan_loai():
    """Mo hinh phan loai lai/lo kem nguong canh bao da chon o notebook 10."""
    return _joblib_load(MODELS_DIR / "10_mo_hinh_phan_loai.joblib")


@st.cache_resource
def tao_explainer(_mo_hinh):
    import shap
    return shap.TreeExplainer(_mo_hinh)


def _chia_chi_so() -> tuple:
    """Chia train/test giong cac notebook (80/20, seed co dinh)."""
    from sklearn.model_selection import train_test_split
    from src.config import RANDOM_STATE, TEST_SIZE
    return train_test_split(nap_du_lieu().index, test_size=TEST_SIZE,
                            random_state=RANDOM_STATE)


@st.cache_data
def bang_bien_goc_tap_train() -> dict:
    """Bien goc lich su cua san pham, chi tinh tu tap huan luyen."""
    df = nap_du_lieu()
    idx_tr, _ = _chia_chi_so()
    return tao_bang_bien_goc(df.loc[idx_tr])


def bang_ten_thi_truong(tr: pd.DataFrame) -> dict:
    """Bien goc trung binh theo (ten san pham, thi truong), chi tu tap huan luyen."""
    m = bien_goc_dong(tr)
    return {k: float(v) for k, v in m.groupby([tr["Product Name"], tr["Market"]]).mean().items()}


def tra_bien_goc_dh(san_pham: str, thi_truong: str, nhom: str, bang: dict,
                    bang_tt: dict) -> tuple:
    """Bien goc cho mot dong hang nhap tren trang (khong co ma san pham).

    Luc huan luyen bien goc tra theo ma san pham, ma nay gan voi thi truong, nen o day
    tra theo (ten, thi truong) truoc, roi den ten, roi nhom. Tra ve (bien goc, cach tra).
    """
    if (san_pham, thi_truong) in bang_tt:
        return float(bang_tt[(san_pham, thi_truong)]), "ten_thi_truong"
    if san_pham in bang["ten"].index:
        return float(bang["ten"][san_pham]), "ten"
    if nhom in bang["nhom"].index:
        return float(bang["nhom"][nhom]), "nhom"
    return float(bang["chung"]), "chung"


@st.cache_data
def bang_bien_goc_ten_tt() -> dict:
    """Bang tra (ten, thi truong) dung cho muc 05, dung tu tap huan luyen."""
    df = nap_du_lieu()
    idx_tr, _ = _chia_chi_so()
    return bang_ten_thi_truong(df.loc[idx_tr])


@st.cache_data
def san_pham_pho_bien() -> dict:
    """San pham ban nhieu nhat cua tung nhom, dung khi doi nhom san pham."""
    df = nap_du_lieu()
    return df.groupby("Sub-Category")["Product Name"].agg(lambda s: s.mode().iloc[0]).to_dict()


def nhom_chiet_khau(s: pd.Series) -> pd.Series:
    """Chia muc chiet khau thanh 7 nhom, dung chung cho muc 02 va 03."""
    return pd.cut(s, [-0.001, 0, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0],
                  labels=["0%", "0–10%", "10–20%", "20–30%", "30–40%", "40–50%", ">50%"])


def xac_suat_chu(x: float) -> str:
    """Xac suat de doc: khong ghi 100,0% hay 0,0% de khoi doc thanh chac chan."""
    if x >= 0.9995:
        return "trên 99,9%"
    if x < 0.0005:
        return "dưới 0,1%"
    return f"{so_viet(x * 100, 1)}%"


@st.cache_data(show_spinner="Đang chấm điểm trên dữ liệu kiểm tra...")
def chi_so_kiem_tra() -> dict:
    """Cac chi so tren tap kiem tra, tinh lai tu du lieu va hai mo hinh da luu."""
    from sklearn.metrics import mean_absolute_error, r2_score

    df = nap_du_lieu()
    idx_tr, idx_te = _chia_chi_so()
    tr, te = df.loc[idx_tr], df.loc[idx_te]
    bang = bang_bien_goc_tap_train()
    goi, goi_pl = nap_mo_hinh(), nap_mo_hinh_phan_loai()

    y = te["Profit Margin"]
    cong_thuc = du_doan_cong_thuc(te, bang)
    X_te = (tao_dac_trung(te, bang_bien_goc=bang)[0]
            .reindex(columns=goi_pl["cot_dac_trung"], fill_value=0).astype(float))
    du_doan = goi["mo_hinh"].predict(X_te[goi["cot_dac_trung"]])

    lo = te["Is Profitable"].values == 0
    xs_lo = 1 - goi_pl["mo_hinh"].predict_proba(X_te)[:, 1]
    nguong = float(goi_pl["nguong_canh_bao"])

    def dem(co: np.ndarray) -> dict:
        # bat duoc, bo sot, bao nham va ty le gan co dung
        co = np.asarray(co, dtype=bool)
        return {"bat": float((co & lo).sum() / lo.sum()), "bo_sot": int((~co & lo).sum()),
                "bao_nham": int((co & ~lo).sum()), "dung": float((co & lo).sum() / max(co.sum(), 1))}

    # quy tac noi them: muc noi chon tren tap train (bien goc ngoai mau, giong luc huan luyen)
    # de bat >= muc toi thieu, lay muc co ty le gan co dung cao nhat, cung cach chon nguong
    muc_toi_thieu = float(goi_pl.get("muc_recall_toi_thieu", 0.98))
    bg_tr = bien_goc_ngoai_mau(tr).values
    lo_tr = tr["Is Profitable"].values == 0
    ung_vien = []
    for noi in np.round(np.arange(-0.05, 0.1501, 0.0025), 4):
        co = tr["Discount"].values >= bg_tr - noi
        bat = (co & lo_tr).sum() / lo_tr.sum()
        if bat >= muc_toi_thieu:
            ung_vien.append(((co & lo_tr).sum() / co.sum(), -noi, float(noi)))
    muc_noi = max(ung_vien)[2]

    # sai so trung binh theo nhom chiet khau: mo hinh sai nhieu o dau, so voi cong thuc
    nhom_te = nhom_chiet_khau(te["Discount"])
    bang_ss = (pd.DataFrame({"nhom": nhom_te.values,
                             "mh": np.abs(np.asarray(du_doan) - y.values),
                             "ct": np.abs(np.asarray(cong_thuc) - y.values)})
               .groupby("nhom", observed=True)
               .agg(so=("mh", "size"), mh=("mh", "mean"), ct=("ct", "mean")))

    return {
        "sai_so_theo_ck": [(str(k), int(r["so"]), float(r["mh"]), float(r["ct"]))
                           for k, r in bang_ss.iterrows()],
        "so_dong_test": int(len(te)), "so_dong_train": int(len(tr)),
        "so_khong_lai": int(lo.sum()), "ty_le_khong_lai": float(lo.mean()),
        "r2_mo_hinh": float(r2_score(y, du_doan)), "mae_mo_hinh": float(mean_absolute_error(y, du_doan)),
        "r2_cong_thuc": float(r2_score(y, cong_thuc)),
        "mae_cong_thuc": float(mean_absolute_error(y, cong_thuc)),
        "nguong": nguong, "muc_toi_thieu": muc_toi_thieu,
        "mo_hinh_nguong": dem(xs_lo >= nguong), "mo_hinh_05": dem(xs_lo >= 0.5),
        "quy_tac": dem(X_te["Discount"].values >= X_te["Bien_goc_SP"].values),
        "muc_noi": muc_noi,
        "quy_tac_noi": dem(X_te["Discount"].values >= X_te["Bien_goc_SP"].values - muc_noi),
        "train_ck_80": int((tr["Discount"] >= 0.8).sum()),
        # dong hang trung binh ma SHAP lay lam moc (trung binh tren tap huan luyen)
        "ck_tb_train": float(tr["Discount"].mean()),
        "bg_tb_train": float(bien_goc_dong(tr).mean()),
    }


@st.cache_data(show_spinner="Đang huấn luyện mô hình dự báo...")
def du_bao_hw() -> dict:
    """Holt-Winters cong tren thang log.

    Mo hinh hoc 2011-2013 de cham diem tren 2014; mo hinh cung dang hoc lai ca
    2011-2014 de du bao cac thang sau du lieu.
    """
    import warnings
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    chuoi = nap_du_lieu().set_index("Order Date").resample("MS")["Sales"].sum()
    train, test = chuoi[:"2013-12-01"], chuoi["2014-01-01":]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # dang cong tren thang log, chon bang nam 2013 o notebook 09
        m = ExponentialSmoothing(np.log(train), trend="add", seasonal="add",
                                 seasonal_periods=12).fit()
        m_du = ExponentialSmoothing(np.log(chuoi), trend="add", seasonal="add",
                                    seasonal_periods=12).fit()
    log_db = m.forecast(len(test) + 12)

    # mo hinh hoc duoc gi: hai thang cach nhau 12 thang thi mua vu triet tieu, con lai xu huong
    xu_huong = float((log_db.iloc[12] - log_db.iloc[0]) / 12)
    mua_vu = log_db.iloc[:12].values - xu_huong * np.arange(12)
    he_so_mv = pd.Series(np.exp(mua_vu - mua_vu.mean()), index=log_db.index[:12].month)
    return {
        "train": train, "test": test, "du_bao": np.exp(log_db.iloc[:len(test)]),
        "du_bao_tiep": np.exp(m_du.forecast(12)),
        "tang_moi_thang": float(np.exp(xu_huong) - 1),
        "he_so_mua_vu": he_so_mv,
        "lam_tron": {k: float(m.params[k]) for k in
                     ("smoothing_level", "smoothing_trend", "smoothing_seasonal")},
    }


def _dat_vi_du(ten: str) -> None:
    st.session_state.update(VI_DU[ten])


# ---------------------------------------------------------------------------
# SO LIEU TONG QUAN (dung cho ranh, phan mo dau va muc 01)
# ---------------------------------------------------------------------------
df = nap_du_lieu()

tong_dt = df["Sales"].sum()
tong_ln = df["Profit"].sum()
bien = tong_ln / tong_dt * 100
so_khong_lai = int((1 - df["Is Profitable"]).sum())
ty_le_lo = so_khong_lai / len(df) * 100
so_dong = so_viet(len(df), 0)
thang_dau, thang_cuoi = f"{df['Order Date'].min():%m/%Y}", f"{df['Order Date'].max():%m/%Y}"
nam_dau, nam_cuoi = df["Order Date"].min().year, df["Order Date"].max().year
so_qg, so_tt = df["Country"].nunique(), df["Market"].nunique()

# so lieu tinh truc tiep tu du lieu, khong go cung
ln_quoc_gia = df.groupby("Country")["Profit"].sum()
so_qg_lo = int((ln_quoc_gia < 0).sum())

def _doi_giao_dien() -> None:
    """Ghi lua chon giao dien len dia chi trang de tai lai van giu."""
    if st.session_state["giao_dien_toi"]:
        st.query_params["giao_dien"] = "toi"
    else:
        st.query_params.pop("giao_dien", None)


ranh, than = st.columns([1, 5.1], gap="large")

with ranh:
    gd.ranh_muc_luc(
        CAC_MUC,
        f"{so_dong} dòng hàng<br>{thang_dau} – {thang_cuoi}<br>"
        f"{so_qg} quốc gia, {so_tt} thị trường<br>Dữ liệu mẫu, công ty hư cấu",
        NHOM_MUC)


# ===========================================================================
with than:
    _, o_giao_dien = st.columns([6, 1.3])
    with o_giao_dien:
        st.toggle("Giao diện tối", key="giao_dien_toi", on_change=_doi_giao_dien)

    # =======================================================================
    # MO DAU: do an lam gi, hoc may nam o dau, bon dieu rut ra, cach doc trang
    # =======================================================================
    gd.de_trang(
        "Đồ án tốt nghiệp · Khoa Công nghệ thông tin, Trường Đại học Tài nguyên và Môi trường "
        "TP.HCM",
        "Ứng dụng Machine Learning trong đánh giá và dự báo hiệu quả kinh doanh doanh nghiệp",
        '<span class="nhan-muc-tieu">Mục tiêu</span>Tìm yếu tố quyết định lãi lỗ của từng dòng '
        'hàng, dự đoán biên lợi nhuận, cảnh báo dòng hàng có nguy cơ không có lãi, giải thích '
        'từng dự đoán và dự báo doanh thu theo tháng.',
        neo="m0")

    gd.khoi_chu([
        ("Bối cảnh",
         f"Công ty bán hàng ở {so_qg} quốc gia, doanh thu tăng đều và vẫn có lãi, nhưng "
         f"{so_viet(ty_le_lo)}% dòng hàng không có lãi."
         + gd.hoi("Mỗi dòng hàng là một sản phẩm trong một đơn hàng; một đơn có thể có nhiều "
                  "dòng. Không có lãi nghĩa là lợi nhuận bằng 0 hoặc âm.")),
        ("Dữ liệu",
         f"Global Superstore (Kaggle): {so_dong} dòng hàng, {thang_dau}–{thang_cuoi}. "
         f"Đây là <b>dữ liệu mẫu</b> của một công ty hư cấu, nên kết quả minh họa phương pháp, "
         f"không phải lời khuyên kinh doanh thật."
         + gd.hoi("Lợi nhuận trong dữ liệu được tính bằng công thức từ biên gốc (lãi của sản "
                  "phẩm khi chưa giảm giá) và chiết khấu.", phai=True)),
    ])

    gd.quy_trinh("Quy trình học máy", [
        ("Dữ liệu", "Lịch sử bán hàng đã biết kết quả: dòng nào lãi, dòng nào lỗ.",
         f"{so_dong} dòng hàng"),
        ("Đặc trưng", "Những thông tin mô hình được xem: chiết khấu, số lượng, loại sản phẩm, "
                      "nơi bán, biên gốc.",
         f"{SO_CO_DINH['so_dac_trung']} đặc trưng, đã bỏ các cột làm lộ đáp án"),
        ("Mô hình", "Thuật toán tự tìm quy luật nối đặc trưng với kết quả, học trên phần lớn "
                    "dữ liệu.",
         "XGBoost, LightGBM, Holt-Winters"),
        ("Kết quả", "Chấm điểm trên phần dữ liệu để riêng mà mô hình chưa thấy, rồi dùng cho "
                    "đơn hàng mới.",
         "biên lợi nhuận, xác suất không có lãi, doanh thu tháng tới"),
        ("Giải thích", "Chỉ ra yếu tố nào đẩy kết quả lên hay kéo xuống, để người dùng tự kiểm tra.",
         "phương pháp SHAP, ở mục 05"),
    ])

    so = SO_CO_DINH
    gd.diem_rut_ra("Kết quả chính", [
        ("Lãi hay lỗ của một dòng hàng gần như do hai thứ quyết định: <b>mức chiết khấu</b> và "
         "<b>biên gốc của sản phẩm</b>. Riêng chiết khấu giải thích "
         f"{so_viet(so['eta2_chiet_khau'] * 100, 1)}% sự khác nhau về biên lợi nhuận giữa các "
         "dòng hàng.", "Mục 03", "m3"),
        (f"Mô hình đoán biên lợi nhuận rất sát (R²\u00a0=\u00a0{so_viet(so['r2_mo_hinh'], 4)}), "
         f"nhưng công thức kế toán không cần học máy cũng đạt {so_viet(so['r2_cong_thuc'], 4)} "
         f"và lệch ít hơn. Dữ liệu mẫu được tạo từ công thức đó, nên điểm cao không chứng tỏ mô "
         f"hình giỏi.", "Mục 04", "m4"),
        (f"Ở bài cảnh báo, khi cùng phải bắt khoảng {so_viet(so['recall_canh_bao'] * 100, 0)}% "
         f"dòng không có lãi, mô hình báo nhầm {so['bao_nham_nguong']} dòng, còn quy tắc đơn giản "
         f"“chiết khấu ≥ biên gốc” báo nhầm {so['bao_nham_quy_tac_noi']} dòng.",
         "Mục 04", "m4"),
        (f"Dự báo doanh thu lệch khoảng {so_viet(so['mape_khoang'][0], 0)}% đến "
         f"{so_viet(so['mape_khoang'][1], 1)}% mỗi tháng, tùy năm dùng để thử. Một cách tính đơn "
         f"giản không học máy có năm còn lệch ít hơn, nên chưa thể nói mô hình tốt hơn.",
         "Mục 06", "m6"),
    ])

    # danh sach cac muc (chi hien tren man hinh hep, vi ranh muc luc da an) va thuat ngu
    cac_nhom = []
    for so_muc, ten, neo in CAC_MUC[1:]:
        if neo in NHOM_MUC:
            cac_nhom.append((NHOM_MUC[neo], []))
        cac_nhom[-1][1].append((so_muc, ten, neo))
    gd.ban_do_va_thuat_ngu(
        "Các mục", cac_nhom,
        "Thuật ngữ", [
            ("Dòng hàng", "Một sản phẩm trong một đơn hàng. Mọi con số ở đây tính theo dòng hàng."),
            ("Biên lợi nhuận", "Lợi nhuận chia doanh thu. Biên 10% nghĩa là bán được 100 thì "
                               "lãi 10; biên âm là lỗ."),
            ("Chiết khấu", "Phần trăm giảm so với giá niêm yết."),
            ("Biên gốc", "Biên lợi nhuận của sản phẩm khi bán đúng giá niêm yết, ước tính từ các "
                         "dòng hàng của sản phẩm đó trong dữ liệu học."),
            ("Điểm %", "Khoảng cách giữa hai tỷ lệ. Từ 10% lên 12% là tăng 2 điểm\u00a0%."),
            ("Mô hình học máy", "Chương trình tự rút ra quy luật từ dữ liệu cũ để đoán cho "
                                "trường hợp mới."),
            ("Đặc trưng", "Một thông tin đầu vào mà mô hình được xem, ví dụ mức chiết khấu."),
            ("Dữ liệu kiểm tra", "Phần dữ liệu để riêng, mô hình không được xem lúc học; dùng "
                                 "để chấm điểm."),
            ("R²", "Điểm từ 0 đến 1: mô hình giải thích được bao nhiêu sự khác nhau giữa các "
                   "dòng hàng; 1 là đoán đúng hoàn toàn."),
            ("Mốc so sánh", "Cách làm đơn giản không học máy, như công thức kế toán (mục 03) hay "
                            "quy tắc “chiết khấu ≥ biên gốc”. Mô hình chỉ đáng dùng khi hơn được "
                            "mốc này."),
            ("Bỏ sót, báo nhầm", "Bỏ sót: dòng thật sự không có lãi mà không bị cảnh báo. Báo "
                                 "nhầm: dòng có lãi mà bị cảnh báo."),
            ("Quá khớp", "Mô hình nhớ dữ liệu học thay vì học quy luật, nên điểm lúc học cao hơn "
                         "hẳn điểm lúc kiểm tra."),
        ])

    # =======================================================================
    # 01. Tong quan
    # =======================================================================
    gd.ke(dam=True)
    gd.tieu_de_muc(
        "01", "Tổng quan",
        dan_de=f"Doanh thu tăng đều suốt bốn năm và công ty có lãi, nhưng {so_viet(ty_le_lo)}% "
               f"dòng hàng không có lãi.",
        neo="m1")

    gd.hang_so_lieu([
        ("Doanh thu", so_tien(tong_dt), f"cả giai đoạn {nam_dau}–{nam_cuoi}"),
        ("Lợi nhuận", so_tien(tong_ln), f"biên lợi nhuận {so_viet(bien)}%", "",
         f"Biên lợi nhuận là lợi nhuận chia doanh thu: {so_viet(bien)}% nghĩa là cứ bán được 100 "
         f"thì lãi khoảng {so_viet(bien, 1)}."),
        ("Dòng hàng không có lãi", f"{so_viet(ty_le_lo)}%",
         f"{so_viet(so_khong_lai, 0)} trên {so_dong} dòng", "",
         "Dòng hàng là một sản phẩm trong một đơn. Không có lãi nghĩa là lợi nhuận bằng 0 hoặc "
         "âm."),
        ("Quốc gia lỗ", f"{so_qg_lo}", f"trên {len(ln_quoc_gia)} quốc gia, cộng cả bốn năm"),
    ])

    st.write("")
    t1, t2 = st.columns([7, 5], gap="large")
    with t1:
        chuoi = df.set_index("Order Date").resample("MS")["Sales"].sum().reset_index()
        ty_trong_cuoi_nam = (chuoi.loc[chuoi["Order Date"].dt.month >= 9, "Sales"].sum()
                             / chuoi["Sales"].sum() * 100)
        gd.nhan(f"Doanh thu từng tháng ({len(chuoi)} tháng)",
                ket=f"Doanh thu đi lên qua các năm; tháng 9 đến 12 chiếm "
                    f"{so_viet(ty_trong_cuoi_nam, 1)}% tổng doanh thu",
                cach_doc="mỗi điểm là tổng doanh thu của một tháng. Đường đi lên theo thời gian, "
                         "và có đỉnh lặp lại vào cuối mỗi năm.")
        fig = go.Figure(go.Scatter(
            x=chuoi["Order Date"], y=chuoi["Sales"], mode="lines",
            line=dict(color=MUC, width=1.6), fill="tozeroy",
            fillcolor=gd.VUNG_NHAT, name="Doanh thu",
            hovertemplate="%{x|%m/%Y}<br>%{y:,.0f}<extra></extra>"))
        fig.update_xaxes(tickformat="%m/%Y", dtick="M6")
        fig.update_yaxes(tickformat=",.0f")
        gd.ve(gd.dinh_dang_bieu_do(fig, 268))

    with t2:
        theo_nam = df.groupby("Year").agg(
            dt=("Sales", "sum"), ln=("Profit", "sum")).reset_index()
        theo_nam["bien"] = theo_nam["ln"] / theo_nam["dt"] * 100
        gd.nhan("Biên lợi nhuận theo năm (%)", phai=True,
                ket=f"Biên lợi nhuận gần như đứng yên, từ {so_viet(theo_nam['bien'].min())}% đến "
                    f"{so_viet(theo_nam['bien'].max())}%",
                cach_doc=f"biên lợi nhuận là lợi nhuận chia doanh thu. {so_viet(bien)}% nghĩa là "
                         f"cứ bán được 100 thì lãi khoảng {so_viet(bien, 1)}.",
                them="Con số tổng ổn định dễ làm ta yên tâm, trong khi bên dưới vẫn có nhiều dòng "
                     "hàng lỗ.")
        fig = go.Figure(go.Scatter(
            x=theo_nam["Year"], y=theo_nam["bien"], mode="lines+markers+text",
            line=dict(color=LAI, width=2.2), marker=dict(size=7, color=LAI),
            text=[f"{so_viet(v)}%" for v in theo_nam["bien"]],
            textposition="top center",
            textfont=dict(family=gd.CHU_SO, size=12, color=MUC),
            hovertemplate="%{x}<br>%{y:.2f}%<extra></extra>"))
        # truc tu 0 de thay dung muc do on dinh
        fig.update_yaxes(range=[0, theo_nam["bien"].max() * 1.3], ticksuffix="%")
        fig.update_xaxes(tickvals=theo_nam["Year"])
        gd.ve(gd.dinh_dang_bieu_do(fig, 268))

    # bac thang chi tiet: cang chia nho cang thay lo
    ln_dm = df.groupby("Category")["Profit"].sum()
    ln_nhom = df.groupby("Sub-Category")["Profit"].sum()
    ln_sp = df.groupby("Product Name")["Profit"].sum()
    dm_lo, nhom_lo_01, sp_lo = ln_dm[ln_dm < 0], ln_nhom[ln_nhom < 0], ln_sp[ln_sp < 0]
    st.write("")
    gd.nhan("Càng nhìn chi tiết, càng thấy lỗ")
    gd.hang_so_lieu([
        ("Theo danh mục", f"{len(dm_lo)}/{len(ln_dm)} lỗ",
         f"cả {len(ln_dm)} danh mục đều có lãi" if len(dm_lo) == 0
         else f"{len(dm_lo)} danh mục lỗ: {', '.join(dm_lo.index)}"),
        ("Theo nhóm sản phẩm", f"{len(nhom_lo_01)}/{len(ln_nhom)} lỗ",
         f"chỉ có nhóm {', '.join(nhom_lo_01.index)}" if len(nhom_lo_01)
         else "không nhóm nào lỗ"),
        ("Theo từng sản phẩm", f"{so_viet(len(sp_lo), 0)} lỗ",
         f"trên {so_viet(len(ln_sp), 0)} sản phẩm; tổng tiền lỗ bằng "
         f"{so_viet(-sp_lo.sum() / tong_ln * 100, 1)}% lợi nhuận", "lo"),
    ])

    # =======================================================================
    # 02. Lai lo theo tung nhom
    # =======================================================================
    ten_chieu = {"Category": "Danh mục sản phẩm", "Sub-Category": "Nhóm sản phẩm",
                 "Market": "Thị trường", "Region": "Khu vực",
                 "Segment": "Phân khúc khách hàng", "Ship Mode": "Hạng vận chuyển"}
    # cau ket qua cua muc: tinh tren ca bon nam, ca sau cach chia, so voi chia theo chiet khau
    tong_nhom, nhom_lo_ca, chenh_lon = 0, [], 0.0
    for c in ten_chieu:
        bc = df.groupby(c).agg(dt=("Sales", "sum"), ln=("Profit", "sum"))
        bien_c = bc["ln"] / bc["dt"] * 100
        tong_nhom += len(bc)
        nhom_lo_ca += list(bc.index[bc["ln"] < 0])
        chenh_lon = max(chenh_lon, float(bien_c.max() - bien_c.min()))
    bc = df.groupby(nhom_chiet_khau(df["Discount"]), observed=True).agg(
        dt=("Sales", "sum"), ln=("Profit", "sum"))
    bien_ck = bc["ln"] / bc["dt"] * 100
    chenh_ck = float(bien_ck["0%"] - bien_ck[">50%"])

    gd.ke(dam=True)
    gd.tieu_de_muc(
        "02", "Lãi lỗ theo từng nhóm",
        dan_de=f"Trong {tong_nhom} nhóm của sáu cách chia quen thuộc, "
               + (f"chỉ {len(nhom_lo_ca)} nhóm lỗ ({', '.join(nhom_lo_ca)})" if nhom_lo_ca
                  else "không nhóm nào lỗ")
               + f"; biên lợi nhuận giữa các nhóm chênh nhiều nhất {so_viet(chenh_lon)} {DIEM}, "
                 f"trong khi chia theo mức chiết khấu thì chênh {so_viet(chenh_ck)} {DIEM}.",
        giai_thich="Sáu cách chia: danh mục sản phẩm, nhóm sản phẩm, thị trường, khu vực, phân khúc "
                   "khách hàng, hạng vận chuyển. Chênh lệch tính giữa nhóm có biên lợi nhuận cao "
                   "nhất và thấp nhất, cộng cả bốn năm; với chiết khấu là giữa dòng hàng không chiết "
                   "khấu và dòng hàng chiết khấu trên 50%.",
        neo="m2")
    c1, c2 = st.columns([2, 3], gap="large")
    with c1:
        chieu = st.selectbox(
            "Chiều phân tích", ["Category", "Sub-Category", "Market", "Region",
                                "Segment", "Ship Mode"],
            format_func=lambda x: ten_chieu[x])
    with c2:
        nam_chon = st.multiselect("Lọc theo năm (bỏ trống là tất cả)",
                                  sorted(df["Year"].unique()),
                                  placeholder="Tất cả các năm")

    dl = df[df["Year"].isin(nam_chon)] if nam_chon else df
    bang = dl.groupby(chieu).agg(
        dt=("Sales", "sum"), ln=("Profit", "sum"), sd=("Sales", "size")).reset_index()
    bang["bien"] = bang["ln"] / bang["dt"] * 100
    bang["lo"] = (dl.groupby(chieu)["Is Profitable"]
                  .apply(lambda s: (1 - s.mean()) * 100).values)
    # hai bieu do xep cung mot thu tu (theo bien loi nhuan) de cac hang thang nhau
    bang = bang.sort_values("bien")
    thu_tu_nhom = list(bang[chieu])

    khoang = bang["bien"].max() - bang["bien"].min()
    nhom_lo = bang[bang["ln"] < 0]
    st.write("")
    gd.nhan("", ket=f"Chia theo {ten_chieu[chieu].lower()}: "
                    + (f"{len(nhom_lo)} nhóm lỗ" if len(nhom_lo) else "không nhóm nào lỗ")
                    + f", biên lợi nhuận chênh {so_viet(khoang)} {DIEM} giữa nhóm cao nhất và "
                      f"thấp nhất")
    cao = max(240, 30 * len(bang))
    g1, g2 = st.columns([5, 7], gap="large")
    with g1:
        gd.nhan("Tổng lợi nhuận",
                cach_doc="mỗi hàng là một nhóm, hai biểu đồ xếp cùng thứ tự. Biểu đồ này là tổng "
                         "tiền lãi của nhóm; thanh đỏ nằm bên trái vạch 0 là nhóm lỗ.")
        fig = go.Figure(go.Bar(
            x=bang["ln"], y=bang[chieu], orientation="h",
            marker_color=[LO if v < 0 else LAI for v in bang["ln"]],
            text=[so_tien(v) for v in bang["ln"]], textposition="outside",
            textfont=dict(family=gd.CHU_SO, size=12, color=MUC_NHAN),
            hovertemplate="%{y}<br>%{x:,.0f}<extra></extra>"))
        fig.add_vline(x=0, line_width=1, line_color=MUC)
        fig.update_xaxes(range=gd.khoang_dem(bang["ln"], 0.6), tickformat=",.0f")
        fig.update_yaxes(categoryorder="array", categoryarray=thu_tu_nhom)
        gd.dinh_dang_bieu_do(fig, cao, hien_luoi_doc=True)
        # nhan truc cuoi (vd 1.000.000) dai, can le phai rong hon de khong bi cat o mep the
        fig.update_layout(margin=dict(t=6, b=6, l=0, r=40))
        gd.ve(fig)
    with g2:
        gd.nhan("Biên lợi nhuận (%), thước đo hiệu quả", phai=True,
                cach_doc="biên lợi nhuận là lãi trên mỗi 100 doanh thu, nên so được nhóm lớn với "
                         "nhóm nhỏ. Thanh đỏ bên trái vạch 0 là nhóm lỗ.")
        fig = go.Figure(go.Bar(
            x=bang["bien"], y=bang[chieu], orientation="h",
            marker_color=[LO if v < 0 else LAI for v in bang["bien"]],
            text=[so_viet(v) for v in bang["bien"]],
            textposition="outside",
            textfont=dict(family=gd.CHU_SO, size=12, color=MUC_NHAN),
            hovertemplate="%{y}<br>%{x:.2f}%<extra></extra>"))
        fig.add_vline(x=0, line_width=1, line_color=MUC)
        fig.update_xaxes(range=gd.khoang_dem(bang["bien"], 0.3), ticksuffix="%")
        fig.update_yaxes(categoryorder="array", categoryarray=thu_tu_nhom)
        gd.ve(gd.dinh_dang_bieu_do(fig, cao, hien_luoi_doc=True))

    if len(nhom_lo):
        gd.nhan_manh(
            "Nhóm lỗ: "
            + ", ".join(f"{r[chieu]} ({so_tien(r['ln'])})" for _, r in nhom_lo.iterrows())
            + ".", loai="lo")

    with st.expander("Xem bảng số liệu đầy đủ"):
        gd.bang_so("", ["Nhóm", "Doanh thu", "Lợi nhuận", "Số dòng", "Biên lợi nhuận (%)",
                        "Không có lãi (%)"],
                   [(r[chieu], so_viet(r["dt"], 0), so_viet(r["ln"], 0), so_viet(r["sd"], 0),
                     so_viet(r["bien"]), so_viet(r["lo"])) for _, r in bang.iterrows()])

    # =======================================================================
    # 03. Chiet khau va bien goc
    # =======================================================================
    bien_goc_tb = bien_goc_dong(df).mean()
    gd.ke(dam=True)
    gd.tieu_de_muc(
        "03", "Chiết khấu và biên gốc",
        dan_de=f"Chiết khấu vượt <b>biên gốc</b> của sản phẩm thì dòng hàng lỗ; biên gốc trung bình "
               f"là {so_viet(bien_goc_tb * 100, 1)}%.",
        giai_thich="Biên gốc là biên lợi nhuận của sản phẩm khi bán đúng giá niêm yết. Trong dữ "
                   "liệu mẫu này, biên lợi nhuận của mỗi dòng hàng được tính đúng bằng một công "
                   "thức từ chiết khấu và biên gốc.",
        neo="m3")


    # vi du bang so: gia 100, chi phi giu nguyen, chi gia ban giam
    chi_phi = 100 * (1 - bien_goc_tb)
    st.write("")
    gd.nhan(f"Ví dụ: món hàng giá 100, biên gốc {so_viet(bien_goc_tb*100, 1)}% (mức trung bình)",
            giai_thich=f"Chi phí của món hàng là {so_viet(chi_phi, 1)}, giữ nguyên khi giảm giá. "
                       f"Số lớn trong mỗi ô là <b>tiền lãi</b> trên món hàng; dòng nhỏ là <b>biên "
                       f"lợi nhuận</b>, tức tiền lãi chia giá bán. Giảm giá làm giá bán thấp đi "
                       f"nhưng chi phí giữ nguyên, nên tiền lãi mất đi rất nhanh. Công thức: biên "
                       f"lợi nhuận = 1 − (1 − biên gốc) / (1 − chiết khấu). Hòa vốn khi chiết khấu "
                       f"bằng đúng biên gốc.")
    o_vi_du = []
    for d in (0, 10, 20, 30):
        gia_ban = 100 - d
        lai = gia_ban - chi_phi
        o_vi_du.append((
            "Không giảm giá" if d == 0 else f"Giảm {d}%", so_dau(lai, 1),
            ("tiền lãi khi bán đúng giá 100" if d == 0 else f"tiền lãi khi giá bán còn {gia_ban}")
            + f"; biên {so_dau(lai / gia_ban * 100, 1)}%",
            "lo" if lai < 0 else "lai"))
    gd.hang_so_lieu(o_vi_du)

    st.write("")
    nhom = nhom_chiet_khau(df["Discount"])
    tt = df.groupby(nhom, observed=True).agg(
        sd=("Profit", "size"), ln=("Profit", "mean"),
        lo=("Is Profitable", lambda s: (1 - s.mean()) * 100)).reset_index()
    tt.columns = ["muc", "So don", "Loi nhuan TB", "Ty le lo"]

    nhom_dau_am = tt.loc[tt["Loi nhuan TB"] < 0, "muc"]
    lo_tren_50 = float(tt["Ty le lo"].iloc[-1])
    h1, h2 = st.columns(2, gap="large")
    with h1:
        gd.nhan("Lợi nhuận trung bình mỗi dòng hàng, theo mức chiết khấu",
                ket=(f"Lãi trung bình chuyển sang lỗ từ nhóm chiết khấu {nhom_dau_am.iloc[0]}"
                     if len(nhom_dau_am) else "Ở mọi mức chiết khấu, dòng hàng vẫn lãi trung bình"),
                cach_doc="mỗi cột là một nhóm mức chiết khấu. Cột xanh phía trên vạch 0 là lãi "
                         "trung bình, cột đỏ phía dưới là lỗ trung bình (tính bằng tiền).")
        fig = go.Figure(go.Bar(
            x=tt["muc"], y=tt["Loi nhuan TB"],
            marker_color=[LO if v < 0 else LAI for v in tt["Loi nhuan TB"]],
            text=[so_dau(v, 1) for v in tt["Loi nhuan TB"]], textposition="outside",
            textfont=dict(family=gd.CHU_SO, size=12, color=MUC_NHAN),
            hovertemplate="%{x}<br>%{y:,.1f}<extra></extra>"))
        fig.add_hline(y=0, line_width=1, line_color=MUC)
        fig.update_yaxes(range=gd.khoang_dem(tt["Loi nhuan TB"]))
        gd.ve(gd.dinh_dang_bieu_do(fig, 300))
    with h2:
        gd.nhan("Tỷ lệ dòng hàng không có lãi (%), theo mức chiết khấu",
                ket=f"Chiết khấu trên 50%: {so_viet(lo_tren_50, 0)}% dòng hàng không có lãi"
                    + (", không một ngoại lệ" if lo_tren_50 == 100 else ""),
                cach_doc="cột càng cao thì trong nhóm đó càng nhiều dòng hàng không có lãi.",
                phai=True)
        fig = go.Figure(go.Bar(
            x=tt["muc"], y=tt["Ty le lo"], marker_color=MUC,
            text=[so_viet(v, 1) for v in tt["Ty le lo"]], textposition="outside",
            textfont=dict(family=gd.CHU_SO, size=12, color=MUC_NHAN),
            hovertemplate="%{x}<br>%{y:.1f}%<extra></extra>"))
        fig.update_yaxes(range=[0, 118], ticksuffix="%")
        gd.ve(gd.dinh_dang_bieu_do(fig, 300))

    # eta binh phuong: phan bien dong cua bien loi nhuan giai thich boi nhom chiet khau
    bien_dong = df["Profit Margin"]
    tb_nhom = bien_dong.groupby(nhom, observed=True).transform("mean")
    eta2 = float(((tb_nhom - bien_dong.mean()) ** 2).sum()
                 / ((bien_dong - bien_dong.mean()) ** 2).sum())
    gd.doan(f"Riêng mức chiết khấu giải thích {so_viet(eta2 * 100, 1)}% sự khác nhau về "
            f"biên lợi nhuận giữa các dòng hàng.",
            giai_thich="Đo bằng phân tích phương sai. Đây là kết quả của công thức với biên gốc có "
                       "trong dữ liệu mẫu, không phải một quy luật kinh doanh chung.")

    st.write("")
    gd.nhan("Chia dòng hàng theo một mức chiết khấu",
            giai_thich="Các dòng hàng được chia làm hai phía: chiết khấu từ mức đã chọn trở xuống và "
                       "trên mức đó. Mức 20% không phải ngưỡng khuyến nghị; mỗi sản phẩm có điểm hòa "
                       "vốn riêng, bằng biên gốc của nó.")
    nguong = st.slider("Chia tại mức chiết khấu (%)", 0, 80, 20, step=5)
    duoi, tren = df[df["Discount"] * 100 <= nguong], df[df["Discount"] * 100 > nguong]

    def _o_lai_tb(phan: pd.DataFrame) -> tuple:
        if not len(phan):
            return ("Lợi nhuận trung bình", "-", "không có dòng hàng nào")
        tb = phan["Profit"].mean()
        it = (f"; chỉ có {so_viet(len(phan), 0)} dòng, chưa đủ để kết luận"
              if len(phan) < 30 else "")
        return ("Lợi nhuận trung bình", so_dau(tb, 1), "mỗi dòng hàng; số âm là lỗ" + it,
                "lo" if tb < 0 else "lai")

    gd.hang_so_lieu([
        (f"Chiết khấu ≤ {nguong}%", so_viet(len(duoi), 0),
         f"dòng hàng, {so_viet((1-duoi['Is Profitable'].mean())*100, 1)}% không có lãi"),
        _o_lai_tb(duoi),
        (f"Chiết khấu > {nguong}%", so_viet(len(tren), 0) if len(tren) else "-",
         f"dòng hàng, {so_viet((1-tren['Is Profitable'].mean())*100, 1)}% không có lãi"
         if len(tren) else "không có dòng hàng nào"),
        _o_lai_tb(tren),
    ])

    he_so_hv = {d: bien_goc_tb / (bien_goc_tb - d / 100) for d in (10, 20)}
    gd.nhan_manh(
        "Mỗi sản phẩm hòa vốn khi chiết khấu bằng đúng biên gốc. Muốn giữ nguyên tổng lợi nhuận, "
        f"giảm 10% phải bán gấp {so_viet(he_so_hv[10])} lần, giảm 20% gấp "
        f"{so_viet(he_so_hv[20])} lần.",
        de="Phép tính hòa vốn",
        chi_tiet=f"Tính ở biên gốc trung bình {so_viet(bien_goc_tb * 100, 1)}%: lượng bán cần tăng "
                 f"gấp m / (m − d) lần, với m là biên gốc và d là chiết khấu.")

    gd.nhan_manh(
        "Lượng bán trong dữ liệu mẫu không đổi theo chiết khấu, nên dữ liệu không trả lời "
        "được giảm giá có lời hay không.",
        de="Giới hạn cần nói rõ",
        chi_tiet="Đây là dữ liệu mẫu của công ty hư cấu. Nghiên cứu trên dữ liệu thật của chuỗi "
                 "nhà thuốc CVS ở Mỹ (Ailawadi và cộng sự, 2007) cho thấy hơn một nửa số khuyến "
                 "mãi không có lời vì lượng bán tăng thêm không bù được phần biên mất đi.")

    # =======================================================================
    # 04. Mo hinh hoc may
    # =======================================================================
    goi = nap_mo_hinh()
    goi_pl = nap_mo_hinh_phan_loai()
    cs = goi_pl["chi_so_test"]
    kt = chi_so_kiem_tra()
    cot = goi["cot_dac_trung"]

    gd.ke(dam=True)
    gd.tieu_de_muc(
        "04", "Mô hình học máy",
        dan_de="Mô hình dự đoán biên lợi nhuận sát thực tế nhưng không vượt công thức kế toán; mô "
               "hình cảnh báo báo nhầm ít hơn quy tắc đơn giản.",
        giai_thich=f"Mô hình dự đoán cho biết một dòng hàng lãi bao nhiêu phần trăm; mô hình cảnh "
                   f"báo cho biết dòng hàng có nguy cơ không có lãi. Hai mô hình học trên cùng "
                   f"{len(cot)} đặc trưng và được chấm trên {so_viet(kt['so_dong_test'], 0)} dòng "
                   f"hàng chưa thấy lúc học (dữ liệu kiểm tra).",
        neo="m4")

    phan_con_lai = 100 - SO_CO_DINH["shap_chiet_khau"] - SO_CO_DINH["shap_bien_goc"]
    gd.ket_luan(
        f'Khi dự đoán, mô hình dựa chủ yếu vào hai thứ: chiết khấu '
        f'(<span class="so-lon">{so_viet(SO_CO_DINH["shap_chiet_khau"], 1)}%</span> mức ảnh '
        f'hưởng) và biên gốc (<span class="so-lon">{so_viet(SO_CO_DINH["shap_bien_goc"], 1)}%'
        f'</span>).',
        giai_thich=f"Mọi yếu tố khác cộng lại chỉ {so_viet(phan_con_lai, 1)}%, đo bằng phương pháp "
                   f"SHAP (xem mục 05). Kết quả khớp với công thức ở mục 03 vì dữ liệu được tạo từ "
                   f"chính công thức đó, nên không phải một bằng chứng độc lập.")

    # ---- du doan bien loi nhuan ----
    gd.tieu_de_phu(
        "Dự đoán biên lợi nhuận",
        giai_thich="Cách chấm điểm: <b>R²</b> cho biết mô hình giải thích được bao nhiêu phần sự "
                   "khác nhau về biên lợi nhuận giữa các dòng hàng. R² = 1 là đoán đúng hoàn toàn, "
                   "R² = 0 là không hơn việc lúc nào cũng đoán bằng mức trung bình. <b>Sai số "
                   f"trung bình</b> cho biết mỗi dự đoán lệch khoảng bao nhiêu {DIEM}.")

    gd.hang_so_lieu([
        ("R² của mô hình", so_viet(kt["r2_mo_hinh"], 4),
         f"{goi['ten'].replace(' (đã tinh chỉnh)', '')}, mô hình được chọn", "",
         "R² là điểm từ 0 đến 1, không có đơn vị: càng gần 1 thì dự đoán càng sát."),
        ("R² của công thức", so_viet(kt["r2_cong_thuc"], 4), "công thức kế toán, không học máy",
         "", "Công thức tính thẳng biên lợi nhuận từ biên gốc và chiết khấu, không học gì; dùng "
             "làm mốc so sánh cho mô hình."),
        ("Sai số của mô hình", f"{so_viet(kt['mae_mo_hinh'] * 100)} {DIEM}",
         "trung bình mỗi dự đoán lệch chừng này", "",
         f"Điểm % là khoảng cách giữa hai tỷ lệ: đoán biên 20% mà thật là 22% thì lệch 2 {DIEM}, "
         f"không phải 2%."),
        ("Sai số của công thức", f"{so_viet(kt['mae_cong_thuc'] * 100)} {DIEM}",
         "ít hơn mô hình"),
    ])

    st.write("")
    ket_qua = pd.DataFrame([
        ("XGBoost (tinh chỉnh)", 0.9829, -0.0041), ("LightGBM (tinh chỉnh)", 0.9827, -0.0030),
        ("Random Forest (tinh chỉnh)", 0.9824, 0.0047), ("Random Forest (mặc định)", 0.9798, 0.0166),
        ("LR + spline", 0.9520, -0.0053), ("Hồi quy tuyến tính", 0.8804, 0.0002),
    ], columns=["mh", "r2", "qk"])
    duoc_chon = "XGBoost (tinh chỉnh)"
    # ten mo hinh xuong dong de man hinh hep (dien thoai, phan mo rong) khong cat chu
    ten_hien = {"XGBoost (tinh chỉnh)": "XGBoost<br>(tinh chỉnh),<br>được chọn",
                "LightGBM (tinh chỉnh)": "LightGBM<br>(tinh chỉnh)",
                "Random Forest (tinh chỉnh)": "Random Forest<br>(tinh chỉnh)",
                "Random Forest (mặc định)": "Random Forest<br>(mặc định)",
                "LR + spline": "Hồi quy<br>tuyến tính<br>+ spline",
                "Hồi quy tuyến tính": "Hồi quy<br>tuyến tính"}

    r2_tot_nhat = float(ket_qua["r2"].max())
    gd.nhan("Điểm R² trên dữ liệu kiểm tra, càng sang phải càng đúng",
            ket=(f"Không mô hình nào vượt công thức kế toán: R² cao nhất {so_viet(r2_tot_nhat, 4)}, "
                 f"công thức {so_viet(kt['r2_cong_thuc'], 4)}"
                 if r2_tot_nhat <= kt["r2_cong_thuc"] else
                 f"R² cao nhất {so_viet(r2_tot_nhat, 4)}, công thức kế toán "
                 f"{so_viet(kt['r2_cong_thuc'], 4)}"),
            cach_doc="mỗi chấm là một mô hình. Vạch đứt là công thức kế toán không dùng học máy. "
                     "Các mô hình mạnh nằm sát vạch này nhưng không vượt qua. Công thức và mô hình "
                     "được chọn có R² bằng nhau, nhưng công thức lệch ít hơn trung bình "
                     f"({so_viet(kt['mae_cong_thuc'] * 100)} so với "
                     f"{so_viet(kt['mae_mo_hinh'] * 100)} {DIEM}).")
    b = ket_qua.sort_values("r2")
    fig = go.Figure(go.Scatter(
        x=b["r2"], y=[ten_hien[t] for t in b["mh"]], mode="markers+text",
        marker=dict(size=[13 if t == duoc_chon else 11 for t in b["mh"]],
                    color=[MUC if t == duoc_chon else MUC_MO for t in b["mh"]]),
        text=[so_viet(v, 4) for v in b["r2"]],
        textposition=["middle right" if v < 0.9 else "middle left" for v in b["r2"]],
        textfont=dict(family=gd.CHU_SO, size=12, color=MUC_NHAN), showlegend=False,
        hovertemplate="%{y}<br>R² = %{x:.4f}<extra></extra>"))
    fig.add_vline(x=kt["r2_cong_thuc"], line_dash="dash", line_color=MUC, line_width=1.2)
    # vach cong thuc co ten trong chu giai thay vi chu thich de len cac nhan o man hinh hep
    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="lines", line=dict(color=MUC, dash="dash", width=1.2),
        name=f"Công thức kế toán (không học máy): {so_viet(kt['r2_cong_thuc'], 4)}"))
    fig.update_xaxes(range=[0.86, 1.005])
    gd.dinh_dang_bieu_do(fig, 340, hien_luoi_doc=True)
    fig.update_layout(showlegend=True, legend=dict(y=1.02, yanchor="bottom"))
    gd.ve(fig)

    # mo hinh sai nhieu o dau: sai so trung binh theo nhom chiet khau, so voi cong thuc
    st.write("")
    ss = pd.DataFrame(kt["sai_so_theo_ck"], columns=["muc", "so", "mh", "ct"])
    ss[["mh", "ct"]] *= 100
    ss_dau, ss_cuoi = ss.iloc[0], ss.iloc[-1]

    def _o_nhom(m: str) -> str:
        return ("khi không chiết khấu" if m == "0%" else
                "khi chiết khấu trên 50%" if m == ">50%" else f"ở nhóm {m}")

    nhom_it = ss.loc[ss["so"].idxmin()]
    gd.nhan("Sai số trung bình của mỗi dự đoán, theo mức chiết khấu",
            ket=(f"Mô hình sai nhiều hơn khi chiết khấu cao" if ss_cuoi["mh"] > 2 * ss_dau["mh"]
                 else "Sai số của mô hình theo mức chiết khấu")
                + f": {so_viet(ss_dau['mh'])} {DIEM} {_o_nhom(ss_dau['muc'])}, "
                  f"{so_viet(ss_cuoi['mh'])} {DIEM} {_o_nhom(ss_cuoi['muc'])}",
            cach_doc=f"mỗi cặp cột là một nhóm mức chiết khấu trong dữ liệu kiểm tra: cột đậm là "
                     f"sai số trung bình của mô hình, cột nhạt là của công thức kế toán, tính bằng "
                     f"{DIEM}. Cột càng cao thì dự đoán càng lệch.",
            them=("Ở mọi nhóm, công thức sai ít hơn mô hình. " if (ss["ct"] < ss["mh"]).all()
                  else "")
                 + f"Nhóm {nhom_it['muc']} chỉ có {so_viet(nhom_it['so'], 0)} dòng kiểm tra nên "
                   f"con số của nhóm này dao động nhiều hơn.")
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=ss["muc"], y=ss["mh"], name=f"Mô hình {goi['ten'].replace(' (đã tinh chỉnh)', '')}",
        marker_color=MUC, text=[so_viet(v) for v in ss["mh"]], textposition="outside",
        textfont=dict(family=gd.CHU_SO, size=12, color=MUC_NHAN),
        customdata=ss["so"], hovertemplate="%{x}<br>mô hình %{y:.2f}<br>%{customdata} dòng"
                                            "<extra></extra>"))
    fig.add_trace(go.Bar(
        x=ss["muc"], y=ss["ct"], name="Công thức kế toán", marker_color=MUC_MO,
        hovertemplate="%{x}<br>công thức %{y:.2f}<extra></extra>"))
    fig.update_yaxes(range=[0, float(ss["mh"].max()) * 1.22], title_text=DIEM)
    gd.dinh_dang_bieu_do(fig, 300)
    fig.update_layout(barmode="group", bargap=0.28, bargroupgap=0.06,
                      legend=dict(y=1.02, yanchor="bottom"))
    gd.ve(fig)

    gd.nhan_manh(
        "R² gần 1 ở đây <b>không chứng tỏ mô hình giỏi</b>: dữ liệu mẫu được tạo từ chính công "
        "thức kế toán.",
        de="Nhìn đúng con số R²",
        chi_tiet="Mô hình không được cho biết công thức, nhưng đầu vào biên gốc của nó được tính "
                 "ngược từ chính công thức trên dữ liệu học, nên đây là bài kiểm tra dễ. Điểm cao "
                 "phản ánh dữ liệu mẫu.")

    with st.expander("Vì sao chọn XGBoost mà không phải LightGBM?"):
        gd.doan("Hai mô hình gần như ngang nhau. Khi chia dữ liệu theo 10 cách khác nhau rồi so "
                "từng cặp, chênh lệch không có ý nghĩa thống kê "
                f"(p = {so_viet(SO_CO_DINH['p_xgb_lgbm'], 4)}, lớn hơn mức 0,05). Vì vậy đồ án "
                "chọn mô hình ít quá khớp hơn.")
        qk_rf, qk_sach = SO_CO_DINH["qua_khop_rf"], SO_CO_DINH["qua_khop_sach"]
        gd.nhan("Mức quá khớp: R² lúc học trừ R² lúc kiểm tra",
                cach_doc="số dương lớn nghĩa là mô hình thuộc lòng dữ liệu học nhưng kém hơn trên "
                         f"dữ liệu mới; tinh chỉnh giúp Random Forest giảm từ "
                         f"{so_viet(qk_rf[0], 4)} xuống {so_viet(qk_rf[1], 4)}. Số âm có thể xảy ra "
                         "ở đây vì trên dòng học, biên gốc của mỗi dòng được tính từ các dòng học "
                         "khác (để không nhìn đáp án của chính nó), tức từ ít dữ liệu hơn so với "
                         "dòng kiểm tra, nên dòng học lại khó đoán hơn một chút.")
        b = ket_qua.sort_values("qk")
        fig = go.Figure(go.Bar(
            x=b["qk"], y=[ten_hien[t] for t in b["mh"]], orientation="h",
            marker_color=[LO if v > 0.02 else (MUC if t == duoc_chon else MUC_MO)
                          for v, t in zip(b["qk"], b["mh"])],
            text=[so_dau(v, 4) for v in b["qk"]], textposition="outside",
            textfont=dict(family=gd.CHU_SO, size=12, color=MUC_NHAN),
            hovertemplate="%{y}<br>%{x:.4f}<extra></extra>"))
        fig.add_vline(x=0, line_width=1, line_color=MUC)
        fig.update_xaxes(range=gd.khoang_dem(b["qk"], 0.55))
        gd.ve(gd.dinh_dang_bieu_do(fig, 320, hien_luoi_doc=True))
        gd.doan("Lựa chọn được kiểm tra lại bằng một cách đo chỉ dùng dữ liệu học (mỗi phần dữ "
                "liệu học được chấm bởi mô hình chưa học phần đó): XGBoost "
                f"{so_viet(qk_sach[0], 4)}, LightGBM {so_viet(qk_sach[1], 4)}, XGBoost vẫn ít "
                "quá khớp hơn. Chênh lệch này rất nhỏ, nên dùng mô hình nào cũng cho kết quả gần "
                "như nhau.")

    # ---- canh bao dong hang khong co lai ----
    mh_ng, mh_05 = kt["mo_hinh_nguong"], kt["mo_hinh_05"]
    qt, qt_noi = kt["quy_tac"], kt["quy_tac_noi"]
    nguong_pt = so_viet(kt["nguong"] * 100, 1)
    muc_bat = so_viet(kt["muc_toi_thieu"] * 100, 0)

    gd.tieu_de_phu("Cảnh báo dòng hàng có nguy cơ không có lãi")
    gd.doan(f"Dòng hàng có xác suất không có lãi từ {nguong_pt}% trở lên bị gắn cờ "
            f"“cần xem lại”.",
            giai_thich=f"Mô hình cảnh báo ({goi_pl['ten']}) cho mỗi dòng hàng một xác suất không "
                       f"có lãi, từ 0% đến 100%. Ngưỡng {nguong_pt}% thấp hơn 50% có chủ ý: để bắt "
                       f"được gần hết dòng không có lãi (ít nhất {muc_bat}% trên dữ liệu học). So "
                       f"với ngưỡng 50%, nó bớt được {mh_05['bo_sot'] - mh_ng['bo_sot']} dòng bỏ "
                       f"sót nhưng báo nhầm thêm {mh_ng['bao_nham'] - mh_05['bao_nham']} dòng.")

    gd.hang_so_lieu([
        ("Bắt được", f"{so_viet(mh_ng['bat'] * 100, 1)}%",
         f"dòng không có lãi bị gắn cờ, ở ngưỡng {nguong_pt}%", "",
         "Trong các dòng thật sự không có lãi, bao nhiêu phần bị gắn cờ (còn gọi là Recall)."),
        ("Gắn cờ đúng", f"{so_viet(mh_ng['dung'] * 100, 1)}%",
         "trong các dòng bị gắn cờ, phần thật sự không có lãi", "",
         "Trong các dòng bị gắn cờ, bao nhiêu phần thật sự không có lãi (còn gọi là Precision)."),
        ("Dòng không có lãi", so_viet(kt["so_khong_lai"], 0),
         f"trên {so_viet(kt['so_dong_test'], 0)} dòng kiểm tra"),
    ])

    def _dong_bang(ten: str, d: dict) -> tuple:
        return (ten, f"{so_viet(d['bat'] * 100, 1)}%", so_viet(d["bo_sot"], 0),
                so_viet(d["bao_nham"], 0))

    gd.bang_so(
        f"So các cách cảnh báo trên {so_viet(kt['so_dong_test'], 0)} dòng kiểm tra, trong đó "
        f"{so_viet(kt['so_khong_lai'], 0)} dòng không có lãi",
        ["Cách cảnh báo", "Bắt được", "Bỏ sót", "Báo nhầm"],
        [_dong_bang(f"Mô hình, ngưỡng đã chọn {nguong_pt}%", mh_ng),
         _dong_bang("Mô hình, ngưỡng 50%", mh_05),
         _dong_bang("Quy tắc đơn giản “chiết khấu ≥ biên gốc”", qt),
         _dong_bang(f"Quy tắc nới thêm {so_viet(kt['muc_noi'] * 100)} {DIEM} để bắt khoảng "
                    f"{muc_bat}%", qt_noi)],
        giai_thich=gd.giai_thich(cach_doc="<b>bỏ sót</b> là dòng thật sự không có lãi mà không bị "
                                          "gắn cờ; <b>báo nhầm</b> là dòng có lãi mà bị gắn cờ. Cả "
                                          "hai càng ít càng tốt, nhưng bớt cái này thường phải "
                                          "chịu thêm cái kia."))

    gd.nhan_manh(
        f"Khi cùng phải bắt khoảng {muc_bat}% dòng không có lãi, mô hình chỉ báo nhầm "
        f"{mh_ng['bao_nham']} dòng, quy tắc đơn giản phải báo nhầm {qt_noi['bao_nham']} dòng.",
        de="Nhìn đúng kết quả cảnh báo",
        chi_tiet=f"Ở ngưỡng 50%, mô hình bỏ sót ít hơn quy tắc đơn giản ({mh_05['bo_sot']} so với "
                 f"{qt['bo_sot']}) nhưng báo nhầm nhiều hơn ({mh_05['bao_nham']} so với "
                 f"{qt['bao_nham']}). Kết quả đến từ một lần chia dữ liệu mẫu.")

    with st.expander("Ghi chú phương pháp"):
        gd.doan(
            f"Ngưỡng {nguong_pt}% được chọn chỉ bằng dữ liệu học: mỗi dòng học được chấm bởi một "
            f"mô hình chưa thấy dòng đó (xác suất ngoài mẫu), rồi trong các ngưỡng bắt được ít "
            f"nhất {muc_bat}% dòng không có lãi, chọn ngưỡng gắn cờ đúng nhiều nhất. Quy tắc nới "
            f"cũng được chọn theo cách đó: gắn cờ khi chiết khấu ≥ biên gốc trừ "
            f"{so_viet(kt['muc_noi'] * 100)} {DIEM}, với biên gốc của mỗi dòng học tính từ các "
            f"dòng học khác.")
        gd.doan(
            f"PR-AUC của mô hình cảnh báo là {so_viet(cs['PR-AUC'], 4)}: trung bình tỷ lệ gắn cờ "
            f"đúng khi hạ dần ngưỡng để bắt từ ít đến hết các dòng không có lãi. 1 là hoàn hảo; "
            f"đoán bừa chỉ được khoảng {so_viet(kt['ty_le_khong_lai'] * 100, 1)}%.")
        gd.doan(
            "Lợi nhuận là đáp án nên không được làm đầu vào. Doanh thu và phí vận chuyển cũng bị "
            "bỏ: chúng chủ yếu cho biết đơn hàng to hay nhỏ, nên nếu đoán tiền lãi thì mô hình sẽ "
            "học “đơn to thì lãi to” thay vì học hiệu quả. Khi đoán biên lợi nhuận, bỏ doanh thu "
            f"gần như không làm mô hình kém đi. Hai mô hình dùng chung {len(cot)} đặc trưng.")
        gd.doan(
            "Ở bước thiết kế, một vài phương án đầu vào đã được so trên chính phần dữ liệu kiểm "
            "tra này; chênh lệch rất nhỏ nên không làm điểm số đẹp lên đáng kể.")

    # the mo hinh: gom muc dich, du lieu, ket qua so voi moc va gioi han vao mot cho
    ten_hq = goi["ten"].replace(" (đã tinh chỉnh)", "")
    gd.the_mo_hinh(
        "Thẻ mô hình: dùng khi nào, không dùng khi nào",
        [f"Mô hình dự đoán ({ten_hq})", f"Mô hình cảnh báo ({goi_pl['ten']})"],
        [("Dùng để", ["Ước biên lợi nhuận của một dòng hàng trước khi bán.",
                      "Gắn cờ dòng hàng có nguy cơ không có lãi để người bán xem lại."]),
         ("Đầu vào", [f"{len(cot)} đặc trưng từ chiết khấu, số lượng, biên gốc, danh mục, nhóm "
                      f"sản phẩm, thị trường, khu vực. Không dùng doanh thu, lợi nhuận, phí vận "
                      f"chuyển.", "Cùng bộ đặc trưng với mô hình dự đoán."]),
         ("Học và chấm", [f"Học trên {so_viet(kt['so_dong_train'], 0)} dòng, chấm trên "
                          f"{so_viet(kt['so_dong_test'], 0)} dòng chưa thấy (chia ngẫu nhiên "
                          f"80/20).",
                          f"Cùng cách chia; ngưỡng {nguong_pt}% chọn chỉ bằng dữ liệu học."]),
         ("So với mốc", [f"R² {so_viet(kt['r2_mo_hinh'], 4)}, công thức kế toán "
                         f"{so_viet(kt['r2_cong_thuc'], 4)}; sai số {so_viet(kt['mae_mo_hinh'] * 100)} "
                         f"so với {so_viet(kt['mae_cong_thuc'] * 100)} {DIEM}, công thức sai ít hơn.",
                         f"Cùng bắt khoảng {muc_bat}% dòng không có lãi: mô hình báo nhầm "
                         f"{mh_ng['bao_nham']} dòng, quy tắc đơn giản {qt_noi['bao_nham']} dòng."]),
         ("Không dùng để", ["Đoán lượng bán khi giảm giá, vì dữ liệu không có phản ứng của người "
                            "mua; dùng cho công ty thật khi chưa học lại trên dữ liệu thật.",
                            "Tự động từ chối đơn hàng: cờ chỉ là gợi ý để người xem lại; mức "
                            "ngưỡng là lựa chọn chính sách."]),
         ("Giới hạn", ["Dữ liệu mẫu được tạo từ công thức kế toán nên R² cao không chứng tỏ mô "
                       "hình giỏi; sai số lớn hơn ở chiết khấu cao.",
                       "Kết quả từ một lần chia dữ liệu mẫu; xác suất là điểm số, không phải lời "
                       "bảo đảm."])],
        giai_thich="Khối này gom ở một chỗ: mô hình dùng để làm gì, học trên dữ liệu nào, hơn kém "
                   "mốc so sánh ra sao và giới hạn ở đâu, để người xem không hiểu quá lên các con "
                   "số ở trên.")

    # =======================================================================
    # 05. Du doan mot dong hang
    # =======================================================================
    gd.ke(dam=True)
    gd.tieu_de_muc(
        "05", "Dự đoán một dòng hàng",
        dan_de="Biên lợi nhuận dự đoán, cảnh báo và lý do cho một dòng hàng cụ thể.",
        giai_thich="Một dòng hàng là một sản phẩm trong một đơn, gồm sản phẩm, nơi bán, số lượng "
                   "và mức chiết khấu.",
        neo="m5")

    mo_hinh = goi["mo_hinh"]
    explainer = tao_explainer(mo_hinh)
    bang_goc = bang_bien_goc_tap_train()
    bang_tt = bang_bien_goc_ten_tt()

    # gia tri ban dau lay tu vi du 1; nut vi du doi gia tri qua on_click
    for k, v in VI_DU[VI_DU_MAC_DINH].items():
        st.session_state.setdefault(k, v)
    dang_xem = next((t for t, gt in VI_DU.items()
                     if all(st.session_state.get(k) == v for k, v in gt.items())), None)

    st.write("")
    vd = VI_DU[VI_DU_MAC_DINH]
    gd.nhan("Ví dụ có sẵn",
            giai_thich=f"Cả ba ví dụ dùng cùng sản phẩm {vd['dh_san_pham']} (nhóm {vd['dh_nhom']}, "
                       f"thị trường {vd['dh_thi_truong']}, khu vực {vd['dh_khu_vuc']}, số lượng "
                       f"{vd['dh_so_luong']}), chỉ khác mức chiết khấu.")
    cot_vd = st.columns(len(VI_DU), gap="small")
    for i, (ten_vd, o_cot) in enumerate(zip(VI_DU, cot_vd), start=1):
        with o_cot:
            st.button(ten_vd, key=f"vd_{i}", on_click=_dat_vi_du, args=(ten_vd,),
                      type="primary" if ten_vd == dang_xem else "secondary",
                      use_container_width=True)

    st.write("")
    n1, n2, n3 = st.columns(3, gap="large")
    # moi lua chon phu thuoc duoc sua TRUOC khi tao o chon cua no, de doi danh muc khong loi
    with n1:
        category = st.selectbox("Danh mục", sorted(df["Category"].unique()), key="dh_danh_muc")
        lua_nhom = sorted(df.loc[df["Category"] == category, "Sub-Category"].unique())
        if st.session_state.get("dh_nhom") not in lua_nhom:
            st.session_state["dh_nhom"] = lua_nhom[0]
        sub_cat = st.selectbox("Nhóm sản phẩm", lua_nhom, key="dh_nhom")
        lua_sp = sorted(df.loc[df["Sub-Category"] == sub_cat, "Product Name"].unique())
        if st.session_state.get("dh_san_pham") not in lua_sp:
            st.session_state["dh_san_pham"] = san_pham_pho_bien()[sub_cat]
        san_pham = st.selectbox("Sản phẩm", lua_sp, key="dh_san_pham")
    with n2:
        market = st.selectbox("Thị trường", sorted(df["Market"].unique()), key="dh_thi_truong")
        lua_kv = sorted(df.loc[df["Market"] == market, "Region"].unique())
        if st.session_state.get("dh_khu_vuc") not in lua_kv:
            st.session_state["dh_khu_vuc"] = lua_kv[0]
        region = st.selectbox("Khu vực", lua_kv, key="dh_khu_vuc")
    with n3:
        # thanh truot thay o so: o so cua Streamlit co hai nut +/- khong co ten
        quantity = st.slider("Số lượng", 1, 20, step=1, key="dh_so_luong")

    discount = st.slider("Mức chiết khấu (%)", 0, 85, step=5, key="dh_chiet_khau") / 100

    # dung tao_dac_trung_du_doan vi chi co mot dong du lieu
    dong = pd.DataFrame([{
        "Discount": discount, "Quantity": quantity, "Category": category,
        "Sub-Category": sub_cat, "Region": region, "Market": market, "Product Name": san_pham,
    }])
    X_moi = tao_dac_trung_du_doan(dong, goi["cot_dac_trung"], bang_goc)
    # bien goc tra theo san pham VA thi truong, giong ma san pham luc huan luyen
    bien_goc_sp, cach_tra = tra_bien_goc_dh(san_pham, market, sub_cat, bang_goc, bang_tt)
    X_moi["Bien_goc_SP"] = bien_goc_sp

    with n3:
        gd.hang_so_lieu([("Biên gốc của sản phẩm", f"{so_viet(bien_goc_sp * 100, 1)}%",
                          f"ở thị trường {market}", "",
                          "Biên lợi nhuận của sản phẩm khi bán đúng giá, tra từ dữ liệu học theo "
                          "sản phẩm và thị trường; không cần nhập.")])
    ghi_chu_tra = {
        "ten": f" Sản phẩm này chưa bán ở thị trường {market} trong dữ liệu học, nên biên gốc lấy "
               f"trung bình các thị trường khác.",
        "nhom": f" Sản phẩm này chưa có trong dữ liệu học, nên biên gốc lấy trung bình của nhóm "
                f"{sub_cat}.",
        "chung": " Sản phẩm và nhóm này chưa có trong dữ liệu học, nên biên gốc lấy trung bình "
                 "chung.",
    }.get(cach_tra, "")
    gd.chu_thich(f"Hòa vốn khi chiết khấu bằng biên gốc, khoảng {so_viet(bien_goc_sp * 100, 1)}%."
                 + ghi_chu_tra)

    du_doan = float(mo_hinh.predict(X_moi)[0])
    cong_thuc = 1 - (1 - bien_goc_sp) / (1 - discount)
    shap_vals = explainer.shap_values(X_moi)[0]
    co_so = float(explainer.expected_value)

    X_pl = X_moi.reindex(columns=goi_pl["cot_dac_trung"], fill_value=0)
    xac_suat_lo = float(1 - goi_pl["mo_hinh"].predict_proba(X_pl)[0, 1])
    nguong_cb = float(goi_pl["nguong_canh_bao"])
    canh_bao = xac_suat_lo >= nguong_cb

    # lai mong: tu 0 den duoi 5%
    if du_doan < 0:
        danh_gia, danh_gia_dai = "lỗ", "lỗ"
    elif du_doan < 0.05:
        danh_gia, danh_gia_dai = "lãi mỏng", "lãi mỏng, dưới 5%"
    else:
        danh_gia, danh_gia_dai = "có lãi", "có lãi"
    loai_dd = "lo" if du_doan < 0 else "lai"

    st.write("")
    gd.ket_luan(
        f'Biên lợi nhuận dự đoán <span class="so-lon {loai_dd}">{so_dau(du_doan * 100)}%</span>, '
        f'tức là {danh_gia}. Cảnh báo: <span class="so-lon {"lo" if canh_bao else "lai"}">'
        f'{"cần xem lại" if canh_bao else "không"}</span>.')

    gd.hang_so_lieu([
        ("Biên lợi nhuận dự đoán", f"{so_dau(du_doan * 100)}%",
         f"mô hình {goi['ten'].replace(' (đã tinh chỉnh)', '')}; {danh_gia_dai}", loai_dd,
         "Lợi nhuận chia doanh thu mà mô hình dự đoán cho dòng hàng này: dưới 5% là lãi mỏng, "
         "số âm là lỗ."),
        ("Công thức kế toán", f"{so_dau(cong_thuc * 100)}%", "theo công thức của dữ liệu mẫu",
         "lo" if cong_thuc < 0 else "lai",
         "Dữ liệu mẫu được tạo từ công thức này, nên đây là đáp án; mô hình không được biết công "
         "thức mà cố học lại nó. Khi hai con số khác nhau, công thức đáng tin hơn."),
        ("Xác suất không có lãi", xac_suat_chu(xac_suat_lo),
         f"gắn cờ khi từ {so_viet(nguong_cb * 100, 1)}% trở lên", "",
         "Điểm số của mô hình cảnh báo, từ 0% đến 100%. Đây là điểm số, không phải lời bảo "
         "đảm."),
        ("Cảnh báo", "CẦN XEM LẠI" if canh_bao else "TRONG NGƯỠNG",
         f"mô hình {goi_pl['ten']}", "lo" if canh_bao else "lai"),
    ])
    if min(du_doan, cong_thuc) < -1:
        gd.chu_thich("Biên dưới -100% nghĩa là tiền lỗ lớn hơn cả doanh thu của dòng hàng: giá "
                     "bán sau khi giảm chưa bằng một nửa chi phí.")

    if canh_bao != (du_doan < 0):
        gd.nhan_manh(
            f"Mô hình dự đoán cho biên {so_dau(du_doan * 100)}%, nhưng mô hình cảnh báo "
            f"{'lại gắn cờ' if canh_bao else 'không gắn cờ'}. Điều này hay xảy ra ở vùng sát hòa "
            f"vốn. Nên coi đây là dòng hàng cần người xem lại, thay vì tin vào một mô hình.",
            de="Hai mô hình nói khác nhau", loai="lo")

    st.write("")
    s1, s2 = st.columns([7, 5], gap="large")
    with s1:
        # gop dong gop SHAP cua cac cot 0/1 ve bien goc; SHAP cong duoc nen tong khong doi
        nhom_shap = pd.Series(shap_vals, index=goi["cot_dac_trung"]).groupby(
            lambda c: "loai_hang" if c.startswith(("Category_", "Sub-Category_"))
            else "noi_ban" if c.startswith(("Market_", "Region_")) else c).sum()
        cac_yt = [("Bien_goc_SP", f"Biên gốc ({so_viet(bien_goc_sp * 100, 1)}%)"),
                  ("Discount", f"Chiết khấu ({round(discount * 100)}%)"),
                  ("noi_ban", f"Nơi bán ({market}, {region})"),
                  ("loai_hang", f"Loại hàng ({sub_cat})"),
                  ("Quantity", f"Số lượng ({quantity})")]
        gia_tri = np.array([float(nhom_shap.get(k, 0.0)) for k, _ in cac_yt]) * 100
        nhan_y = ["Dòng hàng trung bình"] + [t for _, t in cac_yt] + ["Dự đoán"]
        tong_luy_ke = co_so * 100 + np.cumsum(gia_tri)
        fig = go.Figure(go.Waterfall(
            orientation="h", measure=["absolute"] + ["relative"] * len(cac_yt) + ["total"],
            y=nhan_y, x=[co_so * 100, *gia_tri, None],
            text=[f"{so_dau(co_so * 100)}%"] + [so_dau(v) for v in gia_tri]
                 + [f"{so_dau(du_doan * 100)}%"],
            textposition="auto", cliponaxis=False,
            textfont=dict(family=gd.CHU_SO, size=12),
            insidetextfont=dict(family=gd.CHU_SO, size=12, color=GIAY),
            outsidetextfont=dict(family=gd.CHU_SO, size=12, color=MUC),
            increasing={"marker": {"color": LAI}}, decreasing={"marker": {"color": LO}},
            totals={"marker": {"color": MUC}},
            connector={"line": {"color": KE, "width": 1}},
            hovertemplate="%{y}: %{text}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        fig.add_vline(x=0, line_width=1, line_color=MUC)
        fig.update_xaxes(range=gd.khoang_dem([co_so * 100, *tong_luy_ke], 0.45), ticksuffix="%")
        tong_shap = float(shap_vals.sum()) * 100
        ten_ngan = {"Bien_goc_SP": f"biên gốc {so_viet(bien_goc_sp * 100, 1)}%",
                    "Discount": f"chiết khấu {round(discount * 100)}%",
                    "noi_ban": f"nơi bán {market}", "loai_hang": f"loại hàng {sub_cat}",
                    "Quantity": f"số lượng {quantity}"}
        gd.nhan(
            "Vì sao mô hình dự đoán mức lãi này?",
            ket=gd.cau_shap([(ten_ngan[k], v) for (k, _), v in zip(cac_yt, gia_tri)], DIEM),
            cach_doc="bắt đầu từ biên lợi nhuận của một dòng hàng trung bình mà mô hình đã học. "
                     "Mỗi thanh là phần một yếu tố đẩy lên (xanh, dấu +) hoặc kéo xuống (đỏ, dấu "
                     f"-) so với dòng hàng trung bình đó, tính bằng {DIEM}; cộng hết lại ra đúng "
                     f"con số dự đoán. Cách chia phần này gọi là SHAP. Dòng hàng trung bình được "
                     f"chiết khấu khoảng {so_viet(kt['ck_tb_train'] * 100, 0)}% và có biên gốc "
                     f"khoảng {so_viet(kt['bg_tb_train'] * 100, 0)}%, nên không giảm giá vẫn hiện "
                     f"thành một thanh xanh.",
            them=f"Cộng lại: {so_viet(co_so * 100)}% {'+' if tong_shap >= 0 else '-'} "
                 f"{so_viet(abs(tong_shap))} {DIEM} = {so_dau(du_doan * 100)}%. SHAP chỉ cho biết "
                 f"vì sao mô hình ra con số này, không chứng minh đó là nguyên nhân thật và không "
                 f"phải lời khuyên nên đổi gì.")
        gd.ve(gd.dinh_dang_bieu_do(fig, 300, hien_luoi_doc=True))
    with s2:
        gd.nhan("Xác suất không có lãi so với ngưỡng cảnh báo", phai=True,
                ket=f"{'Bị gắn cờ' if canh_bao else 'Không bị gắn cờ'}: xác suất không có lãi "
                    f"{xac_suat_chu(xac_suat_lo)}, ngưỡng {so_viet(nguong_cb * 100, 1)}%",
                cach_doc="thanh màu dài tới đâu thì xác suất tới đó (con số ghi ở mép phải). Chạm "
                         "hoặc vượt vạch đen thì dòng hàng bị gắn cờ cần xem lại. Ở dữ liệu này "
                         "xác suất thường rất gần 0% hoặc 100%, vì lãi lỗ gần như do công thức "
                         "quyết định. Đây là điểm số của mô hình, không phải lời bảo đảm.")
        fig = go.Figure()
        # thanh nen 0 den 100% de thay ca khi xac suat gan 0
        fig.add_trace(go.Bar(x=[100], y=[0], orientation="h", width=0.5, marker_color=RANH,
                             marker_line=dict(color=KE, width=1), hoverinfo="skip"))
        fig.add_trace(go.Bar(
            x=[xac_suat_lo * 100], y=[0], orientation="h", width=0.5,
            marker_color=LO if canh_bao else LAI,
            hovertemplate="%{x:.1f}%<extra></extra>"))
        fig.add_annotation(x=100, y=0, xanchor="right", xshift=-6, showarrow=False,
                           text=xac_suat_chu(xac_suat_lo),
                           font=dict(family=gd.CHU_SO, size=13, color=MUC),
                           bgcolor=GIAY, borderpad=2)
        fig.add_vline(x=nguong_cb * 100, line_color=MUC, line_width=2)
        fig.add_annotation(x=nguong_cb * 100, y=1, yref="paper", yanchor="bottom",
                           xanchor="left", xshift=6, showarrow=False,
                           text=f"ngưỡng {so_viet(nguong_cb * 100, 1)}%",
                           font=dict(family=gd.CHU_SO, size=12, color=MUC))
        gd.dinh_dang_bieu_do(fig, 140, hien_luoi_doc=True)
        fig.update_xaxes(range=[-1, 103], tickvals=[0, 25, 50, 75, 100],
                         ticktext=["0%", "25%", "50%", "75%", "100%"])
        fig.update_yaxes(showticklabels=False, showgrid=False)
        fig.update_layout(barmode="overlay", showlegend=False,
                          margin=dict(t=30, b=6, l=16, r=18))
        gd.ve(fig)

    # cung san pham o moi muc chiet khau: mot lan predict cho 18 dong, cung bien goc tren
    st.write("")
    cac_ck = np.arange(0, 90, 5) / 100
    dong_ck = pd.concat([dong] * len(cac_ck), ignore_index=True).assign(Discount=cac_ck)
    X_ck = tao_dac_trung_du_doan(dong_ck, goi["cot_dac_trung"], bang_goc)
    X_ck["Bien_goc_SP"] = bien_goc_sp
    du_doan_ck = mo_hinh.predict(X_ck) * 100
    cong_thuc_ck = (1 - (1 - bien_goc_sp) / (1 - cac_ck)) * 100
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=cac_ck * 100, y=cong_thuc_ck, mode="lines", name="Công thức kế toán",
        line=dict(color=MUC, width=1.4, dash="dash"),
        hovertemplate="chiết khấu %{x:.0f}%<br>công thức %{y:.2f}%<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=cac_ck * 100, y=du_doan_ck, mode="markers", name="Mô hình dự đoán",
        marker=dict(size=8, color=[LO if v < 0 else LAI for v in du_doan_ck]),
        hovertemplate="chiết khấu %{x:.0f}%<br>mô hình %{y:.2f}%<extra></extra>"))
    fig.add_hline(y=0, line_width=1, line_color=MUC,
                  annotation_text="0: hòa vốn", annotation_position="bottom right",
                  annotation_font=dict(family=gd.CHU_SO, size=12, color=MUC_NHAN))
    fig.add_vline(x=discount * 100, line_width=1.2, line_dash="dot", line_color=MUC_NHAN,
                  annotation_text="đang chọn", annotation_position="bottom right",
                  annotation_font=dict(family=gd.CHU_SO, size=12, color=MUC_NHAN))
    # truc doc dung lai o -110% de vung quanh diem hoa von khong bi ep det
    thap_nhat = float(min(du_doan_ck.min(), cong_thuc_ck.min()))
    cao_nhat = float(max(du_doan_ck.max(), cong_thuc_ck.max()))
    fig.update_xaxes(ticksuffix="%", dtick=10, title_text="mức chiết khấu")
    fig.update_yaxes(ticksuffix="%", title_text="biên lợi nhuận",
                     range=[max(-110, thap_nhat - 5), cao_nhat + 8])
    gd.dinh_dang_bieu_do(fig, 300)
    fig.update_layout(legend=dict(y=1.02, yanchor="bottom"))
    ck_lo_mh = cac_ck[du_doan_ck < 0]
    gd.nhan(
        "Cùng sản phẩm này ở mọi mức chiết khấu",
        ket=(f"Theo mô hình, sản phẩm này lỗ từ mức chiết khấu {round(ck_lo_mh[0] * 100)}%"
             if len(ck_lo_mh) else
             f"Theo mô hình, sản phẩm này có lãi ở mọi mức chiết khấu đến "
             f"{round(cac_ck[-1] * 100)}%")
            + f"; theo công thức, hòa vốn tại {so_viet(bien_goc_sp * 100, 1)}%",
        cach_doc="mỗi chấm là biên lợi nhuận mô hình dự đoán cho sản phẩm này ở một mức chiết khấu "
                 "(xanh: lãi, đỏ: lỗ). Đường đứt là công thức kế toán. Chấm cắt vạch 0 ở đâu là "
                 "điểm hòa vốn theo mô hình; đường đứt cắt vạch 0 đúng tại biên gốc."
                 + (" Các điểm dưới -110% nằm ngoài khung." if thap_nhat < -110 else ""),
        them="Mô hình không được biết công thức; nó ghép lại công thức bằng rất nhiều bậc thang "
             f"nhỏ, nên có thể lệch vài {DIEM}. Ở chiết khấu cao, một sai lệch nhỏ của biên gốc bị "
             f"phóng đại và dữ liệu học thưa hơn (từ 80% trở lên chỉ có "
             f"{so_viet(kt['train_ck_80'], 0)} trên {so_viet(kt['so_dong_train'], 0)} dòng học), "
             f"nên lệch thường lớn hơn.")
    gd.ve(fig)
    gd.chu_thich("Khi hai con số khác nhau, công thức đáng tin hơn vì dữ liệu mẫu được tạo ra từ "
                 "chính công thức đó.")

    with st.expander(f"Xem đóng góp của từng đặc trưng gốc ({len(cot)} cột)"):
        gd.chu_thich("Thị trường, khu vực, danh mục và nhóm sản phẩm được mã hóa thành nhiều cột "
                     "0/1, nên ở biểu đồ trên chúng được gộp lại; tổng không đổi. Một cột như "
                     "Market_LATAM vẫn có đóng góp dù bạn không chọn LATAM, vì “không phải LATAM” "
                     "cũng là thông tin mô hình dùng.")
        thu_tu_dg = np.argsort(-np.abs(shap_vals))[:12]
        gd.bang_so("", ["Đặc trưng", "Giá trị đầu vào", f"Đóng góp ({DIEM})"],
                   [(goi["cot_dac_trung"][i],
                     so_viet(float(X_moi.iloc[0, i]), 4).rstrip("0").rstrip(","),
                     so_dau(float(shap_vals[i]) * 100)) for i in thu_tu_dg])

    # =======================================================================
    # 06. Du bao doanh thu
    # =======================================================================
    gd.ke(dam=True)
    gd.tieu_de_muc(
        "06", "Dự báo doanh thu",
        dan_de="Mô hình Holt-Winters bắt được xu hướng tăng và mùa vụ lặp lại mỗi năm, nhưng chưa "
               "đủ căn cứ nói nó dự báo tốt hơn một cách tính đơn giản.",
        giai_thich="Để chấm điểm công bằng, mô hình chỉ được học dữ liệu 2011–2013, rồi dự báo năm "
                   "2014 để so với số thật.",
        neo="m6")

    hw = du_bao_hw()
    train, test = hw["train"], hw["test"]
    db_test = hw["du_bao"].values
    mape = float(np.mean(np.abs((test.values - db_test) / test.values)) * 100)
    sai_so = test.values - db_test
    ktc = SO_CO_DINH["khoang_tin_cay_mape"]

    gd.hang_so_lieu([
        ("Sai số trung bình (MAPE)", f"{so_viet(mape)}%",
         f"mỗi tháng năm {test.index[0].year} lệch trung bình chừng này", "",
         "MAPE là mức lệch trung bình theo phần trăm giữa dự báo và thực tế; càng nhỏ càng tốt."),
        ("Độ dao động của MAPE 2014",
         f'<span style="white-space:nowrap">{so_viet(ktc[0])}–{so_viet(ktc[1])}%</span>',
         "lấy mẫu lại 12 tháng năm 2014", "",
         f"Lấy mẫu lại 12 tháng năm 2014 nhiều lần để xem MAPE có thể dao động trong khoảng nào. "
         f"Năm 2013 mô hình lệch {so_viet(SO_CO_DINH['mape_2013_mo_hinh'])}%, nằm ngoài khoảng "
         f"này, nên độ không chắc chắn thật còn lớn hơn."),
        ("Cách tính đơn giản", f"{so_viet(SO_CO_DINH['mape_don_gian_2014'])}%",
         "cùng tháng năm trước × mức tăng, năm 2014", "",
         "Lấy doanh thu cùng tháng năm trước nhân với mức tăng trưởng, không học máy; dùng làm "
         "mốc so sánh."),
        ("Số tháng kiểm tra", f"{len(test)}", "chỉ một năm, nên kết luận còn yếu"),
    ])

    st.write("")
    so_thang = st.slider("Số tháng dự báo thêm ngoài dữ liệu đã có", 0, 12, 6)
    db_tiep = hw["du_bao_tiep"].iloc[:so_thang]

    thang_sat = int((np.abs(sai_so) / test.values < 0.10).sum())
    gd.nhan("Doanh thu từng tháng: thực tế và dự báo",
            ket=f"Dự báo năm {test.index[0].year} lệch trung bình {so_viet(mape)}%; "
                f"{thang_sat}/{len(test)} tháng lệch dưới 10%",
            cach_doc="đường xám là doanh thu mô hình được học. Đường đen là doanh thu thật năm 2014 "
                     "mà mô hình không được xem. Đường chấm màu nâu là dự báo, càng sát đường đen "
                     "càng đúng." + (" Vùng nền xám bên phải là các tháng sau dữ liệu, dự báo "
                                     "bằng mô hình cùng dạng học lại cả bốn năm; không có số thật "
                                     "để kiểm tra. Mỗi tháng ở đây có thể lệch 6% đến 11,5% hoặc "
                                     "hơn, càng xa càng kém chắc chắn." if so_thang > 0 else ""))
    mau_tt = "%{x|%m/%Y}<br>%{y:,.0f}<extra></extra>"
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=train.index, y=train.values,
                             name=f"Thực tế {train.index[0].year}–{train.index[-1].year} "
                                  f"(dữ liệu học)",
                             line=dict(color=MUC_MO, width=1.5), hovertemplate=mau_tt))
    fig.add_trace(go.Scatter(x=test.index, y=test.values,
                             name=f"Thực tế {test.index[0].year} (mô hình không được xem)",
                             line=dict(color=MUC, width=2.2), mode="lines+markers",
                             marker=dict(size=6), hovertemplate=mau_tt))
    fig.add_trace(go.Scatter(x=test.index, y=db_test,
                             name=f"Dự báo {test.index[0].year}",
                             line=dict(color=DU_BAO, width=2, dash="dot"), mode="lines+markers",
                             marker=dict(size=7, symbol="diamond"), hovertemplate=mau_tt))
    if so_thang > 0:
        # noi tu thang thuc te cuoi cung de duong lien mach; diem dau an di
        x_tiep = [test.index[-1], *db_tiep.index]
        y_tiep = [test.values[-1], *db_tiep.values]
        fig.add_trace(go.Scatter(x=x_tiep, y=y_tiep,
                                 name="Dự báo tiếp (chưa kiểm chứng)",
                                 line=dict(color=DU_BAO, width=2, dash="dot"), mode="lines+markers",
                                 marker=dict(size=[0] + [8] * so_thang, symbol="diamond-open",
                                             line=dict(width=1.6, color=DU_BAO)),
                                 hovertemplate=mau_tt))
        # vung chua co so that; plotly 5.24 loi khi gan chu vao vrect tren truc ngay
        fig.add_vrect(x0=test.index[-1] + pd.Timedelta(days=15),
                      x1=db_tiep.index[-1] + pd.Timedelta(days=15),
                      fillcolor=gd.VUNG_DU_BAO, line_width=0, layer="below")
    fig.add_vline(x=test.index[0], line_width=1, line_dash="dot", line_color=MUC_NHAN)
    fig.add_annotation(x=test.index[0], y=0.03, yref="paper", yanchor="bottom", xanchor="right",
                       xshift=-4, showarrow=False, text="bắt đầu kiểm tra",
                       font=dict(family=gd.CHU_SO, size=11.5, color=MUC_NHAN))
    fig.update_xaxes(tickformat="%m/%Y", dtick="M6")
    fig.update_yaxes(tickformat=",.0f")
    gd.dinh_dang_bieu_do(fig, 380)
    fig.update_layout(legend=dict(y=1.02, yanchor="bottom"))
    gd.ve(fig)

    # mo hinh hoc duoc gi, doc truc tiep tu mo hinh hoc 2011-2013
    mv = hw["he_so_mua_vu"]
    th_cao, th_thap = int(mv.idxmax()), int(mv.idxmin())
    doanh_thu_thang = chuoi.groupby(chuoi["Order Date"].dt.month)["Sales"].sum()
    lam_tron = hw["lam_tron"]
    cau_lam_tron = (
        "Các hệ số làm trơn, tức mức mô hình tự chỉnh theo những tháng mới nhất, đều gần bằng 0, "
        "nên dự báo chỉ đơn giản như vậy."
        if max(lam_tron.values()) < 0.01 else
        "Các hệ số làm trơn (mức mô hình tự chỉnh theo những tháng mới nhất) là "
        + ", ".join(so_viet(v, 3) for v in lam_tron.values()) + ".")
    gd.nhan_manh(
        f"Doanh thu tăng đều khoảng {so_viet(hw['tang_moi_thang'] * 100)}% mỗi tháng, nhân "
        f"với một hệ số mùa vụ cố định cho từng tháng trong năm.",
        de="Mô hình học được gì",
        chi_tiet=f"Hệ số tháng {th_cao} gấp khoảng {so_viet(mv.max() / mv.min(), 1)} lần tháng "
                 f"{th_thap}, sau khi đã bỏ phần tăng trưởng giữa hai tháng (nếu tính cả tăng "
                 f"trưởng, cộng bốn năm thì tháng {th_cao} gấp "
                 f"{so_viet(doanh_thu_thang[th_cao] / doanh_thu_thang[th_thap])} lần tháng "
                 f"{th_thap}). " + cau_lam_tron)

    gd.nhan_manh(
        f"Chỉ có {len(test)} tháng để kiểm tra mỗi lần, và trên năm 2013 mô hình gần như "
        f"ngang cách đơn giản. Nên hiểu sai số là khoảng <b>6% đến 11,5%</b> mỗi tháng, và xem dự "
        f"báo là một khoảng ước chừng.",
        de="Hạn chế phải nêu rõ", loai="lo",
        chi_tiet=f"Năm 2014, mô hình lệch {so_viet(mape)}%, ít hơn cách đơn giản lấy cùng tháng năm "
                 f"trước nhân với mức tăng trưởng ({so_viet(SO_CO_DINH['mape_don_gian_2014'])}%). "
                 f"Nhưng trên năm 2013, lúc chọn dạng mô hình, hai cách gần như ngang nhau: mô hình "
                 f"{so_viet(SO_CO_DINH['mape_2013_mo_hinh'])}%, cách đơn giản "
                 f"{so_viet(SO_CO_DINH['mape_2013_don_gian'])}%. Chưa đủ căn cứ nói mô hình tốt "
                 f"hơn cách đơn giản.")

    with st.expander("Xem sai số từng tháng"):
        gd.chu_thich(
            f"Dự báo thấp hơn thực tế ở {(sai_so > 0).sum()}/{len(test)} tháng, cao hơn ở "
            f"{(sai_so < 0).sum()}/{len(test)} tháng. Sai số trung bình nửa đầu năm "
            f"{so_tien(sai_so[:6].mean())}, nửa cuối năm {so_tien(sai_so[6:].mean())} (số dương: "
            f"dự báo thấp hơn thực tế).")
        gd.bang_so("", ["Tháng", "Thực tế", "Dự báo", "Lệch", "Lệch (%)"],
                   [(d.strftime("%m/%Y"), so_viet(t, 0), so_viet(p, 0), so_dau(e, 0),
                     so_dau(e / t * 100, 1))
                    for d, t, p, e in zip(test.index, test.values, db_test, sai_so)])

    if so_thang > 0:
        with st.expander(f"Dự báo {so_thang} tháng tiếp theo (mô hình học lại cả bốn năm, "
                         f"ngoài phạm vi dữ liệu)"):
            gd.bang_so("", ["Tháng", "Doanh thu dự báo"],
                       [(d.strftime("%m/%Y"), so_viet(v, 0))
                        for d, v in zip(db_tiep.index, db_tiep.values)])
            gd.chu_thich("Phần dự báo ngoài phạm vi dữ liệu không kiểm chứng được; độ tin cậy "
                         "giảm dần theo khoảng cách thời gian.")

    # ---------------- CHAN TRANG ----------------
    gd.ke(dam=True)
    st.markdown(
        f'<div lang="vi" style="font-family:{gd.CHU_SO}; font-size:11.5px; letter-spacing:.08em; '
        f'color:{MUC_NHAN}; line-height:1.9; padding-bottom:1rem">'
        f'DỮ LIỆU: Global Superstore (Kaggle, ODbL), dữ liệu mẫu của công ty hư cấu, lợi nhuận '
        f'tính theo công thức, {so_dong} dòng, {nam_dau}–{nam_cuoi}<br>'
        f'MÔ HÌNH: XGBoost (dự đoán biên lợi nhuận), LightGBM (cảnh báo), Holt-Winters (dự báo '
        f'doanh thu), {len(cot)} đặc trưng, đã bỏ các cột làm lộ đáp án<br>'
        f'TÁI TẠO: toàn bộ kết quả chạy lại được, xem README mục 6<br>'
        f'<a href="#m0" style="color:{MUC}">↑ Về phần mở đầu</a>'
        f'<a class="ve-dau" href="#ban-do">↑ Mục lục</a></div>',
        unsafe_allow_html=True)
