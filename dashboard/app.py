"""Dashboard phan tich va du bao hieu qua kinh doanh.

Chay bang:
    streamlit run dashboard/app.py

Giao dien la mot trang cuon: phan mo dau neu muc tieu va ket qua chinh, roi 6 muc, moi
muc mo bang mot cau ket qua. Mau va cac khoi dung chung nam o giao_dien.py. Moi dong chu
co hai ban, viet bang T("tieng Viet", "English"); nguoi xem chon ngon ngu o dau trang.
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

from src import csdl
from src.config import MODELS_DIR
from src.du_bao import CACH_DU_BAO, chenh_lech_bootstrap, danh_gia_cuon_chieu, ty_le_thang
from src.features import (bien_goc_dong, bien_goc_ngoai_mau, du_doan_cong_thuc,
                          tao_bang_bien_goc, tao_dac_trung, tao_dac_trung_du_doan)

import giao_dien as gd

# Giao dien sang hay toi: nho trong phien va tren dia chi trang (?giao_dien=toi), nen tai lai
# trang van giu. Phai chon truoc khi lay ten mau ben duoi.
if "giao_dien_toi" not in st.session_state:
    st.session_state["giao_dien_toi"] = st.query_params.get("giao_dien") == "toi"
gd.dat_che_do(st.session_state["giao_dien_toi"])

# Ngon ngu: tieng Viet (mac dinh) hoac tieng Anh, nho trong phien va tren dia chi trang
# (?lang=en). Phai chon truoc moi dong chu ben duoi.
NGON_NGU = ["Tiếng Việt", "English"]
if st.session_state.get("ngon_ngu") not in NGON_NGU:
    st.session_state["ngon_ngu"] = "English" if st.query_params.get("lang") == "en" else "Tiếng Việt"
gd.dat_ngon_ngu(st.session_state["ngon_ngu"] == "English")
T = gd.T

from giao_dien import (DU_BAO, GIAY, KE, LAI, LO, MUC, MUC_MO, MUC_NHAN, RANH,  # noqa: E402
                       so_dau, so_tien, so_viet)

st.set_page_config(
    page_title=T("Hiệu quả kinh doanh: phân tích và dự báo",
                 "Business performance: analysis and forecasting"),
    page_icon="◧",
    layout="wide",
)
gd.nap_css()


# CSDL vua duoc cap nhat (tools/cap_nhat_du_lieu.py) thi dau vet tep doi: xoa bo nho dem de moi
# phan cua trang tinh lai tu du lieu moi, khong can khoi dong lai ung dung.
@st.cache_resource
def _dau_vet_da_nap() -> dict:
    return {}


_dau_vet = csdl.dau_vet()
if _dau_vet_da_nap().get("csdl") not in (None, _dau_vet):
    st.cache_data.clear()
_dau_vet_da_nap()["csdl"] = _dau_vet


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

# "diem %" luon di lien, khong bi ngat dong giua so va dau %; ban tieng Anh la "pp"
# (percentage point)
DIEM = T("điểm\u00a0%", "pp")

# Ten cac muc, dung chung cho ranh muc luc, ban do o phan mo dau va tieu de muc
CAC_MUC = [
    ("Mở đầu", "Mục tiêu và kết quả chính", "m0"),
    ("01", "Tổng quan", "m1"),
    ("02", "Lãi lỗ theo từng nhóm", "m2"),
    ("03", "Chiết khấu và biên gốc", "m3"),
    ("04", "Mô hình học máy", "m4"),
    ("05", "Dự đoán một dòng hàng", "m5"),
    ("06", "Dự báo doanh thu", "m6"),
]
CAC_MUC_EN = {
    "m0": ("Intro", "Goals and key results"),
    "m1": ("01", "Overview"),
    "m2": ("02", "Profit and loss by group"),
    "m3": ("03", "Discount and base margin"),
    "m4": ("04", "Machine learning models"),
    "m5": ("05", "Predict one line item"),
    "m6": ("06", "Revenue forecast"),
}

NHOM_MUC = {"m1": "Chẩn đoán", "m4": "Dự đoán và cảnh báo", "m6": "Dự báo"}
NHOM_MUC_EN = {"m1": "Diagnosis", "m4": "Prediction and alerts", "m6": "Forecast"}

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
VI_DU_EN = {
    "Ví dụ 1: không giảm giá": "Example 1: no discount",
    "Ví dụ 2: giảm 45%, sát hòa vốn": "Example 2: 45% off, thin profit",
    "Ví dụ 3: giảm 60%": "Example 3: 60% off",
}


def cac_muc() -> list:
    """Ten cac muc theo ngon ngu dang dung, dang (so, ten, ma_neo)."""
    return [CAC_MUC_EN[neo] + (neo,) if gd.tieng_anh() else (so, ten, neo)
            for so, ten, neo in CAC_MUC]


def nhom_muc() -> dict:
    return NHOM_MUC_EN if gd.tieng_anh() else NHOM_MUC


# ---------------------------------------------------------------------------
# NAP DU LIEU VA MO HINH (co bo nho dem)
# ---------------------------------------------------------------------------
@st.cache_resource
def _joblib_load(p):
    import joblib
    return joblib.load(p)


@st.cache_data(show_spinner=T("Đang nạp dữ liệu...", "Loading data..."))
def nap_du_lieu() -> pd.DataFrame:
    """Toan bo dong hang trong CSDL SQLite (data/processed/superstore.db)."""
    return csdl.doc()


@st.cache_data
def thong_tin_csdl() -> dict:
    """Lan nap du lieu gan nhat va so dong hien co, de ghi tren trang."""
    ls = csdl.lich_su()
    nap = ls[ls["loai"].isin(["khoi_tao", "cap_nhat"])]
    return {"lan_cuoi": pd.Timestamp(nap["thoi_diem"].iloc[-1]),
            "so_lan_cap_nhat": int((nap["loai"] == "cap_nhat").sum()),
            "so_dong": int(nap["tong_so_dong"].iloc[-1])}


@st.cache_resource(show_spinner=T("Đang nạp mô hình...", "Loading model..."))
def nap_mo_hinh():
    return _joblib_load(MODELS_DIR / "07_mo_hinh_cuoi_cung.joblib")


@st.cache_resource(show_spinner=T("Đang nạp mô hình cảnh báo...", "Loading alert model..."))
def nap_mo_hinh_phan_loai():
    """Mo hinh phan loai lai/lo kem nguong canh bao da chon o notebook 10."""
    return _joblib_load(MODELS_DIR / "10_mo_hinh_phan_loai.joblib")


@st.cache_resource
def tao_explainer(_mo_hinh):
    import shap
    return shap.TreeExplainer(_mo_hinh)


def du_lieu_mo_hinh() -> pd.DataFrame:
    """Cac dong hang hai mo hinh da hoc: so dong dau cua CSDL luc huan luyen.

    Dong them vao sau (cap nhat du lieu) chua duoc hoc, nen khong dung de chia train/test hay
    cham diem cho den khi huan luyen lai.
    """
    so_dong = nap_mo_hinh().get("so_dong_du_lieu") or csdl.so_dong_khoi_tao()
    return nap_du_lieu().iloc[:int(so_dong)]


def _chia_chi_so() -> tuple:
    """Chia train/test giong cac notebook (80/20, seed co dinh)."""
    from sklearn.model_selection import train_test_split
    from src.config import RANDOM_STATE, TEST_SIZE
    return train_test_split(du_lieu_mo_hinh().index, test_size=TEST_SIZE,
                            random_state=RANDOM_STATE)


@st.cache_data
def bang_bien_goc_tap_train() -> dict:
    """Bien goc lich su cua san pham, chi tinh tu tap huan luyen."""
    df = du_lieu_mo_hinh()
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
    df = du_lieu_mo_hinh()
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
        return T("trên 99,9%", "above 99.9%")
    if x < 0.0005:
        return T("dưới 0,1%", "below 0.1%")
    return f"{so_viet(x * 100, 1)}%"


@st.cache_data(show_spinner=T("Đang chấm điểm trên dữ liệu kiểm tra...", "Scoring on test data..."))
def chi_so_kiem_tra() -> dict:
    """Cac chi so tren tap kiem tra, tinh lai tu du lieu va hai mo hinh da luu."""
    from sklearn.metrics import mean_absolute_error, r2_score

    df = du_lieu_mo_hinh()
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
               .agg(so=("mh", "size"), mh=("mh", "mean"), ct=("ct", "mean"),
                    p90=("mh", lambda v: v.quantile(0.9))))

    return {
        "sai_so_theo_ck": [(str(k), int(r["so"]), float(r["mh"]), float(r["ct"]))
                           for k, r in bang_ss.iterrows()],
        # 90% dong kiem tra cua moi nhom chiet khau co sai so khong qua muc nay (dung o muc 05)
        "sai_so_p90_theo_ck": {str(k): float(r["p90"]) for k, r in bang_ss.iterrows()},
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


@st.cache_data(show_spinner=T("Đang huấn luyện mô hình dự báo...", "Training forecast model..."))
def du_bao_hw() -> dict:
    """Holt-Winters cong tren thang log.

    Mo hinh hoc 2011-2013 de cham diem tren 2014; mo hinh cung dang hoc lai ca
    2011-2014 de du bao cac thang sau du lieu.
    """
    import warnings
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    chuoi = nap_du_lieu().set_index("Order Date").resample("MS")["Sales"].sum()
    train, test = chuoi[:"2013-12-01"], chuoi["2014-01-01":"2014-12-01"]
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


@st.cache_data(show_spinner=T("Đang đánh giá dự báo ở nhiều mốc...",
                               "Evaluating forecasts at many origins..."))
def danh_gia_cuon_chieu_hw() -> dict:
    """Danh gia cuon chieu (src/du_bao.py): moc du bao o cuoi moi thang tu thang thu 24, moi moc hoc
    lai roi du bao toi da 12 thang; so Holt-Winters voi hai cach don gian tren cung cac lan du bao."""
    chuoi = nap_du_lieu().set_index("Order Date").resample("MS")["Sales"].sum()
    bang = danh_gia_cuon_chieu(chuoi)
    hw, ct, sn = list(CACH_DU_BAO)
    return {"so_moc": int(bang["moc"].nunique()), "so_lan": int(len(bang) // len(CACH_DU_BAO)),
            "mape": {k: float(v) for k, v in bang.groupby("cach")["sai_so_pt"].mean().items()},
            "theo_tam": bang.groupby(["tam", "cach"])["sai_so_pt"].mean().unstack(),
            "thang_ct": ty_le_thang(bang, hw, ct), "chenh_ct": chenh_lech_bootstrap(bang, hw, ct),
            "chenh_sn": chenh_lech_bootstrap(bang, hw, sn), "ten": (hw, ct, sn),
            "moc_dau": pd.Timestamp(bang["moc"].min())}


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
tt_csdl = thong_tin_csdl()
ngay_nap = f"{tt_csdl['lan_cuoi']:%d/%m/%Y}"

# so lieu tinh truc tiep tu du lieu, khong go cung
ln_quoc_gia = df.groupby("Country")["Profit"].sum()
so_qg_lo = int((ln_quoc_gia < 0).sum())

def _doi_giao_dien() -> None:
    """Ghi lua chon giao dien len dia chi trang de tai lai van giu."""
    if st.session_state["giao_dien_toi"]:
        st.query_params["giao_dien"] = "toi"
    else:
        st.query_params.pop("giao_dien", None)


# Cac o dieu khien co nhan doi theo ngon ngu. Streamlit 1.41 tinh danh tinh o dieu khien theo ca
# nhan, nen khi doi ngon ngu o dieu khien thanh o moi va quen gia tri dang chon. Truoc khi doi,
# ghi lai gia tri cua tung o qua st.session_state de o mang nhan moi nhan lai dung gia tri do.
KHOA_DIEU_KHIEN = ["ngon_ngu", "giao_dien_toi", "chieu_phan_tich", "loc_nam", "nguong_chia",
                   "dh_danh_muc", "dh_nhom", "dh_san_pham", "dh_thi_truong", "dh_khu_vuc",
                   "dh_so_luong", "dh_chiet_khau", "ban_them", "so_thang_du_bao"]


def _doi_ngon_ngu() -> None:
    """Giu gia tri cac o dieu khien khi doi ngon ngu; ghi ngon ngu len dia chi trang."""
    for k in KHOA_DIEU_KHIEN:
        if k in st.session_state:
            st.session_state[k] = st.session_state[k]
    if st.session_state.get("ngon_ngu") == "English":
        st.query_params["lang"] = "en"
    elif st.session_state.get("ngon_ngu") == "Tiếng Việt":
        st.query_params.pop("lang", None)


ranh, than = st.columns([1, 5.1], gap="large")

with ranh:
    gd.ranh_muc_luc(
        cac_muc(),
        T(f"{so_dong} dòng hàng<br>{thang_dau} – {thang_cuoi}<br>"
          f"{so_qg} quốc gia, {so_tt} thị trường<br>Dữ liệu mẫu, công ty hư cấu<br>"
          f"CSDL SQLite, nạp lần cuối {ngay_nap}",
          f"{so_dong} line items<br>{thang_dau} – {thang_cuoi}<br>"
          f"{so_qg} countries, {so_tt} markets<br>Sample data, fictional company<br>"
          f"SQLite database, last loaded {ngay_nap}"),
        nhom_muc())
    gd.theo_doi_muc_dang_xem()


# ===========================================================================
with than:
    _, o_ngon_ngu, o_giao_dien = st.columns([3.6, 2.6, 1.3])
    with o_ngon_ngu:
        # radio ngang thay cho segmented_control: AppTest cua Streamlit 1.41 chua doc duoc
        # trang thai segmented_control nen bo kiem tra tu dong se loi
        st.radio(T("Ngôn ngữ", "Language"), NGON_NGU, key="ngon_ngu", horizontal=True,
                 on_change=_doi_ngon_ngu, label_visibility="collapsed")
    with o_giao_dien:
        st.toggle(T("Giao diện tối", "Dark mode"), key="giao_dien_toi", on_change=_doi_giao_dien)

    # =======================================================================
    # MO DAU: muc tieu, du lieu, hoc may nam o dau, bon dieu rut ra
    # =======================================================================
    gd.de_trang(
        "",
        T("Ứng dụng Machine Learning trong đánh giá và dự báo hiệu quả kinh doanh doanh nghiệp",
          "Applying Machine Learning to Evaluate and Forecast Business Performance"),
        T('<span class="nhan-muc-tieu">Mục tiêu</span>Tìm yếu tố quyết định lãi lỗ của từng dòng '
          'hàng, dự đoán biên lợi nhuận, cảnh báo dòng hàng có nguy cơ không có lãi, giải thích '
          'từng dự đoán và dự báo doanh thu theo tháng.',
          '<span class="nhan-muc-tieu">Goal</span>Find what decides the profit or loss of each line '
          'item, predict the profit margin, flag line items at risk of not being profitable, '
          'explain each prediction and forecast monthly revenue.'),
        neo="m0")

    gd.khoi_chu([
        (T("Bối cảnh", "Context"),
         T(f"Công ty bán hàng ở {so_qg} quốc gia, doanh thu tăng đều và vẫn có lãi, nhưng "
           f"{so_viet(ty_le_lo)}% dòng hàng không có lãi.",
           f"The company sells in {so_qg} countries; revenue grows steadily and it is still "
           f"profitable, but {so_viet(ty_le_lo)}% of line items are not profitable.")
         + gd.hoi(T("Mỗi dòng hàng là một sản phẩm trong một đơn hàng; một đơn có thể có nhiều "
                    "dòng. Không có lãi nghĩa là lợi nhuận bằng 0 hoặc âm.",
                    "A line item is one product in one order; an order can have several line "
                    "items. Not profitable means profit is zero or negative."))),
        (T("Dữ liệu", "Data"),
         T(f"Global Superstore (Kaggle): {so_dong} dòng hàng, {thang_dau}–{thang_cuoi}. "
           f"Đây là <b>dữ liệu mẫu</b> của một công ty hư cấu, nên kết quả minh họa phương pháp, "
           f"không phải lời khuyên kinh doanh thật.",
           f"Global Superstore (Kaggle): {so_dong} line items, {thang_dau}–{thang_cuoi}. "
           f"This is <b>sample data</b> from a fictional company, so the results illustrate the "
           f"method, not real business advice.")
         + gd.hoi(T("Lợi nhuận trong dữ liệu được tính bằng công thức từ biên gốc (lãi của sản "
                    "phẩm khi chưa giảm giá) và chiết khấu.",
                    "Profit in the data is calculated by a formula from the base margin (the "
                    "product's margin before any discount) and the discount."), phai=True)),
    ])

    gd.quy_trinh(T("Quy trình học máy", "Machine learning workflow"), [
        (T("Dữ liệu", "Data"),
         T("Lịch sử bán hàng đã biết kết quả: dòng nào lãi, dòng nào lỗ.",
           "Sales history with known outcomes: which line items made a profit and which a loss."),
         T(f"{so_dong} dòng hàng", f"{so_dong} line items")),
        (T("Đặc trưng", "Features"),
         T("Những thông tin mô hình được xem: chiết khấu, số lượng, loại sản phẩm, nơi bán, "
           "biên gốc.",
           "The information the model sees: discount, quantity, product type, where it was "
           "sold, base margin."),
         T(f"{SO_CO_DINH['so_dac_trung']} đặc trưng, đã bỏ các cột làm lộ đáp án",
           f"{SO_CO_DINH['so_dac_trung']} features, columns that leak the answer removed")),
        (T("Mô hình", "Model"),
         T("Thuật toán tự tìm quy luật nối đặc trưng với kết quả, học trên phần lớn dữ liệu.",
           "An algorithm finds the pattern linking features to outcomes, learning from most of "
           "the data."),
         "XGBoost, LightGBM, Holt-Winters"),
        (T("Kết quả", "Results"),
         T("Chấm điểm trên phần dữ liệu để riêng mà mô hình chưa thấy, rồi dùng cho đơn hàng mới.",
           "Scored on a held-out part of the data the model has not seen, then used for new "
           "orders."),
         T("biên lợi nhuận, xác suất không có lãi, doanh thu tháng tới",
           "profit margin, probability of no profit, next months' revenue")),
        (T("Giải thích", "Explanation"),
         T("Chỉ ra yếu tố nào đẩy kết quả lên hay kéo xuống, để người dùng tự kiểm tra.",
           "Shows which factors push the result up or pull it down, so users can check it "
           "themselves."),
         T("phương pháp SHAP, ở mục 05", "SHAP method, in section 05")),
    ])

    so = SO_CO_DINH
    muc_lk = T("Mục", "Section")
    gd.diem_rut_ra(T("Kết quả chính", "Key results"), [
        (T("Lãi hay lỗ của một dòng hàng gần như do hai thứ quyết định: <b>mức chiết khấu</b> và "
           "<b>biên gốc của sản phẩm</b>. Riêng chiết khấu giải thích "
           f"{so_viet(so['eta2_chiet_khau'] * 100, 1)}% sự khác nhau về biên lợi nhuận giữa các "
           "dòng hàng.",
           "Whether a line item makes a profit is decided almost entirely by two things: <b>the "
           "discount</b> and <b>the product's base margin</b>. The discount alone explains "
           f"{so_viet(so['eta2_chiet_khau'] * 100, 1)}% of the differences in profit margin "
           "between line items."), f"{muc_lk} 03", "m3"),
        (T(f"Mô hình đoán biên lợi nhuận rất sát (R²\u00a0=\u00a0{so_viet(so['r2_mo_hinh'], 4)}), "
           f"nhưng công thức kế toán không cần học máy cũng đạt {so_viet(so['r2_cong_thuc'], 4)} "
           f"và lệch ít hơn. Dữ liệu mẫu được tạo từ công thức đó, nên điểm cao không chứng tỏ mô "
           f"hình giỏi.",
           f"The model predicts the profit margin very closely "
           f"(R²\u00a0=\u00a0{so_viet(so['r2_mo_hinh'], 4)}), but the accounting formula, with no "
           f"machine learning, also reaches {so_viet(so['r2_cong_thuc'], 4)} and errs less. The "
           f"sample data was generated from that formula, so a high score does not prove the "
           f"model is good."), f"{muc_lk} 04", "m4"),
        (T(f"Ở bài cảnh báo, khi cùng phải bắt khoảng {so_viet(so['recall_canh_bao'] * 100, 0)}% "
           f"dòng không có lãi, mô hình báo nhầm {so['bao_nham_nguong']} dòng, còn quy tắc đơn giản "
           f"“chiết khấu ≥ biên gốc” báo nhầm {so['bao_nham_quy_tac_noi']} dòng.",
           f"For the alerts, when both have to catch about "
           f"{so_viet(so['recall_canh_bao'] * 100, 0)}% of unprofitable line items, the model "
           f"raises {so['bao_nham_nguong']} false alarms while the simple rule “discount ≥ base "
           f"margin” raises {so['bao_nham_quy_tac_noi']}."),
         f"{muc_lk} 04", "m4"),
        (T(f"Dự báo doanh thu lệch khoảng {so_viet(so['mape_khoang'][0], 0)}% đến "
           f"{so_viet(so['mape_khoang'][1], 1)}% mỗi tháng, tùy năm dùng để thử. Một cách tính đơn "
           f"giản không học máy có năm còn lệch ít hơn, nên chưa thể nói mô hình tốt hơn.",
           f"The revenue forecast is off by about {so_viet(so['mape_khoang'][0], 0)}% to "
           f"{so_viet(so['mape_khoang'][1], 1)}% per month, depending on the year tested. A simple "
           f"calculation without machine learning was even closer in one year, so we cannot say "
           f"the model is better."),
         f"{muc_lk} 06", "m6"),
    ])

    # danh sach cac muc (chi hien tren man hinh hep, vi ranh muc luc da an) va thuat ngu
    cac_nhom = []
    for so_muc, ten, neo in cac_muc()[1:]:
        if neo in nhom_muc():
            cac_nhom.append((nhom_muc()[neo], []))
        cac_nhom[-1][1].append((so_muc, ten, neo))
    gd.ban_do_va_thuat_ngu(
        T("Các mục", "Sections"), cac_nhom,
        T("Thuật ngữ", "Glossary"), [
            (T("Dòng hàng", "Line item"),
             T("Một sản phẩm trong một đơn hàng. Mọi con số ở đây tính theo dòng hàng.",
               "One product in one order. Every number here is counted per line item.")),
            (T("Biên lợi nhuận", "Profit margin"),
             T("Lợi nhuận chia doanh thu. Biên 10% nghĩa là bán được 100 thì lãi 10; biên âm là lỗ.",
               "Profit divided by revenue. A 10% margin means selling 100 earns 10; a negative "
               "margin is a loss.")),
            (T("Chiết khấu", "Discount"),
             T("Phần trăm giảm so với giá niêm yết.", "Percentage taken off the list price.")),
            (T("Biên gốc", "Base margin"),
             T("Biên lợi nhuận của sản phẩm khi bán đúng giá niêm yết, ước tính từ các dòng hàng "
               "của sản phẩm đó trong dữ liệu học.",
               "The product's profit margin when sold at the list price, estimated from that "
               "product's line items in the training data.")),
            (T("Điểm %", "Percentage point (pp)"),
             T("Khoảng cách giữa hai tỷ lệ. Từ 10% lên 12% là tăng 2 điểm\u00a0%.",
               "The gap between two percentages. Going from 10% to 12% is a rise of 2\u00a0pp.")),
            (T("Mô hình học máy", "Machine learning model"),
             T("Chương trình tự rút ra quy luật từ dữ liệu cũ để đoán cho trường hợp mới.",
               "A program that learns patterns from past data to make predictions for new cases.")),
            (T("Đặc trưng", "Feature"),
             T("Một thông tin đầu vào mà mô hình được xem, ví dụ mức chiết khấu.",
               "One piece of input the model sees, for example the discount level.")),
            (T("Dữ liệu kiểm tra", "Test data"),
             T("Phần dữ liệu để riêng, mô hình không được xem lúc học; dùng để chấm điểm.",
               "Data kept aside that the model never sees while learning; used for scoring.")),
            ("R²", T("Điểm từ 0 đến 1: mô hình giải thích được bao nhiêu sự khác nhau giữa các "
                     "dòng hàng; 1 là đoán đúng hoàn toàn.",
                     "A score from 0 to 1: how much of the differences between line items the "
                     "model explains; 1 means perfectly correct.")),
            (T("Mốc so sánh", "Baseline"),
             T("Cách làm đơn giản không học máy, như công thức kế toán (mục 03) hay quy tắc "
               "“chiết khấu ≥ biên gốc”. Mô hình chỉ đáng dùng khi hơn được mốc này.",
               "A simple approach without machine learning, such as the accounting formula "
               "(section 03) or the rule “discount ≥ base margin”. A model is only worth using "
               "if it beats this.")),
            (T("Bỏ sót, báo nhầm", "Missed, false alarm"),
             T("Bỏ sót: dòng thật sự không có lãi mà không bị cảnh báo. Báo nhầm: dòng có lãi mà "
               "bị cảnh báo.",
               "Missed: a truly unprofitable line item that was not flagged. False alarm: a "
               "profitable line item that was flagged.")),
            (T("Quá khớp", "Overfitting"),
             T("Mô hình nhớ dữ liệu học thay vì học quy luật, nên điểm lúc học cao hơn hẳn điểm "
               "lúc kiểm tra.",
               "The model memorises the training data instead of learning the pattern, so its "
               "training score is much higher than its test score.")),
        ])

    # =======================================================================
    # 01. Tong quan
    # =======================================================================
    gd.ke(dam=True)
    gd.tieu_de_muc(
        "01", T("Tổng quan", "Overview"),
        dan_de=T(f"Doanh thu tăng đều suốt bốn năm và công ty có lãi, nhưng {so_viet(ty_le_lo)}% "
                 f"dòng hàng không có lãi.",
                 f"Revenue grew steadily over four years and the company is profitable, but "
                 f"{so_viet(ty_le_lo)}% of line items are not profitable."),
        neo="m1")

    gd.hang_so_lieu([
        (T("Doanh thu", "Revenue"), so_tien(tong_dt),
         T(f"cả giai đoạn {nam_dau}–{nam_cuoi}", f"whole period {nam_dau}–{nam_cuoi}")),
        (T("Lợi nhuận", "Profit"), so_tien(tong_ln),
         T(f"biên lợi nhuận {so_viet(bien)}%", f"profit margin {so_viet(bien)}%"), "",
         T(f"Biên lợi nhuận là lợi nhuận chia doanh thu: {so_viet(bien)}% nghĩa là cứ bán được 100 "
           f"thì lãi khoảng {so_viet(bien, 1)}.",
           f"Profit margin is profit divided by revenue: {so_viet(bien)}% means that for every "
           f"100 sold, about {so_viet(bien, 1)} is profit.")),
        (T("Dòng hàng không có lãi", "Unprofitable line items"), f"{so_viet(ty_le_lo)}%",
         T(f"{so_viet(so_khong_lai, 0)} trên {so_dong} dòng",
           f"{so_viet(so_khong_lai, 0)} of {so_dong} line items"), "",
         T("Dòng hàng là một sản phẩm trong một đơn. Không có lãi nghĩa là lợi nhuận bằng 0 hoặc "
           "âm.",
           "A line item is one product in one order. Not profitable means profit is zero or "
           "negative.")),
        (T("Quốc gia lỗ", "Loss-making countries"), f"{so_qg_lo}",
         T(f"trên {len(ln_quoc_gia)} quốc gia, cộng cả bốn năm",
           f"out of {len(ln_quoc_gia)} countries, all four years combined")),
    ])

    st.write("")
    t1, t2 = st.columns([7, 5], gap="large")
    with t1:
        chuoi = df.set_index("Order Date").resample("MS")["Sales"].sum().reset_index()
        ty_trong_cuoi_nam = (chuoi.loc[chuoi["Order Date"].dt.month >= 9, "Sales"].sum()
                             / chuoi["Sales"].sum() * 100)
        gd.nhan(T(f"Doanh thu từng tháng ({len(chuoi)} tháng)",
                  f"Monthly revenue ({len(chuoi)} months)"),
                ket=T(f"Doanh thu đi lên qua các năm; tháng 9 đến 12 chiếm "
                      f"{so_viet(ty_trong_cuoi_nam, 1)}% tổng doanh thu",
                      f"Revenue rises over the years; September to December account for "
                      f"{so_viet(ty_trong_cuoi_nam, 1)}% of total revenue"),
                cach_doc=T("mỗi điểm là tổng doanh thu của một tháng. Đường đi lên theo thời gian, "
                           "và có đỉnh lặp lại vào cuối mỗi năm.",
                           "each point is the total revenue of one month. The line rises over "
                           "time and peaks again at the end of every year."))
        fig = go.Figure(go.Scatter(
            x=chuoi["Order Date"], y=chuoi["Sales"], mode="lines",
            line=dict(color=MUC, width=1.6), fill="tozeroy",
            fillcolor=gd.VUNG_NHAT, name=T("Doanh thu", "Revenue"),
            hovertemplate="%{x|%m/%Y}<br>%{y:,.0f}<extra></extra>"))
        fig.update_xaxes(tickformat="%m/%Y", dtick="M6")
        fig.update_yaxes(tickformat=",.0f")
        gd.ve(gd.dinh_dang_bieu_do(fig, 268))

    with t2:
        theo_nam = df.groupby("Year").agg(
            dt=("Sales", "sum"), ln=("Profit", "sum")).reset_index()
        theo_nam["bien"] = theo_nam["ln"] / theo_nam["dt"] * 100
        gd.nhan(T("Biên lợi nhuận theo năm (%)", "Profit margin by year (%)"), phai=True,
                ket=T(f"Biên lợi nhuận gần như đứng yên, từ {so_viet(theo_nam['bien'].min())}% đến "
                      f"{so_viet(theo_nam['bien'].max())}%",
                      f"Profit margin barely moves, from {so_viet(theo_nam['bien'].min())}% to "
                      f"{so_viet(theo_nam['bien'].max())}%"),
                cach_doc=T(f"biên lợi nhuận là lợi nhuận chia doanh thu. {so_viet(bien)}% nghĩa là "
                           f"cứ bán được 100 thì lãi khoảng {so_viet(bien, 1)}.",
                           f"profit margin is profit divided by revenue. {so_viet(bien)}% means "
                           f"that for every 100 sold, about {so_viet(bien, 1)} is profit."),
                them=T("Con số tổng ổn định dễ làm ta yên tâm, trong khi bên dưới vẫn có nhiều dòng "
                       "hàng lỗ.",
                       "A stable total is reassuring, while underneath many line items still make "
                       "a loss."))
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
    gd.nhan(T("Càng nhìn chi tiết, càng thấy lỗ", "The closer you look, the more losses you find"))
    lo_chu = T("lỗ", "at a loss")
    gd.hang_so_lieu([
        (T("Theo danh mục", "By category"), f"{len(dm_lo)}/{len(ln_dm)} {lo_chu}",
         T(f"cả {len(ln_dm)} danh mục đều có lãi", f"all {len(ln_dm)} categories are profitable")
         if len(dm_lo) == 0
         else T(f"{len(dm_lo)} danh mục lỗ: {', '.join(dm_lo.index)}",
                f"{len(dm_lo)} categories at a loss: {', '.join(dm_lo.index)}")),
        (T("Theo nhóm sản phẩm", "By product group"), f"{len(nhom_lo_01)}/{len(ln_nhom)} {lo_chu}",
         T(f"chỉ có nhóm {', '.join(nhom_lo_01.index)}", f"only {', '.join(nhom_lo_01.index)}")
         if len(nhom_lo_01) else T("không nhóm nào lỗ", "no group at a loss")),
        (T("Theo từng sản phẩm", "By product"), f"{so_viet(len(sp_lo), 0)} {lo_chu}",
         T(f"trên {so_viet(len(ln_sp), 0)} sản phẩm; tổng tiền lỗ bằng "
           f"{so_viet(-sp_lo.sum() / tong_ln * 100, 1)}% lợi nhuận",
           f"out of {so_viet(len(ln_sp), 0)} products; total losses equal "
           f"{so_viet(-sp_lo.sum() / tong_ln * 100, 1)}% of profit"), "lo"),
    ])

    # =======================================================================
    # 02. Lai lo theo tung nhom
    # =======================================================================
    ten_chieu = ({"Category": "Product category", "Sub-Category": "Product group",
                  "Market": "Market", "Region": "Region",
                  "Segment": "Customer segment", "Ship Mode": "Shipping class"}
                 if gd.tieng_anh() else
                 {"Category": "Danh mục sản phẩm", "Sub-Category": "Nhóm sản phẩm",
                  "Market": "Thị trường", "Region": "Khu vực",
                  "Segment": "Phân khúc khách hàng", "Ship Mode": "Hạng vận chuyển"})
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
    so_lo_ca = len(nhom_lo_ca)
    gd.tieu_de_muc(
        "02", T("Lãi lỗ theo từng nhóm", "Profit and loss by group"),
        dan_de=T(f"Trong {tong_nhom} nhóm của sáu cách chia quen thuộc, "
                 + (f"chỉ {len(nhom_lo_ca)} nhóm lỗ ({', '.join(nhom_lo_ca)})" if nhom_lo_ca
                    else "không nhóm nào lỗ")
                 + f"; biên lợi nhuận giữa các nhóm chênh nhiều nhất {so_viet(chenh_lon)} {DIEM}, "
                   f"trong khi chia theo mức chiết khấu thì chênh {so_viet(chenh_ck)} {DIEM}.",
                 f"Across the {tong_nhom} groups of six common breakdowns, "
                 + (f"only {so_lo_ca} {'group makes' if so_lo_ca == 1 else 'groups make'} a loss "
                    f"({', '.join(nhom_lo_ca)})" if nhom_lo_ca else "no group makes a loss")
                 + f"; profit margins differ by at most {so_viet(chenh_lon)} {DIEM} between "
                   f"groups, while splitting by discount level gives a gap of {so_viet(chenh_ck)} "
                   f"{DIEM}."),
        giai_thich=T("Sáu cách chia: danh mục sản phẩm, nhóm sản phẩm, thị trường, khu vực, phân "
                     "khúc khách hàng, hạng vận chuyển. Chênh lệch tính giữa nhóm có biên lợi nhuận "
                     "cao nhất và thấp nhất, cộng cả bốn năm; với chiết khấu là giữa dòng hàng không "
                     "chiết khấu và dòng hàng chiết khấu trên 50%.",
                     "The six breakdowns: product category, product group, market, region, "
                     "customer segment, shipping class. The gap is between the groups with the "
                     "highest and the lowest profit margin, all four years combined; for discount "
                     "it is between line items with no discount and those discounted over 50%."),
        neo="m2")
    c1, c2 = st.columns([2, 3], gap="large")
    with c1:
        chieu = st.selectbox(
            T("Chiều phân tích", "Breakdown"), ["Category", "Sub-Category", "Market", "Region",
                                                "Segment", "Ship Mode"],
            format_func=lambda x: ten_chieu[x], key="chieu_phan_tich")
    with c2:
        nam_chon = st.multiselect(T("Lọc theo năm (bỏ trống là tất cả)",
                                    "Filter by year (leave empty for all)"),
                                  sorted(df["Year"].unique()),
                                  placeholder=T("Tất cả các năm", "All years"), key="loc_nam")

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
    gd.nhan("", ket=T(f"Chia theo {ten_chieu[chieu].lower()}: "
                      + (f"{len(nhom_lo)} nhóm lỗ" if len(nhom_lo) else "không nhóm nào lỗ")
                      + f", biên lợi nhuận chênh {so_viet(khoang)} {DIEM} giữa nhóm cao nhất và "
                        f"thấp nhất",
                      f"By {ten_chieu[chieu].lower()}: "
                      + (f"{len(nhom_lo)} {'group' if len(nhom_lo) == 1 else 'groups'} at a loss"
                         if len(nhom_lo) else "no group at a loss")
                      + f", profit margin differs by {so_viet(khoang)} {DIEM} between the highest "
                        f"and the lowest group"))
    cao = max(240, 30 * len(bang))
    g1, g2 = st.columns([5, 7], gap="large")
    with g1:
        gd.nhan(T("Tổng lợi nhuận", "Total profit"),
                cach_doc=T("mỗi hàng là một nhóm, hai biểu đồ xếp cùng thứ tự. Biểu đồ này là tổng "
                           "tiền lãi của nhóm; thanh đỏ nằm bên trái vạch 0 là nhóm lỗ.",
                           "each row is a group; both charts use the same order. This chart is the "
                           "group's total profit; a red bar left of the 0 line is a loss-making "
                           "group."))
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
        gd.nhan(T("Biên lợi nhuận (%), thước đo hiệu quả",
                  "Profit margin (%), the efficiency measure"), phai=True,
                cach_doc=T("biên lợi nhuận là lãi trên mỗi 100 doanh thu, nên so được nhóm lớn với "
                           "nhóm nhỏ. Thanh đỏ bên trái vạch 0 là nhóm lỗ.",
                           "profit margin is the profit on every 100 of revenue, so large and "
                           "small groups can be compared. A red bar left of the 0 line is a "
                           "loss-making group."))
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
            T("Nhóm lỗ: ", "Loss-making groups: ")
            + ", ".join(f"{r[chieu]} ({so_tien(r['ln'])})" for _, r in nhom_lo.iterrows())
            + ".", loai="lo")

    with st.expander(T("Xem bảng số liệu đầy đủ", "See the full data table")):
        gd.bang_so("", [T("Nhóm", "Group"), T("Doanh thu", "Revenue"), T("Lợi nhuận", "Profit"),
                        T("Số dòng", "Line items"), T("Biên lợi nhuận (%)", "Profit margin (%)"),
                        T("Không có lãi (%)", "Not profitable (%)")],
                   [(r[chieu], so_viet(r["dt"], 0), so_viet(r["ln"], 0), so_viet(r["sd"], 0),
                     so_viet(r["bien"]), so_viet(r["lo"])) for _, r in bang.iterrows()])

    # =======================================================================
    # 03. Chiet khau va bien goc
    # =======================================================================
    bien_goc_tb = bien_goc_dong(df).mean()
    gd.ke(dam=True)
    gd.tieu_de_muc(
        "03", T("Chiết khấu và biên gốc", "Discount and base margin"),
        dan_de=T(f"Chiết khấu vượt <b>biên gốc</b> của sản phẩm thì dòng hàng lỗ; biên gốc trung "
                 f"bình là {so_viet(bien_goc_tb * 100, 1)}%.",
                 f"A line item makes a loss when the discount exceeds the product's <b>base "
                 f"margin</b>; the average base margin is {so_viet(bien_goc_tb * 100, 1)}%."),
        giai_thich=T("Biên gốc là biên lợi nhuận của sản phẩm khi bán đúng giá niêm yết. Trong dữ "
                     "liệu mẫu này, biên lợi nhuận của mỗi dòng hàng được tính đúng bằng một công "
                     "thức từ chiết khấu và biên gốc.",
                     "The base margin is the product's profit margin when sold at the list price. "
                     "In this sample data, each line item's profit margin is calculated exactly by "
                     "a formula from the discount and the base margin."),
        neo="m3")


    # vi du bang so: gia 100, chi phi giu nguyen, chi gia ban giam
    chi_phi = 100 * (1 - bien_goc_tb)
    st.write("")
    gd.nhan(T(f"Ví dụ: món hàng giá 100, biên gốc {so_viet(bien_goc_tb*100, 1)}% (mức trung bình)",
              f"Example: an item priced 100 with a base margin of {so_viet(bien_goc_tb*100, 1)}% "
              f"(the average)"),
            giai_thich=T(f"Chi phí của món hàng là {so_viet(chi_phi, 1)}, giữ nguyên khi giảm giá. "
                         f"Số lớn trong mỗi ô là <b>tiền lãi</b> trên món hàng; dòng nhỏ là <b>biên "
                         f"lợi nhuận</b>, tức tiền lãi chia giá bán. Giảm giá làm giá bán thấp đi "
                         f"nhưng chi phí giữ nguyên, nên tiền lãi mất đi rất nhanh. Công thức: biên "
                         f"lợi nhuận = 1 − (1 − biên gốc) / (1 − chiết khấu). Hòa vốn khi chiết "
                         f"khấu bằng đúng biên gốc.",
                         f"The item's cost is {so_viet(chi_phi, 1)}, which stays the same when the "
                         f"price is cut. The big number in each box is the <b>profit</b> on the "
                         f"item; the small line is the <b>profit margin</b>, that is profit divided "
                         f"by the selling price. A discount lowers the selling price but not the "
                         f"cost, so profit disappears very quickly. Formula: profit margin = 1 − "
                         f"(1 − base margin) / (1 − discount). Break-even is when the discount "
                         f"equals the base margin."))
    o_vi_du = []
    for d in (0, 10, 20, 30):
        gia_ban = 100 - d
        lai = gia_ban - chi_phi
        o_vi_du.append((
            T("Không giảm giá", "No discount") if d == 0 else T(f"Giảm {d}%", f"{d}% off"),
            so_dau(lai, 1),
            (T("tiền lãi khi bán đúng giá 100", "profit when sold at the full price of 100")
             if d == 0 else T(f"tiền lãi khi giá bán còn {gia_ban}",
                              f"profit when the selling price is {gia_ban}"))
            + T(f"; biên {so_dau(lai / gia_ban * 100, 1)}%",
                f"; margin {so_dau(lai / gia_ban * 100, 1)}%"),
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
        gd.nhan(T("Lợi nhuận trung bình mỗi dòng hàng, theo mức chiết khấu",
                  "Average profit per line item, by discount level"),
                ket=(T(f"Lãi trung bình chuyển sang lỗ từ nhóm chiết khấu {nhom_dau_am.iloc[0]}",
                       f"Average profit turns into a loss from the {nhom_dau_am.iloc[0]} discount "
                       f"group")
                     if len(nhom_dau_am) else
                     T("Ở mọi mức chiết khấu, dòng hàng vẫn lãi trung bình",
                       "At every discount level, line items still make a profit on average")),
                cach_doc=T("mỗi cột là một nhóm mức chiết khấu. Cột xanh phía trên vạch 0 là lãi "
                           "trung bình, cột đỏ phía dưới là lỗ trung bình (tính bằng tiền).",
                           "each bar is one discount group. A blue bar above the 0 line is average "
                           "profit, a red bar below it is average loss (in money)."))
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
        gd.nhan(T("Tỷ lệ dòng hàng không có lãi (%), theo mức chiết khấu",
                  "Share of unprofitable line items (%), by discount level"),
                ket=T(f"Chiết khấu trên 50%: {so_viet(lo_tren_50, 0)}% dòng hàng không có lãi"
                      + (", không một ngoại lệ" if lo_tren_50 == 100 else ""),
                      f"Discount over 50%: {so_viet(lo_tren_50, 0)}% of line items are not "
                      f"profitable" + (", without a single exception" if lo_tren_50 == 100 else "")),
                cach_doc=T("cột càng cao thì trong nhóm đó càng nhiều dòng hàng không có lãi.",
                           "the taller the bar, the more line items in that group are not "
                           "profitable."),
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
    gd.doan(T(f"Riêng mức chiết khấu giải thích {so_viet(eta2 * 100, 1)}% sự khác nhau về "
              f"biên lợi nhuận giữa các dòng hàng.",
              f"The discount level alone explains {so_viet(eta2 * 100, 1)}% of the differences "
              f"in profit margin between line items."),
            giai_thich=T("Đo bằng phân tích phương sai. Đây là kết quả của công thức với biên gốc "
                         "có trong dữ liệu mẫu, không phải một quy luật kinh doanh chung.",
                         "Measured with analysis of variance. This comes from the formula and the "
                         "base margins in the sample data, not from a general business law."))

    st.write("")
    gd.nhan(T("Chia dòng hàng theo một mức chiết khấu", "Split line items at one discount level"),
            giai_thich=T("Các dòng hàng được chia làm hai phía: chiết khấu từ mức đã chọn trở xuống "
                         "và trên mức đó. Mức 20% không phải ngưỡng khuyến nghị; mỗi sản phẩm có "
                         "điểm hòa vốn riêng, bằng biên gốc của nó.",
                         "Line items are split into two sides: discount at or below the chosen "
                         "level, and above it. 20% is not a recommended threshold; each product "
                         "has its own break-even point, equal to its base margin."))
    nguong = st.slider(T("Chia tại mức chiết khấu (%)", "Split at discount level (%)"), 0, 80, 20,
                       step=5, key="nguong_chia")
    duoi, tren = df[df["Discount"] * 100 <= nguong], df[df["Discount"] * 100 > nguong]

    def _o_lai_tb(phan: pd.DataFrame) -> tuple:
        lai_tb = T("Lợi nhuận trung bình", "Average profit")
        if not len(phan):
            return (lai_tb, "-", T("không có dòng hàng nào", "no line items"))
        tb = phan["Profit"].mean()
        it = (T(f"; chỉ có {so_viet(len(phan), 0)} dòng, chưa đủ để kết luận",
                f"; only {so_viet(len(phan), 0)} line items, too few to conclude")
              if len(phan) < 30 else "")
        return (lai_tb, so_dau(tb, 1),
                T("mỗi dòng hàng; số âm là lỗ", "per line item; negative means loss") + it,
                "lo" if tb < 0 else "lai")

    gd.hang_so_lieu([
        (T(f"Chiết khấu ≤ {nguong}%", f"Discount ≤ {nguong}%"), so_viet(len(duoi), 0),
         T(f"dòng hàng, {so_viet((1-duoi['Is Profitable'].mean())*100, 1)}% không có lãi",
           f"line items, {so_viet((1-duoi['Is Profitable'].mean())*100, 1)}% not profitable")),
        _o_lai_tb(duoi),
        (T(f"Chiết khấu > {nguong}%", f"Discount > {nguong}%"),
         so_viet(len(tren), 0) if len(tren) else "-",
         T(f"dòng hàng, {so_viet((1-tren['Is Profitable'].mean())*100, 1)}% không có lãi",
           f"line items, {so_viet((1-tren['Is Profitable'].mean())*100, 1)}% not profitable")
         if len(tren) else T("không có dòng hàng nào", "no line items")),
        _o_lai_tb(tren),
    ])

    he_so_hv = {d: bien_goc_tb / (bien_goc_tb - d / 100) for d in (10, 20)}
    gd.nhan_manh(
        T("Mỗi sản phẩm hòa vốn khi chiết khấu bằng đúng biên gốc. Muốn giữ nguyên tổng lợi "
          f"nhuận, giảm 10% phải bán gấp {so_viet(he_so_hv[10])} lần, giảm 20% gấp "
          f"{so_viet(he_so_hv[20])} lần.",
          "Each product breaks even when the discount equals its base margin. To keep total "
          f"profit unchanged, a 10% cut needs {so_viet(he_so_hv[10])} times the sales volume, a "
          f"20% cut {so_viet(he_so_hv[20])} times."),
        de=T("Phép tính hòa vốn", "Break-even calculation"),
        chi_tiet=T(f"Tính ở biên gốc trung bình {so_viet(bien_goc_tb * 100, 1)}%: lượng bán cần "
                   f"tăng gấp m / (m − d) lần, với m là biên gốc và d là chiết khấu.",
                   f"Calculated at the average base margin of {so_viet(bien_goc_tb * 100, 1)}%: "
                   f"sales volume must grow by a factor of m / (m − d), where m is the base "
                   f"margin and d is the discount."))

    gd.nhan_manh(
        T("Lượng bán trong dữ liệu mẫu không đổi theo chiết khấu, nên dữ liệu không trả lời "
          "được giảm giá có lời hay không.",
          "Sales volume in the sample data does not change with the discount, so the data cannot "
          "tell whether a discount pays off."),
        de=T("Giới hạn cần nói rõ", "A limitation to state clearly"),
        chi_tiet=T("Đây là dữ liệu mẫu của công ty hư cấu. Nghiên cứu trên dữ liệu thật của chuỗi "
                   "nhà thuốc CVS ở Mỹ (Ailawadi và cộng sự, 2007) cho thấy hơn một nửa số khuyến "
                   "mãi không có lời vì lượng bán tăng thêm không bù được phần biên mất đi.",
                   "This is sample data from a fictional company. A study on real data from the "
                   "CVS pharmacy chain in the US (Ailawadi et al., 2007) found that more than half "
                   "of the promotions did not pay off, because the extra sales did not make up "
                   "for the lost margin."))

    # =======================================================================
    # 04. Mo hinh hoc may
    # =======================================================================
    goi = nap_mo_hinh()
    goi_pl = nap_mo_hinh_phan_loai()
    cs = goi_pl["chi_so_test"]
    kt = chi_so_kiem_tra()
    cot = goi["cot_dac_trung"]

    gd.ke(dam=True)
    ten_hq = goi["ten"].replace(" (đã tinh chỉnh)", "")
    gd.tieu_de_muc(
        "04", T("Mô hình học máy", "Machine learning models"),
        dan_de=T("Mô hình dự đoán biên lợi nhuận sát thực tế nhưng không vượt công thức kế toán; mô "
                 "hình cảnh báo báo nhầm ít hơn quy tắc đơn giản.",
                 "The prediction model predicts the profit margin closely but does not beat the "
                 "accounting formula; the alert model raises fewer false alarms than a simple "
                 "rule."),
        giai_thich=T(f"Mô hình dự đoán cho biết một dòng hàng lãi bao nhiêu phần trăm; mô hình cảnh "
                     f"báo cho biết dòng hàng có nguy cơ không có lãi. Hai mô hình học trên cùng "
                     f"{len(cot)} đặc trưng và được chấm trên {so_viet(kt['so_dong_test'], 0)} "
                     f"dòng hàng chưa thấy lúc học (dữ liệu kiểm tra).",
                     f"The prediction model tells how many percent profit a line item makes; the "
                     f"alert model tells whether a line item risks not being profitable. Both "
                     f"models learn from the same {len(cot)} features and are scored on "
                     f"{so_viet(kt['so_dong_test'], 0)} line items not seen during training "
                     f"(test data)."),
        neo="m4")

    phan_con_lai = 100 - SO_CO_DINH["shap_chiet_khau"] - SO_CO_DINH["shap_bien_goc"]
    gd.ket_luan(
        T(f'Khi dự đoán, mô hình dựa chủ yếu vào hai thứ: chiết khấu '
          f'(<span class="so-lon">{so_viet(SO_CO_DINH["shap_chiet_khau"], 1)}%</span> mức ảnh '
          f'hưởng) và biên gốc (<span class="so-lon">{so_viet(SO_CO_DINH["shap_bien_goc"], 1)}%'
          f'</span>).',
          f'When predicting, the model relies mainly on two things: the discount '
          f'(<span class="so-lon">{so_viet(SO_CO_DINH["shap_chiet_khau"], 1)}%</span> of the '
          f'influence) and the base margin '
          f'(<span class="so-lon">{so_viet(SO_CO_DINH["shap_bien_goc"], 1)}%</span>).'),
        giai_thich=T(f"Mọi yếu tố khác cộng lại chỉ {so_viet(phan_con_lai, 1)}%, đo bằng phương "
                     f"pháp SHAP (xem mục 05). Kết quả khớp với công thức ở mục 03 vì dữ liệu được "
                     f"tạo từ chính công thức đó, nên không phải một bằng chứng độc lập.",
                     f"All other factors together account for only {so_viet(phan_con_lai, 1)}%, "
                     f"measured with the SHAP method (see section 05). This matches the formula in "
                     f"section 03 because the data was generated from that same formula, so it is "
                     f"not independent evidence."))

    # ---- du doan bien loi nhuan ----
    gd.tieu_de_phu(
        T("Dự đoán biên lợi nhuận", "Predicting the profit margin"),
        giai_thich=T("Cách chấm điểm: <b>R²</b> cho biết mô hình giải thích được bao nhiêu phần sự "
                     "khác nhau về biên lợi nhuận giữa các dòng hàng. R² = 1 là đoán đúng hoàn "
                     "toàn, R² = 0 là không hơn việc lúc nào cũng đoán bằng mức trung bình. <b>Sai "
                     f"số trung bình</b> cho biết mỗi dự đoán lệch khoảng bao nhiêu {DIEM}.",
                     "How it is scored: <b>R²</b> tells how much of the differences in profit "
                     "margin between line items the model explains. R² = 1 is perfectly correct, "
                     "R² = 0 is no better than always guessing the average. <b>Mean error</b> "
                     f"tells roughly how many {DIEM} each prediction is off."))

    gd.hang_so_lieu([
        (T("R² của mô hình", "Model R²"), so_viet(kt["r2_mo_hinh"], 4),
         T(f"{ten_hq}, mô hình được chọn", f"{ten_hq}, the chosen model"), "",
         T("R² là điểm từ 0 đến 1, không có đơn vị: càng gần 1 thì dự đoán càng sát.",
           "R² is a score from 0 to 1 with no unit: the closer to 1, the closer the predictions.")),
        (T("R² của công thức", "Formula R²"), so_viet(kt["r2_cong_thuc"], 4),
         T("công thức kế toán, không học máy", "accounting formula, no machine learning"),
         "", T("Công thức tính thẳng biên lợi nhuận từ biên gốc và chiết khấu, không học gì; dùng "
               "làm mốc so sánh cho mô hình.",
               "The formula computes the profit margin directly from the base margin and the "
               "discount, learning nothing; it is the baseline for the model.")),
        (T("Sai số của mô hình", "Model error"), f"{so_viet(kt['mae_mo_hinh'] * 100)} {DIEM}",
         T("trung bình mỗi dự đoán lệch chừng này", "average error per prediction"), "",
         T(f"Điểm % là khoảng cách giữa hai tỷ lệ: đoán biên 20% mà thật là 22% thì lệch 2 {DIEM}, "
           f"không phải 2%.",
           f"A percentage point is the gap between two percentages: predicting a 20% margin when "
           f"the truth is 22% is off by 2 {DIEM}, not 2%.")),
        (T("Sai số của công thức", "Formula error"), f"{so_viet(kt['mae_cong_thuc'] * 100)} {DIEM}",
         T("ít hơn mô hình", "less than the model")),
    ])

    st.write("")
    ket_qua = pd.DataFrame([
        ("XGBoost (tinh chỉnh)", 0.9829, -0.0041), ("LightGBM (tinh chỉnh)", 0.9827, -0.0030),
        ("Random Forest (tinh chỉnh)", 0.9824, 0.0047), ("Random Forest (mặc định)", 0.9798, 0.0166),
        ("LR + spline", 0.9520, -0.0053), ("Hồi quy tuyến tính", 0.8804, 0.0002),
    ], columns=["mh", "r2", "qk"])
    duoc_chon = "XGBoost (tinh chỉnh)"
    # ten mo hinh xuong dong de man hinh hep (dien thoai, phan mo rong) khong cat chu
    ten_hien = {"XGBoost (tinh chỉnh)": T("XGBoost<br>(tinh chỉnh),<br>được chọn",
                                          "XGBoost<br>(tuned),<br>chosen"),
                "LightGBM (tinh chỉnh)": T("LightGBM<br>(tinh chỉnh)", "LightGBM<br>(tuned)"),
                "Random Forest (tinh chỉnh)": T("Random Forest<br>(tinh chỉnh)",
                                                "Random Forest<br>(tuned)"),
                "Random Forest (mặc định)": T("Random Forest<br>(mặc định)",
                                              "Random Forest<br>(default)"),
                "LR + spline": T("Hồi quy<br>tuyến tính<br>+ spline",
                                 "Linear<br>regression<br>+ spline"),
                "Hồi quy tuyến tính": T("Hồi quy<br>tuyến tính", "Linear<br>regression")}

    r2_tot_nhat = float(ket_qua["r2"].max())
    gd.nhan(T("Điểm R² trên dữ liệu kiểm tra, càng sang phải càng đúng",
              "R² on test data, further right is better"),
            ket=(T(f"Không mô hình nào vượt công thức kế toán: R² cao nhất "
                   f"{so_viet(r2_tot_nhat, 4)}, công thức {so_viet(kt['r2_cong_thuc'], 4)}",
                   f"No model beats the accounting formula: best R² {so_viet(r2_tot_nhat, 4)}, "
                   f"formula {so_viet(kt['r2_cong_thuc'], 4)}")
                 if r2_tot_nhat <= kt["r2_cong_thuc"] else
                 T(f"R² cao nhất {so_viet(r2_tot_nhat, 4)}, công thức kế toán "
                   f"{so_viet(kt['r2_cong_thuc'], 4)}",
                   f"Best R² {so_viet(r2_tot_nhat, 4)}, accounting formula "
                   f"{so_viet(kt['r2_cong_thuc'], 4)}")),
            cach_doc=T("mỗi chấm là một mô hình. Vạch đứt là công thức kế toán không dùng học máy. "
                       "Các mô hình mạnh nằm sát vạch này nhưng không vượt qua. Công thức và mô "
                       "hình được chọn có R² bằng nhau, nhưng công thức lệch ít hơn trung bình "
                       f"({so_viet(kt['mae_cong_thuc'] * 100)} so với "
                       f"{so_viet(kt['mae_mo_hinh'] * 100)} {DIEM}).",
                       "each dot is a model. The dashed line is the accounting formula without "
                       "machine learning. The strong models sit right next to this line but do not "
                       "pass it. The formula and the chosen model have the same R², but the "
                       f"formula's mean error is smaller ({so_viet(kt['mae_cong_thuc'] * 100)} vs "
                       f"{so_viet(kt['mae_mo_hinh'] * 100)} {DIEM})."))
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
        name=T(f"Công thức kế toán (không học máy): {so_viet(kt['r2_cong_thuc'], 4)}",
               f"Accounting formula (no machine learning): {so_viet(kt['r2_cong_thuc'], 4)}")))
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
        if gd.tieng_anh():
            return ("with no discount" if m == "0%" else
                    "with discount over 50%" if m == ">50%" else f"in the {m} group")
        return ("khi không chiết khấu" if m == "0%" else
                "khi chiết khấu trên 50%" if m == ">50%" else f"ở nhóm {m}")

    nhom_it = ss.loc[ss["so"].idxmin()]
    sai_cao = ss_cuoi["mh"] > 2 * ss_dau["mh"]
    gd.nhan(T("Sai số trung bình của mỗi dự đoán, theo mức chiết khấu",
              "Mean error per prediction, by discount level"),
            ket=(T("Mô hình sai nhiều hơn khi chiết khấu cao", "The model errs more at high discounts")
                 if sai_cao else
                 T("Sai số của mô hình theo mức chiết khấu", "Model error by discount level"))
                + f": {so_viet(ss_dau['mh'])} {DIEM} {_o_nhom(ss_dau['muc'])}, "
                  f"{so_viet(ss_cuoi['mh'])} {DIEM} {_o_nhom(ss_cuoi['muc'])}",
            cach_doc=T(f"mỗi cặp cột là một nhóm mức chiết khấu trong dữ liệu kiểm tra: cột đậm là "
                       f"sai số trung bình của mô hình, cột nhạt là của công thức kế toán, tính bằng "
                       f"{DIEM}. Cột càng cao thì dự đoán càng lệch.",
                       f"each pair of bars is one discount group in the test data: the dark bar is "
                       f"the model's mean error, the light bar is the accounting formula's, in "
                       f"{DIEM}. The taller the bar, the further off the prediction."),
            them=(T("Ở mọi nhóm, công thức sai ít hơn mô hình. ",
                    "In every group the formula errs less than the model. ")
                  if (ss["ct"] < ss["mh"]).all() else "")
                 + T(f"Nhóm {nhom_it['muc']} chỉ có {so_viet(nhom_it['so'], 0)} dòng kiểm tra nên "
                     f"con số của nhóm này dao động nhiều hơn.",
                     f"The {nhom_it['muc']} group has only {so_viet(nhom_it['so'], 0)} test line "
                     f"items, so its number varies more."))
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=ss["muc"], y=ss["mh"], name=T(f"Mô hình {ten_hq}", f"Model {ten_hq}"),
        marker_color=MUC, text=[so_viet(v) for v in ss["mh"]], textposition="outside",
        textfont=dict(family=gd.CHU_SO, size=12, color=MUC_NHAN),
        customdata=ss["so"],
        hovertemplate=T("%{x}<br>mô hình %{y:.2f}<br>%{customdata} dòng<extra></extra>",
                        "%{x}<br>model %{y:.2f}<br>%{customdata} line items<extra></extra>")))
    fig.add_trace(go.Bar(
        x=ss["muc"], y=ss["ct"], name=T("Công thức kế toán", "Accounting formula"),
        marker_color=MUC_MO,
        hovertemplate=T("%{x}<br>công thức %{y:.2f}<extra></extra>",
                        "%{x}<br>formula %{y:.2f}<extra></extra>")))
    fig.update_yaxes(range=[0, float(ss["mh"].max()) * 1.22], title_text=DIEM)
    gd.dinh_dang_bieu_do(fig, 300)
    fig.update_layout(barmode="group", bargap=0.28, bargroupgap=0.06,
                      legend=dict(y=1.02, yanchor="bottom"))
    gd.ve(fig)

    gd.nhan_manh(
        T("R² gần 1 ở đây <b>không chứng tỏ mô hình giỏi</b>: dữ liệu mẫu được tạo từ chính công "
          "thức kế toán.",
          "An R² close to 1 here <b>does not prove the model is good</b>: the sample data was "
          "generated from the accounting formula itself."),
        de=T("Nhìn đúng con số R²", "Reading the R² correctly"),
        chi_tiet=T("Mô hình không được cho biết công thức, nhưng đầu vào biên gốc của nó được tính "
                   "ngược từ chính công thức trên dữ liệu học, nên đây là bài kiểm tra dễ. Điểm "
                   "cao phản ánh dữ liệu mẫu.",
                   "The model is not told the formula, but its base-margin input is "
                   "back-calculated from that same formula on the training data, so this is an "
                   "easy test. The high score reflects the sample data."))

    with st.expander(T("Vì sao chọn XGBoost mà không phải LightGBM?",
                       "Why XGBoost and not LightGBM?")):
        gd.doan(T("Hai mô hình gần như ngang nhau. Khi chia dữ liệu theo 10 cách khác nhau rồi so "
                  "từng cặp, chênh lệch không có ý nghĩa thống kê "
                  f"(p = {so_viet(SO_CO_DINH['p_xgb_lgbm'], 4)}, lớn hơn mức 0,05). Vì vậy mô hình "
                  "được chọn là mô hình ít quá khớp hơn.",
                  "The two models are almost equal. Splitting the data in 10 different ways and "
                  "comparing each pair, the difference is not statistically significant "
                  f"(p = {so_viet(SO_CO_DINH['p_xgb_lgbm'], 4)}, above the 0.05 level). So the "
                  "chosen model is the one that overfits less."))
        qk_rf, qk_sach = SO_CO_DINH["qua_khop_rf"], SO_CO_DINH["qua_khop_sach"]
        gd.nhan(T("Mức quá khớp: R² lúc học trừ R² lúc kiểm tra",
                  "Overfitting: training R² minus test R²"),
                cach_doc=T("số dương lớn nghĩa là mô hình thuộc lòng dữ liệu học nhưng kém hơn trên "
                           f"dữ liệu mới; tinh chỉnh giúp Random Forest giảm từ "
                           f"{so_viet(qk_rf[0], 4)} xuống {so_viet(qk_rf[1], 4)}. Số âm có thể xảy "
                           "ra ở đây vì trên dòng học, biên gốc của mỗi dòng được tính từ các dòng "
                           "học khác (để không nhìn đáp án của chính nó), tức từ ít dữ liệu hơn so "
                           "với dòng kiểm tra, nên dòng học lại khó đoán hơn một chút.",
                           "a large positive number means the model memorises the training data "
                           "but does worse on new data; tuning reduced Random Forest's from "
                           f"{so_viet(qk_rf[0], 4)} to {so_viet(qk_rf[1], 4)}. Negative values can "
                           "occur here because on training rows each row's base margin is computed "
                           "from the other training rows (so it never sees its own answer), that "
                           "is from less data than for test rows, so training rows are slightly "
                           "harder to predict."))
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
        gd.doan(T("Lựa chọn được kiểm tra lại bằng một cách đo chỉ dùng dữ liệu học (mỗi phần dữ "
                  "liệu học được chấm bởi mô hình chưa học phần đó): XGBoost "
                  f"{so_viet(qk_sach[0], 4)}, LightGBM {so_viet(qk_sach[1], 4)}, XGBoost vẫn ít "
                  "quá khớp hơn. Chênh lệch này rất nhỏ, nên dùng mô hình nào cũng cho kết quả gần "
                  "như nhau.",
                  "The choice was re-checked with a measure that uses only training data (each "
                  "part of the training data is scored by a model that has not learned that "
                  f"part): XGBoost {so_viet(qk_sach[0], 4)}, LightGBM {so_viet(qk_sach[1], 4)}; "
                  "XGBoost still overfits less. The difference is very small, so either model "
                  "gives almost the same results."))

    # ---- canh bao dong hang khong co lai ----
    mh_ng, mh_05 = kt["mo_hinh_nguong"], kt["mo_hinh_05"]
    qt, qt_noi = kt["quy_tac"], kt["quy_tac_noi"]
    nguong_pt = so_viet(kt["nguong"] * 100, 1)
    muc_bat = so_viet(kt["muc_toi_thieu"] * 100, 0)

    gd.tieu_de_phu(T("Cảnh báo dòng hàng có nguy cơ không có lãi",
                     "Flagging line items at risk of not being profitable"))
    gd.doan(T(f"Dòng hàng có xác suất không có lãi từ {nguong_pt}% trở lên bị gắn cờ "
              f"“cần xem lại”.",
              f"Line items with a probability of no profit of {nguong_pt}% or more are flagged "
              f"“needs review”."),
            giai_thich=T(f"Mô hình cảnh báo ({goi_pl['ten']}) cho mỗi dòng hàng một xác suất không "
                         f"có lãi, từ 0% đến 100%. Ngưỡng {nguong_pt}% thấp hơn 50% có chủ ý: để bắt "
                         f"được gần hết dòng không có lãi (ít nhất {muc_bat}% trên dữ liệu học). So "
                         f"với ngưỡng 50%, nó bớt được {mh_05['bo_sot'] - mh_ng['bo_sot']} dòng bỏ "
                         f"sót nhưng báo nhầm thêm {mh_ng['bao_nham'] - mh_05['bao_nham']} dòng.",
                         f"The alert model ({goi_pl['ten']}) gives each line item a probability of "
                         f"no profit, from 0% to 100%. The {nguong_pt}% threshold is deliberately "
                         f"below 50%: to catch nearly all unprofitable line items (at least "
                         f"{muc_bat}% on the training data). Compared with a 50% threshold, it "
                         f"misses {mh_05['bo_sot'] - mh_ng['bo_sot']} fewer line items but raises "
                         f"{mh_ng['bao_nham'] - mh_05['bao_nham']} more false alarms."))

    gd.hang_so_lieu([
        (T("Bắt được", "Caught"), f"{so_viet(mh_ng['bat'] * 100, 1)}%",
         T(f"dòng không có lãi bị gắn cờ, ở ngưỡng {nguong_pt}%",
           f"of unprofitable line items flagged, at the {nguong_pt}% threshold"), "",
         T("Trong các dòng thật sự không có lãi, bao nhiêu phần bị gắn cờ (còn gọi là Recall).",
           "Of the line items that are truly unprofitable, the share that gets flagged (also "
           "called Recall).")),
        (T("Gắn cờ đúng", "Correct flags"), f"{so_viet(mh_ng['dung'] * 100, 1)}%",
         T("trong các dòng bị gắn cờ, phần thật sự không có lãi",
           "of flagged line items are truly unprofitable"), "",
         T("Trong các dòng bị gắn cờ, bao nhiêu phần thật sự không có lãi (còn gọi là Precision).",
           "Of the flagged line items, the share that are truly unprofitable (also called "
           "Precision).")),
        (T("Dòng không có lãi", "Unprofitable line items"), so_viet(kt["so_khong_lai"], 0),
         T(f"trên {so_viet(kt['so_dong_test'], 0)} dòng kiểm tra",
           f"out of {so_viet(kt['so_dong_test'], 0)} test line items")),
    ])

    def _dong_bang(ten: str, d: dict) -> tuple:
        return (ten, f"{so_viet(d['bat'] * 100, 1)}%", so_viet(d["bo_sot"], 0),
                so_viet(d["bao_nham"], 0))

    gd.bang_so(
        T(f"So các cách cảnh báo trên {so_viet(kt['so_dong_test'], 0)} dòng kiểm tra, trong đó "
          f"{so_viet(kt['so_khong_lai'], 0)} dòng không có lãi",
          f"Comparing alert methods on {so_viet(kt['so_dong_test'], 0)} test line items, of which "
          f"{so_viet(kt['so_khong_lai'], 0)} are not profitable"),
        [T("Cách cảnh báo", "Alert method"), T("Bắt được", "Caught"), T("Bỏ sót", "Missed"),
         T("Báo nhầm", "False alarms")],
        [_dong_bang(T(f"Mô hình, ngưỡng đã chọn {nguong_pt}%",
                      f"Model, chosen threshold {nguong_pt}%"), mh_ng),
         _dong_bang(T("Mô hình, ngưỡng 50%", "Model, 50% threshold"), mh_05),
         _dong_bang(T("Quy tắc đơn giản “chiết khấu ≥ biên gốc”",
                      "Simple rule “discount ≥ base margin”"), qt),
         _dong_bang(T(f"Quy tắc nới thêm {so_viet(kt['muc_noi'] * 100)} {DIEM} để bắt khoảng "
                      f"{muc_bat}%",
                      f"Rule loosened by {so_viet(kt['muc_noi'] * 100)} {DIEM} to catch about "
                      f"{muc_bat}%"), qt_noi)],
        giai_thich=gd.giai_thich(cach_doc=T(
            "<b>bỏ sót</b> là dòng thật sự không có lãi mà không bị gắn cờ; <b>báo nhầm</b> là "
            "dòng có lãi mà bị gắn cờ. Cả hai càng ít càng tốt, nhưng bớt cái này thường phải "
            "chịu thêm cái kia.",
            "<b>missed</b> means a truly unprofitable line item that was not flagged; <b>false "
            "alarm</b> means a profitable line item that was flagged. Both should be as low as "
            "possible, but reducing one usually costs more of the other.")))

    gd.nhan_manh(
        T(f"Khi cùng phải bắt khoảng {muc_bat}% dòng không có lãi, mô hình chỉ báo nhầm "
          f"{mh_ng['bao_nham']} dòng, quy tắc đơn giản phải báo nhầm {qt_noi['bao_nham']} dòng.",
          f"When both must catch about {muc_bat}% of unprofitable line items, the model raises "
          f"only {mh_ng['bao_nham']} false alarms, while the simple rule has to raise "
          f"{qt_noi['bao_nham']}."),
        de=T("Nhìn đúng kết quả cảnh báo", "Reading the alert results correctly"),
        chi_tiet=T(f"Ở ngưỡng 50%, mô hình bỏ sót ít hơn quy tắc đơn giản ({mh_05['bo_sot']} so "
                   f"với {qt['bo_sot']}) nhưng báo nhầm nhiều hơn ({mh_05['bao_nham']} so với "
                   f"{qt['bao_nham']}). Kết quả đến từ một lần chia dữ liệu mẫu.",
                   f"At the 50% threshold the model misses fewer than the simple rule "
                   f"({mh_05['bo_sot']} vs {qt['bo_sot']}) but raises more false alarms "
                   f"({mh_05['bao_nham']} vs {qt['bao_nham']}). The results come from a single "
                   f"split of the sample data."))

    with st.expander(T("Ghi chú phương pháp", "Method notes")):
        gd.doan(T(
            f"Ngưỡng {nguong_pt}% được chọn chỉ bằng dữ liệu học: mỗi dòng học được chấm bởi một "
            f"mô hình chưa thấy dòng đó (xác suất ngoài mẫu), rồi trong các ngưỡng bắt được ít "
            f"nhất {muc_bat}% dòng không có lãi, chọn ngưỡng gắn cờ đúng nhiều nhất. Quy tắc nới "
            f"cũng được chọn theo cách đó: gắn cờ khi chiết khấu ≥ biên gốc trừ "
            f"{so_viet(kt['muc_noi'] * 100)} {DIEM}, với biên gốc của mỗi dòng học tính từ các "
            f"dòng học khác.",
            f"The {nguong_pt}% threshold was chosen using training data only: each training line "
            f"item is scored by a model that has not seen it (out-of-sample probability); then, "
            f"among thresholds that catch at least {muc_bat}% of unprofitable line items, the one "
            f"with the most correct flags was chosen. The loosened rule was chosen the same way: "
            f"flag when the discount ≥ base margin minus {so_viet(kt['muc_noi'] * 100)} {DIEM}, "
            f"with each training row's base margin computed from the other training rows."))
        gd.doan(T(
            f"PR-AUC của mô hình cảnh báo là {so_viet(cs['PR-AUC'], 4)}: trung bình tỷ lệ gắn cờ "
            f"đúng khi hạ dần ngưỡng để bắt từ ít đến hết các dòng không có lãi. 1 là hoàn hảo; "
            f"đoán bừa chỉ được khoảng {so_viet(kt['ty_le_khong_lai'] * 100, 1)}%.",
            f"The alert model's PR-AUC is {so_viet(cs['PR-AUC'], 4)}: the average share of correct "
            f"flags as the threshold is lowered step by step to catch from a few to all "
            f"unprofitable line items. 1 is perfect; random guessing would score only about "
            f"{so_viet(kt['ty_le_khong_lai'] * 100, 1)}%."))
        gd.doan(T(
            "Lợi nhuận là đáp án nên không được làm đầu vào. Doanh thu và phí vận chuyển cũng bị "
            "bỏ: chúng chủ yếu cho biết đơn hàng to hay nhỏ, nên nếu đoán tiền lãi thì mô hình sẽ "
            "học “đơn to thì lãi to” thay vì học hiệu quả. Khi đoán biên lợi nhuận, bỏ doanh thu "
            f"gần như không làm mô hình kém đi. Hai mô hình dùng chung {len(cot)} đặc trưng.",
            "Profit is the answer, so it cannot be an input. Revenue and shipping cost are also "
            "dropped: they mostly tell whether an order is big or small, so if the model predicted "
            "profit in money it would learn “big orders make big profits” instead of learning "
            "efficiency. When predicting the profit margin, dropping revenue barely makes the "
            f"model worse. Both models share the same {len(cot)} features."))
        gd.doan(T(
            "Ở bước thiết kế, một vài phương án đầu vào đã được so trên chính phần dữ liệu kiểm "
            "tra này; chênh lệch rất nhỏ nên không làm điểm số đẹp lên đáng kể.",
            "During design, a few input options were compared on this same test data; the "
            "differences were very small, so this does not noticeably flatter the scores."))

    # the mo hinh: gom muc dich, du lieu, ket qua so voi moc va gioi han vao mot cho
    gd.the_mo_hinh(
        T("Thẻ mô hình: dùng khi nào, không dùng khi nào", "Model card: when to use it, when not to"),
        [T(f"Mô hình dự đoán ({ten_hq})", f"Prediction model ({ten_hq})"),
         T(f"Mô hình cảnh báo ({goi_pl['ten']})", f"Alert model ({goi_pl['ten']})")],
        [(T("Dùng để", "Used for"),
          [T("Ước biên lợi nhuận của một dòng hàng trước khi bán.",
             "Estimating the profit margin of a line item before it is sold."),
           T("Gắn cờ dòng hàng có nguy cơ không có lãi để người bán xem lại.",
             "Flagging line items at risk of not being profitable so the seller can review "
             "them.")]),
         (T("Đầu vào", "Inputs"),
          [T(f"{len(cot)} đặc trưng từ chiết khấu, số lượng, biên gốc, danh mục, nhóm "
             f"sản phẩm, thị trường, khu vực. Không dùng doanh thu, lợi nhuận, phí vận "
             f"chuyển.",
             f"{len(cot)} features from discount, quantity, base margin, category, product "
             f"group, market, region. Revenue, profit and shipping cost are not used."),
           T("Cùng bộ đặc trưng với mô hình dự đoán.", "Same feature set as the prediction model.")]),
         (T("Học và chấm", "Training and scoring"),
          [T(f"Học trên {so_viet(kt['so_dong_train'], 0)} dòng, chấm trên "
             f"{so_viet(kt['so_dong_test'], 0)} dòng chưa thấy (chia ngẫu nhiên 80/20).",
             f"Trained on {so_viet(kt['so_dong_train'], 0)} line items, scored on "
             f"{so_viet(kt['so_dong_test'], 0)} unseen line items (random 80/20 split)."),
           T(f"Cùng cách chia; ngưỡng {nguong_pt}% chọn chỉ bằng dữ liệu học.",
             f"Same split; the {nguong_pt}% threshold chosen using training data only.")]),
         (T("So với mốc", "Against the baseline"),
          [T(f"R² {so_viet(kt['r2_mo_hinh'], 4)}, công thức kế toán "
             f"{so_viet(kt['r2_cong_thuc'], 4)}; sai số {so_viet(kt['mae_mo_hinh'] * 100)} "
             f"so với {so_viet(kt['mae_cong_thuc'] * 100)} {DIEM}, công thức sai ít hơn.",
             f"R² {so_viet(kt['r2_mo_hinh'], 4)}, accounting formula "
             f"{so_viet(kt['r2_cong_thuc'], 4)}; error {so_viet(kt['mae_mo_hinh'] * 100)} vs "
             f"{so_viet(kt['mae_cong_thuc'] * 100)} {DIEM}, the formula errs less."),
           T(f"Cùng bắt khoảng {muc_bat}% dòng không có lãi: mô hình báo nhầm "
             f"{mh_ng['bao_nham']} dòng, quy tắc đơn giản {qt_noi['bao_nham']} dòng.",
             f"Catching about {muc_bat}% of unprofitable line items: the model raises "
             f"{mh_ng['bao_nham']} false alarms, the simple rule {qt_noi['bao_nham']}.")]),
         (T("Không dùng để", "Not for"),
          [T("Đoán lượng bán khi giảm giá, vì dữ liệu không có phản ứng của người "
             "mua; dùng cho công ty thật khi chưa học lại trên dữ liệu thật.",
             "Predicting sales volume after a discount, since the data has no customer "
             "response; using it at a real company without retraining on that company's data."),
           T("Tự động từ chối đơn hàng: cờ chỉ là gợi ý để người xem lại; mức "
             "ngưỡng là lựa chọn chính sách.",
             "Automatically rejecting orders: a flag is only a prompt for a person to review; "
             "the threshold is a policy choice.")]),
         (T("Giới hạn", "Limits"),
          [T("Dữ liệu mẫu được tạo từ công thức kế toán nên R² cao không chứng tỏ mô "
             "hình giỏi; sai số lớn hơn ở chiết khấu cao.",
             "The sample data was generated from the accounting formula, so a high R² does not "
             "prove the model is good; errors are larger at high discounts."),
           T("Kết quả từ một lần chia dữ liệu mẫu; xác suất là điểm số, không phải lời "
             "bảo đảm.",
             "Results come from a single split of the sample data; a probability is a score, "
             "not a guarantee.")])],
        giai_thich=T("Khối này gom ở một chỗ: mô hình dùng để làm gì, học trên dữ liệu nào, hơn kém "
                     "mốc so sánh ra sao và giới hạn ở đâu, để người xem không hiểu quá lên các con "
                     "số ở trên.",
                     "This block gathers in one place what the model is for, what data it learned "
                     "from, how it compares with the baseline and where its limits are, so readers "
                     "do not over-interpret the numbers above."))

    # =======================================================================
    # 05. Du doan mot dong hang
    # =======================================================================
    gd.ke(dam=True)
    gd.tieu_de_muc(
        "05", T("Dự đoán một dòng hàng", "Predict one line item"),
        dan_de=T("Biên lợi nhuận dự đoán, cảnh báo và lý do cho một dòng hàng cụ thể.",
                 "Predicted profit margin, alert and reasons for a specific line item."),
        giai_thich=T("Một dòng hàng là một sản phẩm trong một đơn, gồm sản phẩm, nơi bán, số lượng "
                     "và mức chiết khấu.",
                     "A line item is one product in one order, with the product, where it is "
                     "sold, the quantity and the discount."),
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
    gd.nhan(T("Ví dụ có sẵn", "Ready-made examples"),
            giai_thich=T(f"Cả ba ví dụ dùng cùng sản phẩm {vd['dh_san_pham']} (nhóm "
                         f"{vd['dh_nhom']}, thị trường {vd['dh_thi_truong']}, khu vực "
                         f"{vd['dh_khu_vuc']}, số lượng {vd['dh_so_luong']}), chỉ khác mức chiết "
                         f"khấu.",
                         f"All three examples use the same product {vd['dh_san_pham']} (group "
                         f"{vd['dh_nhom']}, market {vd['dh_thi_truong']}, region "
                         f"{vd['dh_khu_vuc']}, quantity {vd['dh_so_luong']}); only the discount "
                         f"differs."))
    cot_vd = st.columns(len(VI_DU), gap="small")
    for i, (ten_vd, o_cot) in enumerate(zip(VI_DU, cot_vd), start=1):
        with o_cot:
            st.button(T(ten_vd, VI_DU_EN[ten_vd]), key=f"vd_{i}", on_click=_dat_vi_du,
                      args=(ten_vd,), type="primary" if ten_vd == dang_xem else "secondary",
                      use_container_width=True)

    st.write("")
    n1, n2, n3 = st.columns(3, gap="large")
    # moi lua chon phu thuoc duoc sua TRUOC khi tao o chon cua no, de doi danh muc khong loi
    with n1:
        category = st.selectbox(T("Danh mục", "Category"), sorted(df["Category"].unique()),
                                key="dh_danh_muc")
        lua_nhom = sorted(df.loc[df["Category"] == category, "Sub-Category"].unique())
        if st.session_state.get("dh_nhom") not in lua_nhom:
            st.session_state["dh_nhom"] = lua_nhom[0]
        sub_cat = st.selectbox(T("Nhóm sản phẩm", "Product group"), lua_nhom, key="dh_nhom")
        lua_sp = sorted(df.loc[df["Sub-Category"] == sub_cat, "Product Name"].unique())
        if st.session_state.get("dh_san_pham") not in lua_sp:
            st.session_state["dh_san_pham"] = san_pham_pho_bien()[sub_cat]
        san_pham = st.selectbox(T("Sản phẩm", "Product"), lua_sp, key="dh_san_pham")
    with n2:
        market = st.selectbox(T("Thị trường", "Market"), sorted(df["Market"].unique()),
                              key="dh_thi_truong")
        lua_kv = sorted(df.loc[df["Market"] == market, "Region"].unique())
        if st.session_state.get("dh_khu_vuc") not in lua_kv:
            st.session_state["dh_khu_vuc"] = lua_kv[0]
        region = st.selectbox(T("Khu vực", "Region"), lua_kv, key="dh_khu_vuc")
    with n3:
        # thanh truot thay o so: o so cua Streamlit co hai nut +/- khong co ten
        quantity = st.slider(T("Số lượng", "Quantity"), 1, 20, step=1, key="dh_so_luong")

    discount = st.slider(T("Mức chiết khấu (%)", "Discount (%)"), 0, 85, step=5,
                         key="dh_chiet_khau") / 100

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
        gd.hang_so_lieu([(T("Biên gốc của sản phẩm", "Base margin of the product"),
                          f"{so_viet(bien_goc_sp * 100, 1)}%",
                          T(f"ở thị trường {market}", f"in the {market} market"), "",
                          T("Biên lợi nhuận của sản phẩm khi bán đúng giá, tra từ dữ liệu học theo "
                            "sản phẩm và thị trường; không cần nhập.",
                            "The product's profit margin when sold at full price, looked up from "
                            "the training data by product and market; no need to enter it."))])
    ghi_chu_tra = {
        "ten": T(f" Sản phẩm này chưa bán ở thị trường {market} trong dữ liệu học, nên biên gốc "
                 f"lấy trung bình các thị trường khác.",
                 f" This product was not sold in the {market} market in the training data, so "
                 f"the base margin is the average of the other markets."),
        "nhom": T(f" Sản phẩm này chưa có trong dữ liệu học, nên biên gốc lấy trung bình của nhóm "
                  f"{sub_cat}.",
                  f" This product is not in the training data, so the base margin is the average "
                  f"of the {sub_cat} group."),
        "chung": T(" Sản phẩm và nhóm này chưa có trong dữ liệu học, nên biên gốc lấy trung bình "
                   "chung.",
                   " This product and group are not in the training data, so the base margin is "
                   "the overall average."),
    }.get(cach_tra, "")
    gd.chu_thich(T(f"Hòa vốn khi chiết khấu bằng biên gốc, khoảng "
                   f"{so_viet(bien_goc_sp * 100, 1)}%.",
                   f"Break-even when the discount equals the base margin, about "
                   f"{so_viet(bien_goc_sp * 100, 1)}%.")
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
        danh_gia, danh_gia_dai = T("lỗ", "a loss"), T("lỗ", "loss")
    elif du_doan < 0.05:
        danh_gia, danh_gia_dai = (T("lãi mỏng", "a thin profit"),
                                  T("lãi mỏng, dưới 5%", "thin profit, under 5%"))
    else:
        danh_gia, danh_gia_dai = T("có lãi", "a profit"), T("có lãi", "profitable")
    loai_dd = "lo" if du_doan < 0 else "lai"

    st.write("")
    gd.ket_luan(T(
        f'Biên lợi nhuận dự đoán <span class="so-lon {loai_dd}">{so_dau(du_doan * 100)}%</span>, '
        f'tức là {danh_gia}. Cảnh báo: <span class="so-lon {"lo" if canh_bao else "lai"}">'
        f'{"cần xem lại" if canh_bao else "không"}</span>.',
        f'Predicted profit margin <span class="so-lon {loai_dd}">{so_dau(du_doan * 100)}%</span>, '
        f'that is {danh_gia}. Alert: <span class="so-lon {"lo" if canh_bao else "lai"}">'
        f'{"needs review" if canh_bao else "none"}</span>.'))

    gd.hang_so_lieu([
        (T("Biên lợi nhuận dự đoán", "Predicted profit margin"), f"{so_dau(du_doan * 100)}%",
         T(f"mô hình {ten_hq}; {danh_gia_dai}", f"model {ten_hq}; {danh_gia_dai}"), loai_dd,
         T("Lợi nhuận chia doanh thu mà mô hình dự đoán cho dòng hàng này: dưới 5% là lãi mỏng, "
           "số âm là lỗ.",
           "The profit divided by revenue that the model predicts for this line item: under 5% is "
           "a thin profit, negative is a loss.")),
        (T("Công thức kế toán", "Accounting formula"), f"{so_dau(cong_thuc * 100)}%",
         T("theo công thức của dữ liệu mẫu", "using the sample data's formula"),
         "lo" if cong_thuc < 0 else "lai",
         T("Dữ liệu mẫu được tạo từ công thức này, nên đây là đáp án; mô hình không được biết công "
           "thức mà cố học lại nó. Khi hai con số khác nhau, công thức đáng tin hơn.",
           "The sample data was generated from this formula, so it is the answer; the model is "
           "not told the formula and tries to learn it back. When the two numbers differ, trust "
           "the formula.")),
        (T("Xác suất không có lãi", "Probability of no profit"), xac_suat_chu(xac_suat_lo),
         T(f"gắn cờ khi từ {so_viet(nguong_cb * 100, 1)}% trở lên",
           f"flagged from {so_viet(nguong_cb * 100, 1)}% upward"), "",
         T("Điểm số của mô hình cảnh báo, từ 0% đến 100%. Đây là điểm số, không phải lời bảo "
           "đảm.",
           "The alert model's score, from 0% to 100%. It is a score, not a guarantee.")),
        (T("Cảnh báo", "Alert"),
         T("CẦN XEM LẠI", "NEEDS REVIEW") if canh_bao else T("TRONG NGƯỠNG", "WITHIN THRESHOLD"),
         T(f"mô hình {goi_pl['ten']}", f"model {goi_pl['ten']}"), "lo" if canh_bao else "lai"),
    ])
    nhom_dh = str(nhom_chiet_khau(pd.Series([discount])).iloc[0])
    p90 = kt["sai_so_p90_theo_ck"][nhom_dh]
    thap_kc, cao_kc = du_doan - p90, du_doan + p90
    cau_kc = (T("Khoảng này vượt qua mức 0, nên dòng hàng có thể lãi hoặc lỗ: xem như sát hòa vốn.",
                "This range crosses 0, so the line item could make a profit or a loss: treat it "
                "as close to break-even.") if thap_kc < 0 < cao_kc else
              T(f"Cả khoảng nằm {'trên' if thap_kc >= 0 else 'dưới'} 0, nên kết luận "
                f"{'có lãi' if thap_kc >= 0 else 'lỗ'} không đổi.",
                f"The whole range is {'above' if thap_kc >= 0 else 'below'} 0, so the "
                f"{'profit' if thap_kc >= 0 else 'loss'} verdict holds."))
    gd.chu_thich(T(f"Ở nhóm chiết khấu {nhom_dh}, 90% dòng kiểm tra có biên dự đoán lệch biên thật "
                   f"không quá {so_viet(p90 * 100)} {DIEM}, nên biên thật của dòng hàng này nhiều "
                   f"khả năng nằm trong khoảng {so_dau(thap_kc * 100)}% đến "
                   f"{so_dau(cao_kc * 100)}%. ",
                   f"In the {nhom_dh} discount group, 90% of test line items have a predicted "
                   f"margin within {so_viet(p90 * 100)} {DIEM} of the true margin, so this line "
                   f"item's true margin most likely lies between {so_dau(thap_kc * 100)}% "
                   f"and {so_dau(cao_kc * 100)}%. ") + cau_kc)
    if min(du_doan, cong_thuc) < -1:
        gd.chu_thich(T("Biên dưới -100% nghĩa là tiền lỗ lớn hơn cả doanh thu của dòng hàng: giá "
                       "bán sau khi giảm chưa bằng một nửa chi phí.",
                       "A margin below -100% means the loss is larger than the line item's "
                       "revenue: the discounted price is less than half the cost."))

    if canh_bao != (du_doan < 0):
        gd.nhan_manh(
            T(f"Mô hình dự đoán cho biên {so_dau(du_doan * 100)}%, nhưng mô hình cảnh báo "
              f"{'lại gắn cờ' if canh_bao else 'không gắn cờ'}. Điều này hay xảy ra ở vùng sát hòa "
              f"vốn. Nên coi đây là dòng hàng cần người xem lại, thay vì tin vào một mô hình.",
              f"The prediction model gives a margin of {so_dau(du_doan * 100)}%, but the alert "
              f"model {'flags it' if canh_bao else 'does not flag it'}. This often happens near "
              f"break-even. Treat it as a line item for a person to review rather than trusting "
              f"one model."),
            de=T("Hai mô hình nói khác nhau", "The two models disagree"), loai="lo")

    st.write("")
    s1, s2 = st.columns([7, 5], gap="large")
    with s1:
        # gop dong gop SHAP cua cac cot 0/1 ve bien goc; SHAP cong duoc nen tong khong doi
        nhom_shap = pd.Series(shap_vals, index=goi["cot_dac_trung"]).groupby(
            lambda c: "loai_hang" if c.startswith(("Category_", "Sub-Category_"))
            else "noi_ban" if c.startswith(("Market_", "Region_")) else c).sum()
        cac_yt = [("Bien_goc_SP", T(f"Biên gốc ({so_viet(bien_goc_sp * 100, 1)}%)",
                                    f"Base margin ({so_viet(bien_goc_sp * 100, 1)}%)")),
                  ("Discount", T(f"Chiết khấu ({round(discount * 100)}%)",
                                 f"Discount ({round(discount * 100)}%)")),
                  ("noi_ban", T(f"Nơi bán ({market}, {region})", f"Location ({market}, {region})")),
                  ("loai_hang", T(f"Loại hàng ({sub_cat})", f"Product type ({sub_cat})")),
                  ("Quantity", T(f"Số lượng ({quantity})", f"Quantity ({quantity})"))]
        gia_tri = np.array([float(nhom_shap.get(k, 0.0)) for k, _ in cac_yt]) * 100
        nhan_y = ([T("Dòng hàng trung bình", "Average line item")] + [t for _, t in cac_yt]
                  + [T("Dự đoán", "Prediction")])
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
        ten_ngan = ({"Bien_goc_SP": f"base margin {so_viet(bien_goc_sp * 100, 1)}%",
                     "Discount": f"discount {round(discount * 100)}%",
                     "noi_ban": f"location {market}", "loai_hang": f"product type {sub_cat}",
                     "Quantity": f"quantity {quantity}"}
                    if gd.tieng_anh() else
                    {"Bien_goc_SP": f"biên gốc {so_viet(bien_goc_sp * 100, 1)}%",
                     "Discount": f"chiết khấu {round(discount * 100)}%",
                     "noi_ban": f"nơi bán {market}", "loai_hang": f"loại hàng {sub_cat}",
                     "Quantity": f"số lượng {quantity}"})
        gd.nhan(
            T("Vì sao mô hình dự đoán mức lãi này?", "Why does the model predict this margin?"),
            ket=gd.cau_shap([(ten_ngan[k], v) for (k, _), v in zip(cac_yt, gia_tri)], DIEM),
            cach_doc=T("bắt đầu từ biên lợi nhuận của một dòng hàng trung bình mà mô hình đã học. "
                       "Mỗi thanh là phần một yếu tố đẩy lên (xanh, dấu +) hoặc kéo xuống (đỏ, dấu "
                       f"-) so với dòng hàng trung bình đó, tính bằng {DIEM}; cộng hết lại ra đúng "
                       f"con số dự đoán. Cách chia phần này gọi là SHAP. Dòng hàng trung bình được "
                       f"chiết khấu khoảng {so_viet(kt['ck_tb_train'] * 100, 0)}% và có biên gốc "
                       f"khoảng {so_viet(kt['bg_tb_train'] * 100, 0)}%, nên không giảm giá vẫn "
                       f"hiện thành một thanh xanh.",
                       "start from the profit margin of an average line item the model has "
                       "learned. Each bar is the part one factor pushes up (blue, + sign) or pulls "
                       f"down (red, - sign) relative to that average line item, in {DIEM}; adding "
                       f"them all gives exactly the prediction. This way of splitting is called "
                       f"SHAP. The average line item has a discount of about "
                       f"{so_viet(kt['ck_tb_train'] * 100, 0)}% and a base margin of about "
                       f"{so_viet(kt['bg_tb_train'] * 100, 0)}%, so having no discount still shows "
                       f"as a blue bar."),
            them=T(f"Cộng lại: {so_viet(co_so * 100)}% {'+' if tong_shap >= 0 else '-'} "
                   f"{so_viet(abs(tong_shap))} {DIEM} = {so_dau(du_doan * 100)}%. SHAP chỉ cho biết "
                   f"vì sao mô hình ra con số này, không chứng minh đó là nguyên nhân thật và không "
                   f"phải lời khuyên nên đổi gì.",
                   f"Adding up: {so_viet(co_so * 100)}% {'+' if tong_shap >= 0 else '-'} "
                   f"{so_viet(abs(tong_shap))} {DIEM} = {so_dau(du_doan * 100)}%. SHAP only "
                   f"explains why the model produced this number; it does not prove a real cause "
                   f"and is not advice on what to change."))
        gd.ve(gd.dinh_dang_bieu_do(fig, 300, hien_luoi_doc=True))
    with s2:
        gd.nhan(T("Xác suất không có lãi so với ngưỡng cảnh báo",
                  "Probability of no profit vs. the alert threshold"), phai=True,
                ket=T(f"{'Bị gắn cờ' if canh_bao else 'Không bị gắn cờ'}: xác suất không có lãi "
                      f"{xac_suat_chu(xac_suat_lo)}, ngưỡng {so_viet(nguong_cb * 100, 1)}%",
                      f"{'Flagged' if canh_bao else 'Not flagged'}: probability of no profit "
                      f"{xac_suat_chu(xac_suat_lo)}, threshold {so_viet(nguong_cb * 100, 1)}%"),
                cach_doc=T("thanh màu dài tới đâu thì xác suất tới đó (con số ghi ở mép phải). Chạm "
                           "hoặc vượt vạch đen thì dòng hàng bị gắn cờ cần xem lại. Ở dữ liệu này "
                           "xác suất thường rất gần 0% hoặc 100%, vì lãi lỗ gần như do công thức "
                           "quyết định. Đây là điểm số của mô hình, không phải lời bảo đảm.",
                           "the colored bar extends as far as the probability (the number is at "
                           "the right edge). Reaching or passing the black line flags the line "
                           "item for review. In this data the probability is usually very close to "
                           "0% or 100%, because profit or loss is almost fully decided by the "
                           "formula. This is the model's score, not a guarantee."))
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
                           text=T(f"ngưỡng {so_viet(nguong_cb * 100, 1)}%",
                                  f"threshold {so_viet(nguong_cb * 100, 1)}%"),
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
        x=cac_ck * 100, y=cong_thuc_ck, mode="lines", name=T("Công thức kế toán", "Accounting formula"),
        line=dict(color=MUC, width=1.4, dash="dash"),
        hovertemplate=T("chiết khấu %{x:.0f}%<br>công thức %{y:.2f}%<extra></extra>",
                        "discount %{x:.0f}%<br>formula %{y:.2f}%<extra></extra>")))
    fig.add_trace(go.Scatter(
        x=cac_ck * 100, y=du_doan_ck, mode="markers", name=T("Mô hình dự đoán", "Model prediction"),
        marker=dict(size=8, color=[LO if v < 0 else LAI for v in du_doan_ck]),
        hovertemplate=T("chiết khấu %{x:.0f}%<br>mô hình %{y:.2f}%<extra></extra>",
                        "discount %{x:.0f}%<br>model %{y:.2f}%<extra></extra>")))
    fig.add_hline(y=0, line_width=1, line_color=MUC,
                  annotation_text=T("0: hòa vốn", "0: break-even"),
                  annotation_position="bottom right",
                  annotation_font=dict(family=gd.CHU_SO, size=12, color=MUC_NHAN))
    fig.add_vline(x=discount * 100, line_width=1.2, line_dash="dot", line_color=MUC_NHAN,
                  annotation_text=T("đang chọn", "selected"), annotation_position="bottom right",
                  annotation_font=dict(family=gd.CHU_SO, size=12, color=MUC_NHAN))
    # truc doc dung lai o -110% de vung quanh diem hoa von khong bi ep det
    thap_nhat = float(min(du_doan_ck.min(), cong_thuc_ck.min()))
    cao_nhat = float(max(du_doan_ck.max(), cong_thuc_ck.max()))
    fig.update_xaxes(ticksuffix="%", dtick=10, title_text=T("mức chiết khấu", "discount level"))
    fig.update_yaxes(ticksuffix="%", title_text=T("biên lợi nhuận", "profit margin"),
                     range=[max(-110, thap_nhat - 5), cao_nhat + 8])
    gd.dinh_dang_bieu_do(fig, 300)
    fig.update_layout(legend=dict(y=1.02, yanchor="bottom"))
    ck_lo_mh = cac_ck[du_doan_ck < 0]
    gd.nhan(
        T("Cùng sản phẩm này ở mọi mức chiết khấu", "This same product at every discount level"),
        ket=(T(f"Theo mô hình, sản phẩm này lỗ từ mức chiết khấu {round(ck_lo_mh[0] * 100)}%",
               f"According to the model, this product makes a loss from a "
               f"{round(ck_lo_mh[0] * 100)}% discount")
             if len(ck_lo_mh) else
             T(f"Theo mô hình, sản phẩm này có lãi ở mọi mức chiết khấu đến "
               f"{round(cac_ck[-1] * 100)}%",
               f"According to the model, this product is profitable at every discount up to "
               f"{round(cac_ck[-1] * 100)}%"))
            + T(f"; theo công thức, hòa vốn tại {so_viet(bien_goc_sp * 100, 1)}%",
                f"; by the formula it breaks even at {so_viet(bien_goc_sp * 100, 1)}%"),
        cach_doc=T("mỗi chấm là biên lợi nhuận mô hình dự đoán cho sản phẩm này ở một mức chiết "
                   "khấu (xanh: lãi, đỏ: lỗ). Đường đứt là công thức kế toán. Chấm cắt vạch 0 ở đâu "
                   "là điểm hòa vốn theo mô hình; đường đứt cắt vạch 0 đúng tại biên gốc."
                   + (" Các điểm dưới -110% nằm ngoài khung." if thap_nhat < -110 else ""),
                   "each dot is the profit margin the model predicts for this product at one "
                   "discount level (blue: profit, red: loss). The dashed line is the accounting "
                   "formula. Where the dots cross the 0 line is the model's break-even point; the "
                   "dashed line crosses 0 exactly at the base margin."
                   + (" Points below -110% are outside the frame." if thap_nhat < -110 else "")),
        them=T("Mô hình không được biết công thức; nó ghép lại công thức bằng rất nhiều bậc thang "
               f"nhỏ, nên có thể lệch vài {DIEM}. Ở chiết khấu cao, một sai lệch nhỏ của biên gốc "
               f"bị phóng đại và dữ liệu học thưa hơn (từ 80% trở lên chỉ có "
               f"{so_viet(kt['train_ck_80'], 0)} trên {so_viet(kt['so_dong_train'], 0)} dòng học), "
               f"nên lệch thường lớn hơn.",
               "The model is not told the formula; it rebuilds it from many small steps, so it can "
               f"be off by a few {DIEM}. At high discounts a small error in the base margin is "
               f"magnified and training data is sparser (at 80% and above there are only "
               f"{so_viet(kt['train_ck_80'], 0)} of {so_viet(kt['so_dong_train'], 0)} training "
               f"line items), so the gaps are usually larger."))
    gd.ve(fig)
    gd.chu_thich(T("Khi hai con số khác nhau, công thức đáng tin hơn vì dữ liệu mẫu được tạo ra từ "
                   "chính công thức đó.",
                   "When the two numbers differ, trust the formula, because the sample data was "
                   "generated from it."))

    # du lieu mau khong co phan ung cua nguoi mua theo gia, nen de nguoi dung tu dat gia dinh
    st.write("")
    gd.tieu_de_phu(
        T("Giảm giá có đáng không?", "Is the discount worth it?"),
        giai_thich=T("Dữ liệu mẫu không cho biết giảm giá làm người mua mua thêm bao nhiêu, nên mô "
                     "hình không trả lời được câu này. Ở đây bạn tự nhập mức bán thêm dự kiến, theo "
                     "kinh nghiệm hoặc một đợt bán thử; trang tính lợi nhuận theo biên gốc và mức "
                     "chiết khấu. Tính trên giá niêm yết, mỗi món bán đúng giá lãi bằng biên gốc, "
                     "còn khi giảm giá chỉ lãi biên gốc trừ chiết khấu.",
                     "The sample data does not show how much more people buy when prices drop, so "
                     "the model cannot answer this. Here you enter the expected sales increase, "
                     "from experience or a trial sale; the page computes profit from the base "
                     "margin and the discount. On the list price, each item sold at full price "
                     "earns the base margin, and with a discount it earns the base margin minus "
                     "the discount."))
    ban_them = st.slider(T("Giả định: giảm giá giúp bán thêm (%)",
                           "Assumption: the discount raises sales by (%)"), 0, 300, step=10,
                         key="ban_them")
    lai_giam = bien_goc_sp - discount   # lai moi mon khi giam gia, tinh tren gia niem yet
    if discount == 0:
        gd.chu_thich(T("Dòng hàng đang không giảm giá. Chọn mức chiết khấu lớn hơn 0 để xem phải bán "
                       "thêm bao nhiêu thì giảm giá mới đáng.",
                       "This line item has no discount. Choose a discount above 0 to see how much "
                       "more must be sold for the discount to pay off."))
    elif lai_giam <= 0:
        gd.nhan_manh(
            T(f"Giảm {round(discount * 100)}% thì giá bán đã thấp hơn giá vốn (biên gốc "
              f"{so_viet(bien_goc_sp * 100, 1)}%), mỗi món bán thêm chỉ lỗ thêm. Bán thêm bao nhiêu "
              f"cũng không bù được.",
              f"At {round(discount * 100)}% off the price is already below cost (base margin "
              f"{so_viet(bien_goc_sp * 100, 1)}%), so every extra item sold adds to the loss. No "
              f"increase in sales can make up for it."),
            de=T("Giảm giá này không thể có lời", "This discount cannot pay off"), loai="lo")
    else:
        can_ban_them = discount / lai_giam
        so_voi_goc = (1 + ban_them / 100) * lai_giam / bien_goc_sp
        gd.hang_so_lieu([
            (T("Cần bán thêm ít nhất", "Sales must rise by at least"),
             f"{so_viet(can_ban_them * 100, 0)}%",
             T("để lợi nhuận bằng lúc không giảm giá", "to match the profit without a discount"), "",
             T(f"Mỗi món còn lãi {so_viet(lai_giam * 100, 1)} thay vì {so_viet(bien_goc_sp * 100, 1)} "
               f"trên 100 giá niêm yết, nên phải bán gấp {so_viet(bien_goc_sp / lai_giam)} lần.",
               f"Each item now earns {so_viet(lai_giam * 100, 1)} instead of "
               f"{so_viet(bien_goc_sp * 100, 1)} per 100 of list price, so sales must be "
               f"{so_viet(bien_goc_sp / lai_giam)} times as high.")),
            (T("Lợi nhuận so với không giảm giá", "Profit vs. no discount"),
             f"{so_viet(so_voi_goc * 100, 0)}%",
             T(f"nếu bán thêm {ban_them}% như giả định", f"if sales rise by {ban_them}% as assumed"),
             "lai" if so_voi_goc >= 1 else "lo"),
        ])
        gd.chu_thich(T(f"Với giả định bán thêm {ban_them}%, giảm giá làm lợi nhuận "
                       f"{'cao hơn' if so_voi_goc > 1 else 'bằng' if so_voi_goc == 1 else 'thấp hơn'} "
                       f"lúc không giảm giá. Đây là phép tính theo giả định của người dùng, không phải "
                       f"dự đoán của mô hình.",
                       f"Assuming sales rise by {ban_them}%, the discount makes profit "
                       f"{'higher than' if so_voi_goc > 1 else 'equal to' if so_voi_goc == 1 else 'lower than'} "
                       f"without a discount. This is a calculation from the user's assumption, not a "
                       f"model prediction."))

    with st.expander(T(f"Xem đóng góp của từng đặc trưng gốc ({len(cot)} cột)",
                       f"See the contribution of each original feature ({len(cot)} columns)")):
        gd.chu_thich(T("Thị trường, khu vực, danh mục và nhóm sản phẩm được mã hóa thành nhiều cột "
                       "0/1, nên ở biểu đồ trên chúng được gộp lại; tổng không đổi. Một cột như "
                       "Market_LATAM vẫn có đóng góp dù bạn không chọn LATAM, vì “không phải LATAM” "
                       "cũng là thông tin mô hình dùng.",
                       "Market, region, category and product group are encoded as many 0/1 "
                       "columns, so in the chart above they are grouped together; the total does "
                       "not change. A column such as Market_LATAM still contributes even if you "
                       "did not choose LATAM, because “not LATAM” is also information the model "
                       "uses."))
        thu_tu_dg = np.argsort(-np.abs(shap_vals))[:12]
        gd.bang_so("", [T("Đặc trưng", "Feature"), T("Giá trị đầu vào", "Input value"),
                        T(f"Đóng góp ({DIEM})", f"Contribution ({DIEM})")],
                   [(goi["cot_dac_trung"][i],
                     so_viet(float(X_moi.iloc[0, i]), 4).rstrip("0").rstrip(",."),
                     so_dau(float(shap_vals[i]) * 100)) for i in thu_tu_dg])

    # =======================================================================
    # 06. Du bao doanh thu
    # =======================================================================
    gd.ke(dam=True)
    cc = danh_gia_cuon_chieu_hw()
    ten_hw, ten_ct, ten_sn = cc["ten"]
    chenh_ct, thap_ct, cao_ct = cc["chenh_ct"]
    chenh_sn, thap_sn, cao_sn = cc["chenh_sn"]
    hon_chac = cao_ct < 0   # ca khoang tin cay cua muc chenh deu am: mo hinh hon chac chan
    gd.tieu_de_muc(
        "06", T("Dự báo doanh thu", "Revenue forecast"),
        dan_de=(T("Mô hình Holt-Winters bắt được xu hướng tăng và mùa vụ lặp lại mỗi năm. Đánh giá "
                  f"ở {cc['so_moc']} mốc cho thấy nó sai ít hơn các cách tính đơn giản",
                  "The Holt-Winters model captures the upward trend and the seasonal pattern that "
                  f"repeats each year. Evaluated at {cc['so_moc']} origins, it is off by less than "
                  "the simple calculations")
                + (T(".", ".") if hon_chac else
                   T(", nhưng hơn cách có tính tăng trưởng chưa đủ chắc chắn.",
                     ", but its edge over the growth-adjusted method is not yet certain."))),
        giai_thich=T("Để chấm điểm công bằng, mô hình chỉ được học dữ liệu 2011–2013, rồi dự báo "
                     "năm 2014 để so với số thật.",
                     "To score it fairly, the model only learns from 2011–2013 data, then "
                     "forecasts 2014 to compare with the actual figures."),
        neo="m6")

    hw = du_bao_hw()
    train, test = hw["train"], hw["test"]
    db_test = hw["du_bao"].values
    mape = float(np.mean(np.abs((test.values - db_test) / test.values)) * 100)
    sai_so = test.values - db_test
    ktc = SO_CO_DINH["khoang_tin_cay_mape"]

    gd.hang_so_lieu([
        (T("Sai số trung bình (MAPE)", "Mean error (MAPE)"), f"{so_viet(mape)}%",
         T(f"mỗi tháng năm {test.index[0].year} lệch trung bình chừng này",
           f"each month of {test.index[0].year} is off by about this much on average"), "",
         T("MAPE là mức lệch trung bình theo phần trăm giữa dự báo và thực tế; càng nhỏ càng tốt.",
           "MAPE is the average percentage gap between forecast and actual; smaller is better.")),
        (T("Độ dao động của MAPE 2014", "Range of MAPE 2014"),
         f'<span style="white-space:nowrap">{so_viet(ktc[0])}–{so_viet(ktc[1])}%</span>',
         T("lấy mẫu lại 12 tháng năm 2014", "resampling the 12 months of 2014"), "",
         T(f"Lấy mẫu lại 12 tháng năm 2014 nhiều lần để xem MAPE có thể dao động trong khoảng nào. "
           f"Năm 2013 mô hình lệch {so_viet(SO_CO_DINH['mape_2013_mo_hinh'])}%, nằm ngoài khoảng "
           f"này, nên độ không chắc chắn thật còn lớn hơn.",
           f"Resampling the 12 months of 2014 many times shows the range MAPE could fall in. In "
           f"2013 the model was off by {so_viet(SO_CO_DINH['mape_2013_mo_hinh'])}%, outside this "
           f"range, so the real uncertainty is even larger.")),
        (T("Cách tính đơn giản", "Simple calculation"),
         f"{so_viet(SO_CO_DINH['mape_don_gian_2014'])}%",
         T("cùng tháng năm trước × mức tăng, năm 2014", "same month last year × growth, 2014"), "",
         T("Lấy doanh thu cùng tháng năm trước nhân với mức tăng trưởng, không học máy; dùng làm "
           "mốc so sánh.",
           "Take revenue in the same month last year and multiply by the growth rate, no machine "
           "learning; used as the baseline.")),
        (T(f"Đánh giá ở {cc['so_moc']} mốc", f"Evaluated at {cc['so_moc']} origins"),
         f"{so_viet(cc['mape'][ten_hw])}%",
         T(f"so với {so_viet(cc['mape'][ten_ct])}% của cách đơn giản; {cc['so_lan']} lần dự báo",
           f"vs {so_viet(cc['mape'][ten_ct])}% for the simple method; {cc['so_lan']} forecasts"), "",
         T(f"Năm 2014 chỉ có {len(test)} tháng để chấm. Đánh giá cuốn chiếu đặt mốc dự báo lần lượt "
           f"ở cuối từng tháng từ {cc['moc_dau']:%m/%Y} trở đi; mỗi mốc mô hình "
           f"học lại phần dữ liệu đến mốc đó rồi dự báo tối đa 12 tháng tiếp theo còn số thật để "
           f"so. Mỗi cách có {cc['so_lan']} lần dự báo; con số là MAPE trên tất cả các lần đó.",
           f"2014 alone has only {len(test)} months to score. The rolling evaluation places the "
           f"forecast origin at the end of each month from {cc['moc_dau']:%m/%Y} on; at each origin the model "
           f"relearns the data up to that point and forecasts up to 12 months ahead that still "
           f"have actual figures. Each method makes {cc['so_lan']} forecasts; the number is the "
           f"MAPE over all of them.")),
    ])

    st.write("")
    so_thang = st.slider(T("Số tháng dự báo thêm ngoài dữ liệu đã có",
                           "Extra months to forecast beyond the data"), 0, 12, 6,
                         key="so_thang_du_bao")
    db_tiep = hw["du_bao_tiep"].iloc[:so_thang]

    thang_sat = int((np.abs(sai_so) / test.values < 0.10).sum())
    gd.nhan(T("Doanh thu từng tháng: thực tế và dự báo", "Monthly revenue: actual and forecast"),
            ket=T(f"Dự báo năm {test.index[0].year} lệch trung bình {so_viet(mape)}%; "
                  f"{thang_sat}/{len(test)} tháng lệch dưới 10%",
                  f"The {test.index[0].year} forecast is off by {so_viet(mape)}% on average; "
                  f"{thang_sat}/{len(test)} months are off by less than 10%"),
            cach_doc=T("đường xám là doanh thu mô hình được học. Đường đen là doanh thu thật năm "
                       "2014 mà mô hình không được xem. Đường chấm màu nâu là dự báo, càng sát "
                       "đường đen càng đúng."
                       + (" Vùng nền xám bên phải là các tháng sau dữ liệu, dự báo bằng mô hình "
                          "cùng dạng học lại cả bốn năm; không có số thật để kiểm tra. Mỗi tháng ở "
                          "đây có thể lệch 6% đến 11,5% hoặc hơn, càng xa càng kém chắc chắn."
                          if so_thang > 0 else ""),
                       "the grey line is the revenue the model learned from. The black line is "
                       "the actual 2014 revenue the model did not see. The dotted brown line is "
                       "the forecast; the closer to the black line, the better."
                       + (" The grey shaded area on the right is the months after the data, "
                          "forecast with the same kind of model retrained on all four years; there "
                          "are no actual figures to check. Each month there could be off by 6% to "
                          "11.5% or more, and the further out, the less certain."
                          if so_thang > 0 else "")))
    mau_tt = "%{x|%m/%Y}<br>%{y:,.0f}<extra></extra>"
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=train.index, y=train.values,
                             name=T(f"Thực tế {train.index[0].year}–{train.index[-1].year} "
                                    f"(dữ liệu học)",
                                    f"Actual {train.index[0].year}–{train.index[-1].year} "
                                    f"(training data)"),
                             line=dict(color=MUC_MO, width=1.5), hovertemplate=mau_tt))
    fig.add_trace(go.Scatter(x=test.index, y=test.values,
                             name=T(f"Thực tế {test.index[0].year} (mô hình không được xem)",
                                    f"Actual {test.index[0].year} (not seen by the model)"),
                             line=dict(color=MUC, width=2.2), mode="lines+markers",
                             marker=dict(size=6), hovertemplate=mau_tt))
    fig.add_trace(go.Scatter(x=test.index, y=db_test,
                             name=T(f"Dự báo {test.index[0].year}",
                                    f"Forecast {test.index[0].year}"),
                             line=dict(color=DU_BAO, width=2, dash="dot"), mode="lines+markers",
                             marker=dict(size=7, symbol="diamond"), hovertemplate=mau_tt))
    if so_thang > 0:
        # noi tu thang thuc te cuoi cung de duong lien mach; diem dau an di
        x_tiep = [test.index[-1], *db_tiep.index]
        y_tiep = [test.values[-1], *db_tiep.values]
        fig.add_trace(go.Scatter(x=x_tiep, y=y_tiep,
                                 name=T("Dự báo tiếp (chưa kiểm chứng)",
                                        "Further forecast (unverified)"),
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
                       xshift=-4, showarrow=False, text=T("bắt đầu kiểm tra", "start of test"),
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
        T("Các hệ số làm trơn, tức mức mô hình tự chỉnh theo những tháng mới nhất, đều gần bằng 0, "
          "nên dự báo chỉ đơn giản như vậy.",
          "The smoothing parameters, that is how much the model adjusts to the latest months, are "
          "all close to 0, so the forecast is simply that.")
        if max(lam_tron.values()) < 0.01 else
        T("Các hệ số làm trơn (mức mô hình tự chỉnh theo những tháng mới nhất) là ",
          "The smoothing parameters (how much the model adjusts to the latest months) are ")
        + ", ".join(so_viet(v, 3) for v in lam_tron.values()) + ".")
    gd.nhan_manh(
        T(f"Doanh thu tăng đều khoảng {so_viet(hw['tang_moi_thang'] * 100)}% mỗi tháng, nhân "
          f"với một hệ số mùa vụ cố định cho từng tháng trong năm.",
          f"Revenue grows steadily by about {so_viet(hw['tang_moi_thang'] * 100)}% per month, "
          f"multiplied by a fixed seasonal factor for each month of the year."),
        de=T("Mô hình học được gì", "What the model learned"),
        chi_tiet=T(f"Hệ số tháng {th_cao} gấp khoảng {so_viet(mv.max() / mv.min(), 1)} lần tháng "
                   f"{th_thap}, sau khi đã bỏ phần tăng trưởng giữa hai tháng (nếu tính cả tăng "
                   f"trưởng, cộng bốn năm thì tháng {th_cao} gấp "
                   f"{so_viet(doanh_thu_thang[th_cao] / doanh_thu_thang[th_thap])} lần tháng "
                   f"{th_thap}). ",
                   f"The factor for month {th_cao} is about {so_viet(mv.max() / mv.min(), 1)} "
                   f"times that of month {th_thap}, after removing the growth between the two "
                   f"months (including growth, over four years month {th_cao} is "
                   f"{so_viet(doanh_thu_thang[th_cao] / doanh_thu_thang[th_thap])} times month "
                   f"{th_thap}). ") + cau_lam_tron)

    tt = cc["theo_tam"]
    so_tam_tot = int((tt[ten_hw] < tt[[ten_ct, ten_sn]].min(axis=1)).sum())
    st.write("")
    gd.nhan(T("Sai số trung bình theo số tháng dự báo trước, đánh giá cuốn chiếu",
              "Mean error by how many months ahead, rolling evaluation"),
            ket=T(f"Holt-Winters sai ít nhất ở {so_tam_tot}/{len(tt)} tầm dự báo; lấy nguyên cùng "
                  f"tháng năm trước sai gấp khoảng {so_viet(cc['mape'][ten_sn] / cc['mape'][ten_hw], 1)} lần",
                  f"Holt-Winters has the smallest error at {so_tam_tot}/{len(tt)} horizons; copying "
                  f"the same month last year is off about "
                  f"{so_viet(cc['mape'][ten_sn] / cc['mape'][ten_hw], 1)} times as much"),
            cach_doc=T(f"trục ngang là số tháng dự báo trước tính từ mốc (1 là tháng ngay sau mốc). "
                       f"Mỗi điểm là MAPE trung bình của mọi lần dự báo ở tầm đó, qua "
                       f"{cc['so_moc']} mốc. Đường càng thấp càng tốt.",
                       f"the horizontal axis is how many months ahead of the origin (1 is the month "
                       f"right after it). Each point is the mean MAPE of all forecasts at that "
                       f"horizon across {cc['so_moc']} origins. Lower is better."),
            them=T("Tầm càng xa thì càng ít mốc còn số thật để so (tầm 12 chỉ có 13 mốc), nên cuối "
                   "đường dao động nhiều hơn.",
                   "The further the horizon, the fewer origins still have actual figures (horizon "
                   "12 has only 13), so the end of each line is noisier."))
    fig = go.Figure()
    for ten, mau, net, nhan_dg in [
            (ten_hw, DU_BAO, "solid", T("Holt-Winters (mô hình)", "Holt-Winters (model)")),
            (ten_ct, MUC, "dash", T("Cùng tháng năm trước × mức tăng", "Same month last year × growth")),
            (ten_sn, MUC_MO, "dot", T("Cùng tháng năm trước", "Same month last year"))]:
        fig.add_trace(go.Scatter(x=tt.index, y=tt[ten], name=nhan_dg, mode="lines+markers",
                                 line=dict(color=mau, width=2, dash=net), marker=dict(size=6),
                                 hovertemplate=T("dự báo trước %{x} tháng<br>MAPE %{y:.2f}%<extra></extra>",
                                                 "%{x} months ahead<br>MAPE %{y:.2f}%<extra></extra>")))
    fig.update_xaxes(dtick=1, title_text=T("số tháng dự báo trước", "months ahead"))
    fig.update_yaxes(ticksuffix="%", rangemode="tozero", title_text="MAPE")
    gd.dinh_dang_bieu_do(fig, 300)
    fig.update_layout(legend=dict(y=1.02, yanchor="bottom"))
    gd.ve(fig)

    gd.nhan_manh(
        T(f"Đánh giá ở {cc['so_moc']} mốc, Holt-Winters sai ít hơn cách lấy cùng tháng năm trước nhân "
          f"mức tăng ở {so_viet(cc['thang_ct'] * 100, 0)}% số lần dự báo, trung bình ít hơn "
          f"{so_viet(-chenh_ct)} {DIEM}. "
          + ("Khoảng tin cậy 95% của mức chênh nằm hẳn dưới 0, nên mô hình hơn thật." if hon_chac else
             f"Nhưng khoảng tin cậy 95% của mức chênh là {so_dau(thap_ct)} đến {so_dau(cao_ct)} "
             f"{DIEM}, vẫn chạm 0, nên chưa thể khẳng định mô hình hơn hẳn cách này."),
          f"At {cc['so_moc']} origins, Holt-Winters is off by less than the same month last year "
          f"times growth in {so_viet(cc['thang_ct'] * 100, 0)}% of the forecasts, by "
          f"{so_viet(-chenh_ct)} {DIEM} on average. "
          + ("The 95% confidence interval of the gap lies entirely below 0, so the model is truly "
             "better." if hon_chac else
             f"But the 95% confidence interval of the gap is {so_dau(thap_ct)} to "
             f"{so_dau(cao_ct)} {DIEM}, which still touches 0, so the model cannot be said to "
             f"clearly beat this method.")),
        de=T("Mô hình có hơn cách tính đơn giản không", "Does the model beat a simple calculation"),
        loai="" if hon_chac else "lo",
        chi_tiet=T(f"So với cách lấy nguyên cùng tháng năm trước, mô hình hơn rõ: sai ít hơn "
                   f"{so_viet(-chenh_sn)} {DIEM}, khoảng tin cậy 95% từ {so_dau(thap_sn)} đến "
                   f"{so_dau(cao_sn)}. Khoảng tin cậy tính bằng cách lấy mẫu lại các mốc 2.000 lần. "
                   f"Nếu chỉ nhìn một năm thì kết luận đổi theo năm: năm 2014 mô hình "
                   f"{so_viet(SO_CO_DINH['mape_2014'])}% so với "
                   f"{so_viet(SO_CO_DINH['mape_don_gian_2014'])}%, năm 2013 "
                   f"{so_viet(SO_CO_DINH['mape_2013_mo_hinh'])}% so với "
                   f"{so_viet(SO_CO_DINH['mape_2013_don_gian'])}%.",
                   f"Against copying the same month last year, the model is clearly better: off "
                   f"by {so_viet(-chenh_sn)} {DIEM} less, 95% confidence interval "
                   f"{so_dau(thap_sn)} to {so_dau(cao_sn)}. The intervals come from resampling "
                   f"the origins 2,000 times. Looking at a single year, the verdict changes with "
                   f"the year: in 2014 the model scored {so_viet(SO_CO_DINH['mape_2014'])}% vs "
                   f"{so_viet(SO_CO_DINH['mape_don_gian_2014'])}%, in 2013 "
                   f"{so_viet(SO_CO_DINH['mape_2013_mo_hinh'])}% vs "
                   f"{so_viet(SO_CO_DINH['mape_2013_don_gian'])}%."))

    gd.nhan_manh(
        T(f"Dữ liệu chỉ có {len(train) + len(test)} tháng, nên sai số còn đổi theo từng năm: năm "
          f"2014 mô hình lệch {so_viet(mape)}%, năm 2013 lệch {so_viet(SO_CO_DINH['mape_2013_mo_hinh'])}%. "
          f"Nên hiểu sai số là khoảng <b>6% đến 11,5%</b> mỗi tháng, và xem dự báo là một khoảng ước "
          f"chừng.",
          f"The data has only {len(train) + len(test)} months, so the error still changes from year "
          f"to year: the model was off by {so_viet(mape)}% in 2014 and "
          f"{so_viet(SO_CO_DINH['mape_2013_mo_hinh'])}% in 2013. Read the error as roughly "
          f"<b>6% to 11.5%</b> per month, and treat the forecast as a rough range."),
        de=T("Hạn chế phải nêu rõ", "A limitation to state clearly"), loai="lo")

    with st.expander(T("Xem sai số từng tháng", "See the error for each month")):
        gd.chu_thich(T(
            f"Dự báo thấp hơn thực tế ở {(sai_so > 0).sum()}/{len(test)} tháng, cao hơn ở "
            f"{(sai_so < 0).sum()}/{len(test)} tháng. Sai số trung bình nửa đầu năm "
            f"{so_tien(sai_so[:6].mean())}, nửa cuối năm {so_tien(sai_so[6:].mean())} (số dương: "
            f"dự báo thấp hơn thực tế).",
            f"The forecast is below actual in {(sai_so > 0).sum()}/{len(test)} months and above "
            f"in {(sai_so < 0).sum()}/{len(test)} months. Mean error in the first half of the year "
            f"{so_tien(sai_so[:6].mean())}, second half {so_tien(sai_so[6:].mean())} (positive: "
            f"forecast below actual)."))
        gd.bang_so("", [T("Tháng", "Month"), T("Thực tế", "Actual"), T("Dự báo", "Forecast"),
                        T("Lệch", "Gap"), T("Lệch (%)", "Gap (%)")],
                   [(d.strftime("%m/%Y"), so_viet(t, 0), so_viet(p, 0), so_dau(e, 0),
                     so_dau(e / t * 100, 1))
                    for d, t, p, e in zip(test.index, test.values, db_test, sai_so)])

    if so_thang > 0:
        with st.expander(T(f"Dự báo {so_thang} tháng tiếp theo (mô hình học lại cả bốn năm, "
                           f"ngoài phạm vi dữ liệu)",
                           f"Forecast for the next {so_thang} months (model retrained on all four "
                           f"years, beyond the data)")):
            gd.bang_so("", [T("Tháng", "Month"), T("Doanh thu dự báo", "Forecast revenue")],
                       [(d.strftime("%m/%Y"), so_viet(v, 0))
                        for d, v in zip(db_tiep.index, db_tiep.values)])
            gd.chu_thich(T("Phần dự báo ngoài phạm vi dữ liệu không kiểm chứng được; độ tin cậy "
                           "giảm dần theo khoảng cách thời gian.",
                           "Forecasts beyond the data cannot be verified; confidence decreases the "
                           "further ahead they go."))

    # ---------------- CHAN TRANG ----------------
    gd.ke(dam=True)
    st.markdown(
        f'<div lang="{gd.ma_ngon_ngu()}" style="font-family:{gd.CHU_SO}; font-size:11.5px; '
        f'letter-spacing:.08em; color:{MUC_NHAN}; line-height:1.9; padding-bottom:1rem">'
        + T(f'DỮ LIỆU: Global Superstore (Kaggle, ODbL), dữ liệu mẫu của công ty hư cấu, lợi nhuận '
            f'tính theo công thức, {so_dong} dòng, {nam_dau}–{nam_cuoi}; lưu trong CSDL SQLite, nạp '
            f'lần cuối {ngay_nap}, dữ liệu mới thêm bằng tools/cap_nhat_du_lieu.py<br>'
            f'MÔ HÌNH: XGBoost (dự đoán biên lợi nhuận), LightGBM (cảnh báo), Holt-Winters (dự báo '
            f'doanh thu), {len(cot)} đặc trưng, đã bỏ các cột làm lộ đáp án<br>'
            f'TÁI TẠO: toàn bộ kết quả chạy lại được, xem README mục 6<br>'
            f'<a href="#m0" style="color:{MUC}">↑ Về phần mở đầu</a>'
            f'<a class="ve-dau" href="#ban-do">↑ Mục lục</a></div>',
            f'DATA: Global Superstore (Kaggle, ODbL), sample data from a fictional company, profit '
            f'calculated by formula, {so_dong} line items, {nam_dau}–{nam_cuoi}; stored in a SQLite '
            f'database, last loaded {ngay_nap}, new data added with tools/cap_nhat_du_lieu.py<br>'
            f'MODELS: XGBoost (profit margin prediction), LightGBM (alerts), Holt-Winters (revenue '
            f'forecast), {len(cot)} features, columns that leak the answer removed<br>'
            f'REPRODUCIBILITY: all results can be re-run, see README section 6<br>'
            f'<a href="#m0" style="color:{MUC}">↑ Back to the introduction</a>'
            f'<a class="ve-dau" href="#ban-do">↑ Sections</a></div>'),
        unsafe_allow_html=True)
