"""Mau, chu va cac khoi giao dien dung chung cua dashboard.

Bo cuc doc tu tren xuong. Nen xam; chi o so lieu va bieu do dat tren the trang phang (vien
manh, goc bo nho, khong do bong), phan chu de tren nen va phan cach bang duong ke. Tieu de bieu
do la cau ket luan. Chi dung hai mau co nghia (xanh = lai, do = lo).

Co hai bang mau: sang (mac dinh) va toi. Bang mau duoc chon cho tung phien xem (dat_che_do), luu
theo luong chay cua phien, nen hai tab mo hai che do khac nhau khong lan mau cua nhau. Cac ten mau
(MUC, KE, LAI...) doc qua __getattr__ cua module, luon tra ve mau cua che do dang dung.
"""

from __future__ import annotations

import itertools
import json
import threading

import streamlit as st
import streamlit.components.v1 as components

# Hai bang mau. So trong ngoac la ty le tuong phan thap nhat tren moi nen cua cung bang mau
# (WCAG AA can >= 4,5:1 cho chu, >= 3:1 cho duong ve); kiem_tra_app.py do lai ca hai bang.
BANG_MAU_SANG = {
    "NEN": "#E3E6EA",        # nen trang (xam nhat)
    "GIAY": "#FFFFFF",       # nen the
    "RANH": "#F2F4F7",       # nen nhat ben trong the
    "DO_NHAT": "#FDF3F2",    # nen the canh bao
    "XANH_NHAT": "#F1F6FC",  # nen the tich cuc
    "VANG": "#FFE9A8",       # vang nhat (hien khong dung cho nhan manh)
    "MUC": "#12100E",        # chu chinh                                  (15,16:1)
    "MUC_PHU": "#45413B",    # chu phu, dan de                            ( 8,09:1)
    "MUC_NHAN": "#5B564D",   # nhan nho, chu thich                        ( 5,82:1)
    "MUC_MO": "#8B857C",     # cot so sanh, duong ke dam
    "KE": "#D3D8DE",         # vien the, duong ke manh
    "KE_XAM": "#C3C9D1",     # duong ke giua cac muc
    "KE_DAM": "#12100E",     # duong ke nhan manh
    "LAI": "#1B4F8C",        # gia tri duong                              ( 6,59:1)
    "LO": "#B3261E",         # gia tri am                                 ( 5,22:1)
    "TRUNG_TINH": "#8B857C",
    "DU_BAO": "#8C5A3C",     # duong du bao                               ( 4,60:1)
    "NEN_GIAI_THICH": "rgba(18, 16, 14, .93)",   # bong giai thich cua nut ?
    "VIEN_GIAI_THICH": "rgba(18, 16, 14, .93)",
    "CHU_GIAI_THICH": "#FFFFFF",
    "RE_CHUOT": "rgba(255, 255, 255, .55)",      # nen khi re chuot len lien ket muc luc
    "VUNG_NHAT": "rgba(18, 16, 14, .055)",       # vung to duoi duong doanh thu
    "VUNG_DU_BAO": "rgba(18, 16, 14, .06)",      # vung cac thang ngoai du lieu
}
BANG_MAU_TOI = {
    "NEN": "#15181C",
    "GIAY": "#1F2329",
    "RANH": "#2A2F36",
    "DO_NHAT": "#2E2121",
    "XANH_NHAT": "#1C2533",
    "VANG": "#3A3421",
    "MUC": "#ECEAE6",        #                                            (10,32:1)
    "MUC_PHU": "#C9C4BC",    #                                            ( 7,15:1)
    "MUC_NHAN": "#ADA79D",   #                                            ( 5,19:1)
    "MUC_MO": "#7C766D",
    "KE": "#353B43",
    "KE_XAM": "#434A54",
    "KE_DAM": "#ECEAE6",
    "LAI": "#7FB2EE",        #                                            ( 5,61:1)
    "LO": "#F2857A",         #                                            ( 4,97:1)
    "TRUNG_TINH": "#7C766D",
    "DU_BAO": "#D79F73",     #                                            ( 5,84:1)
    "NEN_GIAI_THICH": "rgba(44, 49, 57, .98)",
    "VIEN_GIAI_THICH": "#59616C",
    "CHU_GIAI_THICH": "#F4F2EF",
    "RE_CHUOT": "rgba(255, 255, 255, .06)",
    "VUNG_NHAT": "rgba(236, 234, 230, .07)",
    "VUNG_DU_BAO": "rgba(236, 234, 230, .07)",
}
_luong = threading.local()


def dat_che_do(toi: bool) -> None:
    """Chon bang mau cho phien dang chay. Goi o dau app, truoc khi lay ten mau."""
    _luong.bang = BANG_MAU_TOI if toi else BANG_MAU_SANG


def bang_mau() -> dict:
    """Bang mau cua phien dang chay (mac dinh la bang sang)."""
    return getattr(_luong, "bang", BANG_MAU_SANG)


def che_do_toi() -> bool:
    return bang_mau() is BANG_MAU_TOI


# Ngon ngu hien thi: tieng Viet (mac dinh) hoac tieng Anh. Luu theo luong chay cua phien giong
# bang mau, nen hai tab mo hai ngon ngu khac nhau khong lan chu cua nhau.
def dat_ngon_ngu(tieng_anh: bool) -> None:
    """Chon ngon ngu cho phien dang chay. Goi o dau app, truoc moi dong chu."""
    _luong.anh = bool(tieng_anh)


def tieng_anh() -> bool:
    return getattr(_luong, "anh", False)


def T(vi: str, en: str) -> str:
    """Chon chu theo ngon ngu dang dung: T("Doanh thu", "Revenue")."""
    return en if tieng_anh() else vi


def ma_ngon_ngu() -> str:
    """Gia tri thuoc tinh lang cua HTML."""
    return "en" if tieng_anh() else "vi"


def __getattr__(ten: str):
    # gd.MUC, from giao_dien import MUC... deu tra ve mau cua che do dang dung
    bang = bang_mau()
    if ten in bang:
        return bang[ten]
    raise AttributeError(f"module 'giao_dien' has no attribute {ten!r}")


CHU_DISPLAY = "'IBM Plex Serif', Georgia, serif"
CHU_THAN = "'IBM Plex Sans', system-ui, sans-serif"
CHU_SO = "'IBM Plex Mono', ui-monospace, monospace"


def nap_css() -> None:
    """Nap CSS, goi mot lan o dau app (sau dat_che_do)."""
    m = bang_mau()
    (NEN, GIAY, RANH, MUC, MUC_PHU, MUC_NHAN, KE, KE_XAM, KE_DAM, LAI, LO, NEN_GIAI_THICH,
     VIEN_GIAI_THICH, CHU_GIAI_THICH, RE_CHUOT) = (
        m[k] for k in ("NEN", "GIAY", "RANH", "MUC", "MUC_PHU", "MUC_NHAN", "KE", "KE_XAM", "KE_DAM",
                       "LAI", "LO", "NEN_GIAI_THICH", "VIEN_GIAI_THICH", "CHU_GIAI_THICH",
                       "RE_CHUOT"))
    st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600&family=IBM+Plex+Serif:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

/* ---------- Nen va khung chung ---------- */
[data-testid="stAppViewContainer"] {{ background: {GIAY}; }}
[data-testid="stHeader"] {{ background: transparent; height: 0; }}
/* An thanh cong cu "Deploy" cua Streamlit: nguoi xem khong can, va no lam ban
   anh chup man hinh. */
[data-testid="stToolbar"] {{ display: none; }}
/* Dai mau cau vong mac dinh cua Streamlit o mep tren - khong hop voi bo cuc bao chi */
[data-testid="stDecoration"] {{ display: none; }}
section[data-testid="stSidebar"] {{ display: none; }}
/* Khung noi dung cua Streamlit 1.41 la stMainBlockContainer */
[data-testid="stMainBlockContainer"] {{
    padding: 2.2rem 3.2rem 6rem 3.2rem;
    max-width: 1500px;
}}

/* ---------- Chu ---------- */
html, body, [data-testid="stAppViewContainer"] * {{
    font-family: {CHU_THAN};
    color: {MUC};
}}
p, li {{ font-size: 15.5px; line-height: 1.65; color: {MUC_PHU}; }}

/* So lieu luon dung chu don cach co be rong CO DINH, de cot so thang hang
   va khong bi nhay khi gia tri doi. */
.so, .so-lon, .so-vua {{
    font-family: {CHU_SO};
    font-variant-numeric: tabular-nums;
    font-feature-settings: "tnum" 1;
}}


/* ---------- Ranh muc luc ben trai ---------- */
/* Phai cho CHINH COT dinh, khong phai the <nav> ben trong.
   Ly do: Streamlit dat chieu cao cot bang chieu cao noi dung (~420px), nen mot
   phan tu sticky nam ben trong chi dinh duoc trong pham vi 420px do roi troi
   mat. Dat sticky len cot, kem align-self: flex-start de cot giu chieu cao tu
   nhien trong hang flex cao ~9700px - khi do no dinh suot chieu dai trang.
   Chi chon cot chua ranh, de cac cot ben trong cac muc khong bi dinh theo. */
[data-testid="stColumn"]:has(.ranh) {{
    position: sticky; top: 0; align-self: flex-start; z-index: 5;
    padding-top: .35rem; background: {GIAY};
}}
.ranh {{
    border-right: 1px solid {KE};
    padding-right: 1.4rem;
}}
.ranh-de {{
    font-family: {CHU_SO}; font-size: 10px; letter-spacing: .18em;
    text-transform: uppercase; color: {MUC_NHAN};
    padding-bottom: .5rem; margin-bottom: .9rem;
    border-bottom: 1px solid {KE};
}}
.ranh a {{
    display: block; text-decoration: none; padding: .48rem 0;
    border-bottom: 1px solid {RANH};
}}
.ranh a:hover {{ background: {RANH}; }}
.ranh-so {{
    font-family: {CHU_SO}; font-size: 11px; color: {MUC_NHAN};
    letter-spacing: .1em; display: block;
}}
.ranh-nhom {{
    font-family: {CHU_SO}; font-size: 9.5px; letter-spacing: .16em;
    text-transform: uppercase; color: {MUC_NHAN}; margin: .9rem 0 .1rem 0;
}}
.ranh-ten {{
    font-family: {CHU_DISPLAY}; font-size: 14px; font-weight: 500;
    color: {MUC}; line-height: 1.25; display: block;
}}
.ranh-tt {{
    margin-top: 1.1rem; padding-top: .8rem; border-top: 1px solid {KE};
    font-family: {CHU_SO}; font-size: 11.5px; line-height: 1.75; color: {MUC_NHAN};
}}

/* ---------- Tieu de muc ---------- */
.neo {{ scroll-margin-top: 1.2rem; }}
.muc-so {{
    font-family: {CHU_DISPLAY}; font-size: 46px; font-weight: 400;
    color: {KE}; line-height: 1; margin-bottom: -.15rem;
}}
.muc-ten {{
    font-family: {CHU_DISPLAY}; font-size: 30px; font-weight: 600;
    color: {MUC}; line-height: 1.15; letter-spacing: -.015em;
    margin: 0 0 .55rem 0;
}}
.muc-dande {{
    font-size: 16.5px; line-height: 1.62; color: {MUC_PHU};
    max-width: 62ch; margin-bottom: .2rem;
}}
.muc-dande b {{ color: {MUC}; font-weight: 600; }}
.muc-cau-hoi {{
    font-family: {CHU_DISPLAY}; font-size: 19px; line-height: 1.4; font-weight: 500;
    color: {MUC}; margin: 0 0 .45rem 0; max-width: 62ch;
}}
.nhan-cau-hoi, .nhan-muc-tieu {{
    font-family: {CHU_SO}; font-size: 10px; letter-spacing: .16em; text-transform: uppercase;
    color: {MUC_NHAN}; margin-right: .6rem; vertical-align: .15em;
}}
h3.muc-phu {{
    font-family: {CHU_DISPLAY}; font-size: 21px; font-weight: 600; color: {MUC};
    line-height: 1.25; margin: 1.8rem 0 .4rem 0; padding: 0;
}}
p.doan {{ font-size: 15.5px; line-height: 1.65; color: {MUC_PHU}; max-width: 72ch; margin: .5rem 0 .6rem 0; }}
p.doan b {{ color: {MUC}; font-weight: 600; }}
.cach-doc {{
    font-size: 14px; line-height: 1.55; color: {MUC_PHU}; margin-top: .3rem; max-width: 80ch;
}}
.cach-doc .nhan-cd {{
    font-family: {CHU_SO}; font-size: 11px; letter-spacing: .14em; text-transform: uppercase;
    color: {MUC_PHU}; margin-right: .45rem;
}}
/* chu chi danh cho trinh doc man hinh */
.an-di {{
    position: absolute !important; width: 1px; height: 1px; overflow: hidden;
    clip: rect(0 0 0 0); white-space: nowrap;
}}

/* ---------- Phan mo dau ---------- */
.mo-dau {{ border-bottom: 2px solid {MUC}; padding-bottom: 1rem; margin-bottom: .4rem; }}
.mo-dau-nhan {{
    font-family: {CHU_THAN}; font-size: 13px; letter-spacing: .02em; line-height: 1.55;
    color: {MUC_NHAN}; margin-bottom: .5rem;
}}
.mo-dau-goi-y {{ font-size: 14px; line-height: 1.55; color: {MUC_PHU}; margin: .6rem 0 0 0; }}
.mo-dau-goi-y a {{ color: {MUC} !important; text-decoration: underline; text-underline-offset: 2px; }}
.mo-dau h1.tieu-de-trang {{
    font-family: {CHU_DISPLAY}; font-size: 40px; font-weight: 600; line-height: 1.1;
    letter-spacing: -.02em; margin: 0 0 .6rem 0; padding: 0; color: {MUC};
}}
.mo-dau-dan {{ font-size: 17px; line-height: 1.6; color: {MUC_PHU}; max-width: 66ch; margin: 0; }}
.mo-dau-dan b {{ color: {MUC}; font-weight: 600; }}
h2.mo-dau-de {{
    font-family: {CHU_SO}; font-size: 11px; font-weight: 500; letter-spacing: .16em;
    text-transform: uppercase; color: {MUC_NHAN}; margin: 1.6rem 0 .6rem 0; padding: 0;
    line-height: 1.5;
}}
.luoi-khoi {{
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
    border-bottom: 1px solid {KE};
}}
.luoi-khoi .khoi {{ padding: .85rem 1.4rem .9rem 0; }}
.luoi-khoi .khoi + .khoi {{ padding-left: 1.4rem; border-left: 1px solid {KE}; }}
.luoi-khoi p {{ font-size: 15px; line-height: 1.6; margin: 0; max-width: 60ch; color: {MUC_PHU}; }}
.luoi-khoi p b {{ color: {MUC}; font-weight: 600; }}
ol.quy-trinh {{
    display: flex; list-style: none; margin: 0 !important; padding: 0 !important;
    border-top: 2px solid {MUC};
}}
ol.quy-trinh li {{
    flex: 1 1 0; position: relative; list-style: none; margin: 0; min-width: 0;
    padding: .8rem 1.3rem .9rem 0; border-right: 1px solid {KE}; font-size: 14px;
}}
ol.quy-trinh li + li {{ padding-left: 1.3rem; }}
ol.quy-trinh li:last-child {{ border-right: 0; }}
ol.quy-trinh li + li::before {{
    content: "\\2192"; content: "\\2192" / ""; position: absolute; left: -.55rem; top: .75rem;
    background: {GIAY}; font-family: {CHU_SO}; font-size: 15px; line-height: 1; color: {MUC};
}}
.qt-so {{
    display: block; font-family: {CHU_SO}; font-size: 10.5px; letter-spacing: .14em;
    text-transform: uppercase; color: {MUC_NHAN};
}}
.qt-ten {{
    display: block; font-family: {CHU_DISPLAY}; font-size: 19px; font-weight: 600;
    color: {MUC}; margin: .1rem 0 .3rem 0; line-height: 1.25;
}}
.qt-mo-ta {{ display: block; font-size: 14px; line-height: 1.5; color: {MUC_PHU}; }}
.qt-vi-du {{
    display: block; font-family: {CHU_SO}; font-size: 12px; line-height: 1.45;
    color: {MUC_NHAN}; margin-top: .45rem;
}}
ol.rut-ra {{
    list-style: none; margin: 0 !important; padding: 0 !important; display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0 2.4rem; counter-reset: rr;
}}
ol.rut-ra li {{
    counter-increment: rr; display: grid; grid-template-columns: 2.2rem 1fr; list-style: none;
    padding: .7rem 0; margin: 0; border-top: 1px solid {KE}; font-size: 15px; line-height: 1.55;
    color: {MUC_PHU};
}}
ol.rut-ra li::before {{
    content: counter(rr); font-family: {CHU_SO}; font-size: 22px; line-height: 1.1; color: {MUC_NHAN};
}}
ol.rut-ra li b {{ color: {MUC}; font-weight: 600; }}
a.rr-lk {{
    font-family: {CHU_SO}; font-size: 11.5px; color: {MUC_PHU} !important; white-space: nowrap;
    text-decoration: underline; text-underline-offset: 2px;
}}
.luoi-ban-do {{ display: grid; grid-template-columns: 7fr 5fr; gap: 0 2.8rem; }}
.ban-do-nhom {{
    font-family: {CHU_SO}; font-size: 10px; letter-spacing: .16em; text-transform: uppercase;
    color: {MUC_NHAN}; margin: .9rem 0 .2rem 0;
}}
.ban-do a {{
    display: grid; grid-template-columns: 2.4rem 1fr; text-decoration: none;
    padding: .45rem 0; border-top: 1px solid {KE};
}}
.ban-do a:hover {{ background: {RANH}; }}
.bd-so {{ font-family: {CHU_SO}; font-size: 12px; color: {MUC_NHAN}; padding-top: .2rem; }}
.bd-ten {{ display: block; font-family: {CHU_DISPLAY}; font-size: 16px; font-weight: 600; color: {MUC}; }}
.bd-cau-hoi {{ display: block; font-size: 14px; line-height: 1.45; color: {MUC_PHU}; }}
.the-tu-thu {{
    font-family: {CHU_THAN}; font-size: 13px; font-weight: 400; color: {MUC_NHAN};
    margin-left: .35rem; white-space: nowrap;
}}
dl.thuat-ngu {{ margin: 0; }}
dl.thuat-ngu dt {{ font-weight: 600; font-size: 14.5px; color: {MUC}; margin-top: .55rem; }}
dl.thuat-ngu dd {{ margin: 0; font-size: 14px; line-height: 1.5; color: {MUC_PHU}; }}

/* ---------- Duong ke ---------- */
.ke {{ border: 0; border-top: 1px solid {KE}; margin: 1.7rem 0 1.4rem 0; }}
.ke-dam {{ border: 0; border-top: 2px solid {KE_DAM}; margin: 2.6rem 0 1.2rem 0; }}

/* ---------- Hang so lieu (thay cho the KPI) ---------- */
.hang-so {{ display: flex; gap: 0; border-top: 1px solid {KE_DAM};
            border-bottom: 1px solid {KE}; }}
.o-so {{ flex: 1; padding: .9rem 1.2rem .95rem 0; border-right: 1px solid {KE}; }}
.o-so:last-child {{ border-right: 0; }}
.o-so + .o-so {{ padding-left: 1.2rem; }}
.o-nhan {{
    font-family: {CHU_THAN}; font-size: 12.5px; letter-spacing: .12em;
    text-transform: uppercase; color: {MUC_NHAN}; margin-bottom: .32rem;
}}
.o-gt {{
    font-family: {CHU_SO}; font-variant-numeric: tabular-nums;
    font-size: 27px; font-weight: 500; line-height: 1.05; color: {MUC};
}}
.o-gt.lo {{ color: {LO}; }}
.o-gt.lai {{ color: {LAI}; }}
.o-phu {{ font-size: 13.5px; color: {MUC_PHU}; margin-top: .28rem; line-height: 1.4; }}

/* ---------- Cau nhan manh (thay cho st.info/success/error) ---------- */
.nhan-manh {{
    border-left: 3px solid {MUC}; padding: .1rem 0 .1rem 1.15rem;
    margin: 1.15rem 0; font-size: 15.5px; line-height: 1.6; color: {MUC_PHU};
}}
.nhan-manh.lo {{ border-left-color: {LO}; }}
.nhan-manh.lai {{ border-left-color: {LAI}; }}
.nhan-manh b {{ color: {MUC}; font-weight: 600; }}
.nhan-manh .de {{
    display: block; font-family: {CHU_SO}; font-size: 10px; letter-spacing: .16em;
    text-transform: uppercase; color: {MUC_NHAN}; margin-bottom: .3rem;
}}

/* ---------- Cau ket luan co lon (dat dau moi muc) ---------- */
.ket-luan {{
    font-family: {CHU_DISPLAY}; font-size: 21px; font-weight: 500;
    line-height: 1.42; color: {MUC}; max-width: 64ch;
    border-top: 2px solid {MUC}; padding-top: .75rem; margin: .2rem 0 .1rem 0;
}}
.ket-luan .so-lon {{
    font-size: 25px; font-weight: 600; font-family: {CHU_DISPLAY};
    font-variant-numeric: lining-nums tabular-nums;
}}
.ket-luan .lo {{ color: {LO}; }}
.ket-luan .lai {{ color: {LAI}; }}

/* ---------- Nhan nho dung chung ---------- */
.nhan {{
    font-family: {CHU_THAN}; font-size: 12.5px; letter-spacing: .12em;
    text-transform: uppercase; color: {MUC_NHAN}; margin-bottom: .45rem;
}}
.chu-thich {{ font-size: 13.5px; color: {MUC_PHU}; line-height: 1.55; margin-top: .3rem; }}

/* ---------- Dieu khien nhap lieu: vuong, vien manh ---------- */
[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
[data-testid="stMultiSelect"] div[data-baseweb="select"] > div,
[data-testid="stNumberInput"] input {{
    background: {GIAY}; border: 1px solid {KE}; border-radius: 0 !important;
}}
[data-testid="stWidgetLabel"] p {{
    font-size: 12.5px !important; letter-spacing: .12em; text-transform: uppercase;
    color: {MUC_NHAN} !important; font-weight: 500;
}}
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {{
    background: {MUC} !important; border: 0 !important;
    width: 18px !important; height: 18px !important;
}}
/* bo do bong xoa mat vong tieu diem cua thanh truot, nen ve lai bang outline */
[data-testid="stSlider"] [role="slider"]:focus-visible {{
    outline: 2px solid {MUC} !important; outline-offset: 3px;
}}
[data-testid="stButton"] button {{ background: {GIAY}; border: 1px solid {MUC}; color: {MUC}; }}
[data-testid="stButton"] button:hover {{ background: {RANH}; }}
[data-testid="stButton"] button p {{ font-size: 14px; color: {MUC}; }}
/* nut vi du dang ap dung: nen muc, chu giay */
[data-testid="stButton"] button[data-testid="stBaseButton-primary"] {{
    background: {MUC} !important; border: 1px solid {MUC} !important;
}}
[data-testid="stButton"] button[data-testid="stBaseButton-primary"] p {{ color: {GIAY} !important; }}

/* ---------- Bang so nho (so sanh cach canh bao) ---------- */
table.bang-so {{
    border-collapse: collapse; width: 100%; max-width: 780px; margin: .5rem 0 .7rem 0;
    border: 0 !important; font-size: 14.5px;
}}
table.bang-so caption {{
    caption-side: top; text-align: left; font-size: 13.5px; color: {MUC_PHU};
    padding: 0 0 .4rem 0;
}}
table.bang-so th, table.bang-so td {{
    border: 0 !important; border-bottom: 1px solid {KE} !important; background: transparent !important;
    padding: .45rem .9rem .45rem 0; text-align: left; vertical-align: top;
}}
table.bang-so thead th {{
    font-size: 12.5px; font-weight: 500; letter-spacing: .08em; text-transform: uppercase;
    color: {MUC_NHAN}; border-bottom: 1px solid {KE_DAM} !important;
}}
table.bang-so thead th + th, table.bang-so td {{ text-align: right; }}
table.bang-so td {{ font-family: {CHU_SO}; font-variant-numeric: tabular-nums; color: {MUC}; }}
table.bang-so tbody th {{ font-weight: 400; color: {MUC}; }}
#ban-do {{ scroll-margin-top: 1.2rem; }}
.ve-dau {{ display: none; }}

/* ---------- Giao dien the phang ----------
   Nen xam lam diu mat. Chi o so lieu va bieu do nam tren the trang phang: vien manh 1px, goc bo
   4px, khong do bong. Phan chu (mo dau, cac buoc, ban do, ket luan) de tren nen va phan cach bang
   duong ke, tranh luoi the giong het nhau o khap noi. */
[data-testid="stAppViewContainer"] {{ background: {NEN}; }}
[data-testid="stColumn"]:has(.ranh) {{ background: {NEN}; }}
.ranh {{ border-right: 1px solid {KE_XAM}; }}
.ranh a {{ border-bottom-color: {KE}; }}
.ranh a:hover, .ban-do a:hover {{ background: {RE_CHUOT}; }}
/* Muc dang xem (lop dang-xem do theo_doi_muc_dang_xem them vao): khoi trang lan sang trai mot
   chut, co vach dam ben trai; chu giu nguyen cho nen khong bi xo dong khi doi muc */
.ranh a {{ transition: background .15s; }}
.ranh a.dang-xem, .ranh a.dang-xem:hover {{
    background: {GIAY}; box-shadow: inset 3px 0 0 {MUC};
    margin-left: -.75rem; padding-left: .75rem; border-bottom-color: transparent;
}}
.ranh a.dang-xem .ranh-so {{ color: {MUC}; }}
/* Iframe cao 0 chua script theo doi muc: dua ra khoi dong chay de khong tao khoang trong */
[data-testid="stElementContainer"]:has(> iframe[height="0"]) {{
    position: absolute; width: 0; height: 0; overflow: hidden;
}}
ol.quy-trinh li + li::before {{ background: {NEN}; }}
.ke-dam {{ border-top: 1px solid {KE_XAM}; margin: 2.6rem 0 1.4rem 0; }}
/* So muc: chu so don cach mau nhat dung ngay truoc ten muc, khong lam nhan rieng */
.muc-ten .muc-so {{
    font-family: {CHU_SO}; font-size: .6em; font-weight: 500; color: {MUC_NHAN};
    letter-spacing: .04em; margin-right: .6rem; vertical-align: .2em;
}}
/* Hang so lieu: moi o la mot the phang; chi o lai/lo co vach mau o mep tren */
.hang-so {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: .8rem;
    border: 0; margin: .4rem 0 .2rem 0;
}}
.o-so, .o-so + .o-so, .o-so:last-child {{
    background: {GIAY}; border: 1px solid {KE}; border-radius: 4px;
    padding: .85rem 1.1rem .95rem 1.1rem;
}}
.o-so.lai {{ box-shadow: inset 0 3px 0 {LAI}; }}
.o-so.lo {{ box-shadow: inset 0 3px 0 {LO}; }}
/* Cac the cung hang chia chung ba dong luoi (nhan, so, chu phu), nen nhan dai xuong dong
   o the nay thi con so o moi the van thang hang nhau */
.hang-so > .o-so {{
    position: relative; display: grid; grid-row: span 3; grid-template-rows: subgrid;
    row-gap: 0; align-content: start;
}}
/* Nut ? cua the so lieu nam o goc tren ben phai, khong chen vao dong nhan */
.o-so .o-nhan:has(.hoi-bao) {{ padding-right: 1.6rem; }}
.o-so .o-nhan .hoi-bao {{ position: absolute; top: .85rem; right: .85rem; margin: 0; }}
.o-nhan {{ font-weight: 600; }}
.o-gt {{ font-size: 30px; font-weight: 600; }}
/* Khoi nhan manh: nen trang, vach mau ben trai, goc vuong (kieu ghi chu cua bao) */
.nhan-manh {{ background: {GIAY}; border-left: 3px solid {MUC}; padding: .8rem 1.15rem; }}
.nhan-manh.lo {{ border-left-color: {LO}; }}
.nhan-manh.lai {{ border-left-color: {LAI}; }}
/* Lam noi con so va y chinh trong doan van: chi gach chan mau den, khong in dam, khong to nen
   (chon mot cach nhan manh duy nhat) */
.muc-dande b, .mo-dau-dan b, .nhan-manh b, p.doan b, .luoi-khoi p b, ol.rut-ra li b,
.cach-doc b, .chu-thich b {{
    font-weight: inherit; color: {MUC};
    text-decoration: underline; text-decoration-color: {MUC};
    text-decoration-thickness: 1.5px; text-underline-offset: 3px;
}}
/* Ten bieu do: cau ket luan o tren (doc la hieu bieu do noi gi), dong mo ta nho o duoi */
.nhan-bd {{ margin-bottom: .55rem; }}
.nhan-bd .ket-bd {{
    font-family: {CHU_DISPLAY}; font-size: 17px; font-weight: 600; line-height: 1.38;
    color: {MUC}; max-width: 62ch;
}}
.nhan-bd .nhan {{ margin: .2rem 0 0 0; }}
/* Hai bieu do dat canh nhau: chua san cho hai dong tieu de, de hai bieu do bat dau cung do cao */
@media (min-width: 901px) {{
    [data-testid="stHorizontalBlock"] [data-testid="stHorizontalBlock"] .ket-bd {{ min-height: 2.76em; }}
}}
/* Bieu do nam tren the. Le trong dat o khung st.container boc rieng bieu do (ham ve), khong
   dat tren chinh bieu do: Streamlit do be rong cua khung boc roi ve Plotly dung be rong do,
   nen le dat tren bieu do se day hinh lan ra ngoai mep phai cua the. */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]
    > [data-testid="stElementContainer"] > [data-testid="stFullScreenFrame"]
    > [data-testid="stPlotlyChart"]) {{
    background: {GIAY}; border: 1px solid {KE}; border-radius: 4px;
    padding: .75rem .85rem .4rem .85rem;
}}
[data-testid="stPlotlyChart"] .modebar-container {{ display: none !important; }}
table.bang-so {{ background: {GIAY}; border: 1px solid {KE} !important; }}
table.bang-so th:first-child, table.bang-so td:first-child {{ padding-left: .8rem; }}
[data-testid="stExpander"] details {{
    background: {GIAY}; border: 1px solid {KE} !important; border-radius: 4px;
}}
/* Streamlit dat overflow: hidden cho khung mo rong, lam bong giai thich gan day khung bi cat.
   Chi bo khi khung da mo xong: luc dang chay hieu ung mo/dong, Streamlit gan chieu cao truc
   tiep vao style, khi do van giu overflow: hidden de noi dung khong lo ra ngoai. */
[data-testid="stExpander"] details[open]:not([style*="height"]) {{ overflow: visible !important; }}
[data-testid="stDataFrame"] {{ background: {GIAY}; border-radius: 4px; }}
/* The mo hinh: dung de lam gi, khong dung de lam gi, hoc tren gi, so voi moc nao, gioi han */
.the-mo-hinh {{
    background: {GIAY}; border: 1px solid {KE}; border-radius: 4px;
    padding: .95rem 1.2rem 1rem 1.2rem; margin: 1.2rem 0 .6rem 0;
}}
.tmh-de {{
    font-family: {CHU_DISPLAY}; font-size: 19px; font-weight: 600; color: {MUC};
    line-height: 1.3; margin-bottom: .55rem;
}}
.the-mo-hinh table {{ border-collapse: collapse; width: 100%; border: 0 !important; margin: 0; }}
.the-mo-hinh th, .the-mo-hinh td {{
    border: 0 !important; border-top: 1px solid {KE} !important; background: transparent !important;
    padding: .5rem 1rem .5rem 0; text-align: left; vertical-align: top;
    font-size: 14.5px; line-height: 1.5;
}}
.the-mo-hinh thead th, .the-mo-hinh thead td {{
    border-top: 0 !important; font-family: {CHU_THAN}; font-size: 12.5px; font-weight: 600;
    letter-spacing: .12em; text-transform: uppercase; color: {MUC_NHAN};
}}
.the-mo-hinh tbody th {{ width: 16%; font-weight: 600; color: {MUC}; }}
.the-mo-hinh tbody td {{ width: 42%; color: {MUC_PHU}; }}
/* O nhap, nut: nen trang, goc bo nho */
[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
[data-testid="stMultiSelect"] div[data-baseweb="select"] > div {{
    background: {GIAY}; border-radius: 4px;
}}
[data-testid="stButton"] button {{ background: {GIAY}; border-radius: 4px; }}
/* Cac nam da chon o o loc: nen xanh chu trang (mac dinh nen toi chu toi, khong doc duoc) */
[data-baseweb="tag"] {{ background: {LAI} !important; border-radius: 3px !important; }}
[data-baseweb="tag"] span, [data-baseweb="tag"] [role="presentation"] {{ color: {GIAY} !important; }}
[data-baseweb="tag"] svg {{ fill: {GIAY} !important; color: {GIAY} !important; }}

/* ---------- Phan Streamlit tu ve: theo bang mau dang dung (sang hoac toi) ---------- */
.stApp, [data-testid="stApp"] {{ background: {NEN}; }}
[data-baseweb="select"] input {{ color: {MUC} !important; }}
[data-baseweb="select"] svg {{ fill: {MUC_NHAN} !important; color: {MUC_NHAN} !important; }}
[data-baseweb="popover"] ul, [data-baseweb="popover"] [role="listbox"],
[data-baseweb="popover"] [data-baseweb="menu"] {{
    background: {GIAY} !important; border: 1px solid {KE};
}}
[data-baseweb="popover"] li, [data-baseweb="popover"] li * {{ color: {MUC} !important; }}
[data-baseweb="popover"] li:hover, [data-baseweb="popover"] li[aria-selected="true"] {{
    background: {RANH} !important;
}}
[data-testid="stExpander"] summary:hover {{ background: {RANH}; }}
/* Thanh truot: phan da keo mac dinh to do (trung mau "lo"); chuyen ve xam trung tinh. Mau nam
   trong mot dai chuyen mau co ty le thay doi theo vi tri keo, nen dung bo loc thay vi to lai. */
[data-testid="stSlider"] div:has(> [role="slider"]) {{ filter: grayscale(1); }}
/* Cong tac giao dien toi: mac dinh Streamlit to do, trung mau "lo"; doi sang xanh khi bat */
[data-testid="stCheckbox"] label[data-baseweb="checkbox"] > div:first-child {{
    background: {KE_XAM} !important;
}}
[data-testid="stCheckbox"] label[data-baseweb="checkbox"]:has(input:checked) > div:first-child {{
    background: {LAI} !important;
}}
[data-testid="stCheckbox"] label[data-baseweb="checkbox"] > div:first-child > div {{
    background: #FFFFFF !important;
}}
/* Nut chon ngon ngu (radio ngang): vong tron theo bang mau dang dung, ca giao dien toi;
   o dang chon to mau xanh giong cong tac giao dien toi khi bat */
[data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child {{
    background: {GIAY} !important; border: 1.5px solid {MUC_NHAN} !important;
}}
/* o chua chon: cham ben trong mac dinh to toi kin vong tron, doi sang mau nen de thanh vong rong */
[data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child > div {{
    background: {GIAY} !important;
}}
[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) > div:first-child {{
    background: {LAI} !important; border-color: {LAI} !important;
}}
[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) > div:first-child > div {{
    background: #FFFFFF !important;
}}
[data-testid="stRadio"] label[data-baseweb="radio"] p {{ font-size: 14px; color: {MUC} !important; }}

/* ---------- Bang du lieu ---------- */
[data-testid="stDataFrame"] {{ border: 1px solid {KE}; }}
[data-testid="stDataFrame"] * {{ font-family: {CHU_SO} !important; font-size: 12.5px !important; }}

/* ---------- Tieu diem ban phim ro rang (yeu cau tro nang) ---------- */
a:focus-visible, button:focus-visible,
[data-baseweb="select"]:focus-within, input:focus-visible {{
    outline: 2px solid {MUC} !important; outline-offset: 2px;
}}

/* ---------- Nut ? tron va bong giai thich ----------
   Phan giai thich (cach doc bieu do, dinh nghia, ghi chu) khong in san tren trang ma nam
   trong bong mo khi re chuot, cham, hoac Tab toi nut ?. Trang gon, van du y khi can. */
.hoi-bao {{ position: relative; display: inline-block; vertical-align: .08em; margin-left: .4rem; }}
.hoi {{
    display: inline-flex; align-items: center; justify-content: center;
    width: 18px; height: 18px; border-radius: 50%; border: 1.5px solid {MUC_NHAN};
    background: {GIAY}; color: {MUC_NHAN} !important; font-family: {CHU_THAN};
    font-size: 11.5px; font-weight: 700; line-height: 1; letter-spacing: 0;
    text-transform: none; cursor: help; user-select: none;
}}
.hoi:hover, .hoi:focus {{ background: {MUC}; border-color: {MUC}; color: {GIAY} !important; }}
.bong-hoi {{
    position: absolute; z-index: 9999; top: calc(100% + 9px); left: -12px;
    width: max-content; max-width: min(340px, 86vw);
    background: {NEN_GIAI_THICH}; border: 1px solid {VIEN_GIAI_THICH};
    padding: .65rem .85rem; border-radius: 9px;
    box-shadow: 0 8px 24px rgba(16, 24, 40, .22);
    font-family: {CHU_THAN}; font-size: 13.5px; font-weight: 400; line-height: 1.55;
    letter-spacing: normal; text-transform: none; text-align: left; white-space: normal;
    opacity: 0; visibility: hidden; transition: opacity .12s ease; pointer-events: none;
    /* an han khoi bo cuc khi chua mo: bong dang an nam sat mep phai van lam trang rong ra, man
       hinh hep (khoang 1024px, may chieu) bi cuon ngang khi bam nut o goc tren */
    display: none;
}}
.bong-hoi::before {{
    content: ""; position: absolute; top: -6px; left: 15px;
    border: 6px solid transparent; border-top: 0; border-bottom-color: {VIEN_GIAI_THICH};
}}
.hoi-bao.phai .bong-hoi {{ left: auto; right: -12px; }}
.hoi-bao.phai .bong-hoi::before {{ left: auto; right: 15px; }}
.hoi-bao:hover .bong-hoi, .hoi:focus + .bong-hoi {{ opacity: 1; visibility: visible; display: block; }}
[data-testid="stAppViewContainer"] .bong-hoi,
[data-testid="stAppViewContainer"] .bong-hoi * {{ color: {CHU_GIAI_THICH} !important; }}
[data-testid="stAppViewContainer"] .bong-hoi b {{
    background: none !important; font-weight: inherit; padding: 0;
    text-decoration: underline; text-decoration-thickness: 1.5px; text-underline-offset: 3px;
}}
.bh-khoi {{ display: block; }}
.bh-khoi + .bh-khoi {{ margin-top: .5rem; }}
.bh-de {{
    display: block; font-family: {CHU_SO}; font-size: 10.5px; letter-spacing: .14em;
    text-transform: uppercase; opacity: .8; margin-bottom: .1rem;
}}
.cach-doc-gon {{ font-size: 12.5px; color: {MUC_NHAN}; margin-top: .35rem; }}
.cach-doc-gon .hoi-bao {{ margin: 0 .35rem 0 0; }}
/* Thuat ngu: moi tu la mot nhan nho, re chuot vao ? de doc nghia */
ul.thuat-ngu {{
    list-style: none; margin: .2rem 0 .7rem 0 !important; padding: 0 !important;
    display: flex; flex-wrap: wrap; gap: .5rem;
}}
ul.thuat-ngu li {{
    margin: 0; padding: .3rem .55rem .3rem .7rem; background: {GIAY}; border: 1px solid {KE};
    border-radius: 3px; font-size: 14px; line-height: 1.3; color: {MUC};
    display: inline-flex; align-items: center;
}}
ul.thuat-ngu .hoi-bao {{ margin-left: .35rem; }}

/* Danh sach cac muc chi can tren man hinh hep: man hinh rong da co ranh muc luc ben trai */
@media (min-width: 901px) {{
    .luoi-ban-do {{ grid-template-columns: 1fr; }}
    .luoi-ban-do > nav {{ display: none; }}
}}

/* ---------- Ton trong nguoi tat hieu ung chuyen dong ---------- */
@media (prefers-reduced-motion: reduce) {{
    * {{ animation: none !important; transition: none !important; }}
}}

/* ---------- Man hinh hep: ranh chuyen thanh thanh ngang ---------- */
@media (max-width: 900px) {{
    [data-testid="stMainBlockContainer"] {{ padding: 1.2rem 1.1rem 4rem 1.1rem; }}
    /* Ranh muc luc an di: ban do sau cau hoi o phan mo dau da co du lien ket */
    [data-testid="stColumn"]:has(.ranh) {{ display: none; }}
    [data-testid="stHorizontalBlock"]:has(.ranh) > [data-testid="stColumn"]:not(:has(.ranh)) {{
        width: 100% !important; flex: 1 1 100% !important; }}
    .luoi-khoi, ol.rut-ra, .luoi-ban-do {{ grid-template-columns: 1fr; }}
    .luoi-khoi .khoi {{ padding-right: 0; }}
    .luoi-khoi .khoi + .khoi {{ padding-left: 0; border-left: 0; border-top: 1px solid {KE}; }}
    ol.quy-trinh {{ flex-direction: column; }}
    ol.quy-trinh li {{ border-right: 0; border-bottom: 1px solid {KE};
                       padding: .7rem 0 .8rem 0 !important; }}
    ol.quy-trinh li:last-child {{ border-bottom: 0; }}
    ol.quy-trinh li + li::before {{ content: "\\2193"; content: "\\2193" / "";
                                    left: auto; right: 0; top: -.6rem; padding: 0 .3rem; }}
    .mo-dau h1.tieu-de-trang {{ font-size: 30px; }}
    .muc-cau-hoi {{ font-size: 17px; }}
    .cach-doc {{ font-size: 14.5px; }}
    .hang-so {{ flex-wrap: wrap; }}
    .o-gt {{ font-size: 22px; }}
    .o-nhan {{ min-height: 2.9em; line-height: 1.45; }}
    a.rr-lk {{ display: inline-block; padding: .5rem .4rem; margin: -.5rem 0; }}
    /* lien ket co dinh ve ban do muc luc, vi ranh da an */
    .ve-dau {{
        display: block; position: fixed; right: 12px; bottom: 12px; z-index: 10;
        background: {GIAY}; border: 1px solid {MUC}; padding: .6rem .85rem;
        font-size: 14px; text-decoration: none !important; color: {MUC} !important;
    }}
    .muc-ten {{ font-size: 24px; }}
    .the-mo-hinh thead {{ display: none; }}
    .the-mo-hinh tr, .the-mo-hinh tbody th, .the-mo-hinh tbody td {{ display: block; width: auto; }}
    .the-mo-hinh tbody th {{ padding-top: .7rem; }}
    .the-mo-hinh tbody td {{ border-top: 0 !important; padding: .1rem 0 .35rem 0; }}
    .the-mo-hinh tbody td::before {{ content: attr(data-cot) ": "; font-weight: 600; color: {MUC_NHAN}; }}
    /* Tren dien thoai, chu than va o nhap phai >= 16px: duoi 16px iOS se TU
       PHONG TO trang khi nguoi dung cham vao o nhap, lam vo bo cuc. */
    p, li {{ font-size: 16px; }}
    input, [data-baseweb="select"] {{ font-size: 16px !important; }}
    .o-nhan, .nhan, [data-testid="stWidgetLabel"] p {{ font-size: 13px !important; }}
    .o-phu, .chu-thich {{ font-size: 14px; }}
    /* bong giai thich hien thanh khung o day man hinh, khong bi tran ra ngoai */
    .bong-hoi, .hoi-bao.phai .bong-hoi {{
        position: fixed; left: 12px; right: 12px; top: auto; bottom: 16px;
        width: auto; max-width: none;
    }}
    .bong-hoi::before {{ display: none; }}
}}
</style>
""", unsafe_allow_html=True)


# Cac khoi dung lai
_so_hoi = itertools.count(1)


def hoi(noi_dung: str, phai: bool = False) -> str:
    """Nut ? tron. Re chuot, cham, hoac Tab toi nut thi hien bong giai thich noi_dung (HTML ngan).

    Tra ve chuoi HTML de gan vao nhan, tieu de, o so lieu. phai=True: bong mo sang trai,
    dung cho nut nam gan mep phai trang.
    """
    i = next(_so_hoi)
    return (f'<span class="hoi-bao{" phai" if phai else ""}">'
            f'<span class="hoi" tabindex="0" role="button" aria-label="{T("Giải thích", "Explanation")}" '
            f'aria-describedby="bh{i}">?</span>'
            f'<span class="bong-hoi" role="tooltip" id="bh{i}">{noi_dung}</span></span>')


def giai_thich(chung: str = "", cach_doc: str = "", them: str = "") -> str:
    """Gop noi dung mot bong giai thich: y chung, cach doc bieu do, dieu dang chu y."""
    phan = [f'<span class="bh-khoi">{chung}</span>' if chung else "",
            f'<span class="bh-khoi"><span class="bh-de">{T("Cách đọc", "How to read")}</span>'
            f'{cach_doc}</span>' if cach_doc else "",
            f'<span class="bh-khoi"><span class="bh-de">{T("Đáng chú ý", "Worth noting")}</span>'
            f'{them}</span>' if them else ""]
    return "".join(phan)


def _nut(noi_dung: str, phai: bool = False) -> str:
    return hoi(noi_dung, phai) if noi_dung else ""


def ranh_muc_luc(cac_muc: list[tuple[str, str, str]], chu_thich: str,
                 nhom: dict | None = None) -> None:
    """Ranh muc luc ben trai. cac_muc: danh sach (so, ten, ma_neo).

    nhom: {ma_neo: ten_nhom}, in ten nhom ngay truoc lien ket cua muc do.
    """
    nhom = nhom or {}
    lien_ket = "".join(
        (f'<div class="ranh-nhom">{nhom[neo]}</div>' if neo in nhom else "")
        + f'<a href="#{neo}"><span class="ranh-so">{so}</span>'
        f'<span class="ranh-ten">{ten}</span></a>'
        for so, ten, neo in cac_muc)
    st.markdown(
        f'<nav class="ranh" aria-label="{T("Mục lục", "Table of contents")}" lang="{ma_ngon_ngu()}">'
        f'<div class="ranh-de">{T("Nội dung", "Contents")}</div>{lien_ket}'
        f'<div class="ranh-tt">{chu_thich}</div></nav>',
        unsafe_allow_html=True)


# Doan script chay tren chinh trang: muc nao co tieu de da cuon qua 35% chieu cao man hinh thi la
# muc dang xem; lien ket cua muc do trong ranh muc luc duoc them lop dang-xem va aria-current.
# Kiem tra lai moi 0,5 giay vi moi lan Streamlit chay lai (doi ngon ngu, doi giao dien) ranh muc
# luc duoc ve lai va mat lop cu.
_MA_THEO_DOI_MUC = """
(function () {
  if (window.__theoDoiMuc) return;
  window.__theoDoiMuc = true;
  var d = document;
  function capNhat() {
    var lk = d.querySelectorAll("nav.ranh a[href^='#']");
    if (!lk.length) return;
    var nguong = window.innerHeight * 0.35, dang = lk[0];
    for (var i = 0; i < lk.length; i++) {
      var neo = d.getElementById(lk[i].getAttribute("href").slice(1));
      if (neo && neo.getBoundingClientRect().top <= nguong) dang = lk[i];
    }
    for (var j = 0; j < lk.length; j++) {
      var bat = lk[j] === dang;
      if (lk[j].classList.contains("dang-xem") === bat) continue;
      lk[j].classList.toggle("dang-xem", bat);
      if (bat) lk[j].setAttribute("aria-current", "location");
      else lk[j].removeAttribute("aria-current");
    }
  }
  // trinh duyet chi phat su kien cuon toi da mot lan moi khung hinh, nen goi thang capNhat
  d.addEventListener("scroll", capNhat, true);
  window.addEventListener("resize", capNhat);
  setInterval(capNhat, 500);
  capNhat();
})();
"""


def theo_doi_muc_dang_xem() -> None:
    """To sang muc dang xem trong ranh muc luc khi cuon trang.

    st.markdown khong chay <script>, nen dung components.html: mot iframe cao 0, cung nguon goc
    voi trang. Iframe chi gan doan script tren vao chinh trang roi thoi, nen script van chay khi
    Streamlit thay iframe sau mot lan chay lai; bien __theoDoiMuc giu cho script chi gan mot lan.
    """
    components.html(
        "<script>var P = window.parent;"
        "if (P && !P.__theoDoiMuc) { var s = P.document.createElement('script');"
        f"s.textContent = {json.dumps(_MA_THEO_DOI_MUC)}; P.document.head.appendChild(s); }}"
        "</script>",
        height=0)


def tieu_de_muc(so: str, ten: str, dan_de: str, neo: str, cau_hoi: str = "",
                giai_thich: str = "") -> None:
    """Tieu de mot muc: so muc, ten, cau hoi dan va doan tra loi ngan (kem nut ? neu co)."""
    dong_hoi = (f'<p class="muc-cau-hoi"><span class="nhan-cau-hoi">{T("Câu hỏi", "Question")}'
                f'</span>{cau_hoi}</p>' if cau_hoi else "")
    st.markdown(
        f'<div class="neo" id="{neo}"></div>'
        f'<h2 class="muc-ten"><span class="muc-so so" aria-hidden="true">{so}</span>'
        f'<span class="an-di">{T("Mục", "Section")} {so}. </span>{ten}</h2>'
        f'{dong_hoi}'
        f'<p class="muc-dande">{dan_de}{_nut(giai_thich)}</p>',
        unsafe_allow_html=True)


def hang_so_lieu(cac_o: list[tuple]) -> None:
    """Hang so lieu ngang. cac_o: danh sach (nhan, gia_tri, chu_thich_phu[, loai[, giai_thich]]).

    loai (tuy chon): "lo" to do, "lai" to xanh cho gia tri. giai_thich: noi dung nut ? o goc the.
    """
    def _o(c):
        loai = c[3] if len(c) > 3 else ""
        # nut ? nam o goc phai cua the nen bong luon mo sang trai, khong tran ra ngoai
        nut = _nut(c[4], phai=True) if len(c) > 4 else ""
        return (f'<div class="o-so {loai}"><div class="o-nhan">{c[0]}{nut}</div>'
                f'<div class="o-gt {loai}">{c[1]}</div><div class="o-phu">{c[2]}</div></div>')
    o = "".join(_o(c) for c in cac_o)
    st.markdown(f'<div class="hang-so">{o}</div>', unsafe_allow_html=True)


def ket_luan(noi_dung: str, giai_thich: str = "") -> None:
    """Cau ket luan dat o dau muc."""
    st.markdown(f'<p class="ket-luan">{noi_dung}{_nut(giai_thich)}</p>', unsafe_allow_html=True)


def nhan_manh(noi_dung: str, de: str = "", loai: str = "", chi_tiet: str = "") -> None:
    """Khoi nhan manh. loai: "" (trung tinh), "lo" (canh bao), "lai" (tich cuc).

    chi_tiet: phan giai thich dai, dat trong nut ? canh tieu de khoi.
    """
    nut = _nut(chi_tiet)
    nhan_de = f'<span class="de">{de}{nut}</span>' if de else ""
    st.markdown(f'<div class="nhan-manh {loai}">{nhan_de}{noi_dung}{"" if de else nut}</div>',
                unsafe_allow_html=True)


def nhan(chu: str, cach_doc: str = "", them: str = "", giai_thich: str = "",
         phai: bool = False, ket: str = "") -> None:
    """Nhan nho tren bieu do hoac khoi so lieu, kem nut ? chua cach doc va dieu dang chu y.

    ket: cau ket luan cua bieu do. Khi co, cau nay lam tieu de (kem nut ?), con chu thanh dong
    mo ta nho ben duoi, de nguoi xem doc tieu de la biet bieu do noi gi.
    """
    noi = globals()["giai_thich"](giai_thich, cach_doc, them)
    if ket:
        dong_mo_ta = f'<div class="nhan">{chu}</div>' if chu else ""
        st.markdown(f'<div class="nhan-bd"><div class="ket-bd">{ket}{_nut(noi, phai)}</div>'
                    f'{dong_mo_ta}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="nhan">{chu}{_nut(noi, phai)}</div>', unsafe_allow_html=True)


def the_mo_hinh(tieu_de: str, cac_cot: list[str], cac_hang: list[tuple[str, list[str]]],
                giai_thich: str = "") -> None:
    """The mo hinh (theo y tuong Model Cards): moi hang la mot cau hoi (dung de lam gi, hoc
    tren gi, so voi moc nao, gioi han...), moi cot la mot mo hinh. Tren dien thoai xep doc."""
    dau = "".join(f'<th scope="col">{c}</th>' for c in cac_cot)
    than = "".join(
        f'<tr><th scope="row">{h}</th>'
        + "".join(f'<td data-cot="{c}">{v}</td>' for c, v in zip(cac_cot, gt)) + "</tr>"
        for h, gt in cac_hang)
    st.markdown(
        f'<div class="the-mo-hinh" lang="{ma_ngon_ngu()}"><div class="tmh-de">{tieu_de}'
        f'{_nut(giai_thich)}</div>'
        f'<table><thead><tr><td></td>{dau}</tr></thead><tbody>{than}</tbody></table></div>',
        unsafe_allow_html=True)


def cau_shap(cac_yt: list[tuple[str, float]], don_vi: str, nguong: float = 0.05) -> str:
    """Cau ket luan cho bieu do SHAP: yeu to day len va keo xuong nhieu nhat.

    cac_yt: danh sach (ten yeu to, dong gop tinh bang diem %). Dong gop nho hon nguong coi
    nhu bang 0. Tra ve mot cau theo ngon ngu dang dung, chu dau viet hoa.
    """
    len_ = max(cac_yt, key=lambda t: t[1])
    xuong = min(cac_yt, key=lambda t: t[1])
    phan = []
    if len_[1] >= nguong:
        phan.append(T(f"{len_[0]} đẩy biên lên nhiều nhất ({so_dau(len_[1])} {don_vi})",
                      f"{len_[0]} pushes the margin up the most ({so_dau(len_[1])} {don_vi})"))
    if xuong[1] <= -nguong:
        phan.append(T(f"{xuong[0]} kéo xuống nhiều nhất ({so_dau(xuong[1])} {don_vi})",
                      f"{xuong[0]} pulls it down the most ({so_dau(xuong[1])} {don_vi})"))
    if not phan:
        return T("Không yếu tố nào làm dự đoán lệch đáng kể so với dòng hàng trung bình",
                 "No factor moves the prediction much away from the average line item")
    cau = ", ".join(phan)
    return cau[0].upper() + cau[1:]


def chu_thich(chu: str) -> None:
    st.markdown(f'<div class="chu-thich">{chu}</div>', unsafe_allow_html=True)


def ke(dam: bool = False) -> None:
    st.markdown(f'<hr class="{"ke-dam" if dam else "ke"}">', unsafe_allow_html=True)


def cach_doc(chu: str) -> None:
    """Huong dan cach doc bieu do dat duoi bieu do, gon lai thanh nut ? kem chu "Cách đọc"."""
    st.markdown(f'<div class="cach-doc-gon">{hoi(giai_thich(cach_doc=chu))}'
                f'{T("Cách đọc", "How to read")}</div>', unsafe_allow_html=True)


def doan(chu: str, giai_thich: str = "") -> None:
    """Doan giai thich thuong."""
    st.markdown(f'<p class="doan">{chu}{_nut(giai_thich)}</p>', unsafe_allow_html=True)


def tieu_de_phu(chu: str, giai_thich: str = "") -> None:
    """Tieu de nho ben trong mot muc."""
    st.markdown(f'<h3 class="muc-phu">{chu}{_nut(giai_thich)}</h3>', unsafe_allow_html=True)


# Phan mo dau: moi khoi la MOT chuoi HTML tren mot dong, khong dong trong, de bo
# phan tich markdown cua Streamlit khong cat ngang khoi.
def de_trang(nhan_tren: str, tieu_de: str, dan_de: str, neo: str, goi_y: str = "") -> None:
    """Dau trang: dong nhan nho, tieu de H1 duy nhat, cau tom tat va dong goi y cach doc."""
    dong_goi_y = f'<p class="mo-dau-goi-y">{goi_y}</p>' if goi_y else ""
    dong_nhan = f'<div class="mo-dau-nhan">{nhan_tren}</div>' if nhan_tren else ""
    st.markdown(
        f'<div class="neo" id="{neo}"></div>'
        f'<div class="mo-dau" lang="{ma_ngon_ngu()}">{dong_nhan}'
        f'<h1 class="tieu-de-trang">{tieu_de}</h1>'
        f'<p class="mo-dau-dan">{dan_de}</p>{dong_goi_y}</div>',
        unsafe_allow_html=True)


def khoi_chu(cac_khoi: list[tuple[str, str]]) -> None:
    """Cac khoi chu dat canh nhau. cac_khoi: danh sach (nhan, noi_dung_html)."""
    khoi = "".join(f'<div class="khoi"><div class="o-nhan">{n}</div><p>{c}</p></div>'
                   for n, c in cac_khoi)
    st.markdown(f'<div class="luoi-khoi" lang="{ma_ngon_ngu()}">{khoi}</div>',
                unsafe_allow_html=True)


def quy_trinh(tieu_de: str, cac_buoc: list[tuple[str, str, str]]) -> None:
    """So do cac buoc lam viec. cac_buoc: danh sach (ten, mo_ta, vi_du); mo_ta nam trong nut ?."""
    buoc = "".join(
        f'<li><span class="qt-so">{T("Bước", "Step")} {i}</span>'
        f'<span class="qt-ten">{ten}{hoi(mo_ta, phai=i > len(cac_buoc) - 2)}</span>'
        f'<span class="qt-vi-du">{vi_du}</span></li>'
        for i, (ten, mo_ta, vi_du) in enumerate(cac_buoc, start=1))
    st.markdown(f'<h2 class="mo-dau-de">{tieu_de}</h2><ol class="quy-trinh" '
                f'lang="{ma_ngon_ngu()}">{buoc}</ol>', unsafe_allow_html=True)


def diem_rut_ra(tieu_de: str, cac_y: list[tuple[str, str, str]]) -> None:
    """Cac ket luan chinh. cac_y: danh sach (noi_dung_html, nhan_lien_ket, ma_neo)."""
    y = "".join(f'<li><span>{nd} <a class="rr-lk" href="#{neo}">{nhan_lk}</a></span></li>'
                for nd, nhan_lk, neo in cac_y)
    st.markdown(f'<h2 class="mo-dau-de">{tieu_de}</h2><ol class="rut-ra" '
                f'lang="{ma_ngon_ngu()}">{y}</ol>', unsafe_allow_html=True)


def ban_do_va_thuat_ngu(tieu_de_bd: str, cac_nhom: list, tieu_de_tn: str,
                        cac_tu: list[tuple[str, str]]) -> None:
    """Danh sach cac muc va bang thuat ngu.

    cac_nhom: danh sach (ten_nhom, [(so, ten, ma_neo), ...]). Danh sach muc chi hien tren man
    hinh hep (ranh muc luc ben trai da an); tren man hinh rong, thuat ngu chiem ca hang.
    """
    ban_do = "".join(
        f'<div class="ban-do-nhom">{ten_nhom}</div><div class="ban-do">'
        + "".join(f'<a href="#{neo}"><span class="bd-so">{so}</span>'
                  f'<span class="bd-ten">{ten}</span></a>' for so, ten, neo in cac_muc)
        + '</div>'
        for ten_nhom, cac_muc in cac_nhom)
    tu = "".join(f'<li><span class="tn-ten">{t}</span>{hoi(g, phai=True)}</li>' for t, g in cac_tu)
    st.markdown(
        f'<div class="luoi-ban-do" lang="{ma_ngon_ngu()}">'
        f'<nav id="ban-do" aria-label="{T("Các mục của trang", "Page sections")}">'
        f'<h2 class="mo-dau-de">{tieu_de_bd}</h2>'
        f'{ban_do}</nav>'
        f'<div><h2 class="mo-dau-de">{tieu_de_tn}</h2><ul class="thuat-ngu">{tu}</ul></div></div>',
        unsafe_allow_html=True)


def bang_so(tieu_de: str, cac_cot: list[str], cac_hang: list[tuple], giai_thich: str = "") -> None:
    """Bang so nho: cot dau la ten hang, cac cot sau la so (can phai, chu don cach)."""
    dau = "".join(f'<th scope="col">{c}</th>' for c in cac_cot)
    than = "".join(
        f'<tr><th scope="row">{h[0]}</th>' + "".join(f'<td>{v}</td>' for v in h[1:]) + '</tr>'
        for h in cac_hang)
    st.markdown(
        f'<table class="bang-so" lang="{ma_ngon_ngu()}">'
        + (f'<caption>{tieu_de}{_nut(giai_thich)}</caption>' if tieu_de else "")
        + f'<thead><tr>{dau}</tr></thead><tbody>{than}</tbody></table>',
        unsafe_allow_html=True)


def ve(fig) -> None:
    """Dat bieu do Plotly len mot the trang.

    Bieu do nam trong st.container rieng: CSS dat le trong cho khung nay, Streamlit do be rong
    ben trong khung (da tru le) roi ve bieu do vua dung, khong lan ra ngoai mep the. Thanh cong
    cu Plotly duoc tat vi no che len cot so lieu; nut phong to cua Streamlit van con.
    """
    with st.container():
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def dinh_dang_bieu_do(fig, cao: int = 320, hien_luoi_doc: bool = False):
    """Dinh dang chung cho bieu do Plotly (luoi nhat, bo khung va nen)."""
    m = bang_mau()
    MUC, MUC_PHU, MUC_NHAN, KE, GIAY = m["MUC"], m["MUC_PHU"], m["MUC_NHAN"], m["KE"], m["GIAY"]
    fig.update_layout(
        height=cao,
        # le phai chua cho nhan so dat ngoai cot va nhan truc cuoi, nhat la o man hinh hep
        margin=dict(t=6, b=6, l=0, r=18),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, sans-serif", size=12.5, color=MUC_PHU),
        hoverlabel=dict(font_family="IBM Plex Mono, monospace", font_size=13,
                        font_color=GIAY, bgcolor=MUC, bordercolor=MUC),
        legend=dict(orientation="h", y=1.08, x=0, bgcolor="rgba(0,0,0,0)",
                    font=dict(size=12.5, color=MUC_PHU)),
        # dau thap phan va dau nghin: kieu Viet "1.234,5", kieu Anh "1,234.5"
        separators=".," if tieng_anh() else ",.",
    )
    fig.update_xaxes(showgrid=hien_luoi_doc, gridcolor=KE, gridwidth=1,
                     zeroline=False, showline=True, linecolor=KE, linewidth=1,
                     ticks="outside", tickcolor=KE, ticklen=4,
                     tickfont=dict(family="IBM Plex Mono, monospace", size=12,
                                   color=MUC_NHAN),
                     title_font=dict(size=12.5, color=MUC_NHAN))
    fig.update_yaxes(showgrid=True, gridcolor=KE, gridwidth=1,
                     zeroline=False, showline=False,
                     tickfont=dict(family="IBM Plex Mono, monospace", size=12,
                                   color=MUC_NHAN),
                     title_font=dict(size=12.5, color=MUC_NHAN))
    # nhan so ngoai cot duoc tran sang le phai thay vi bi cat o mep vung ve
    fig.update_traces(cliponaxis=False, selector=dict(type="bar"))
    return fig


def khoang_dem(gia_tri, ty_le: float = 0.22) -> list[float]:
    """Khoang truc chua cho cho nhan dat ngoai cot (Plotly khong tu noi rong)."""
    import numpy as _np
    v = _np.asarray(list(gia_tri), dtype=float)
    thap, cao = float(v.min()), float(v.max())
    bien = max(abs(thap), abs(cao)) * ty_le or 1.0
    return [min(thap, 0) - bien, max(cao, 0) + bien]


def so_tien(x: float) -> str:
    """Rut gon so tien theo ngon ngu dang dung: '12,64 tr' hoac '12.64M'."""
    if abs(x) >= 1_000_000:
        return so_viet(x / 1_000_000, 2) + T(" tr", "M")
    if abs(x) >= 1_000:
        return so_viet(x / 1_000, 1) + "K"
    return so_viet(x, 0)


def so_viet(x: float, chu_so: int = 2) -> str:
    """12345.678 -> '12.345,68' (kieu Viet Nam) hoac '12,345.68' (kieu Anh)."""
    chu = f"{x:,.{chu_so}f}"
    if tieng_anh():
        return chu
    return chu.replace(",", "@").replace(".", ",").replace("@", ".")


def so_dau(x: float, chu_so: int = 2) -> str:
    """So kem dau: 4.0 -> '+4,00', -3.3 -> '-3,30'. So bang 0 sau lam tron thi khong co dau."""
    chu = so_viet(x, chu_so)
    if chu.lstrip("-").strip("0,.") == "":
        return chu.lstrip("-")
    return ("+" if x > 0 else "") + chu
