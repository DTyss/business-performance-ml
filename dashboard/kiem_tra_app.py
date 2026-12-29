"""Kiem tra logic cua dashboard: ma hoa dac trung, hai mo hinh, bang mau.

Chay bang:
    python dashboard/kiem_tra_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

GOC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GOC))

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split

from src.config import DATA_PROCESSED, MODELS_DIR, RANDOM_STATE, TEST_SIZE
from src.features import (bien_goc_dong, chia_train_test, du_doan_cong_thuc,
                          tao_bang_bien_goc, tao_dac_trung_du_doan)
from src.checks import RaSoat


def _ham_tu_app(ma_app: str, cac_ten: list[str], moi_truong: dict) -> dict:
    """Lay dung ma nguon cac ham thuan trong app.py (bo decorator cache) de kiem tra
    duong tinh cua trang ma khong can chay Streamlit."""
    import ast
    nut = [n for n in ast.parse(ma_app).body
           if isinstance(n, ast.FunctionDef) and n.name in cac_ten]
    for n in nut:
        n.decorator_list = []
    ns = dict(moi_truong)
    exec(compile(ast.Module(body=nut, type_ignores=[]), "app.py", "exec"), ns)
    return {t: ns[t] for t in cac_ten}


def main() -> None:
    df = pd.read_csv(DATA_PROCESSED / "superstore_clean.csv",
                     parse_dates=["Order Date", "Ship Date"])
    goi = joblib.load(MODELS_DIR / "07_mo_hinh_cuoi_cung.joblib")
    mo_hinh, cot = goi["mo_hinh"], goi["cot_dac_trung"]

    idx_tr, idx_te = train_test_split(df.index, test_size=TEST_SIZE,
                                      random_state=RANDOM_STATE)
    bang_goc = tao_bang_bien_goc(df.loc[idx_tr])
    # san pham ban nhieu nhat cua tung nhom, de doi nhom la doi ca bien goc
    san_pham = df.groupby("Sub-Category")["Product Name"].agg(lambda s: s.mode().iloc[0])

    # ham tra bien goc va du bao cua chinh trang (lay tu app.py)
    ma_app = (GOC / "dashboard" / "app.py").read_text(encoding="utf-8")
    ham = _ham_tu_app(ma_app, ["bang_ten_thi_truong", "tra_bien_goc_dh", "du_bao_hw"],
                      {"pd": pd, "np": np, "bien_goc_dong": bien_goc_dong,
                       "nap_du_lieu": lambda: df})
    tra = ham["tra_bien_goc_dh"]
    bang_tt = ham["bang_ten_thi_truong"](df.loc[idx_tr])

    def ma_hoa_nhu_trang(dong: pd.DataFrame) -> pd.DataFrame:
        """Ma hoa nhu trang lam: khong co ma san pham, bien goc tra theo ten va thi truong."""
        dong = dong.drop(columns=["Product ID"], errors="ignore").reset_index(drop=True)
        X = tao_dac_trung_du_doan(dong, cot, bang_goc)
        X["Bien_goc_SP"] = [tra(r["Product Name"], r["Market"], r["Sub-Category"],
                                bang_goc, bang_tt)[0] for _, r in dong.iterrows()]
        return X

    rs = RaSoat(df, ten="Dashboard - kiem tra logic")

    # C1: nap mo hinh
    rs.bat_bien("Nạp được mô hình đã chọn ở notebook 07",
                goi["ten"].startswith("XGBoost"))
    rs.bat_bien("Số cột đặc trưng đúng bằng 39", len(cot) == 39)

    # C3: ma hoa luc du doan phai khop luc huan luyen. Dong hang tao DUNG cach trang tao
    # (bo ma san pham), roi so voi ma hoa luc huan luyen (tra bien goc theo ma san pham).
    X_tr, X_te, y_tr, y_te = chia_train_test(df)
    goc = df.loc[idx_te].reset_index(drop=True).head(300)
    X_moi = ma_hoa_nhu_trang(goc)
    X_cu = X_te.head(300)[cot].astype(float).reset_index(drop=True)
    cot_khac = [c for c in cot if c != "Bien_goc_SP"]
    lech_bg = np.abs(X_moi["Bien_goc_SP"].values - X_cu["Bien_goc_SP"].values)

    # cac cot khac trung hoan toan; bien goc lech duoi 0,005 o it nhat 80% dong
    rs.bat_bien("Mã hóa dự đoán khớp mã hóa huấn luyện (300 dòng)",
                float(np.abs(X_moi[cot_khac].values - X_cu[cot_khac].values).max()) == 0.0
                and (lech_bg < 0.005).mean() >= 0.8)
    # dong nao ma hoa trung nhau thi du doan phai trung nhau
    trung = lech_bg < 1e-12
    rs.bat_bien("Dự đoán từ 2 cách mã hóa giống nhau",
                trung.sum() >= 150
                and float(np.abs(mo_hinh.predict(X_moi[trung])
                                 - mo_hinh.predict(X_cu[trung])).max()) < 1e-6)

    # C4: dau vao phan loai phai lam thay doi ket qua
    def du_doan_thu(**kw):
        mac_dinh = {"Discount": 0.2, "Quantity": 3, "Category": "Furniture",
                    "Sub-Category": "Chairs", "Region": "East", "Market": "US"}
        mac_dinh.update(kw)
        mac_dinh.setdefault("Product Name", san_pham[mac_dinh["Sub-Category"]])
        X = tao_dac_trung_du_doan(pd.DataFrame([mac_dinh]), cot, bang_goc)
        return float(mo_hinh.predict(X)[0])

    ket_qua_danh_muc = {c: du_doan_thu(Category=c, **{"Sub-Category": s})
                        for c, s in [("Furniture", "Chairs"),
                                     ("Technology", "Phones"),
                                     ("Office Supplies", "Binders")]}
    rs.bat_bien("Đổi danh mục sản phẩm làm thay đổi dự đoán",
                len(set(round(v, 6) for v in ket_qua_danh_muc.values())) > 1)

    ket_qua_tt = {m: du_doan_thu(Market=m, Region=r)
                  for m, r in [("US", "East"), ("EU", "North"), ("APAC", "Oceania")]}
    rs.bat_bien("Đổi thị trường làm thay đổi dự đoán",
                len(set(round(v, 6) for v in ket_qua_tt.values())) > 1)

    ghe = df[df["Sub-Category"] == "Chairs"]["Product Name"].value_counts().index[:40]
    bien_ghe = pd.Series(bang_goc["ten"]).reindex(ghe).dropna()
    rs.bat_bien("Đổi sản phẩm có biên gốc khác nhau làm thay đổi dự đoán",
                abs(du_doan_thu(**{"Product Name": bien_ghe.idxmax()})
                    - du_doan_thu(**{"Product Name": bien_ghe.idxmin()})) > 0.01)

    # C4: quan he nghiep vu
    theo_ck = {d: du_doan_thu(Discount=d) for d in [0.0, 0.2, 0.5, 0.8]}
    gia_tri = list(theo_ck.values())
    rs.bat_bien("Chiết khấu tăng thì biên lợi nhuận dự báo giảm",
                all(gia_tri[i] > gia_tri[i+1] for i in range(len(gia_tri)-1)))
    rs.bat_bien("Chiết khấu 0% cho dự báo CÓ LÃI", theo_ck[0.0] > 0)
    rs.bat_bien("Chiết khấu 80% cho dự báo LỖ", theo_ck[0.8] < 0)

    # C1: SHAP thoa tinh cong
    import shap
    explainer = shap.TreeExplainer(mo_hinh)
    mau = X_moi.head(50)
    sv = explainer.shap_values(mau)
    lech = np.abs(mo_hinh.predict(mau) - (explainer.expected_value + sv.sum(axis=1)))
    # cau ket luan cua bieu do SHAP o muc 05 phai chon dung yeu to day len / keo xuong nhieu nhat
    import giao_dien as gd
    cau = gd.cau_shap([("biên gốc 48,0%", 21.04), ("chiết khấu 0%", 4.79),
                       ("nơi bán US", -0.4), ("số lượng 3", -0.02)], "điểm %")
    cau_nho = gd.cau_shap([("a", 0.01), ("b", -0.02)], "điểm %")
    rs.bat_bien("SHAP trong dashboard thỏa tính cộng; câu giải thích chọn đúng yếu tố lớn nhất",
                lech.max() < 1e-4
                and cau == ("Biên gốc 48,0% đẩy biên lên nhiều nhất (+21,04 điểm %), "
                            "nơi bán US kéo xuống nhiều nhất (-0,40 điểm %)")
                and cau_nho.startswith("Không yếu tố"))


    # mo hinh phan loai
    goi_pl = joblib.load(MODELS_DIR / "10_mo_hinh_phan_loai.joblib")
    mo_hinh_pl, cot_pl = goi_pl["mo_hinh"], goi_pl["cot_dac_trung"]
    nguong = float(goi_pl["nguong_canh_bao"])

    rs.bat_bien("Nạp được mô hình phân loại lãi/lỗ",
                goi_pl["bien_muc_tieu"] == "Is Profitable")
    rs.bat_bien("Hai mô hình dùng CHUNG tập đặc trưng", list(cot_pl) == list(cot))
    rs.bat_bien("Ngưỡng cảnh báo thấp hơn 0,5 (ưu tiên bắt đơn lỗ)", 0 < nguong < 0.5)

    def xac_suat_lo(**kw):
        mac_dinh = {"Discount": 0.2, "Quantity": 3, "Category": "Furniture",
                    "Sub-Category": "Chairs", "Region": "East", "Market": "US"}
        mac_dinh.update(kw)
        mac_dinh.setdefault("Product Name", san_pham[mac_dinh["Sub-Category"]])
        X = tao_dac_trung_du_doan(pd.DataFrame([mac_dinh]), cot_pl, bang_goc)
        return float(1 - mo_hinh_pl.predict_proba(X)[0, 1])

    theo_ck_pl = {d: xac_suat_lo(Discount=d) for d in [0.0, 0.2, 0.5, 0.8]}
    gt_pl = list(theo_ck_pl.values())
    rs.bat_bien("Chiết khấu tăng thì xác suất lỗ tăng",
                all(gt_pl[i] < gt_pl[i + 1] for i in range(len(gt_pl) - 1)))
    rs.bat_bien("Chiết khấu 0% KHÔNG bị cảnh báo", theo_ck_pl[0.0] < nguong)
    rs.bat_bien("Chiết khấu 80% BỊ cảnh báo", theo_ck_pl[0.8] >= nguong)
    rs.bat_bien("Đổi danh mục làm thay đổi xác suất lỗ",
                len({round(xac_suat_lo(Category=c, **{"Sub-Category": s}), 6)
                     for c, s in [("Furniture", "Chairs"), ("Technology", "Phones"),
                                  ("Office Supplies", "Binders")]}) > 1)

    # hai mo hinh phai dong y o hai dau cua dai chiet khau
    rs.bat_bien("Hai mô hình đồng ý ở mức chiết khấu 0% (đều nói có lãi)",
                du_doan_thu(Discount=0.0) > 0 and theo_ck_pl[0.0] < nguong)
    rs.bat_bien("Hai mô hình đồng ý ở mức chiết khấu 80% (đều nói lỗ)",
                du_doan_thu(Discount=0.8) < 0 and theo_ck_pl[0.8] >= nguong)

    print()
    print("Xác suất lỗ của mô hình cảnh báo theo mức chiết khấu:")
    for d, v in theo_ck_pl.items():
        print(f"  {d:>4.0%} chiết khấu → xác suất lỗ {v:>6.1%}"
              f"  {'(CẢNH BÁO)' if v >= nguong else '(an toàn)'}")

    # bang mau: do tuong phan WCAG
    import re
    sys.path.insert(0, str(GOC / "dashboard"))
    import giao_dien as gd

    ma_bieu_do = (GOC / "dashboard" / "app.py").read_text(encoding="utf-8")

    def do_sang_kenh(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    def do_sang(ma_mau: str) -> float:
        ma_mau = ma_mau.lstrip("#")
        kenh = [do_sang_kenh(int(ma_mau[i:i + 2], 16) / 255) for i in (0, 2, 4)]
        return 0.2126 * kenh[0] + 0.7152 * kenh[1] + 0.0722 * kenh[2]

    def tuong_phan(a: str, b: str) -> float:
        sa, sb = do_sang(a), do_sang(b)
        return (max(sa, sb) + 0.05) / (min(sa, sb) + 0.05)

    # mau chu phai dat it nhat 4.5:1 tren ca hai nen
    hai_bang = (gd.BANG_MAU_SANG, gd.BANG_MAU_TOI)
    for ten, khoa in [("Mực chính", "MUC"), ("Mực phụ", "MUC_PHU"), ("Mực nhãn", "MUC_NHAN"),
                      ("Màu lãi", "LAI"), ("Màu lỗ", "LO")]:
        thap_nhat = min(tuong_phan(b[khoa], b[nen]) for b in hai_bang
                        for nen in ("NEN", "GIAY", "RANH", "DO_NHAT", "XANH_NHAT", "VANG"))
        rs.bat_bien(f"Tương phản {ten} đạt chuẩn WCAG AA (≥ 4,5:1) trên mọi nền, cả giao diện "
                    f"sáng và tối", thap_nhat >= 4.5)

    # mau lai va mau lo phai khac nhau ro: do bang Delta E (CIE76) trong khong gian Lab,
    # vi ty le tuong phan chi xet do sang
    def khoang_cach_mau(a: str, b: str) -> float:
        def lab(ma):
            ma = ma.lstrip("#")
            r, g, b_ = [do_sang_kenh(int(ma[i:i + 2], 16) / 255) for i in (0, 2, 4)]
            X = r * 0.4124 + g * 0.3576 + b_ * 0.1805
            Y = r * 0.2126 + g * 0.7152 + b_ * 0.0722
            Z = r * 0.0193 + g * 0.1192 + b_ * 0.9505
            def f(v):
                return v ** (1 / 3) if v > 0.008856 else 7.787 * v + 16 / 116
            fx, fy, fz = f(X / 0.95047), f(Y / 1.0), f(Z / 1.08883)
            return (116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz))
        return sum((x - y) ** 2 for x, y in zip(lab(a), lab(b))) ** 0.5

    # Delta E >= 25 la phan biet ro
    rs.bat_bien("Màu lãi và màu lỗ đủ khác nhau để phân biệt bằng mắt (ΔE ≥ 25)",
                min(khoang_cach_mau(b["LAI"], b["LO"]) for b in hai_bang) >= 25)

    # khong dua vao rieng mau: so am/duong con co dau va vach 0
    rs.bat_bien("Không dựa vào riêng màu để phân biệt lãi/lỗ (có vạch 0 trên biểu đồ)",
                ma_bieu_do.count("add_vline(x=0") + ma_bieu_do.count("add_hline(y=0") >= 4)

    # CSS giao dien the: nen xam, o so lieu va bieu do la the trang, nam da chon doc duoc
    css = (GOC / "dashboard" / "giao_dien.py").read_text(encoding="utf-8")
    rs.bat_bien("CSS có nền xám; ô số liệu và biểu đồ là thẻ phẳng (viền mảnh, góc 4px, không đổ "
                "bóng, không viên thuốc)",
                "background: {NEN}" in css and ".o-so, .o-so + .o-so" in css
                and '[data-testid="stPlotlyChart"]' in css and "border-radius: 4px" in css
                and "BONG" not in css and "border-radius: 12px" not in css and "999px" not in css
                and '[data-baseweb="tag"]' in css)
    rs.bat_bien("CSS tôn trọng prefers-reduced-motion",
                "prefers-reduced-motion" in css)
    rs.bat_bien("CSS có tiêu điểm bàn phím rõ ràng", "focus-visible" in css)
    rs.bat_bien("CSS có bố cục cho màn hình hẹp", "@media (max-width: 900px)" in css)

    # ranh muc luc du 6 muc, moi muc co moc neo trong app
    ma_app = (GOC / "dashboard" / "app.py").read_text(encoding="utf-8")
    cac_neo = re.findall(r'"(m\d)"\)', ma_app)
    rs.bat_bien("Mỗi mục trong rãnh mục lục đều có neo tương ứng",
                {f"m{i}" for i in range(1, 7)} <= set(cac_neo))
    from src import csdl
    try:
        pd.testing.assert_frame_equal(csdl.doc(), df)
        csdl_giong = True
    except AssertionError:
        csdl_giong = False
    rs.bat_bien("Dashboard đọc dữ liệu từ CSDL SQLite, và CSDL giống hệt tệp dữ liệu sạch",
                "return csdl.doc()" in ma_app and "superstore_clean.csv" not in ma_app and csdl_giong)
    rs.bat_bien("Rãnh mục lục tô sáng mục đang xem khi cuộn trang",
                "gd.theo_doi_muc_dang_xem()" in ma_app and ".ranh a.dang-xem" in css
                and "aria-current" in css)

    kiem_tra_giao_dien_moi(rs, df, ma_app, gd, tuong_phan, goi, goi_pl, bang_goc,
                           idx_tr, idx_te, X_tr, X_te, y_tr, tra, bang_tt, ham,
                           ma_hoa_nhu_trang)
    print()
    print("Dự đoán theo mức chiết khấu (kiểm tra bằng mắt):")
    for d, v in theo_ck.items():
        print(f"  {d:>4.0%} chiết khấu → biên dự báo {v:+.4f}"
              f"  {'(có lãi)' if v > 0 else '(LỖ)'}")
    print()

    rs.bao_cao()


def _hang_so_app(ma_app: str) -> dict:
    """Doc cac hang so thuan (SO_CO_DINH, CAU_HOI, CAC_MUC, VI_DU...) cua app.py bang ast."""
    import ast
    hang = {}
    for nut in ast.parse(ma_app).body:
        if (isinstance(nut, ast.Assign) and len(nut.targets) == 1
                and isinstance(nut.targets[0], ast.Name)):
            try:
                hang[nut.targets[0].id] = ast.literal_eval(nut.value)
            except Exception:
                pass
    return hang


def _khop(co_dinh: float, tinh_lai: float, chu_so: int) -> bool:
    """So co dinh phai bang so tinh lai sau khi lam tron cung so chu so."""
    return abs(round(float(tinh_lai), chu_so) - co_dinh) < 1e-9


def kiem_tra_giao_dien_moi(rs, df, ma_app, gd, tuong_phan, goi, goi_pl, bang_goc,
                           idx_tr, idx_te, X_tr, X_te, y_tr, tra, bang_tt, ham,
                           ma_hoa_nhu_trang) -> None:
    """Phan mo dau, cau hoi va cach doc o moi muc, so co dinh, vi du o muc 05."""
    import re
    import warnings
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.model_selection import KFold, cross_val_predict
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    hang = _hang_so_app(ma_app)
    so = hang.get("SO_CO_DINH", {})
    mo_hinh, cot = goi["mo_hinh"], goi["cot_dac_trung"]
    mo_hinh_pl = goi_pl["mo_hinh"]

    # ---- cau truc trang ----
    rs.bat_bien("Phần mở đầu có neo m0 và đứng trước mục 01",
                0 <= ma_app.find('neo="m0"') < ma_app.find('neo="m1"'))
    rs.bat_bien("Rãnh mục lục có phần mở đầu và đủ sáu mục",
                [m[-1] for m in hang.get("CAC_MUC", [])] == [f"m{i}" for i in range(7)])
    rs.bat_bien("Mỗi mục 01–06 mở bằng câu kết quả, không in câu hỏi dẫn",
                "CAU_HOI" not in ma_app and "cau_hoi=" not in ma_app
                and ma_app.count("gd.tieu_de_muc(") == 6 and ma_app.count("dan_de=") >= 6)
    vi_tri = [ma_app.find(f'neo="m{i}"') for i in range(1, 7)] + [len(ma_app)]
    rs.bat_bien("Mỗi mục 01–06 có ít nhất một hướng dẫn Cách đọc (dòng riêng hoặc trong nút ?)",
                all(v >= 0 for v in vi_tri)
                and all(("gd.cach_doc(" in ma_app[vi_tri[i]:vi_tri[i + 1]]
                         or "cach_doc=" in ma_app[vi_tri[i]:vi_tri[i + 1]]) for i in range(6)))
    gach_dai = "\u2014"
    rs.bat_bien("Không có gạch dài trong mã dashboard",
                all(gach_dai not in (GOC / "dashboard" / f).read_text(encoding="utf-8")
                    for f in ("app.py", "giao_dien.py", "kiem_tra_app.py")))
    # cong cu chup anh tim o dieu khien theo chu dau nhan (ban tieng Viet, mac dinh), nen nhan
    # phai giu nguyen va chi mot thanh truot co nhan bat dau bang "Mức chiết khấu". Nhan co the
    # boc trong T("tieng Viet", "English").
    nhan_can = ["Chiều phân tích", "Danh mục", "Nhóm sản phẩm", "Thị trường", "Khu vực",
                "Mức chiết khấu (%)"]
    rs.bat_bien("Nhãn điều khiển giữ nguyên cho công cụ chụp ảnh",
                all(re.search(r'st\.(selectbox|slider)\(\s*(T\()?"' + re.escape(n) + '"', ma_app)
                    for n in nhan_can)
                and len(re.findall(r'st\.slider\(\s*(?:T\()?"Mức chiết khấu', ma_app)) == 1)
    rs.bat_bien("Màu đường dự báo đủ tương phản (≥ 3:1), cả giao diện sáng và tối",
                min(tuong_phan(b["DU_BAO"], b[nen]) for b in (gd.BANG_MAU_SANG, gd.BANG_MAU_TOI)
                    for nen in ("NEN", "GIAY", "RANH")) >= 3)
    # o so cua Streamlit sinh hai nut +/- khong co ten (loi tiep can nghiem trong)
    rs.bat_bien("Trang không dùng ô nhập số có nút +/- không tên (số lượng là thanh trượt)",
                "st.number_input(" not in ma_app
                and re.search(r'st\.slider\(\s*(T\()?"Số lượng"', ma_app) is not None)
    css = (GOC / "dashboard" / "giao_dien.py").read_text(encoding="utf-8")
    rs.bat_bien("CSS dùng đúng khung nội dung của Streamlit 1.41 và thanh trượt có viền tiêu điểm",
                "stMainBlockContainer" in css and "stAppViewBlockContainer" not in css
                and '[role="slider"]:focus-visible' in css)

    # ---- so co dinh trong app phai bang so tinh lai ----
    te = df.loc[idx_te]
    tr = df.loc[idx_tr]
    y_bien = te["Profit Margin"].values
    cong_thuc = du_doan_cong_thuc(te, bang_goc).values
    du_doan = mo_hinh.predict(X_te[cot])
    rs.bat_bien(f"Số cố định R² mô hình ({so.get('r2_mo_hinh')}) khớp mô hình đã lưu và tính lại",
                _khop(so.get("r2_mo_hinh", -1), goi["chi_so_test"]["R²"], 4)
                and _khop(so.get("r2_mo_hinh", -1), r2_score(y_bien, du_doan), 4))
    rs.bat_bien(f"Số cố định R² công thức kế toán ({so.get('r2_cong_thuc')}) khớp tính lại",
                _khop(so.get("r2_cong_thuc", -1), r2_score(y_bien, cong_thuc), 4))
    rs.bat_bien("Số cố định sai số trung bình của mô hình và công thức (điểm %) khớp tính lại",
                _khop(so.get("mae_mo_hinh", -1), mean_absolute_error(y_bien, du_doan) * 100, 2)
                and _khop(so.get("mae_cong_thuc", -1),
                          mean_absolute_error(y_bien, cong_thuc) * 100, 2))
    rs.bat_bien(f"Số cố định R² hồi quy tuyến tính ({so.get('r2_hoi_quy_tuyen_tinh')}) khớp tính lại",
                _khop(so.get("r2_hoi_quy_tuyen_tinh", -1),
                      r2_score(y_bien, LinearRegression().fit(X_tr, y_tr).predict(X_te)), 4))

    nhom = pd.cut(df["Discount"], [-0.001, 0, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0])
    bien_ln = df["Profit Margin"]
    tb_nhom = bien_ln.groupby(nhom, observed=True).transform("mean")
    eta2 = ((tb_nhom - bien_ln.mean()) ** 2).sum() / ((bien_ln - bien_ln.mean()) ** 2).sum()
    rs.bat_bien(f"Số cố định eta² của chiết khấu ({so.get('eta2_chiet_khau')}) khớp tính lại",
                _khop(so.get("eta2_chiet_khau", -1), eta2, 3))
    rs.bat_bien("Số cố định số đặc trưng bằng số cột của mô hình",
                so.get("so_dac_trung") == len(cot))

    # canh bao: mo hinh o hai nguong va quy tac chiet khau >= bien goc
    nguong = float(goi_pl["nguong_canh_bao"])
    lo = te["Is Profitable"].values == 0
    xs_lo = 1 - mo_hinh_pl.predict_proba(X_te[goi_pl["cot_dac_trung"]].astype(float))[:, 1]

    def dem(co):
        co = np.asarray(co, dtype=bool)
        return (co & lo).sum() / lo.sum(), int((~co & lo).sum()), int((co & ~lo).sum())

    bat_ng, sot_ng, nham_ng = dem(xs_lo >= nguong)
    _, sot_05, nham_05 = dem(xs_lo >= 0.5)
    bat_qt, sot_qt, nham_qt = dem(X_te["Discount"].values >= X_te["Bien_goc_SP"].values)
    rs.bat_bien(f"Số cố định ngưỡng cảnh báo ({so.get('nguong_canh_bao')}) khớp mô hình đã lưu",
                _khop(so.get("nguong_canh_bao", -1), nguong, 3))
    rs.bat_bien("Số cố định của mô hình cảnh báo ở ngưỡng đã chọn khớp tính lại",
                _khop(so.get("recall_canh_bao", -1), bat_ng, 3) and so.get("bo_sot_nguong") == sot_ng
                and so.get("bao_nham_nguong") == nham_ng)
    rs.bat_bien("Số cố định của mô hình cảnh báo ở ngưỡng 0,5 khớp tính lại",
                so.get("bo_sot_mo_hinh_05") == sot_05 and so.get("bao_nham_mo_hinh_05") == nham_05)
    rs.bat_bien("Số cố định của quy tắc chiết khấu ≥ biên gốc khớp tính lại",
                _khop(so.get("recall_quy_tac", -1), bat_qt, 4)
                and so.get("bo_sot_quy_tac") == sot_qt and so.get("bao_nham_quy_tac") == nham_qt)

    # quy tac noi them, chon tren tap train (bien goc ngoai mau trong X_tr) de bat >= 98%
    lo_tr = tr["Is Profitable"].values == 0
    ung_vien = []
    for noi in np.round(np.arange(-0.05, 0.1501, 0.0025), 4):
        co = X_tr["Discount"].values >= X_tr["Bien_goc_SP"].values - noi
        if (co & lo_tr).sum() / lo_tr.sum() >= goi_pl.get("muc_recall_toi_thieu", 0.98):
            ung_vien.append(((co & lo_tr).sum() / co.sum(), -noi, float(noi)))
    muc_noi = max(ung_vien)[2]
    _, sot_noi, nham_noi = dem(X_te["Discount"].values >= X_te["Bien_goc_SP"].values - muc_noi)
    rs.bat_bien("Số cố định báo nhầm của quy tắc nới để bắt khoảng 98% khớp tính lại",
                so.get("bao_nham_quy_tac_noi") == nham_noi)

    # ---- bien goc o muc 05: tra theo ten VA thi truong nhu ma san pham luc huan luyen ----
    bg_trang = np.array([tra(t, m, n, bang_goc, bang_tt)[0] for t, m, n in
                         zip(te["Product Name"], te["Market"], te["Sub-Category"])])
    mae_ct_trang = float(np.mean(np.abs(1 - (1 - bg_trang) / (1 - te["Discount"].values)
                                        - te["Profit Margin"].values)))
    rs.bat_bien("Biên gốc tra như trang (tên và thị trường) cho công thức sai không quá 0,016",
                mae_ct_trang <= 0.016)
    # mot san pham ban o nhieu thi truong voi bien goc khac nhau ro, chi thuoc mot nhom,
    # va co thi truong chua ban (de thu ca cach lui ve trung binh theo ten)
    m_tr = bien_goc_dong(tr)
    theo_tt = m_tr.groupby([tr["Product Name"], tr["Market"]]).mean()
    cac_tt = sorted(df["Market"].unique())
    tk = theo_tt.groupby(level=0).agg(["count", "min", "max"])
    mot_nhom = df.groupby("Product Name")["Sub-Category"].nunique() == 1
    so_dong_sp = tr["Product Name"].value_counts()
    ung_sp = [t for t in tk[(tk["count"] >= 2) & (tk["count"] < len(cac_tt))
                            & (tk["max"] - tk["min"] >= 0.05)].index if mot_nhom.get(t, False)]
    sp_tt = max(ung_sp, key=lambda t: (so_dong_sp[t], t))
    bg_sp = theo_tt[sp_tt]
    tt_cao, tt_thap = bg_sp.idxmax(), bg_sp.idxmin()
    tt_chua_ban = next(m for m in cac_tt if m not in bg_sp.index)
    nhom_sp = df.loc[df["Product Name"] == sp_tt, "Sub-Category"].iloc[0]
    dm_sp = df.loc[df["Product Name"] == sp_tt, "Category"].iloc[0]
    v_cao, v_thap, v_chua = (tra(sp_tt, m, nhom_sp, bang_goc, bang_tt)
                             for m in (tt_cao, tt_thap, tt_chua_ban))
    rs.bat_bien("Đổi thị trường làm đổi biên gốc khi sản phẩm bán ở nhiều thị trường",
                abs(v_cao[0] - bg_sp[tt_cao]) < 1e-12 and abs(v_thap[0] - bg_sp[tt_thap]) < 1e-12
                and v_cao[0] - v_thap[0] >= 0.05 and v_chua[1] == "ten")

    # SHAP: ty trong tong dong gop cua chiet khau va bien goc tren tap kiem tra
    import shap
    sv = np.abs(shap.TreeExplainer(mo_hinh).shap_values(X_te[cot].astype(float))).mean(axis=0)
    ty_trong = pd.Series(sv, index=cot) / sv.sum() * 100
    rs.bat_bien("Số cố định tỷ trọng SHAP của chiết khấu và biên gốc khớp tính lại",
                _khop(so.get("shap_chiet_khau", -1), ty_trong["Discount"], 1)
                and _khop(so.get("shap_bien_goc", -1), ty_trong["Bien_goc_SP"], 1))

    # qua khop do chi bang tap train (du doan ngoai mau): chi kiem duoc XGBoost vi mo hinh
    # LightGBM hoi quy khong duoc luu
    r2_hoc = r2_score(y_tr, mo_hinh.predict(X_tr[cot]))
    ngoai_mau = cross_val_predict(mo_hinh, X_tr[cot], y_tr, n_jobs=-1,
                                  cv=KFold(5, shuffle=True, random_state=RANDOM_STATE))
    rs.bat_bien("Số cố định quá khớp đo bằng tập huấn luyện của XGBoost khớp tính lại",
                _khop(so.get("qua_khop_sach", (-1,))[0], r2_hoc - r2_score(y_tr, ngoai_mau), 4))

    # du bao doanh thu: Holt-Winters tren log, cach don gian, khoang bootstrap
    chuoi = df.set_index("Order Date").resample("MS")["Sales"].sum()

    def hw(s, h):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.exp(ExponentialSmoothing(np.log(s), trend="add", seasonal="add",
                                               seasonal_periods=12).fit().forecast(h).values)

    def mape(a, b):
        return float(np.mean(np.abs((np.asarray(a) - np.asarray(b)) / np.asarray(a))) * 100)

    def don_gian(s):
        return s.iloc[-12:].values * (s.iloc[-12:].sum() / s.iloc[-24:-12].sum())

    tr14, te14 = chuoi[:"2013-12-01"], chuoi["2014-01-01":]
    tr13, te13 = chuoi[:"2012-12-01"], chuoi["2013-01-01":"2013-12-01"]
    db14 = hw(tr14, len(te14))
    rs.bat_bien(f"Số cố định MAPE 2014 ({so.get('mape_2014')}) khớp mô hình dự báo tính lại",
                _khop(so.get("mape_2014", -1), mape(te14, db14), 2))
    rs.bat_bien("Số cố định MAPE năm 2013 và của cách tính đơn giản khớp tính lại",
                _khop(so.get("mape_2013_mo_hinh", -1), mape(te13, hw(tr13, 12)), 2)
                and _khop(so.get("mape_don_gian_2014", -1), mape(te14, don_gian(tr14)), 2)
                and _khop(so.get("mape_2013_don_gian", -1), mape(te13, don_gian(tr13)), 2))
    mk = so.get("mape_khoang", (-1, -1))
    rs.bat_bien("Khoảng sai số dự báo ở phần mở đầu khớp MAPE hai năm đã làm tròn",
                round(mape(te14, db14)) == mk[0] and round(mape(te13, hw(tr13, 12)), 1) == mk[1])
    # du bao 2014 tu mo hinh hoc 2011-2013; cac thang sau tu mo hinh hoc lai ca 48 thang
    hw_trang = ham["du_bao_hw"]()
    db_tiep = hw(chuoi, 12)
    rs.bat_bien("Dự báo 2014 dùng mô hình học 2011–2013, dự báo tiếp dùng mô hình học lại cả bốn năm",
                np.max(np.abs(hw_trang["du_bao"].values / db14 - 1)) < 1e-9
                and np.max(np.abs(hw_trang["du_bao_tiep"].values / db_tiep - 1)) < 1e-9
                and hw_trang["du_bao_tiep"].index[0] == chuoi.index[-1] + pd.offsets.MonthBegin(1))
    rng = np.random.default_rng(RANDOM_STATE)
    sai = te14.values - db14
    lay_lai = []
    for _ in range(2000):
        i = rng.choice(len(te14), len(te14), replace=True)
        lay_lai.append(np.mean(np.abs(sai[i] / te14.values[i])) * 100)
    thap, cao = np.percentile(lay_lai, [2.5, 97.5])
    ktc = so.get("khoang_tin_cay_mape", (-1, -1))
    rs.bat_bien("Số cố định khoảng tin cậy 95% của MAPE khớp tính lại",
                _khop(ktc[0], thap, 2) and _khop(ktc[1], cao, 2))

    # ---- ba vi du o muc 05: hop le va cho dung ket luan da hua ----
    vi_du = hang.get("VI_DU", {})
    hua = [lambda b, c: b >= 0.05 and not c,       # vi du 1: co lai, khong canh bao
           lambda b, c: 0 < b < 0.05 and not c,    # vi du 2: lai mong, khong canh bao
           lambda b, c: b < 0 and c]               # vi du 3: lo, canh bao
    for (ten, gt), dieu_kien in zip(vi_du.items(), hua):
        sp = df[df["Product Name"] == gt["dh_san_pham"]]
        hop_le = (gt["dh_nhom"] in set(sp["Sub-Category"])
                  and gt["dh_danh_muc"] in set(df.loc[df["Sub-Category"] == gt["dh_nhom"], "Category"])
                  and gt["dh_khu_vuc"] in set(df.loc[df["Market"] == gt["dh_thi_truong"], "Region"]))
        dong = pd.DataFrame([{
            "Discount": gt["dh_chiet_khau"] / 100, "Quantity": gt["dh_so_luong"],
            "Category": gt["dh_danh_muc"], "Sub-Category": gt["dh_nhom"],
            "Region": gt["dh_khu_vuc"], "Market": gt["dh_thi_truong"],
            "Product Name": gt["dh_san_pham"]}])
        X = ma_hoa_nhu_trang(dong)
        b = float(mo_hinh.predict(X)[0])
        c = float(1 - mo_hinh_pl.predict_proba(X[goi_pl["cot_dac_trung"]])[0, 1]) >= nguong
        rs.bat_bien(f"{ten.split(':')[0]} ở mục 05 hợp lệ và cho đúng kết luận đã nêu",
                    hop_le and dieu_kien(b, c))
    rs.bat_bien("Mục 05 có đúng ba ví dụ và ví dụ mặc định nằm trong số đó",
                len(vi_du) == 3 and hang.get("VI_DU_MAC_DINH") in vi_du)

    # ---- chay that trang bang AppTest (chu hien ra, neo, vi du, doi danh muc) ----
    # muc tang moi thang doi chieu bang cach khac: hoi quy log doanh thu theo xu huong
    # va bien gia thang, trung voi Holt-Winters khi he so lam tron bang 0
    n = len(tr14)
    thang = np.array([d.month for d in tr14.index])
    A = np.column_stack([np.ones(n), np.arange(n)] + [(thang == k).astype(float) for k in range(2, 13)])
    he = np.linalg.lstsq(A, np.log(tr14.values), rcond=None)[0]
    tang = float(np.exp(he[1]) - 1)
    hieu_thang = np.r_[0.0, he[2:]]                       # thang 1 lam moc
    th_cao, th_thap = int(np.argmax(hieu_thang)) + 1, int(np.argmin(hieu_thang)) + 1
    ty_mua_vu = float(np.exp(hieu_thang.max() - hieu_thang.min()))
    theo_thang = chuoi.groupby(chuoi.index.month).sum()
    ty_tho = float(theo_thang[th_cao] / theo_thang[th_thap])
    import warnings
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    loi_hw, loi_ct = [], []
    for goc in range(24, len(chuoi)):
        h = min(12, len(chuoi) - goc)
        quakhu, thuc = chuoi.iloc[:goc], chuoi.iloc[goc:goc + h].values
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m_hw = ExponentialSmoothing(np.log(quakhu.values), trend="add", seasonal="add",
                                        seasonal_periods=12).fit()
        loi_hw += list(np.abs(thuc - np.exp(m_hw.forecast(h))) / thuc * 100)
        tang_nam = quakhu.values[-12:].sum() / quakhu.values[-24:-12].sum()
        loi_ct += list(np.abs(thuc - quakhu.values[-12:][:h] * tang_nam) / thuc * 100)
    so_moc_cc = len(chuoi) - 24
    # sai so 90% theo nhom chiet khau 0% (Vi du 1), tinh lai doc lap
    nhom_7 = pd.cut(te["Discount"], [-0.001, 0, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0])
    p90_0 = float(pd.Series(np.abs(du_doan - y_bien)).groupby(nhom_7.values, observed=True)
                  .quantile(0.9).iloc[0])
    bg_vd = tra("3M Organizer Strips", "US", "Binders", bang_goc, bang_tt)[0]
    try:
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(GOC / "dashboard" / "app.py"), default_timeout=240)
        at.run()
        # chay them mot phien o giao dien toi; xong dat lai bang mau sang cho luong kiem tra
        at_toi = AppTest.from_file(str(GOC / "dashboard" / "app.py"), default_timeout=240)
        at_toi.session_state["giao_dien_toi"] = True
        at_toi.run()
        gd.dat_che_do(False)
        css_sang = " ".join(m.value for m in at.markdown)
        css_toi = " ".join(m.value for m in at_toi.markdown)
        rs.bat_bien("Trang chạy không lỗi ở cả giao diện sáng và tối (AppTest)",
                    not at.exception and not at_toi.exception
                    and f"background: {gd.BANG_MAU_SANG['NEN']}" in css_sang
                    and f"background: {gd.BANG_MAU_TOI['NEN']}" in css_toi
                    and len(at_toi.get("plotly_chart")) == len(at.get("plotly_chart")) > 0)
        md = [m.value for m in at.markdown]
        # so khoi chu va bieu do o trang thai ban dau, de so voi ban tieng Anh
        so_khoi_viet = (len(at.markdown), len(at.get("plotly_chart")))
        toan_bo = "\n".join(md)
        thu_tu = [toan_bo.find(f'id="m{i}"') for i in range(7)]
        rs.bat_bien("Neo m0 đến m6 hiện ra đúng thứ tự trên trang",
                    all(v >= 0 for v in thu_tu) and thu_tu == sorted(thu_tu))
        # cau ket qua muc 02: so sanh chenh lech bien loi nhuan cua sau cach chia voi chiet khau
        chenh_lon = 0.0
        for c in ("Category", "Sub-Category", "Market", "Region", "Segment", "Ship Mode"):
            bc = df.groupby(c)[["Profit", "Sales"]].sum()
            b_c = bc["Profit"] / bc["Sales"] * 100
            chenh_lon = max(chenh_lon, float(b_c.max() - b_c.min()))
        bc = df.groupby(pd.cut(df["Discount"], [-0.001, 0, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0]),
                        observed=True)[["Profit", "Sales"]].sum()
        b_ck = (bc["Profit"] / bc["Sales"] * 100).values
        rs.bat_bien("Trang có đủ sáu câu kết quả đầu mục (số ở mục 02 khớp tính lại), không còn câu "
                    "hỏi dẫn hay câu chỉ dẫn thao tác",
                    toan_bo.count('class="muc-dande"') == 6 and 'class="muc-cau-hoi"' not in toan_bo
                    and f"chênh nhiều nhất {gd.so_viet(chenh_lon)} điểm %" in toan_bo
                    and f"chênh {gd.so_viet(b_ck[0] - b_ck[-1])} điểm %" in toan_bo
                    and not any(c in toan_bo for c in ("Rê chuột", "Kéo thanh", "Gợi ý:",
                                                       "Đang xem", "bấm một ví dụ", "Tự thử")))
        chu_khac = ([w.label for loai in ("selectbox", "slider", "multiselect", "number_input",
                                          "button", "expander") for w in at.get(loai)]
                    + [str(o) for w in at.selectbox for o in w.options]
                    + [e.proto.spec for e in at.get("plotly_chart")])
        rs.bat_bien("Không có gạch dài trong chữ hiển thị và biểu đồ",
                    all(gach_dai not in t for t in md + chu_khac))
        vd_dau = vi_du.get(hang.get("VI_DU_MAC_DINH"), {})
        rs.bat_bien("Mục 05 mở ra ở ví dụ mặc định",
                    at.session_state["dh_chiet_khau"] == vd_dau.get("dh_chiet_khau")
                    and at.session_state["dh_san_pham"] == vd_dau.get("dh_san_pham"))
        # sai so theo nhom chiet khau (bieu do moi o muc 04), tinh lai doc lap
        nhom_te = pd.cut(te["Discount"], [-0.001, 0, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0])
        ss_mh = (pd.Series(np.abs(du_doan - y_bien)).groupby(nhom_te.values, observed=True)
                 .mean() * 100)
        diem = "điểm %"
        rs.bat_bien("Số ở mục 04 và 06 trên trang khớp tính lại độc lập (kể cả sai số theo mức "
                    "chiết khấu và thẻ mô hình); mỗi biểu đồ có tiêu đề là câu kết luận",
                    f"{gd.so_viet(ss_mh.iloc[0])} {diem} khi không chiết khấu" in toan_bo
                    and f"{gd.so_viet(ss_mh.iloc[-1])} {diem} khi chiết khấu trên 50%" in toan_bo
                    and 'class="the-mo-hinh"' in toan_bo
                    and f"mô hình báo nhầm {nham_ng} dòng, quy tắc đơn giản {nham_noi} dòng"
                        in toan_bo
                    and toan_bo.count('class="ket-bd"') >= 10
                    and f"({sot_05} so với {sot_qt})" in toan_bo
                    and f"({nham_05} so với {nham_qt})" in toan_bo
                    and f"chỉ báo nhầm {nham_ng} dòng" in toan_bo
                    and f"phải báo nhầm {nham_noi} dòng" in toan_bo
                    and f"<td>{sot_noi}</td><td>{nham_noi}</td>" in toan_bo
                    and f"đoán bừa chỉ được khoảng {gd.so_viet(lo.mean() * 100, 1)}%" in toan_bo
                    and f"{gd.so_viet(tang * 100)}% mỗi tháng" in toan_bo
                    and f"Hệ số tháng {th_cao} gấp khoảng {gd.so_viet(ty_mua_vu, 1)} lần tháng "
                        f"{th_thap}" in toan_bo
                    and f"gấp {gd.so_viet(ty_tho)} lần tháng {th_thap}" in toan_bo)
        rs.bat_bien(f"Đánh giá cuốn chiếu ở mục 06 ({so_moc_cc} mốc, {len(loi_hw)} lần dự báo) khớp "
                    f"tính lại độc lập",
                    f"Đánh giá ở {so_moc_cc} mốc" in toan_bo
                    and f"{gd.so_viet(np.mean(loi_hw))}%" in toan_bo
                    and f"so với {gd.so_viet(np.mean(loi_ct))}% của cách đơn giản; {len(loi_hw)} lần "
                        f"dự báo" in toan_bo)
        rs.bat_bien("Mục 05 nêu khoảng sai số theo nhóm chiết khấu (khớp tính lại) và khung giảm giá "
                    "có đáng không; trang ghi ngày nạp CSDL",
                    f"Ở nhóm chiết khấu 0%, 90% dòng kiểm tra có biên dự đoán lệch biên thật không quá "
                    f"{gd.so_viet(p90_0 * 100)} điểm" in toan_bo
                    and "Dòng hàng đang không giảm giá" in toan_bo
                    and "CSDL SQLite, nạp lần cuối" in toan_bo)
        rs.bat_bien("Trang không dùng lời khen quá mức cho học máy",
                    not any(c in toan_bo for c in ("giúp rõ", "rõ nhất", "thông minh")))
        # nut ? : moi nut tro (aria-describedby) toi dung mot bong giai thich co that tren trang
        ma_nut = re.findall(r'class="hoi"[^>]*aria-describedby="(bh\d+)"', toan_bo)
        ma_bong = re.findall(r'class="bong-hoi" role="tooltip" id="(bh\d+)"', toan_bo)
        rs.bat_bien("Thuật ngữ có R², mốc so sánh, bỏ sót, báo nhầm, quá khớp; mọi nút ? có bóng "
                    "giải thích đi kèm",
                    all(f'<span class="tn-ten">{t}</span>' in toan_bo for t in
                        ("R²", "Mốc so sánh", "Bỏ sót, báo nhầm", "Quá khớp"))
                    and len(ma_nut) >= 30 and sorted(ma_nut) == sorted(ma_bong)
                    and len(set(ma_nut)) == len(ma_nut))
        rs.bat_bien("Nút ví dụ đang áp dụng được tô đậm",
                    [b.proto.type for b in at.button] == ["primary", "secondary", "secondary"])
        at.button(key="vd_2").click().run()
        can_vd2 = 0.45 / (bg_vd - 0.45) * 100
        rs.bat_bien(f"Ví dụ 2 (giảm 45%, biên gốc {gd.so_viet(bg_vd * 100, 1)}%): khung giảm giá báo cần "
                    f"bán thêm ít nhất {gd.so_viet(can_vd2, 0)}%",
                    not at.exception and any("Cần bán thêm ít nhất" in m.value
                                             and f">{gd.so_viet(can_vd2, 0)}%<" in m.value
                                             for m in at.markdown))
        at.button(key="vd_3").click().run()
        rs.bat_bien("Ví dụ 3 (giảm 60%, quá biên gốc): khung giảm giá báo không thể có lời",
                    not at.exception and any("Giảm giá này không thể có lời" in m.value
                                             for m in at.markdown))
        rs.bat_bien("Bấm Ví dụ 3 thì trang báo CẦN XEM LẠI",
                    not at.exception and any("CẦN XEM LẠI" in m.value for m in at.markdown)
                    and [b.proto.type for b in at.button] == ["secondary", "secondary", "primary"])
        at.selectbox(key="dh_danh_muc").set_value("Furniture").run()
        nhom_noi_that = set(df.loc[df["Category"] == "Furniture", "Sub-Category"])
        rs.bat_bien("Đổi danh mục sang Furniture không lỗi, nhóm sản phẩm tự đổi theo",
                    not at.exception and at.session_state["dh_nhom"] in nhom_noi_that)

        # doi thi truong tren trang: bien goc hien ra phai doi theo va dung bang tinh lai
        def bien_goc_hien():
            for m in at.markdown:
                if "Biên gốc của sản phẩm" in m.value and "o-gt" in m.value:
                    return re.search(r'class="o-gt[^"]*">([^<]+)<', m.value).group(1)
            return None

        for k, v in (("dh_danh_muc", dm_sp), ("dh_nhom", nhom_sp), ("dh_san_pham", sp_tt)):
            at.selectbox(key=k).set_value(v).run()
        hien = {}
        for m in (tt_cao, tt_thap, tt_chua_ban):
            at.selectbox(key="dh_thi_truong").set_value(m).run()
            hien[m] = (bien_goc_hien(), any(f"chưa bán ở thị trường {m}" in x.value
                                            for x in at.markdown))
        rs.bat_bien("Đổi thị trường trên trang làm đổi biên gốc hiện ra, đúng bằng tính lại",
                    not at.exception
                    and hien[tt_cao][0] == f"{gd.so_viet(bg_sp[tt_cao] * 100, 1)}%"
                    and hien[tt_thap][0] == f"{gd.so_viet(bg_sp[tt_thap] * 100, 1)}%"
                    and hien[tt_cao][0] != hien[tt_thap][0]
                    and hien[tt_chua_ban][1] and not hien[tt_cao][1])
        kiem_tra_tieng_anh(rs, gd, so_khoi_viet)
    except Exception as e:
        rs.bat_bien(f"Chạy được trang bằng AppTest ({type(e).__name__}: {str(e)[:60]})", False)


def kiem_tra_tieng_anh(rs, gd, so_khoi_viet: tuple) -> None:
    """Chay trang o ban tieng Anh: khong loi, du bieu do, khong sot chu tieng Viet, so viet kieu Anh.

    so_khoi_viet: (so khoi chu, so bieu do) cua ban tieng Viet o trang thai ban dau.
    """
    import html
    import re
    from streamlit.testing.v1 import AppTest

    # chu cai co dau cua tieng Viet; chu tieng Anh va ten san pham trong du lieu khong co
    chu_viet = re.compile("[àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]",
                          re.IGNORECASE)

    def chu_hien(s: str) -> str:
        s = re.sub(r"<style>.*?</style>", " ", s, flags=re.S)
        return html.unescape(re.sub(r"<[^>]+>", " ", s))

    at = AppTest.from_file(str(GOC / "dashboard" / "app.py"), default_timeout=240)
    at.session_state["ngon_ngu"] = "English"
    at.run()
    md = [m.value for m in at.markdown]
    nhan = [w.label for loai in ("selectbox", "slider", "multiselect", "button", "expander",
                                 "toggle", "radio") for w in at.get(loai)]
    lua_chon = [str(o) for w in at.selectbox for o in w.options]
    bieu_do = [e.proto.spec for e in at.get("plotly_chart")]
    sot = [t for t in [chu_hien(x) for x in md] + nhan + lua_chon + bieu_do if chu_viet.search(t)]
    toan_bo = "\n".join(md)
    rs.bat_bien("Bản tiếng Anh chạy không lỗi, đủ biểu đồ và khối chữ như bản tiếng Việt",
                not at.exception
                and len(bieu_do) == so_khoi_viet[1] > 0
                and len(md) == so_khoi_viet[0]
                and toan_bo.count('class="muc-dande"') == 6
                and 'lang="en"' in toan_bo and 'lang="vi"' not in toan_bo)
    rs.bat_bien(f"Bản tiếng Anh không sót chữ tiếng Việt (chữ, nhãn, biểu đồ; {len(sot)} chỗ sót)",
                not sot)
    # so viet kieu Anh: dau cham thap phan, dau phay hang nghin, va dinh dang truc bieu do
    so_dong = f"{len(pd.read_csv(DATA_PROCESSED / 'superstore_clean.csv', usecols=[0])):,}"
    rs.bat_bien("Bản tiếng Anh viết số kiểu Anh (51,290 và 0.9829), trục biểu đồ dùng dấu chấm thập "
                "phân",
                f"{so_dong} line items" in toan_bo and "R²\u00a0=\u00a00.9829" in toan_bo
                and all('"separators":".,"' in b.replace(" ", "") for b in bieu_do))
    # bam Vi du 3 o ban tieng Anh: canh bao bang tieng Anh
    at.button(key="vd_3").click().run()
    rs.bat_bien("Bản tiếng Anh: bấm Ví dụ 3 thì trang báo NEEDS REVIEW",
                not at.exception and any("NEEDS REVIEW" in m.value for m in at.markdown))
    # doi lai tieng Viet trong cung phien: chu tieng Viet tro lai
    at.radio(key="ngon_ngu").set_value("Tiếng Việt").run()
    rs.bat_bien("Đổi lại Tiếng Việt trong cùng phiên thì trang hiện lại tiếng Việt",
                not at.exception and any("CẦN XEM LẠI" in m.value for m in at.markdown))
    gd.dat_ngon_ngu(False)


if __name__ == "__main__":
    main()
