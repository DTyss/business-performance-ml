"""Kiem thu cong cu cap nhat du lieu (tools/cap_nhat_du_lieu.py) bang mot kich ban co dap an.

Kich ban chay trong thu muc tam, khong dong vao CSDL va mo hinh cua project:
    1. khoi tao CSDL chi voi du lieu 2011-2013
    2. nhap bon tep cua bon quy nam 2014 (dang tep goc, chua lam sach) qua thu muc cho
    3. CSDL luc nay phai giong het du lieu sach day du (so theo Row ID)
    4. huan luyen lai hai mo hinh tren CSDL da cap nhat (ban sao mo hinh trong thu muc tam)
    5. gui lai tep quy 1: moi dong phai bi nhan la trung, khong them dong nao
    6. nhap mot tep 10 dong moi, trong do 3 dong sai (doanh thu am, chiet khau > 100%, ngay giao
       truoc ngay dat): 7 dong duoc them, 3 dong bi loai va ghi ra bi_loai/

Chay:  python tools/thu_cap_nhat.py
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

GOC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GOC))
sys.path.insert(0, str(GOC / "tools"))
sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd  # noqa: E402

from cap_nhat_du_lieu import huan_luyen_lai, nhap_tep  # noqa: E402
from src import csdl  # noqa: E402
from src.config import DATA_PROCESSED, DATA_RAW, MODELS_DIR  # noqa: E402
from src.lam_sach import doc_tep_tho  # noqa: E402


def main() -> int:
    tam = Path(tempfile.mkdtemp(prefix="thu_cap_nhat_"))
    ket_qua, dat = [], []
    try:
        duong_dan = tam / "thu.db"
        thu_muc = tam / "moi"
        thu_muc.mkdir()
        sach = pd.read_csv(DATA_PROCESSED / "superstore_clean.csv", parse_dates=["Order Date", "Ship Date"])
        dau = sach[sach["Order Date"] < "2014-01-01"]
        csdl.tao_moi(dau, "kich ban thu: du lieu 2011-2013", duong_dan)
        ket_qua.append(("Khởi tạo với dữ liệu 2011 – 2013", len(dau), len(dau), 0, 0, len(dau)))

        tho = doc_tep_tho(DATA_RAW / "Global_Superstore2.csv")
        ngay = pd.to_datetime(tho["Order Date"], format="%d-%m-%Y")
        for q in range(1, 5):
            phan = tho[(ngay.dt.year == 2014) & (ngay.dt.quarter == q)]
            tep = thu_muc / f"ban_hang_2014_Q{q}.csv"
            phan.to_csv(tep, index=False, encoding="utf-8")
            kq = nhap_tep(tep, duong_dan, thu_muc)
            ket_qua.append((f"Nhập tệp quý {q}/2014", kq["so_dong_doc"], kq["so_dong_them"],
                            kq["so_dong_trung"], kq["so_dong_loi"], len(csdl.doc(duong_dan))))

        sau = csdl.doc(duong_dan).sort_values("Row ID").reset_index(drop=True)
        dung = sach.sort_values("Row ID").reset_index(drop=True)
        try:
            pd.testing.assert_frame_equal(sau, dung)
            giong = True
        except AssertionError:
            giong = False
        dat.append(("CSDL sau bốn lần nhập giống hệt dữ liệu sạch đầy đủ", giong))

        thu_muc_mh = tam / "models"
        thu_muc_mh.mkdir()
        for t in ("07_mo_hinh_cuoi_cung.joblib", "10_mo_hinh_phan_loai.joblib"):
            shutil.copy2(MODELS_DIR / t, thu_muc_mh / t)
        hl = huan_luyen_lai(duong_dan, thu_muc_mh)
        dat.append(("Huấn luyện lại xong, có lưu bản mô hình cũ",
                    len(list((thu_muc_mh / "cu").glob("*/*.joblib"))) == 2))

        tep = thu_muc / "gui_lai_Q1.csv"
        tho[(ngay.dt.year == 2014) & (ngay.dt.quarter == 1)].to_csv(tep, index=False, encoding="utf-8")
        kq = nhap_tep(tep, duong_dan, thu_muc)
        ket_qua.append(("Gửi lại tệp quý 1/2014", kq["so_dong_doc"], kq["so_dong_them"],
                        kq["so_dong_trung"], kq["so_dong_loi"], len(csdl.doc(duong_dan))))
        dat.append(("Gửi lại tệp đã nhập: mọi dòng bị nhận là trùng", kq["so_dong_them"] == 0
                    and kq["so_dong_trung"] == kq["so_dong_doc"]))

        moi = tho[(ngay.dt.year == 2014) & (ngay.dt.quarter == 4)].head(10).copy()
        moi["Row ID"] = range(900001, 900011)          # dong hang moi, chua co trong CSDL
        moi.iloc[0, moi.columns.get_loc("Sales")] = -50.0
        moi.iloc[1, moi.columns.get_loc("Discount")] = 1.5
        moi.iloc[2, moi.columns.get_loc("Ship Date")] = "01-01-2014"   # truoc ngay dat (quy 4)
        tep = thu_muc / "tep_co_dong_loi.csv"
        moi.to_csv(tep, index=False, encoding="utf-8")
        kq = nhap_tep(tep, duong_dan, thu_muc)
        ket_qua.append(("Nhập tệp 10 dòng mới có 3 dòng sai", kq["so_dong_doc"], kq["so_dong_them"],
                        kq["so_dong_trung"], kq["so_dong_loi"], len(csdl.doc(duong_dan))))
        dat.append(("Dòng sai bị loại và ghi ra bi_loai/ để xem lại",
                    kq["so_dong_loi"] == 3 and kq["so_dong_them"] == 7
                    and len(pd.read_csv(thu_muc / "bi_loai" / tep.name)) == 3))
        ls = csdl.lich_su(duong_dan)
        dat.append(("Lịch sử ghi đủ mỗi lần khởi tạo, nhập và huấn luyện lại",
                    list(ls["loai"]) == ["khoi_tao"] + ["cap_nhat"] * 4 + ["huan_luyen_lai"]
                    + ["cap_nhat"] * 2))
        dat.append(("Tệp đã nhập được chuyển sang da_nhap/",
                    len(list((thu_muc / "da_nhap").glob("*.csv"))) == 6
                    and not list(thu_muc.glob("*.csv"))))
    finally:
        shutil.rmtree(tam, ignore_errors=True)

    bang = pd.DataFrame(ket_qua, columns=["Bước", "Đọc", "Thêm", "Trùng", "Bị loại", "Tổng trong CSDL"])
    print(bang.to_string(index=False))
    print()
    print(f"Huấn luyện lại trên {hl['so_dong']:,} dòng: R² {hl['R²']:.4f}, MAE {hl['MAE']:.4f}, "
          f"bắt {hl['Recall (lỗ)'] * 100:.2f}% dòng không có lãi, báo đúng {hl['Precision (lỗ)'] * 100:.2f}%")
    print("(tập kiểm tra khác tập của notebook 07 vì thứ tự dòng trong CSDL đổi sau khi nhập theo quý)")
    print()
    for mo_ta, ok in dat:
        print(f"  {'DAT ' if ok else 'LOI '} {mo_ta}")
    so_dat = sum(ok for _, ok in dat)
    print(f"\nKET LUAN: {so_dat}/{len(dat)} muc DAT")
    return 0 if so_dat == len(dat) else 1


if __name__ == "__main__":
    sys.exit(main())
