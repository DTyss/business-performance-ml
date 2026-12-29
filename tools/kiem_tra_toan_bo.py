"""Chay tat ca cac buoc kiem tra cua project.

    1. tools/doi_chieu_so_lieu.py : so lieu trong README va DATASET so voi du lieu goc
    2. dashboard/kiem_tra_app.py  : logic cua dashboard
    3. kiem tra cac tep ket qua (trong tep nay)
    4. tools/thu_cap_nhat.py      : kich ban thu cong cu cap nhat du lieu vao CSDL

Viec chay lai notebook lam rieng bang tools/tai_tao.py.

Chay:
    python tools/kiem_tra_toan_bo.py
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

GOC = Path(__file__).resolve().parent.parent
PYTHON = sys.executable

MD5_DU_LIEU_THO = "62CA5333AC0D45318433C72C2469C783"
SO_HINH_TOI_THIEU = 45        # bieu do do cac notebook 00 den 10 tao ra
SO_NOTEBOOK = 11


def _tieu_de(chu: str) -> None:
    print()
    print("=" * 78)
    print(chu)
    print("=" * 78)


def kiem_tra_hien_vat() -> bool:
    """Kiem tra cac tep ket qua co day du va du lieu goc con nguyen ven."""
    loi = []

    tho = GOC / "data" / "raw" / "Global_Superstore2.csv"
    if not tho.exists():
        loi.append("Thieu du lieu tho data/raw/Global_Superstore2.csv")
    else:
        md5 = hashlib.md5(tho.read_bytes()).hexdigest().upper()
        if md5 != MD5_DU_LIEU_THO:
            loi.append(f"Du lieu tho DA BI THAY DOI (MD5 {md5}, cho doi {MD5_DU_LIEU_THO})")

    for duong_dan, mo_ta in [
        (GOC / "data" / "processed" / "superstore_clean.csv", "du lieu da lam sach"),
        (GOC / "data" / "processed" / "superstore.db", "co so du lieu SQLite"),
        (GOC / "models" / "07_mo_hinh_cuoi_cung.joblib", "mo hinh hoi quy"),
        (GOC / "models" / "10_mo_hinh_phan_loai.joblib", "mo hinh phan loai"),
        (GOC / "requirements.txt", "danh sach thu vien da ghim phien ban"),
    ]:
        if not duong_dan.exists():
            loi.append(f"Thieu {mo_ta}: {duong_dan.relative_to(GOC)}")

    so_nb = len(list((GOC / "notebooks").glob("*.ipynb")))
    if so_nb != SO_NOTEBOOK:
        loi.append(f"Co {so_nb} notebook, cho doi {SO_NOTEBOOK}")

    so_hinh = len(list((GOC / "reports" / "figures").glob("*.png")))
    if so_hinh < SO_HINH_TOI_THIEU:
        loi.append(f"Chi co {so_hinh} bieu do, cho doi it nhat {SO_HINH_TOI_THIEU}")

    print(f"  Du lieu tho (MD5)        : {'nguyen ven' if tho.exists() else 'THIEU'}")
    print(f"  So notebook              : {so_nb}")
    print(f"  So bieu do trong reports : {so_hinh}")
    for l in loi:
        print("  HONG:", l)
    return not loi


def chay(ten: str, duong_dan: Path) -> bool:
    _tieu_de(ten)
    tt = subprocess.run([PYTHON, str(duong_dan)], cwd=str(GOC))
    return tt.returncode == 0


def main() -> None:
    ket_qua = {}

    ket_qua["1. Doi chieu so lieu voi tai lieu"] = chay(
        "1. DOI CHIEU SO LIEU TRONG TAI LIEU VOI DU LIEU GOC",
        GOC / "tools" / "doi_chieu_so_lieu.py")

    ket_qua["2. Kiem tra dashboard"] = chay(
        "2. KIEM TRA LOGIC DASHBOARD",
        GOC / "dashboard" / "kiem_tra_app.py")

    _tieu_de("3. KIEM TRA HIEN VAT (tep ket qua co day du khong)")
    ket_qua["3. Kiem tra hien vat"] = kiem_tra_hien_vat()

    ket_qua["4. Thu cong cu cap nhat du lieu"] = chay(
        "4. THU CONG CU CAP NHAT DU LIEU (kich ban 2011-2013 roi nhap 2014)",
        GOC / "tools" / "thu_cap_nhat.py")

    _tieu_de("TONG KET KIEM TRA TICH HOP")
    for ten, dat in ket_qua.items():
        print(f"  {'DAT ' if dat else 'HONG'}  {ten}")
    print()
    if all(ket_qua.values()):
        print("TAT CA LOP KIEM TRA DEU DAT.")
    else:
        print("CO LOP KIEM TRA KHONG DAT - xem chi tiet o tren.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
