"""Co so du lieu SQLite cua ung dung: luu du lieu ban hang da lam sach va lich su cap nhat.

Notebook 02 tao CSDL lan dau tu du lieu sach. Sau do du lieu moi duoc them bang
tools/cap_nhat_du_lieu.py (co the hen gio chay hang thang); dashboard doc du lieu tu day.

Hai bang:
    dong_hang          moi dong la mot dong hang da lam sach (cung cot voi superstore_clean.csv);
                       "Row ID" khong trung nhau. Thu tu chen (rowid) giu dung thu tu dong cua tep
                       sach, nen chia train/test tren du lieu doc tu CSDL giong het tren tep CSV.
    lich_su_cap_nhat   moi lan khoi tao hoac cap nhat: thoi diem, nguon, so dong doc/them/trung/loi.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.config import DATA_PROCESSED

DUONG_DAN_CSDL = DATA_PROCESSED / "superstore.db"
BANG_DONG_HANG = "dong_hang"
BANG_LICH_SU = "lich_su_cap_nhat"
COT_NGAY = ["Order Date", "Ship Date"]
COT_KHOA = "Row ID"

# cot cua bang lich su (ten, kieu SQLite)
COT_LICH_SU = [
    ("ma", "INTEGER PRIMARY KEY AUTOINCREMENT"), ("thoi_diem", "TEXT NOT NULL"),
    ("loai", "TEXT NOT NULL"), ("nguon", "TEXT"), ("so_dong_doc", "INTEGER"),
    ("so_dong_them", "INTEGER"), ("so_dong_trung", "INTEGER"), ("so_dong_loi", "INTEGER"),
    ("tong_so_dong", "INTEGER"), ("ghi_chu", "TEXT"),
]


def _kieu_sqlite(dtype) -> str:
    if pd.api.types.is_integer_dtype(dtype):
        return "INTEGER"
    if pd.api.types.is_float_dtype(dtype):
        return "REAL"
    return "TEXT"


@contextmanager
def ket_noi(duong_dan: Path | str | None = None):
    """Mo ket noi, ghi (commit) khi xong va luon dong ket noi (de tep khong bi giu tren Windows)."""
    con = sqlite3.connect(str(duong_dan or DUONG_DAN_CSDL))
    try:
        yield con
        con.commit()
    finally:
        con.close()


def _ghi_lich_su(con, loai, nguon, doc, them, trung, loi, ghi_chu="") -> None:
    tong = con.execute(f'SELECT COUNT(*) FROM "{BANG_DONG_HANG}"').fetchone()[0]
    con.execute(
        f'INSERT INTO "{BANG_LICH_SU}" (thoi_diem, loai, nguon, so_dong_doc, so_dong_them, '
        f'so_dong_trung, so_dong_loi, tong_so_dong, ghi_chu) VALUES (?,?,?,?,?,?,?,?,?)',
        (datetime.now().isoformat(timespec="seconds"), loai, nguon, int(doc), int(them),
         int(trung), int(loi), int(tong), ghi_chu))


def _sang_bang(df: pd.DataFrame) -> pd.DataFrame:
    """Chuyen ngay thanh chu YYYY-MM-DD de luu."""
    ra = df.copy()
    for c in COT_NGAY:
        ra[c] = pd.to_datetime(ra[c]).dt.strftime("%Y-%m-%d")
    return ra


def tao_moi(df: pd.DataFrame, nguon: str, duong_dan: Path | str | None = None) -> int:
    """Tao lai CSDL tu du lieu sach (xoa du lieu cu). Tra ve so dong da luu."""
    if df[COT_KHOA].duplicated().any():
        raise ValueError(f"Cot {COT_KHOA} bi trung, khong dung lam khoa duoc")
    duong_dan = Path(duong_dan or DUONG_DAN_CSDL)
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    if duong_dan.exists():
        duong_dan.unlink()
    cot = ", ".join(f'"{c}" {_kieu_sqlite(t)} NOT NULL' + (" UNIQUE" if c == COT_KHOA else "")
                    for c, t in df.dtypes.items())
    with ket_noi(duong_dan) as con:
        con.execute(f'CREATE TABLE "{BANG_DONG_HANG}" ({cot})')
        con.execute(f'CREATE TABLE "{BANG_LICH_SU}" ('
                    + ", ".join(f"{t} {k}" for t, k in COT_LICH_SU) + ")")
        for c in ("Order Date", "Market", "Category"):
            con.execute(f'CREATE INDEX "chi_muc_{c.replace(" ", "_")}" ON "{BANG_DONG_HANG}" ("{c}")')
        _sang_bang(df).to_sql(BANG_DONG_HANG, con, if_exists="append", index=False)
        _ghi_lich_su(con, "khoi_tao", nguon, len(df), len(df), 0, 0)
    with ket_noi(duong_dan) as con:
        con.execute("VACUUM")
    return len(df)


def them(df_sach: pd.DataFrame, nguon: str, so_dong_doc: int | None = None, so_dong_loi: int = 0,
         duong_dan: Path | str | None = None) -> dict:
    """Them dong hang moi (da lam sach), bo qua dong co Row ID da co. Ghi mot dong lich su."""
    with ket_noi(duong_dan) as con:
        da_co = {r[0] for r in con.execute(f'SELECT "{COT_KHOA}" FROM "{BANG_DONG_HANG}"')}
        moi = df_sach[~df_sach[COT_KHOA].isin(da_co)].drop_duplicates(subset=COT_KHOA)
        cot_bang = [r[1] for r in con.execute(f'PRAGMA table_info("{BANG_DONG_HANG}")')]
        if list(moi.columns) != cot_bang:
            raise ValueError("Cot cua du lieu moi khac cot cua CSDL")
        _sang_bang(moi).to_sql(BANG_DONG_HANG, con, if_exists="append", index=False)
        ket_qua = {"so_dong_doc": int(so_dong_doc if so_dong_doc is not None else len(df_sach)),
                   "so_dong_them": len(moi), "so_dong_trung": len(df_sach) - len(moi),
                   "so_dong_loi": int(so_dong_loi)}
        _ghi_lich_su(con, "cap_nhat", nguon, ket_qua["so_dong_doc"], ket_qua["so_dong_them"],
                     ket_qua["so_dong_trung"], ket_qua["so_dong_loi"])
    return ket_qua


def ghi_su_kien(loai: str, nguon: str, ghi_chu: str, duong_dan: Path | str | None = None) -> None:
    """Ghi mot su kien khong them dong (vd huan luyen lai mo hinh) vao lich su."""
    with ket_noi(duong_dan) as con:
        _ghi_lich_su(con, loai, nguon, 0, 0, 0, 0, ghi_chu)


def doc(duong_dan: Path | str | None = None) -> pd.DataFrame:
    """Doc toan bo dong hang theo dung thu tu da chen."""
    with ket_noi(duong_dan) as con:
        return pd.read_sql(f'SELECT * FROM "{BANG_DONG_HANG}" ORDER BY rowid', con,
                           parse_dates=COT_NGAY)


def lich_su(duong_dan: Path | str | None = None) -> pd.DataFrame:
    with ket_noi(duong_dan) as con:
        return pd.read_sql(f'SELECT * FROM "{BANG_LICH_SU}" ORDER BY ma', con)


def so_dong_khoi_tao(duong_dan: Path | str | None = None) -> int:
    """So dong luc khoi tao CSDL (du lieu cac mo hinh ban dau duoc huan luyen)."""
    with ket_noi(duong_dan) as con:
        return int(con.execute(f'SELECT so_dong_them FROM "{BANG_LICH_SU}" '
                               "WHERE loai = 'khoi_tao' ORDER BY ma DESC LIMIT 1").fetchone()[0])


def dau_vet(duong_dan: Path | str | None = None) -> tuple:
    """Dau vet cua tep CSDL (thoi diem sua, kich thuoc): doi khi CSDL duoc cap nhat."""
    p = Path(duong_dan or DUONG_DAN_CSDL)
    st = p.stat()
    return (st.st_mtime_ns, st.st_size)
