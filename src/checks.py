"""Cac ham ra soat du lieu cuoi moi notebook.

Cach dung trong notebook:
    import sys; sys.path.append("..")
    from src.checks import RaSoat

    rs = RaSoat(df)
    rs.bat_bien("Ship Date >= Order Date", df["Ship Date"] >= df["Order Date"])
    rs.khong_am("Sales", df["Sales"])
    rs.trong_khoang("Discount", df["Discount"], 0, 1)
    rs.bao_cao()          # in bang ket qua, bao loi neu co muc khong dat
"""

from __future__ import annotations

import pandas as pd
import numpy as np


class RaSoat:
    """Thu thap va bao cao ket qua ra soat cua mot notebook."""

    def __init__(self, df: pd.DataFrame | None = None, ten: str = ""):
        self.df = df
        self.ten = ten
        self.ket_qua: list[dict] = []

    # ---------- C1: kiem tra bat bien nghiep vu ----------

    def bat_bien(self, mo_ta: str, dieu_kien) -> "RaSoat":
        """Kiem tra mot dieu kien buoc phai dung tren moi dong.

        `dieu_kien` la Series kieu bool hoac mot gia tri bool.
        """
        if isinstance(dieu_kien, (pd.Series, np.ndarray)):
            so_vi_pham = int((~pd.Series(dieu_kien).fillna(False)).sum())
            dat = so_vi_pham == 0
            chi_tiet = "dat" if dat else f"{so_vi_pham:,} dong vi pham"
        else:
            dat = bool(dieu_kien)
            chi_tiet = "dat" if dat else "khong dat"
        self._them("C1 Bat bien", mo_ta, dat, chi_tiet)
        return self

    def khong_am(self, ten_cot: str, s: pd.Series) -> "RaSoat":
        """Cot so khong duoc co gia tri am."""
        return self.bat_bien(f"{ten_cot} >= 0", s >= 0)

    def duong(self, ten_cot: str, s: pd.Series) -> "RaSoat":
        """Cot so phai lon hon 0 (dung khi cot nay se lam mau so)."""
        return self.bat_bien(f"{ten_cot} > 0", s > 0)

    def trong_khoang(self, ten_cot: str, s: pd.Series, thap: float, cao: float) -> "RaSoat":
        return self.bat_bien(f"{ten_cot} trong [{thap}, {cao}]", s.between(thap, cao))

    def khong_thieu(self, df: pd.DataFrame, bo_qua: list[str] | None = None) -> "RaSoat":
        """Khong con gia tri thieu (tru cac cot duoc phep thieu)."""
        bo_qua = bo_qua or []
        thieu = df.drop(columns=[c for c in bo_qua if c in df.columns]).isna().sum()
        co_thieu = thieu[thieu > 0]
        dat = co_thieu.empty
        chi_tiet = "khong con thieu" if dat else ", ".join(
            f"{k}={v:,}" for k, v in co_thieu.items())
        self._them("C1 Bat bien", "Khong con gia tri thieu", dat, chi_tiet)
        return self

    # ---------- C2: doi chieu truoc / sau ----------

    def so_dong(self, truoc: int, sau: int, ky_vong_mat: int = 0) -> "RaSoat":
        """So dong thay doi co dung nhu du kien khong."""
        thuc_mat = truoc - sau
        dat = thuc_mat == ky_vong_mat
        chi_tiet = f"{truoc:,} -> {sau:,} (mat {thuc_mat:,}, du kien mat {ky_vong_mat:,})"
        self._them("C2 Truoc/sau", "So dong thay doi dung du kien", dat, chi_tiet)
        return self

    def tong_khong_doi(self, mo_ta: str, truoc: float, sau: float,
                       sai_so: float = 0.01) -> "RaSoat":
        """Tong mot chi tieu phai giu nguyen (dung khi chi them cot, khong loc dong)."""
        lech = abs(truoc - sau)
        dat = lech <= sai_so
        chi_tiet = f"{truoc:,.2f} -> {sau:,.2f} (lech {lech:,.4f})"
        self._them("C2 Truoc/sau", f"{mo_ta} giu nguyen", dat, chi_tiet)
        return self

    # ---------- C3: tinh lai bang cach doc lap ----------

    def doi_chieu(self, mo_ta: str, cach_1: float, cach_2: float,
                  sai_so: float = 0.01) -> "RaSoat":
        """Cung mot con so tinh bang hai cach phai cho ket qua giong nhau."""
        lech = abs(cach_1 - cach_2)
        dat = lech <= sai_so
        chi_tiet = f"cach 1 = {cach_1:,.2f} | cach 2 = {cach_2:,.2f} | lech {lech:,.4f}"
        self._them("C3 Doi chieu", mo_ta, dat, chi_tiet)
        return self

    # ---------- C4: kiem chung cheo bang logic nghiep vu ----------

    def thu_tu_tang(self, mo_ta: str, gia_tri: pd.Series) -> "RaSoat":
        """Day gia tri phai tang dan theo thu tu nghiep vu (vd Same Day -> Standard Class)."""
        vals = list(gia_tri)
        dat = all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1))
        chi_tiet = " < ".join(f"{k}={v:.2f}" for k, v in gia_tri.items())
        self._them("C4 Logic nghiep vu", mo_ta, dat, chi_tiet)
        return self

    def ngay_thang_hop_ly(self, ngay_dat: pd.Series, ngay_giao: pd.Series,
                          hang_van_chuyen: pd.Series | None = None,
                          so_ngay_toi_da: int = 30) -> "RaSoat":
        """Kiem tra cap ngay dat / ngay giao."""
        so_ngay = (ngay_giao - ngay_dat).dt.days

        self.bat_bien("Ngay giao khong truoc ngay dat", so_ngay >= 0)
        self.bat_bien(f"Thoi gian giao <= {so_ngay_toi_da} ngay", so_ngay <= so_ngay_toi_da)

        if hang_van_chuyen is not None:
            tb = (pd.DataFrame({"h": hang_van_chuyen, "n": so_ngay})
                    .groupby("h")["n"].mean().sort_values())
            self.thu_tu_tang("Thoi gian giao tang dan theo hang van chuyen", tb)
        return self

    # ---------- C5: nhin tan mat du lieu ----------

    @staticmethod
    def xem_mau(df: pd.DataFrame, cot: list[str] | None = None, n: int = 5,
                seed: int = 42) -> pd.DataFrame:
        """Lay ngau nhien vai dong de tu doc va danh gia bang mat."""
        sub = df[cot] if cot else df
        return sub.sample(min(n, len(sub)), random_state=seed)

    # ---------- bao cao ----------

    def _them(self, nhom: str, mo_ta: str, dat: bool, chi_tiet: str) -> None:
        self.ket_qua.append({
            "Nhom": nhom,
            "Noi dung kiem tra": mo_ta,
            "Ket qua": "DAT" if dat else "KHONG DAT",
            "Chi tiet": chi_tiet,
        })

    def bang(self) -> pd.DataFrame:
        return pd.DataFrame(self.ket_qua)

    def bao_cao(self, dung_neu_loi: bool = True) -> pd.DataFrame:
        """In bang ket qua. Mac dinh se bao loi neu co muc khong dat."""
        bang = self.bang()
        if bang.empty:
            print("Chua chay kiem tra nao.")
            return bang

        tieu_de = f" RA SOAT CUOI {('- ' + self.ten) if self.ten else ''} "
        print("=" * 92)
        print(tieu_de.center(92, "="))
        print("=" * 92)
        print(bang.to_string(index=False))
        print("-" * 92)

        so_loi = int((bang["Ket qua"] == "KHONG DAT").sum())
        tong = len(bang)
        if so_loi == 0:
            print(f"KET LUAN: {tong}/{tong} muc DAT - du lieu dat yeu cau.")
        else:
            print(f"KET LUAN: {tong - so_loi}/{tong} muc dat, CO {so_loi} MUC KHONG DAT.")
            print("Notebook chua duoc coi la hoan thanh.")
        print("=" * 92)

        if dung_neu_loi and so_loi:
            raise AssertionError(
                f"Ra soat that bai: {so_loi} muc khong dat. Xem bang ben tren."
            )
        return bang
