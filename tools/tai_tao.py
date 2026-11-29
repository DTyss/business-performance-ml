"""Kiem tra kha nang tai tao ket qua cua cac notebook.

    truoc : luu ket qua in ra hien tai cua moi notebook va ma bam cac tep ket qua
    chay  : chay lai tung notebook tu dau bang kernel moi
    sau   : so sanh tung dong voi ban da luu

Thoi gian chay va so thu tu o lenh duoc chuan hoa truoc khi so sanh.

Chay:
    python tools/tai_tao.py truoc
    python tools/tai_tao.py chay
    python tools/tai_tao.py sau
"""

from __future__ import annotations

import json
import re
import subprocess
import hashlib
import json
import sys
import time
from pathlib import Path

GOC = Path(__file__).resolve().parent.parent
NOTEBOOKS = GOC / "notebooks"
DICH = GOC / "reports" / "tai_tao"
KERNEL = "business-performance-ml"
PYTHON = sys.executable

# Notebook sau dung ket qua cua notebook truoc nen phai chay dung thu tu
THU_TU = [
    "00_setup_check.ipynb",
    "01_data_audit.ipynb",
    "02_preprocessing.ipynb",
    "03_eda.ipynb",
    "04_factor_analysis.ipynb",
    "05_problem_design.ipynb",
    "06_models_baseline.ipynb",
    "07_models_boosting.ipynb",
    "08_shap_explain.ipynb",
    "09_forecasting.ipynb",
    "10_models_classification.ipynb",
]

# Nhung phan thay doi giua cac lan chay nhung khong lien quan den ket qua
CHUAN_HOA = [
    (re.compile(r"\d+[.,]\d+\s*(?:giây|giay)"), "<thoi_gian> giay"),
    (re.compile(r"\b\d+(?:[.,]\d+)?\s?s\b"), "<thoi_gian>s"),
    (re.compile(r"ipykernel_\d+"), "ipykernel_<tien_trinh>"),
    (re.compile(r"(Thời gian huấn luyện gấp )[\d.,]+( lần)"), r"\1<ty_le>\2"),
    (re.compile(r"0x[0-9a-fA-F]{6,}"), "<dia_chi_bo_nho>"),
]

# Cot thoi gian chay trong cac bang ket qua (luon la cot cuoi)
COT_THOI_GIAN = ("Giây", "Thời gian (s)", "Thời gian (giây)")


def _xoa_cot_thoi_gian(cac_dong):
    """Cat cot thoi gian chay khoi cac bang pandas in ra."""
    ra = []
    cat_tu = None
    for d in cac_dong:
        if not d.strip():
            cat_tu = None
        elif cat_tu is None:
            for ten in COT_THOI_GIAN:
                if d.rstrip().endswith(ten):
                    i = len(d.rstrip()) - len(ten)
                    while i > 0 and d[i - 1] == " ":
                        i -= 1
                    cat_tu = i
                    break
        ra.append(d if cat_tu is None else d[:cat_tu].rstrip())
    return ra


# Dau hieu cua dong canh bao tu thu vien
DAU_HIEU_CANH_BAO = ("Warning:", "warnings.warn(", "site-packages")


def _sap_xep_canh_bao(cac_dong: list[str]) -> list[str]:
    """Dua cac dong canh bao xuong cuoi o lenh va sap xep lai.

    stderr va stdout xen ke nhau khong co dinh giua cac lan chay. Canh bao chi bi
    doi cho chu khong bi xoa, nen canh bao moi xuat hien van so sanh duoc.
    """
    ket_qua, canh_bao = [], []
    for dong in cac_dong:
        (canh_bao if any(d in dong for d in DAU_HIEU_CANH_BAO) else ket_qua).append(dong)
    return ket_qua + sorted(canh_bao)


def _sap_xep_theo_o_lenh(van_ban: str) -> list[str]:
    """Ap dung _sap_xep_canh_bao cho tung o lenh."""
    ra: list[str] = []
    khoi: list[str] = []
    for dong in van_ban.splitlines():
        if dong.startswith("----- o lenh"):
            ra.extend(_sap_xep_canh_bao(khoi))
            khoi = [dong]
        else:
            khoi.append(dong)
    ra.extend(_sap_xep_canh_bao(khoi))
    return ra


def _chuan_hoa(t: str) -> str:
    for mau, thay in CHUAN_HOA:
        t = mau.sub(thay, t)
    cac_dong = _xoa_cot_thoi_gian([d.rstrip() for d in t.splitlines()])
    return "\n".join(_sap_xep_canh_bao(cac_dong))


def trich_ket_qua(duong_dan: Path) -> str:
    """Lay phan van ban notebook in ra (khong lay hinh)."""
    nb = json.loads(duong_dan.read_text(encoding="utf-8"))
    phan = []
    for i, o_lenh in enumerate(nb["cells"]):
        if o_lenh["cell_type"] != "code":
            continue
        cac_dong = []
        for kq in o_lenh.get("outputs", []):
            loai = kq.get("output_type")
            if loai == "stream":
                cac_dong.append("".join(kq.get("text", [])))
            elif loai in ("execute_result", "display_data"):
                du_lieu = kq.get("data", {})
                if "text/plain" in du_lieu:
                    cac_dong.append("".join(du_lieu["text/plain"]))
            elif loai == "error":
                cac_dong.append("LOI: " + kq.get("ename", "") + ": "
                                + kq.get("evalue", ""))
        if cac_dong:
            phan.append(f"----- o lenh #{i} -----\n" + _chuan_hoa("".join(cac_dong)))
    return "\n".join(phan) + "\n"


def bam_hien_vat() -> dict:
    """MD5 cua du lieu sach, mo hinh va bieu do do notebook tao ra.

    Bo qua anh chup dashboard (tien to 11_) vi khong do notebook tao.
    """
    cac_tep = (sorted((GOC / "data" / "processed").glob("*.csv"))
               + sorted((GOC / "models").glob("*.joblib"))
               + sorted(f for f in (GOC / "reports" / "figures").glob("*.png")
                        if not f.name.startswith("11_")))
    return {f.relative_to(GOC).as_posix(): hashlib.md5(f.read_bytes()).hexdigest()
            for f in cac_tep}


def chup(ten_thu_muc: str) -> None:
    thu_muc = DICH / ten_thu_muc
    thu_muc.mkdir(parents=True, exist_ok=True)
    for ten in THU_TU:
        (thu_muc / (ten.replace(".ipynb", ".txt"))).write_text(
            trich_ket_qua(NOTEBOOKS / ten), encoding="utf-8")
    print(f"Da chup {len(THU_TU)} notebook vao {thu_muc}")
    if ten_thu_muc == "truoc":
        bam = bam_hien_vat()
        (DICH / "hien_vat_truoc.json").write_text(
            json.dumps(bam, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"Da ghi ma bam {len(bam)} hien vat vao hien_vat_truoc.json")


def chay() -> None:
    nhat_ky = DICH / "nhat_ky_chay.txt"
    nhat_ky.parent.mkdir(parents=True, exist_ok=True)
    ghi = []
    for ten in THU_TU:
        t0 = time.time()
        # moi lan goi nbconvert la mot kernel moi
        tien_trinh = subprocess.run(
            [PYTHON, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
             "--inplace", f"--ExecutePreprocessor.kernel_name={KERNEL}",
             "--ExecutePreprocessor.timeout=1800", str(NOTEBOOKS / ten)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            cwd=str(GOC))
        giay = time.time() - t0
        dat = tien_trinh.returncode == 0
        dong = f"{'OK  ' if dat else 'LOI '} {ten:<28} {giay:>7.1f}s"
        print(dong, flush=True)
        ghi.append(dong)
        if not dat:
            ghi.append(tien_trinh.stderr[-4000:])
            nhat_ky.write_text("\n".join(ghi), encoding="utf-8")
            raise SystemExit(f"\nNotebook {ten} chay LOI - xem {nhat_ky}")
    nhat_ky.write_text("\n".join(ghi), encoding="utf-8")


def so_sanh() -> int:
    import difflib
    so_lech = 0
    bao_cao = []
    for ten in THU_TU:
        f = ten.replace(".ipynb", ".txt")
        a = _sap_xep_theo_o_lenh((DICH / "truoc" / f).read_text(encoding="utf-8"))
        b = _sap_xep_theo_o_lenh((DICH / "sau" / f).read_text(encoding="utf-8"))
        khac = [d for d in difflib.unified_diff(a, b, "truoc", "sau", n=1, lineterm="")
                if d.startswith(("+", "-")) and not d.startswith(("+++", "---"))]
        trang_thai = "GIONG HET" if not khac else f"LECH {len(khac)} dong"
        print(f"  {ten:<28} {len(a):>4} dong  ->  {trang_thai}")
        bao_cao.append(f"## {ten}\n\n- So dong ket qua: {len(a)}\n- Ket luan: {trang_thai}\n")
        if khac:
            so_lech += 1
            bao_cao.append("```\n" + "\n".join(khac[:80]) + "\n```\n")
    # so ma bam cac tep ket qua
    truoc = json.loads((DICH / "hien_vat_truoc.json").read_text(encoding="utf-8"))
    sau = bam_hien_vat()
    lech_hv = sorted(k for k in set(truoc) | set(sau) if truoc.get(k) != sau.get(k))
    giong = sum(1 for k in truoc if sau.get(k) == truoc[k])
    print(f"  Hien vat (du lieu sach, mo hinh, bieu do): {giong}/{len(truoc)} giong tung byte")
    bao_cao.append(f"## Hien vat\n\n- Giong tung byte: {giong}/{len(truoc)}\n")
    if lech_hv:
        so_lech += 1
        bao_cao.append("```\n" + "\n".join(
            f"{k}: {truoc.get(k, 'KHONG CO')} -> {sau.get(k, 'KHONG CO')}" for k in lech_hv) + "\n```\n")
    (DICH / "so_sanh.md").write_text("\n".join(bao_cao), encoding="utf-8")
    return so_lech


if __name__ == "__main__":
    lenh = sys.argv[1] if len(sys.argv) > 1 else ""
    if lenh == "truoc":
        chup("truoc")
    elif lenh == "chay":
        chay()
    elif lenh == "sau":
        chup("sau")
        n = so_sanh()
        print()
        print("KET LUAN:", "TAT CA notebook va hien vat tai tao duoc y het" if n == 0
              else f"CO {n} muc cho ket qua khac -> xem reports/tai_tao/so_sanh.md")
        raise SystemExit(1 if n else 0)
    else:
        raise SystemExit(__doc__)
