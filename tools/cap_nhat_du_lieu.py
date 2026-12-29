"""Cap nhat du lieu ban hang moi vao CSDL SQLite cua ung dung (va huan luyen lai mo hinh neu can).

Moi tep CSV moi phai cung dang voi tep goc (du 24 cot, ngay dang dd-mm-yyyy). Voi moi tep:
    1. doc tep, kiem tra du cot
    2. lam sach bang dung cac buoc cua notebook 02 (src/lam_sach.py)
    3. loai dong khong dat dieu kien chat luong (ghi ra thu muc bi_loai/ de nguoi xem lai)
    4. them vao CSDL, bo qua dong co Row ID da co
    5. ghi lich su cap nhat va chuyen tep sang thu muc da_nhap/

Chay:
    python tools/cap_nhat_du_lieu.py tep_moi.csv [tep_khac.csv ...]
    python tools/cap_nhat_du_lieu.py --thu-muc data/moi            # nhap moi tep trong thu muc cho
    python tools/cap_nhat_du_lieu.py --thu-muc data/moi --huan-luyen-lai
    python tools/cap_nhat_du_lieu.py --lich-su

Cap nhat dinh ky: hen gio chay lenh --thu-muc moi thang mot lan, vd tren Windows
    schtasks /create /tn CapNhatDuLieu /sc monthly /d 1 /st 02:00 /tr "<python> <duong dan>\\tools\\cap_nhat_du_lieu.py --thu-muc <duong dan>\\data\\moi"
hoac tren Linux them vao crontab:  0 2 1 * * cd <duong dan> && python tools/cap_nhat_du_lieu.py --thu-muc data/moi

Huan luyen lai giu nguyen sieu tham so (notebook 07) va nguong canh bao (notebook 10); muon chon
lai sieu tham so hay nguong thi chay lai cac notebook do.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

GOC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GOC))
sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd  # noqa: E402

from src import csdl  # noqa: E402
from src.config import MODELS_DIR, PROJECT_ROOT  # noqa: E402
from src.lam_sach import doc_tep_tho, dong_hop_le, lam_sach, thieu_cot  # noqa: E402

THU_MUC_CHO = PROJECT_ROOT / "data" / "moi"


def nhap_tep(tep: Path, duong_dan_csdl: Path, thu_muc_xu_ly: Path | None) -> dict:
    """Nhap mot tep vao CSDL. Tra ve so dong doc / them / trung / loi."""
    tho = doc_tep_tho(tep)
    thieu = thieu_cot(tho)
    if thieu:
        raise ValueError(f"{tep.name}: thieu cot {', '.join(thieu)}")
    try:
        sach, _ = lam_sach(tho)
    except ValueError as e:   # vd ngay khong dung dang dd-mm-yyyy
        raise ValueError(f"{tep.name}: khong lam sach duoc ({e})") from e
    hop_le = dong_hop_le(sach)
    if (~hop_le).any() and thu_muc_xu_ly is not None:
        (thu_muc_xu_ly / "bi_loai").mkdir(parents=True, exist_ok=True)
        sach[~hop_le].to_csv(thu_muc_xu_ly / "bi_loai" / tep.name, index=False, encoding="utf-8")
    kq = csdl.them(sach[hop_le], nguon=tep.name, so_dong_doc=len(tho),
                   so_dong_loi=int((~hop_le).sum()), duong_dan=duong_dan_csdl)
    if thu_muc_xu_ly is not None:
        (thu_muc_xu_ly / "da_nhap").mkdir(parents=True, exist_ok=True)
        dau = datetime.now().strftime("%Y%m%d_%H%M%S")
        shutil.move(str(tep), thu_muc_xu_ly / "da_nhap" / f"{dau}_{tep.name}")
    return kq


def huan_luyen_lai(duong_dan_csdl: Path, thu_muc_mo_hinh: Path) -> dict:
    """Huan luyen lai hai mo hinh tren toan bo CSDL, giu sieu tham so va nguong da chon."""
    import joblib
    from sklearn.base import clone
    from sklearn.metrics import mean_absolute_error, r2_score

    from src.features import chia_train_test

    df = csdl.doc(duong_dan_csdl)
    p_hq = thu_muc_mo_hinh / "07_mo_hinh_cuoi_cung.joblib"
    p_pl = thu_muc_mo_hinh / "10_mo_hinh_phan_loai.joblib"
    goi, goi_pl = joblib.load(p_hq), joblib.load(p_pl)

    X_tr, X_te, y_tr, y_te = chia_train_test(df)
    _, _, l_tr, l_te = chia_train_test(df, target="Is Profitable")
    X_tr = X_tr.reindex(columns=goi["cot_dac_trung"], fill_value=0).astype(float)
    X_te = X_te.reindex(columns=goi["cot_dac_trung"], fill_value=0).astype(float)

    t = time.time()
    hq = clone(goi["mo_hinh"]).fit(X_tr, y_tr)
    pl = clone(goi_pl["mo_hinh"]).fit(X_tr[goi_pl["cot_dac_trung"]], l_tr)
    giay = time.time() - t

    du_doan = hq.predict(X_te)
    xs_lo = 1 - pl.predict_proba(X_te[goi_pl["cot_dac_trung"]])[:, 1]
    lo = l_te.values == 0
    co = xs_lo >= goi_pl["nguong_canh_bao"]
    chi_so = {"R²": float(r2_score(y_te, du_doan)), "MAE": float(mean_absolute_error(y_te, du_doan)),
              "Recall (lỗ)": float((co & lo).sum() / lo.sum()),
              "Precision (lỗ)": float((co & lo).sum() / max(co.sum(), 1))}

    # luu ban cu truoc khi ghi de
    dau = datetime.now().strftime("%Y%m%d_%H%M%S")
    cu = thu_muc_mo_hinh / "cu" / dau
    cu.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p_hq, cu / p_hq.name)
    shutil.copy2(p_pl, cu / p_pl.name)
    moc = {"so_dong_du_lieu": len(df), "thoi_diem_huan_luyen": datetime.now().isoformat(timespec="seconds"),
           "nguon_huan_luyen": "tools/cap_nhat_du_lieu.py --huan-luyen-lai"}
    joblib.dump({**goi, **moc, "mo_hinh": hq,
                 "chi_so_test": {**goi["chi_so_test"], "R²": chi_so["R²"], "MAE": chi_so["MAE"]}},
                p_hq, compress=3)
    joblib.dump({**goi_pl, **moc, "mo_hinh": pl,
                 "chi_so_test": {**goi_pl["chi_so_test"], "Recall (lỗ)": chi_so["Recall (lỗ)"],
                                 "Precision (lỗ)": chi_so["Precision (lỗ)"]}}, p_pl, compress=3)
    ghi_chu = (f"R2 {chi_so['R²']:.4f} (ban truoc ghi {goi['chi_so_test']['R²']:.4f}, do tren tap "
               f"kiem tra cu), MAE {chi_so['MAE']:.4f}, "
               f"bat {chi_so['Recall (lỗ)']*100:.2f}% dong lo o nguong {goi_pl['nguong_canh_bao']:.3f}; "
               f"ban cu luu o models/cu/{dau}")
    csdl.ghi_su_kien("huan_luyen_lai", f"{len(df)} dong", ghi_chu, duong_dan_csdl)
    return {**chi_so, "so_dong": len(df), "giay": giay,
            "canh_bao_recall": chi_so["Recall (lỗ)"] < goi_pl.get("muc_recall_toi_thieu", 0.98)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Cap nhat du lieu moi vao CSDL cua ung dung")
    ap.add_argument("tep", nargs="*", type=Path, help="cac tep CSV moi")
    ap.add_argument("--thu-muc", type=Path, help="nhap moi tep *.csv trong thu muc nay (dung khi hen gio)")
    ap.add_argument("--csdl", type=Path, default=csdl.DUONG_DAN_CSDL, help="duong dan tep CSDL")
    ap.add_argument("--huan-luyen-lai", action="store_true", help="huan luyen lai mo hinh sau khi nhap")
    ap.add_argument("--thu-muc-mo-hinh", type=Path, default=MODELS_DIR)
    ap.add_argument("--lich-su", action="store_true", help="in lich su cap nhat roi thoat")
    a = ap.parse_args()

    if a.lich_su:
        print(csdl.lich_su(a.csdl).to_string(index=False))
        return
    if not a.csdl.exists():
        raise SystemExit(f"Chua co CSDL {a.csdl}; chay notebook 02 de tao lan dau.")

    cac_tep = [(t, t.parent) for t in a.tep]
    if a.thu_muc:
        a.thu_muc.mkdir(parents=True, exist_ok=True)
        cac_tep += [(t, a.thu_muc) for t in sorted(a.thu_muc.glob("*.csv"))]
    if not cac_tep and not a.huan_luyen_lai:
        print("Khong co tep moi de nhap.")
        return

    tong_them = 0
    for tep, thu_muc in cac_tep:
        try:
            kq = nhap_tep(tep, a.csdl, thu_muc if a.thu_muc else None)
        except ValueError as e:
            csdl.ghi_su_kien("loi", tep.name, str(e), a.csdl)
            print(f"[LOI] {e}")
            continue
        tong_them += kq["so_dong_them"]
        print(f"[NHAP] {tep.name}: doc {kq['so_dong_doc']:,}, them {kq['so_dong_them']:,}, "
              f"trung {kq['so_dong_trung']:,}, loai {kq['so_dong_loi']:,}")

    tong = len(csdl.doc(a.csdl))
    print(f"CSDL hien co {tong:,} dong hang (vua them {tong_them:,}).")

    if a.huan_luyen_lai:
        kq = huan_luyen_lai(a.csdl, a.thu_muc_mo_hinh)
        print(f"[HUAN LUYEN LAI] {kq['so_dong']:,} dong, {kq['giay']:.1f} giay: R2 {kq['R²']:.4f}, "
              f"MAE {kq['MAE']:.4f}, bat {kq['Recall (lỗ)']*100:.2f}% dong lo")
        if kq["canh_bao_recall"]:
            print("[CANH BAO] Ty le bat dong lo duoi muc toi thieu: nen chay lai notebook 10 de chon lai nguong.")


if __name__ == "__main__":
    main()
