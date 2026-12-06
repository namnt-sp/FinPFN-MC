"""Phan tich bo sung (sau kiem dinh) - DO NHAY THEO PHAN HOACH tren VN-100 2019-2024 (tra loi truc tiep Q2).
So sanh hai lan suy luan CHI KHAC HAT GIONG PHAN HOACH, cho M1 va FinPFN-MC, voi K = 1 va K = 20.
  Lan A = du bao da luu boi script 39 (hat giong [so, 0..3]).
  Lan B = chay moi trong script nay, hat giong [so, 10..13] (khong trung lan A).
Neu trung binh phan hoach lam giam phu thuoc vao cach chia, tuong quan A-B voi K = 20 phai cao hon han K = 1.
Chi suy luan voi mo hinh da khoa (doi chieu ma bam), KHONG tinh chinh, KHONG ghi de file nao cua script 39.
Ra: ../Ketqua/do_nhay_phan_hoach.txt, ../Ketqua/kiem_tra_vn100/du_bao_lan_B.parquet
Chay tu D:\\LuanVan\\Code:  python 49_do_nhay_phan_hoach.py   (~15-25 phut, GPU)
"""
import os, json, hashlib, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy import stats

os.chdir(Path(__file__).resolve().parent)          # chay tu dau cung dung duong dan tuong doi
import finpfn_mc as F
warnings.filterwarnings("ignore", category=stats.ConstantInputWarning)

KQ = Path("../Ketqua"); VN = KQ / "kiem_tra_vn100"
TU, DEN, K = np.datetime64("2019-01-01"), np.datetime64("2024-12-31"), 20
dev = "cuda" if torch.cuda.is_available() else "cpu"
f_log = open(KQ / "do_nhay_phan_hoach.txt", "w", encoding="utf-8")


def ghi(s=""):
    print(s); f_log.write(s + "\n"); f_log.flush()


# ---------------- doi chieu ma bam voi cau hinh khoa (giong script 39)
khoa = json.loads((KQ / "cau_hinh_khoa.json").read_text(encoding="utf-8"))
TEP = {"mo_hinh_M1": KQ / "tinh_chinh/m1_best.ckpt", "mo_hinh_FinPFN_MC": KQ / "tinh_chinh/mc_best.ckpt",
       "dac_trung_vn100": Path("../Data/vn100_dac_trung.parquet"), "nen_vn100": Path("../Data/nen_vn100.parquet"),
       "code_finpfn_mc": Path("finpfn_mc.py"), "code_dac_trung": Path("dac_trung.py"),
       "code_mo_hinh_nen": Path("mo_hinh_nen.py")}
for k, p in TEP.items():
    if hashlib.sha256(p.read_bytes()).hexdigest() != khoa["dau_van_tay_sha256"][k]:
        raise SystemExit(f"MA BAM KHONG KHOP: {k}. Dung lai.")
ghi(f"=== Do nhay theo phan hoach | VN-100 | ma bam khop cau hinh khoa ({khoa['thoi_diem_khoa']}) ===")

# ---------------- du lieu va mo hinh (giong script 39)
df = pd.read_parquet("../Data/vn100_dac_trung.parquet")
nen = pd.read_parquet("../Data/nen_vn100.parquet")
kho1, n1, _ = F.chuan_bi(df, None, tu="2018-11-01", den="2024-12-31")
khoM, nM, _ = F.chuan_bi(df, nen, tu="2018-11-01", den="2024-12-31")
ngay = np.intersect1d(n1, nM)
idx = [i for i in range(1, len(ngay)) if TU <= ngay[i] <= DEN]
m1, c1, _ = F.nap_mo_hinh(KQ / "tinh_chinh/m1_best.ckpt", device=dev)
mc, cm, _ = F.nap_mo_hinh(KQ / "tinh_chinh/mc_best.ckpt", device=dev)
ghi(f"{len(idx)} ngay | thiet bi {dev}")

# cau hinh: ten cot trong du_bao_ngay.parquet -> (mo hinh, crit, kho, K, ma hat giong cua lan A trong script 39)
CH = {"M1": (m1, c1, kho1, 1, 0), "M1+K": (m1, c1, kho1, K, 1),
      "MC": (mc, cm, khoM, K, 2), "MC_K1": (mc, cm, khoM, 1, 3)}
A = pd.read_parquet(VN / "du_bao_ngay.parquet")[["date", "id", "target"] + list(CH)]

# ---------------- lan B (hat giong moi) + kiem tra tai lap lan A tren 5 ngay dau
P = VN / "du_bao_lan_B.parquet"
rows, sai_lech, t0 = [], [], time.time()
for n_, i in enumerate(idx, 1):
    d0, d1 = ngay[i - 1], ngay[i]
    chung = np.intersect1d(F.ghep(kho1, d0, d1)[0], F.ghep(khoM, d0, d1)[0])
    so = int(pd.Timestamp(d1).strftime("%Y%m%d"))
    out, ids0 = {}, None
    for ten, (mo, cr, kho, k, ma) in CH.items():
        ids, p, _ = F.du_bao_ngay(mo, cr, kho, d0, d1, K=k, rng=np.random.default_rng([so, ma + 10]),
                                  device=dev, ids_chon=chung)
        if ids0 is None:
            ids0 = ids
        assert (ids == ids0).all()
        out[ten] = p
        if n_ <= 5:                                        # tai lap dung hat giong lan A, so voi file da luu
            ids_a, p_a, _ = F.du_bao_ngay(mo, cr, kho, d0, d1, K=k, rng=np.random.default_rng([so, ma]),
                                          device=dev, ids_chon=chung)
            luu = A[A["date"] == pd.Timestamp(d1)].set_index("id")[ten].reindex(ids_a).to_numpy()
            sai_lech.append(np.nanmax(np.abs(luu - p_a)))
    rows.append(pd.DataFrame({"date": pd.Timestamp(d1), "id": ids0, **out}))
    if n_ % 100 == 0:
        ghi(f"  {n_}/{len(idx)} ngay | {(time.time() - t0) / 60:.1f} phut")
B = pd.concat(rows, ignore_index=True)
B.to_parquet(P, index=False)
ghi(f"Kiem tra tai lap lan A (5 ngay dau, 4 cau hinh): sai lech tuyet doi lon nhat = {max(sai_lech):.2e}")

# ---------------- phan tich
M = A.merge(B, on=["date", "id"], suffixes=("_A", "_B"))
ok = M.dropna(subset=["target"])


def theo_ngay(d, f):
    return d.groupby("date").apply(f, include_groups=False)


def trung_top(d, c, q=0.2):
    a = d[c + "_A"].rank(pct=True) > 1 - q; b = d[c + "_B"].rank(pct=True) > 1 - q
    return (a & b).sum() / max(a.sum(), 1)


ghi(f"\n{M['date'].nunique()} ngay, TB {M.groupby('date').size().mean():.0f} ma/ngay")
ghi("Tuong quan hang (Spearman) giua lan A va lan B theo ngay; trung nhom 20% dau; IC hai lan")
ghi(f"{'Cau hinh':10} {'K':>3} {'TQ TB':>7} {'TQ trung vi':>12} {'TQ min':>7} {'Trung top20%':>13} "
    f"{'IC lan A':>9} {'IC lan B':>9} {'|IC A - B|':>11}")
for ten, (_, _, _, k, _) in CH.items():
    tq = theo_ngay(M, lambda d: stats.spearmanr(d[ten + "_A"], d[ten + "_B"])[0])
    tp = theo_ngay(M, lambda d: trung_top(d, ten))
    ica = theo_ngay(ok, lambda d: stats.spearmanr(d[ten + "_A"], d["target"])[0]).mean()
    icb = theo_ngay(ok, lambda d: stats.spearmanr(d[ten + "_B"], d["target"])[0]).mean()
    ghi(f"{ten:10} {k:>3} {tq.mean():7.3f} {tq.median():12.3f} {tq.min():7.3f} {tp.mean():13.3f} "
        f"{ica:9.4f} {icb:9.4f} {abs(ica - icb):11.4f}")
ghi("\nDoc ket qua: TQ cang gan 1 thi du bao cang it phu thuoc vao cach chia nhom.")
ghi(f"Luu: {P}")
f_log.close()
