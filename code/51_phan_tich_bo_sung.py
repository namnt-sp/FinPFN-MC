"""Phan tich bo sung SAU KIEM DINH (cac dong danh dau dao trong Bang 7 va Bang 8 cua bai bao).
CHI DOC ket qua da luu cua cac lan chay da khoa; khong chay mo hinh, khong ghi de file nao.
  (1) Chenh lech rank IC theo ngay (Newey-West do tre 5): FinPFN-MC - (M1+K) va M1 - LightGBM, 3 tap kiem tra.
  (2) Do on dinh xep hang tren VN-100 cua M1, M1+K, FinPFN-MC (K=1), FinPFN-MC (K=20).
  (3) Tuong quan Spearman trung binh theo ngay giua du bao cac mo hinh tren VN-100.
p chua hieu chinh da kiem dinh (phan tich mo ta).
Doc: ../Ketqua/kiem_tra_csi500|csi300/ic_theo_ngay.csv, ../Ketqua/kiem_tra_vn100/du_bao_ngay.parquet
Ra:  ../Ketqua/phan_tich_bo_sung.txt
Chay tu thu muc code:  python 51_phan_tich_bo_sung.py   (~1 phut, khong can GPU)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

KQ = Path(__file__).resolve().parent.parent / "Ketqua"
dong = []


def ghi(s=""):
    print(s); dong.append(s)


def nw_se(x, L=5):
    x = np.asarray(x, float) - np.mean(x); n = len(x); s = x @ x / n
    for l in range(1, L + 1):
        s += 2 * (1 - l / (L + 1)) * (x[l:] @ x[:-l]) / n
    return np.sqrt(s / n)


def chenh(ten, d):
    d = np.asarray(d, float); t = d.mean() / nw_se(d)
    ghi(f"  {ten:28} {d.mean():+.4f} | t = {t:5.2f} | p hai phia = {2 * stats.norm.sf(abs(t)):.3g}")


def ic_ngay(df, cot):
    return df.groupby("date")[cot + ["target"]].apply(
        lambda x: pd.Series({m: x[m].rank().corr(x["target"].rank()) for m in cot}))


# ---------------- (1) chenh lech rank IC
ghi("(1) Chenh lech rank IC theo ngay (Newey-West do tre 5; p chua hieu chinh)")
for tt in ("csi500", "csi300"):
    ic = pd.read_csv(KQ / f"kiem_tra_{tt}" / "ic_theo_ngay.csv")
    ghi(f" {tt.upper()} ({len(ic)} ngay)")
    chenh("FinPFN-MC - (M1+K)", ic["MC"] - ic["M1+K"])
    chenh("M1 - LightGBM", ic["M1"] - ic["LGBM"])

d = pd.read_parquet(KQ / "kiem_tra_vn100" / "du_bao_ngay.parquet")
d["Tron chinh"] = d.groupby("date")[["M1", "Ridge", "LGBM"]].rank(pct=True).mean(axis=1)
dl = d.dropna(subset=["target"])
ic = ic_ngay(dl, ["M1", "M1+K", "MC", "LGBM"])
ghi(f" VN-100 ({len(ic)} ngay)")
chenh("FinPFN-MC - (M1+K)", ic["MC"] - ic["M1+K"])
chenh("M1 - LightGBM", ic["M1"] - ic["LGBM"])

# ---------------- (2) do on dinh xep hang (giao cac ma co mat o ca hai ngay)
ghi("\n(2) Do on dinh xep hang VN-100 (tuong quan Spearman du bao hai ngay lien tiep)")
mo = ["M1", "M1+K", "MC_K1", "MC"]
G = {k: v.set_index("id") for k, v in d.groupby("date")}
ngay = sorted(G); od = {m: [] for m in mo}
for a, b in zip(ngay[:-1], ngay[1:]):
    ids = G[a].index.intersection(G[b].index)
    for m in mo:
        od[m].append(G[a].loc[ids, m].rank().corr(G[b].loc[ids, m].rank()))
for m, ten in zip(mo, ["M1", "M1 + K (K = 20)", "FinPFN-MC (K = 1)", "FinPFN-MC (K = 20)"]):
    ghi(f"  {ten:20} {np.nanmean(od[m]):.3f}")

# ---------------- (3) tuong quan giua du bao cac mo hinh
ghi("\n(3) Tuong quan Spearman trung binh theo ngay giua du bao (VN-100)")
for a, b in [("M1", "LGBM"), ("MC", "LGBM"), ("MC", "Tron chinh")]:
    r = dl.groupby("date")[[a, b]].apply(lambda x: x[a].rank().corr(x[b].rank()))
    ghi(f"  {a} ~ {b:12} {r.mean():.2f}")

(KQ / "phan_tich_bo_sung.txt").write_text("\n".join(dong), encoding="utf-8")
print(f"\nLuu: {KQ / 'phan_tich_bo_sung.txt'}")
