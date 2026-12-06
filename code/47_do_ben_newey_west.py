"""Do ben H1, H2 theo do tre Newey-West 1, 5, 10, 20. Ra: ../Ketqua/do_ben_newey_west.txt"""
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats

KQ = Path(__file__).resolve().parent.parent / "Ketqua"
dong = []
def ghi(s): print(s); dong.append(s)

def nw_se(x, L):
    x = np.asarray(x) - np.mean(x); n = len(x); s = x @ x / n
    for l in range(1, L + 1):
        s += 2 * (1 - l / (L + 1)) * (x[l:] @ x[:-l]) / n
    return np.sqrt(s / n)

def bao_cao(ten, d):
    d = np.asarray(d); se5 = nw_se(d, 5)
    ghi(f"{ten}: chenh lech {d.mean():+.4f} | KTC95% (tre 5) [{d.mean()-1.96*se5:+.4f}; {d.mean()+1.96*se5:+.4f}]")
    for L in (1, 5, 10, 20):
        t = d.mean() / nw_se(d, L)
        ghi(f"   tre {L:2d}: t = {t:6.2f} | p hai phia = {2*stats.norm.sf(abs(t)):.2e}")

for tt in ("csi500", "csi300"):
    ic = pd.read_csv(KQ / f"kiem_tra_{tt}" / "ic_theo_ngay.csv")
    bao_cao(f"H1 {tt}: MC - M1", ic["MC"] - ic["M1"])

d = pd.read_parquet(KQ / "kiem_tra_vn100" / "du_bao_ngay.parquet")
dl = d.dropna(subset=["target"])
ic = dl.groupby("date").apply(lambda x: pd.Series({m: x[m].rank().corr(x["target"].rank()) for m in ("M1", "MC")}))
bao_cao("H2 VN-100 IC: MC - M1", ic["MC"] - ic["M1"])

G = {k: v.set_index("id") for k, v in d.groupby("date")}; ngay = sorted(G); od = []
for a, b in zip(ngay[:-1], ngay[1:]):
    ids = G[a].index.intersection(G[b].index)
    od.append([G[a].loc[ids, m].rank().corr(G[b].loc[ids, m].rank()) for m in ("M1", "MC")])
od = np.array(od)
bao_cao("H2 VN-100 on dinh: MC - M1", od[:, 1] - od[:, 0])

(KQ / "do_ben_newey_west.txt").write_text("\n".join(dong), encoding="utf-8")
print("Luu: ../Ketqua/do_ben_newey_west.txt")