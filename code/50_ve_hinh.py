"""Ve Hinh 2 va Hinh 3 cua bai bao truc tiep tu ket qua da luu (CHI DOC, khong chay mo hinh).
  Hinh 2: tong tich luy rank IC theo ngay cua M1, tron chinh va FinPFN-MC (A: CSI 500, B: VN-100).
  Hinh 3: rank IC trung binh va do on dinh xep hang tren VN-100.
Doc:  ../Ketqua/kiem_tra_csi500/ic_theo_ngay.csv, ../Ketqua/kiem_tra_vn100/ic_theo_ngay.csv,
      ../Ketqua/kiem_tra_vn100/on_dinh_theo_ngay.csv
Ra:   ../Ketqua/hinh/hinh2.png|pdf, hinh3.png|pdf, va ../Ketqua/hinh/so_lieu_hinh.txt (so lieu doi chieu)
Chay tu thu muc code:  python 50_ve_hinh.py        (nhan tieng Viet)
                       python 50_ve_hinh.py en     (nhan tieng Anh, cho ban tieng Anh)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

KQ = Path(__file__).resolve().parent.parent / "Ketqua"
RA = KQ / "hinh"
RA.mkdir(exist_ok=True)
EN = len(sys.argv) > 1 and sys.argv[1].lower() == "en"


def T(vi, en):
    return en if EN else vi


def so(x, d):
    s = f"{x:.{d}f}".replace("-", "−")
    return s if EN else s.replace(".", ",")


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
MAU = {"MC": "#1f4e79", "Tron chinh": "#6fa0cf", "M1": "#8c8c8c"}
NHAN = {"M1": "M1", "MC": "FinPFN-MC", "Ridge": "Ridge", "LGBM": "LightGBM",
        "Tron chinh": T("Trộn chính", "Main blend")}

csi = pd.read_csv(KQ / "kiem_tra_csi500/ic_theo_ngay.csv", parse_dates=["date"]).set_index("date")
vn = pd.read_csv(KQ / "kiem_tra_vn100/ic_theo_ngay.csv", parse_dates=["date"]).set_index("date")
od = pd.read_csv(KQ / "kiem_tra_vn100/on_dinh_theo_ngay.csv", parse_dates=["date"]).set_index("date")

# ---------------- Hinh 2
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9))
for ax, (ten, df) in zip(axs, [(T("(A) CSI 500, 5/2023–6/2026", "(A) CSI 500, May 2023–Jun 2026"), csi),
                               (T("(B) VN-100, 2019–2024", "(B) VN-100, 2019–2024"), vn)]):
    for m, lw in [("M1", 1.4), ("Tron chinh", 1.4), ("MC", 1.8)]:
        ax.plot(df.index, df[m].cumsum(), color=MAU[m], lw=lw, label=NHAN[m])
    ax.set_title(ten, fontsize=10, loc="left")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: so(v, 0)))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.tick_params(labelsize=9)
axs[0].set_ylabel(T("Rank IC tích lũy", "Cumulative rank IC"))
axs[0].legend(frameon=False, fontsize=9)
fig.tight_layout()
for duoi in ("png", "pdf"):
    fig.savefig(RA / f"hinh2.{duoi}")
plt.close(fig)

# ---------------- Hinh 3
mh = ["M1", "MC", "Ridge", "LGBM", "Tron chinh"]
ic_tb, od_tb = vn[mh].mean(), od[mh].mean()
lech = {"M1": (6, 4), "MC": (6, -12), "Ridge": (6, 2), "LGBM": (6, 4), "Tron chinh": (-8, 6)}
fig, ax = plt.subplots(figsize=(4.6, 3.2))
for m in mh:
    ax.plot(ic_tb[m], od_tb[m], "o", ms=8, color=MAU.get(m, MAU["M1"]))
    ax.annotate(NHAN[m], (ic_tb[m], od_tb[m]), xytext=lech[m], textcoords="offset points", fontsize=9,
                ha="right" if m == "Tron chinh" else "left")
ax.set_xlabel(T("Rank IC trung bình", "Mean rank IC"))
ax.set_ylabel(T("Độ ổn định xếp hạng", "Rank stability"))
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: so(v, 3)))
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: so(v, 1)))
ax.set_xlim(0.038, 0.072)
ax.set_ylim(0.15, 0.72)
for duoi in ("png", "pdf"):
    fig.savefig(RA / f"hinh3.{duoi}")
plt.close(fig)

# ---------------- So lieu doi chieu voi bai bao
dong = [f"Hinh 2 - rank IC TB CSI 500: " + ", ".join(f"{NHAN[m]} {csi[m].mean():.4f}" for m in ("M1", "Tron chinh", "MC")),
        f"Hinh 2 - rank IC TB VN-100 ({len(vn)} ngay): " + ", ".join(f"{NHAN[m]} {vn[m].mean():.4f}" for m in ("M1", "Tron chinh", "MC")),
        "Hinh 3 - VN-100 (IC TB; do on dinh TB):"]
dong += [f"   {NHAN[m]:12} {ic_tb[m]:.4f}; {od_tb[m]:.3f}" for m in mh]
(RA / "so_lieu_hinh.txt").write_text("\n".join(dong), encoding="utf-8")
print("\n".join(dong))
print(f"Luu: {RA}")
