"""Hinh 1 - So do FinPFN-MC, ve dung kich thuoc in (rong 7 inch), chu >= 8 pt.
Chay: python hinh1_so_do_finpfn_mc.py  ->  hinh1_finpfn_mc.pdf / .svg / .eps (vector) va .png (300 dpi).
He toa do: 1 don vi = 0,1 inch (truc x 0-70, truc y 0-33)."""
import random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

XAM, DAM, NHAT, NEN = "#6e6e6e", "#1f4e79", "#6a9fd4", "#f2f5f9"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "path"})
fig = plt.figure(figsize=(7.0, 3.3))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 70); ax.set_ylim(0, 33); ax.axis("off")
HOP = []                                             # (x, y, w, h, [cac doi tuong chu ben trong]) de tu kiem tra


def hop(x, y, w, h, mau=NEN, vien=DAM, lw=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=mau, ec=vien, lw=lw))
    HOP.append((x, y, w, h, [])); return HOP[-1][4]


def chu(ds, *a, **k):
    t = ax.text(*a, **k); ds.append(t); return t


def mui_ten(x1, y1, x2, y2, mau=DAM):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9,
                                 color=mau, lw=1.1, shrinkA=0, shrinkB=0))


def bang(x, y, co_nhan):
    cot = [(9.0, "10 đặc trưng", "white"), (2.2, "R", NHAT), (2.2, "L", NHAT),
           (2.2, "y" if co_nhan else "?", "#d9d9d9" if co_nhan else "white")]
    cx = x
    for w, nhan, mau in cot:
        ax.text(cx + w / 2, y + 7.3, nhan, ha="center", va="bottom", fontsize=8,
                color="black" if (co_nhan or nhan != "?") else XAM)
        for i in range(5):
            ax.add_patch(Rectangle((cx, y + i * 1.4), w, 1.4, fc=mau, ec="#b0b0b0", lw=0.5))
        cx += w
    ax.add_patch(Rectangle((x, y), cx - x, 7.0, fill=False, ec=DAM, lw=0.9))
    return cx


# ---- (1) hai bang va mo hinh phu tro
x_ket = bang(1.5, 21.5, True)
ax.text(1.5, 30.6, "Ngữ cảnh: ngày t−1", fontsize=8.5, fontweight="bold", color=DAM)
bang(1.5, 1.5, False)
ax.text(1.5, 10.6, "Truy vấn: ngày t", fontsize=8.5, fontweight="bold", color=DAM)
b = hop(1.5, 13.4, 15.6, 5.4, mau="white", vien=NHAT)
chu(b, 9.3, 16.1, "(1) Ridge, LightGBM\nhọc lại mỗi tháng\n→ hạng R, L", ha="center", va="center",
    fontsize=8, linespacing=1.25)
mui_ten(14.9, 18.8, 14.9, 21.5, NHAT)
mui_ten(14.9, 13.4, 14.9, 10.0, NHAT)

# ---- (2) K phan hoach
b = hop(20.5, 1.5, 15.5, 30.0)
chu(b, 28.25, 29.2, "(2) K = 20 phân hoạch", ha="center", va="center", fontsize=8.5, fontweight="bold", color=DAM)
chu(b, 28.25, 25.8, "mỗi lần chia thành\ng = round(n/50) nhóm", ha="center", va="center", fontsize=8, linespacing=1.25)
for k, (nhan, y0) in enumerate([("k = 1", 19.0), ("k = 2", 14.0), ("k = K", 5.5)]):
    chu(b, 21.2, y0 + 0.9, nhan, va="center", fontsize=8)
    random.seed(k + 3); seq = [i % 2 for i in range(10)]; random.shuffle(seq)
    for j, gi in enumerate(seq):
        ax.add_patch(Rectangle((24.9 + j * 1.02, y0), 0.95, 1.8, fc=[DAM, NHAT][gi], ec="white", lw=0.3))
chu(b, 30.0, 10.0, "⋮", ha="center", va="center", fontsize=11)
mui_ten(x_ket + 0.4, 25.0, 20.5, 22.0)
mui_ten(x_ket + 0.4, 5.0, 20.5, 8.0)

# ---- (3) mo hinh
b = hop(41.0, 8.5, 13.0, 16.0, mau="white", lw=1.3)
chu(b, 47.5, 21.6, r"$f_\theta$", ha="center", va="center", fontsize=12, color=DAM)
chu(b, 47.5, 17.6, "TabPFN v2\ntinh chỉnh", ha="center", va="center", fontsize=8, linespacing=1.25)
chu(b, 47.5, 12.0, "(3) cỡ nhóm\nm ~ U{30,…,60}", ha="center", va="center", fontsize=8,
    fontweight="bold", color=DAM, linespacing=1.25)
mui_ten(36.0, 16.5, 41.0, 16.5)
ax.text(38.5, 17.4, "K·g\nnhóm", ha="center", va="bottom", fontsize=8, color=XAM, linespacing=1.1)

# ---- dau ra
b = hop(57.0, 8.5, 12.5, 16.0)
chu(b, 63.25, 21.6, "Gộp K lần", ha="center", va="center", fontsize=8.5, fontweight="bold", color=DAM)
chu(b, 63.25, 17.4, "trung vị\nmỗi nhóm", ha="center", va="center", fontsize=8, linespacing=1.25)
chu(b, 63.25, 12.2, r"$\hat{y}_{i,t}=\frac{1}{K}\sum_k \hat{y}^{(k)}_{i,t}$", ha="center", va="center", fontsize=9)
mui_ten(54.0, 16.5, 57.0, 16.5)

for duoi in ["pdf", "svg", "eps", "png"]:
    fig.savefig(f"hinh1_finpfn_mc.{duoi}", dpi=300 if duoi == "png" else None)

# ---- tu kiem tra: chu khong tran vien hop, khong ra ngoai khung hinh
r = fig.canvas.get_renderer(); tf = ax.transData
loi = []
for x, y, w, h, ds in HOP:
    (x0, y0), (x1, y1) = tf.transform((x, y)), tf.transform((x + w, y + h))
    for t in ds:
        e = t.get_window_extent(r)
        if e.x0 < x0 + 1 or e.x1 > x1 - 1 or e.y0 < y0 + 1 or e.y1 > y1 - 1:
            loi.append(t.get_text().replace("\n", " "))
W, H = fig.get_size_inches() * fig.dpi
loi += [t.get_text() for t in ax.texts if (lambda e: e.x0 < 0 or e.y0 < 0 or e.x1 > W or e.y1 > H)(t.get_window_extent(r))]
print("Chu tran vien:", loi or "khong")
print("Co chu nho nhat:", min(t.get_fontsize() for t in ax.texts), "pt | kich thuoc", fig.get_size_inches(), "inch")
