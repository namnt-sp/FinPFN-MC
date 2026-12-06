"""Do thoi gian suy luan (CHI DOC, khong ghi de file du lieu/mo hinh nao).
M1 (K=1) va FinPFN-MC (K=20) tren toan mat cat: CSI 500 va VN-100, 50 ngay dau cua tap kiem tra.
Bo 3 ngay dau (khoi dong GPU). Luu ket qua: ../Ketqua/thoi_gian_suy_luan.txt
Chay tu D:\\LuanVan\\Code:  python 45_do_thoi_gian.py   (~5 phut)
"""
import json, hashlib, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import finpfn_mc as F

KQ = Path("../Ketqua")
dev = "cuda" if torch.cuda.is_available() else "cpu"
khoa = json.loads((KQ / "cau_hinh_khoa.json").read_text(encoding="utf-8"))
for k, p in {"mo_hinh_M1": KQ / "tinh_chinh/m1_best.ckpt", "mo_hinh_FinPFN_MC": KQ / "tinh_chinh/mc_best.ckpt",
             "code_finpfn_mc": Path("finpfn_mc.py")}.items():
    if hashlib.sha256(p.read_bytes()).hexdigest() != khoa["dau_van_tay_sha256"][k]:
        raise SystemExit(f"DAU VAN TAY KHONG KHOP: {k}")
m1, c1, _ = F.nap_mo_hinh(KQ / "tinh_chinh/m1_best.ckpt", device=dev)
mc, cm, _ = F.nap_mo_hinh(KQ / "tinh_chinh/mc_best.ckpt", device=dev)
f = open(KQ / "thoi_gian_suy_luan.txt", "w", encoding="utf-8")


def ghi(s):
    print(s); f.write(s + "\n"); f.flush()


def dong_bo():
    if dev == "cuda":
        torch.cuda.synchronize()


ghi(f"Thiet bi: {dev} ({torch.cuda.get_device_name(0) if dev == 'cuda' else 'CPU'})")
for ten, tt, tu, den, bd in [("CSI 500", "csi500", "2023-03-01", "2023-08-31", "2023-05-01"),
                             ("VN-100", "vn100", "2018-11-01", "2019-04-30", "2019-01-01")]:
    df = pd.read_parquet(f"../Data/{tt}_dac_trung.parquet"); nen = pd.read_parquet(f"../Data/nen_{tt}.parquet")
    k1, a1, _ = F.chuan_bi(df, None, tu=tu, den=den)
    kM, aM, _ = F.chuan_bi(df, nen, tu=tu, den=den)
    ng = np.intersect1d(a1, aM)
    idx = [i for i in range(1, len(ng)) if ng[i] >= np.datetime64(bd)][:53]
    tg = {"M1 (K=1)": [], "FinPFN-MC (K=20)": []}; so_ma = []
    for n_, i in enumerate(idx):
        ch = np.intersect1d(F.ghep(k1, ng[i - 1], ng[i])[0], F.ghep(kM, ng[i - 1], ng[i])[0])
        for ten_m, (mo, cr, kho, K) in {"M1 (K=1)": (m1, c1, k1, 1), "FinPFN-MC (K=20)": (mc, cm, kM, 20)}.items():
            dong_bo(); t0 = time.perf_counter()
            F.du_bao_ngay(mo, cr, kho, ng[i - 1], ng[i], K=K, rng=np.random.default_rng([i, K]), device=dev, ids_chon=ch)
            dong_bo()
            if n_ >= 3:
                tg[ten_m].append(time.perf_counter() - t0)
        if n_ >= 3:
            so_ma.append(len(ch))
    ghi(f"{ten}: {len(so_ma)} ngay, TB {np.mean(so_ma):.0f} ma/ngay")
    for k, v in tg.items():
        ghi(f"  {k:18} {np.mean(v):.3f} giay/ngay (do lech {np.std(v):.3f})")
