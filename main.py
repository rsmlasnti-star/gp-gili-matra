"""
Stabilitas Weighted dan Preemptive Goal Programming terhadap Variasi
Kapasitas Kapal Wisata Gili Matra, Lombok Utara.

Jalankan:  python main.py
Kebutuhan: pip install -r requirements.txt   (numpy, scipy>=1.9, pandas, matplotlib)

Gaya penulisan mengikuti syntax praktikum Goal Programming (Modul Acara 4):
vektor variabel bernama + idx, A_eq untuk kendala tujuan, A_hard untuk kendala
keras, linprog(method="highs"), dan Lexicographic bertahap dengan kunci epsilon.

Keluaran di folder hasil/:
    data_parameter.csv        parameter model + label nyata/asumsi/dihitung
    hasil_skenario.csv        22 penyelesaian (11 skenario kapasitas x 2 metode)
    ringkasan_stabilitas.csv  E min/maks/rata-rata, rentang R, lambda maks
    sensitivitas.csv          uji bobot, urutan prioritas, D_i, theta, rho
    sensitivitas_rinci.csv    solusi lengkap uji Weighting 5:3:2 dan Lexicographic G1>G3>G2
    gambar1_E_vs_delta.png    E(delta) untuk Weighting dan Lexicographic
    gambar2_kursi.png         kursi terpakai vs kapasitas tersedia
"""

import os

import numpy as np
import pandas as pd
from scipy.optimize import linprog

OUT = "hasil"
EPS = 1e-6

# =============================================================================
# CELL 1: Data (Tabel 1-3 artikel)
# =============================================================================
H_S = (150 + 170 + 200) / 3          # ribu Rp, harga snorkeling shared boat [10]-[12]  nyata
H_D = 640                            # ribu Rp, harga fun dive [13]                      nyata
RHO = 10_350_704 / 12_709_400        # rasio biaya/pendapatan usaha selam [5]            asumsi
P_D = 50                             # ribu Rp, iuran lingkungan per penyelam [2]        nyata
Q, R, N_KAPAL = 40, 4, 13            # kursi/trip [10], trip/hari [10,11], kapal         nyata, nyata, asumsi
THETA = 0.75                         # proporsi wisatawan berwisata bahari [4]           asumsi
KUNJUNGAN_2025 = 741_705             # kunjungan Kec. Pemenang 2025 [1]                  nyata
U_D = 490                            # permintaan selam per hari [5]                     nyata
S_I = [0.728, 0.076, 0.196]          # porsi kunjungan T, M, A tahun 2014 [2]            nyata
V_S, V_D = 1, 2                      # v_j: ruang kursi per peserta (S, D)             asumsi
DDK_SELAM = [1074 + 55, 336 + 95, 480 + 144 + 118]   # T, M, A dari 7 titik layak [5],[6]  nyata
TUTUPAN = [8.08, 34.61, 19.89]       # % tutupan karang keras T, M, A [3]               nyata
DDK_SNORKEL_T = 11                   # DDK snorkeling Gili Trawangan [4]                 nyata

GILI = ["T", "M", "A"]
DELTAS = [round(-0.20 + 0.04 * k, 2) for k in range(11)]
BOBOT = (3, 2, 5)                    # w1 laba, w2 wisatawan, w3 terumbu
PRIORITAS = ["G3", "G1", "G2"]       # P1 terumbu > P2 laba > P3 wisatawan

# Urutan variabel
names = ["xS", "xDT", "xDM", "xDA",
         "d1-", "d1+", "d2-", "d2+",
         "d3T-", "d3T+", "d3M-", "d3M+", "d3A-", "d3A+"]
n = len(names)
idx = {nm: i for i, nm in enumerate(names)}
integrality = np.array([1, 1, 1, 1] + [0] * (n - 4))   # x bilangan bulat, deviasi kontinu
bounds = [(0, None)] * n


def parameter(theta=THETA, rho=RHO, skala_d=1.0):
    """Menurunkan parameter model (Pers. 1 dan Tabel 1-3)."""
    m_s = (1 - rho) * H_S
    m_d = (1 - rho) * H_D - P_D
    t_w = round(theta * KUNJUNGAN_2025 / 365)
    t_l = round((U_D * m_d + (t_w - U_D) * m_s) / 1000) * 1000
    ddk_snorkel = [DDK_SNORKEL_T * t / TUTUPAN[0] for t in TUTUPAN]
    d = [round((DDK_SELAM[i] + round(ddk_snorkel[i])) * skala_d) for i in range(3)]
    return dict(m_s=m_s, m_d=m_d, T_W=t_w, T_L=t_l, D=d, C0=N_KAPAL * Q * R,
                U_Di=[round(s * U_D) for s in S_I], ddk_snorkel=ddk_snorkel)


def model(p):
    """Kendala tujuan (A_eq) dan kendala keras tanpa kapasitas (A_hard)."""
    m_s, m_d, D = p["m_s"], p["m_d"], p["D"]
    #               xS   xDT  xDM  xDA  d1- d1+ d2- d2+ d3T- d3T+ d3M- d3M+ d3A- d3A+
    A_eq = np.array([
        [m_s, m_d, m_d, m_d,  1, -1,  0,  0,   0,   0,   0,   0,   0,   0],   # G1 laba       (5)
        [  1,   1,   1,   1,  0,  0,  1, -1,   0,   0,   0,   0,   0,   0],   # G2 wisatawan  (6)
        [  1,   1,   0,   0,  0,  0,  0,  0,   1,  -1,   0,   0,   0,   0],   # G3 Trawangan  (7)
        [  1,   0,   1,   0,  0,  0,  0,  0,   0,   0,   1,  -1,   0,   0],   # G3 Meno       (7)
        [  1,   0,   0,   1,  0,  0,  0,  0,   0,   0,   0,   0,   1,  -1],   # G3 Air        (7)
    ])
    b_eq = [p["T_L"], p["T_W"], *D]

    A_hard = np.zeros((4, n))
    A_hard[0, :4] = [V_S, V_D, V_D, V_D]           # kapasitas armada (2), ruas kanan per skenario
    for i, v in enumerate(["xDT", "xDM", "xDA"]):  # permintaan selam per gili (3)
        A_hard[i + 1, idx[v]] = 1
    b_hard = [None, *p["U_Di"]]
    return A_eq, b_eq, A_hard, b_hard


def vektor_tujuan(p):
    """Deviasi tak diinginkan yang dinormalisasi (Tabel 4) sebagai vektor biaya."""
    g = {k: np.zeros(n) for k in ["G1", "G2", "G3"]}
    g["G1"][idx["d1-"]] = 1 / p["T_L"]
    g["G2"][idx["d2-"]] = 1 / p["T_W"]
    for i, gl in enumerate(GILI):
        g["G3"][idx[f"d3{gl}+"]] = 1 / p["D"][i]
    return g


def solve(c, p, delta, A_extra=None, b_extra=None):
    """Selesaikan: min c.x terhadap kendala keras + tujuan (+ kendala tambahan)."""
    A_eq, b_eq, A_hard, b_hard = model(p)
    b_ub = list(b_hard)
    b_ub[0] = round((1 + delta) * p["C0"])         # C(delta) = (1 + delta) C0
    A_ub = A_hard
    if A_extra is not None:
        A_ub = np.vstack([A_hard, A_extra])
        b_ub = b_ub + list(b_extra)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, integrality=integrality, method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return res


# =============================================================================
# CELL 2: Weighting, Pers. (8)
# =============================================================================
def weighting(p, delta, bobot=BOBOT):
    g = vektor_tujuan(p)
    c = bobot[0] * g["G1"] + bobot[1] * g["G2"] + bobot[2] * g["G3"]
    return solve(c, p, delta).x


# =============================================================================
# CELL 3: Lexicographic bertahap, Pers. (9)-(10)
# =============================================================================
def lexicographic(p, delta, prioritas=PRIORITAS):
    g = vektor_tujuan(p)
    kunci_A, kunci_b = [], []
    for tujuan in prioritas:
        c = g[tujuan]
        res = solve(c, p, delta,
                    np.array(kunci_A) if kunci_A else None,
                    kunci_b if kunci_b else None)
        kunci_A.append(c)                      # kunci: a_k <= a_k* + eps
        kunci_b.append(res.fun + EPS)
    return res.x


# =============================================================================
# CELL 4: Evaluasi yang sama untuk kedua metode, Pers. (11)-(13)
# =============================================================================
def laporan(p, x, metode, delta):
    xs, xdt, xdm, xda = (int(round(v)) for v in x[:4])
    dive = xdt + xdm + xda
    laba = p["m_s"] * xs + p["m_d"] * dive
    wis = xs + dive
    beban = [xs + xdt, xs + xdm, xs + xda]
    g1 = max(0.0, p["T_L"] - laba) / p["T_L"]
    g2 = max(0.0, p["T_W"] - wis) / p["T_W"]
    g3 = [max(0.0, beban[i] - p["D"][i]) / p["D"][i] for i in range(3)]
    return dict(Metode=metode, delta=delta, kapasitas=round((1 + delta) * p["C0"]),
                xS=xs, xDT=xdt, xDM=xdm, xDA=xda, kursi=V_S * xs + V_D * dive,
                laba=round(laba, 1), wisatawan=wis,
                beban_T=beban[0], beban_M=beban[1], beban_A=beban[2],
                dev_laba=g1, dev_wisatawan=g2, dev_T=g3[0], dev_M=g3[1], dev_A=g3[2],
                E=g1 + g2 + sum(g3) / 3, lam=max(g1, g2, *g3))


def sapuan(p, metode, **kw):
    """11 skenario kapasitas untuk satu metode."""
    f = weighting if metode == "Weighting" else lexicographic
    return pd.DataFrame([laporan(p, f(p, d, **kw), metode, d) for d in DELTAS])


def rentang(df):
    return df["E"].max() - df["E"].min()


# =============================================================================
# CELL 5: Keluaran
# =============================================================================
def tabel_parameter(p):
    rows = [
        ("h_S", "Harga snorkeling (ribu Rp/peserta)", round(H_S, 1), "[10]-[12]", "nyata"),
        ("h_D", "Harga fun dive (ribu Rp/peserta)", H_D, "[13]", "nyata"),
        ("rho", "Rasio biaya terhadap harga", round(RHO, 3), "[5]", "asumsi"),
        ("p_D", "Iuran lingkungan per penyelam (ribu Rp)", P_D, "[2]", "nyata"),
        ("m_S", "Laba per peserta snorkeling (ribu Rp)", round(p["m_s"], 1), "Pers. (1)", "dihitung"),
        ("m_D", "Laba per peserta selam (ribu Rp)", round(p["m_d"], 1), "Pers. (1)", "dihitung"),
        ("q", "Kursi per kapal per trip", Q, "[10]", "nyata"),
        ("r", "Trip per hari", R, "[10],[11]", "nyata"),
        ("n", "Jumlah kapal wisata laut", N_KAPAL, "kalibrasi", "asumsi"),
        ("C0", "Kapasitas dasar (kursi/hari)", p["C0"], "n*q*r", "dihitung"),
        ("theta", "Proporsi wisatawan berwisata bahari", THETA, "[4]", "asumsi"),
        ("T_W", "Target wisatawan (orang/hari)", p["T_W"], "[1]", "dihitung"),
        ("T_L", "Target laba (ribu Rp/hari)", p["T_L"], "-", "asumsi"),
        ("U_D", "Permintaan selam (orang/hari)", U_D, "[5]", "nyata"),
        ("v_S, v_D", "Ruang kursi per peserta snorkeling, selam", f"{V_S}, {V_D}", "-", "asumsi"),
    ]
    for i, gl in enumerate(GILI):
        rows += [
            (f"U_D{gl}", f"Batas permintaan selam {gl}", p["U_Di"][i], "s_i*U_D", "dihitung"),
            (f"DDK_selam_{gl}", f"DDK selam {gl}", DDK_SELAM[i], "[5],[6]", "nyata"),
            (f"DDK_snorkel_{gl}", f"DDK snorkeling {gl}", round(p["ddk_snorkel"][i]), "[3],[4]",
             "nyata" if gl == "T" else "asumsi"),
            (f"D_{gl}", f"Batas kunjungan terumbu {gl}", p["D"][i], "Tabel 3", "dihitung"),
        ]
    return pd.DataFrame(rows, columns=["simbol", "keterangan", "nilai", "sumber", "label"])


def gambar(hasil, lgp_laba):
    """Gambar 1: E(delta). Gambar 2: kursi terpakai vs kapasitas tersedia."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import FuncFormatter
    except ImportError:
        print("(matplotlib tidak ada; gambar dilewati)")
        return
    # format angka Indonesia: koma desimal, titik ribuan
    def id_angka(v, desimal):
        return f"{v:,.{desimal}f}".replace(",", "_").replace(".", ",").replace("_", ".")
    xs = [d * 100 for d in DELTAS]
    seri = [("Weighting 3:2:5", hasil["Weighting"], "o-", 9),
            (r"Lexicographic G3$\succ$G1$\succ$G2", hasil["Lexicographic"], "s--", 5),
            (r"Lexicographic G1$\succ$G3$\succ$G2 (uji)", lgp_laba, "^:", 6)]

    fig, ax = plt.subplots(figsize=(6, 3.6))
    for label, df, gaya, ms in seri:
        ax.plot(xs, df["E"], gaya, ms=ms, label=f"{label}, R = {id_angka(rentang(df), 3)}")
    ax.set_xlabel("Perubahan kapasitas armada, δ (%)")
    ax.set_ylabel("Total deviasi ternormalisasi, E")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: id_angka(v, 2)))
    ax.set_xticks(xs)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "gambar1_E_vs_delta.png"), dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(xs, hasil["Weighting"]["kapasitas"], "k-", lw=2, label="Kapasitas tersedia C(δ)")
    for label, df, gaya, ms in seri:
        ax.plot(xs, df["kursi"], gaya, ms=ms, label=f"Kursi terpakai: {label}")
    ax.set_xlabel("Perubahan kapasitas armada, δ (%)")
    ax.set_ylabel("Kursi per hari")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: id_angka(v, 0)))
    ax.set_xticks(xs)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "gambar2_kursi.png"), dpi=300)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    pd.set_option("display.width", 200)
    p = parameter()
    tabel_parameter(p).to_csv(os.path.join(OUT, "data_parameter.csv"), index=False)
    print(f"m_S = {p['m_s']:.1f}, m_D = {p['m_d']:.1f} ribu Rp | T_W = {p['T_W']} | "
          f"T_L = {p['T_L']} | C0 = {p['C0']} | D = {p['D']} | U_Di = {p['U_Di']}\n")

    # Analisis utama: 11 skenario x 2 metode = 22 penyelesaian
    hasil = {"Weighting": sapuan(p, "Weighting"), "Lexicographic": sapuan(p, "Lexicographic")}
    semua = pd.concat(hasil.values(), ignore_index=True)
    semua.round(4).to_csv(os.path.join(OUT, "hasil_skenario.csv"), index=False)
    tampil = ["delta", "kapasitas", "xS", "xDT", "xDM", "xDA", "kursi", "laba", "wisatawan",
              "dev_laba", "dev_wisatawan", "dev_T", "dev_M", "dev_A", "E"]
    for m, df in hasil.items():
        print(f"=== {m} ===")
        print(df[tampil].round(4).to_string(index=False), "\n")

    ringkas = pd.DataFrame([dict(Metode=m, E_min=df["E"].min(), E_maks=df["E"].max(),
                                 E_rata2=df["E"].mean(), R=rentang(df), lambda_maks=df["lam"].max())
                            for m, df in hasil.items()]).round(4)
    ringkas.to_csv(os.path.join(OUT, "ringkasan_stabilitas.csv"), index=False)
    print("=== Ringkasan kestabilan ===")
    print(ringkas.to_string(index=False), "\n")

    # Analisis sensitivitas
    sens = []
    for b in [(3, 2, 5), (1, 1, 1), (5, 3, 2)]:
        sens.append(("bobot Weighting", ":".join(map(str, b)), "Weighting",
                     rentang(sapuan(p, "Weighting", bobot=b))))
    for urut in [["G3", "G1", "G2"], ["G1", "G3", "G2"], ["G1", "G2", "G3"]]:
        sens.append(("prioritas Lexicographic", " > ".join(urut), "Lexicographic",
                     rentang(sapuan(p, "Lexicographic", prioritas=urut))))
    for uji, nama, kw in [("batas terumbu", "D_i x0,8", dict(skala_d=0.8)),
                          ("batas terumbu", "D_i x1,2", dict(skala_d=1.2)),
                          ("proporsi wisata bahari", "theta = 0,60", dict(theta=0.60)),
                          ("proporsi wisata bahari", "theta = 0,90", dict(theta=0.90)),
                          ("rasio biaya", "rho = 0,75", dict(rho=0.75)),
                          ("rasio biaya", "rho = 0,85", dict(rho=0.85))]:
        pp = parameter(**kw)
        for m in ["Weighting", "Lexicographic"]:
            sens.append((uji, nama, m, rentang(sapuan(pp, m))))
    sens = pd.DataFrame(sens, columns=["uji", "skenario", "metode", "R"]).round(4)
    sens.to_csv(os.path.join(OUT, "sensitivitas.csv"), index=False)
    print("=== Sensitivitas (rentang R) ===")
    print(sens.to_string(index=False), "\n")

    # Rincian solusi uji sensitivitas yang mengubah komposisi paket (subbab 3.5)
    rinci = pd.concat([
        sapuan(p, "Weighting", bobot=(5, 3, 2)).assign(uji="Weighting 5:3:2"),
        sapuan(p, "Lexicographic", prioritas=["G1", "G3", "G2"]).assign(uji="Lexicographic G1>G3>G2"),
    ], ignore_index=True)
    rinci.round(4).to_csv(os.path.join(OUT, "sensitivitas_rinci.csv"), index=False)
    print("=== Rincian uji: Weighting 5:3:2 dan Lexicographic G1>G3>G2 ===")
    print(rinci[["uji"] + tampil].round(4).to_string(index=False))

    # Titik batas bobot (Modul 4.11.4): solusi dasar bertahan selama w3 > batas
    for w1, w2 in [(3, 2), (5, 3)]:
        batas = p["D"][1] * (w1 * p["m_s"] / p["T_L"] + w2 / p["T_W"])
        print(f"Titik batas bobot terumbu untuk w1 = {w1}, w2 = {w2}: w3 > {batas:.2f}")

    gambar(hasil, sapuan(p, "Lexicographic", prioritas=["G1", "G3", "G2"]))
    print(f"\nSemua keluaran tersimpan di folder '{OUT}/'.")


if __name__ == "__main__":
    main()
