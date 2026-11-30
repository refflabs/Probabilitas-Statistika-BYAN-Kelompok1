"""
FASE 3 — Distribusi Kontinu dan Distribution Fitting untuk Return harian BYAN   [revisi 29-11-2026]
Dataset : 3TIC_01_DataHistoris_EventRumorBYAN.xlsx (tidak diubah)
Target  : Return_t (signed), n = 649. Tidak ada observasi yang dihapus pada analisis utama.
Kandidat: Normal (pembanding baku), Student-t (ekor tebal), Laplace (ekor eksponensial; diminta prompt kelompok).
          NIG dihapus pada revisi (di luar materi; tidak mengubah kesimpulan).
Alur    : sama dengan alur fitting pada tugas probabilitas: MLE -> AIC -> uji KS -> Q-Q plot.
GoF     : uji Kolmogorov-Smirnov biasa. Karena parameter diestimasi dari data yang sama, p-value KS biasa
          KONSERVATIF (cenderung terlalu besar), sehingga bila p < 0,05 penolakan tetap sah.
Sensitivitas: (1) Return != 0 (n = 557); (2) tanpa 22 Juni 2026 (batas harga disesuaikan, Return +23,00%).
Pemakaian: python fase3_distribusi.py <path_xlsx> <folder_output>
"""
import sys, json, hashlib, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
SUMBER = "Sumber: data historis BYAN (Yahoo Finance) 3 Jan 2024–1 Okt 2026, diolah Kelompok 1"
TGL_PENYESUAIAN = pd.Timestamp("2026-06-22")
DIST = {"Normal": stats.norm, "Student-t": stats.t, "Laplace": stats.laplace}
PNAMA = {"Normal": ["μ (loc)", "σ (scale)"], "Student-t": ["ν (df)", "μ (loc)", "s (scale)"], "Laplace": ["μ (loc)", "b (scale)"]}
WARNA = {"Normal": "#1f77b4", "Student-t": "#d62728", "Laplace": "#2ca02c"}

d = pd.read_excel(SRC, sheet_name="BYAN_Analysis").dropna(how="all")
r = d.dropna(subset=["Return"])
x_all = r.Return.values.astype(float)
x_nz = x_all[x_all != 0]
x_no22 = r.loc[r.Date != TGL_PENYESUAIAN, "Return"].values.astype(float)

# ---------- 1. Statistik deskriptif (acuan interpretasi: Lembar Pertemuan 4)
s = pd.Series(x_all); q1, q2, q3 = np.percentile(x_all, [25, 50, 75]); iqr = q3 - q1
lo_f, hi_f = q1 - 1.5*iqr, q3 + 1.5*iqr
desk = pd.DataFrame([
    ("n", len(x_all)), ("Mean", s.mean()), ("SD (ddof=1)", s.std()), ("Median", q2),
    ("Q1", q1), ("Q3", q3), ("IQR", iqr), ("Min", s.min()), ("Max", s.max()),
    ("Tanggal Return maksimum", str(r.loc[r.Return.idxmax(), "Date"].date())),
    ("Skewness (sampel, pandas)", s.skew()), ("Excess kurtosis (sampel, pandas; Normal = 0)", s.kurt()),
    ("Skewness kuartil Bowley (Q3+Q1−2Q2)/(Q3−Q1)", (q3 + q1 - 2*q2)/iqr),
    ("Skewness tanpa 5 Return terbesar (sampel)", pd.Series(np.sort(x_all)[:-5]).skew()),
    ("Skewness tanpa 22 Juni 2026 (sampel)", pd.Series(x_no22).skew()),
    ("Excess kurtosis tanpa 22 Juni 2026 (sampel)", pd.Series(x_no22).kurt()),
    ("Pagar bawah IQR (Q1 − 1,5 IQR)", lo_f), ("Pagar atas IQR (Q3 + 1,5 IQR)", hi_f),
    ("Jumlah calon outlier IQR", int(((x_all < lo_f) | (x_all > hi_f)).sum())),
    ("Jumlah Return = 0", int((x_all == 0).sum())), ("Proporsi Return = 0", (x_all == 0).mean())],
    columns=["Statistik", "Nilai"])

# ---------- 2. Fitting MLE + AIC + KS
def fit(dist, x):
    p = dist.fit(x); ll = float(dist.logpdf(x, *p).sum()); k = len(p)
    ks = stats.kstest(x, dist.cdf, args=p)
    return p, ll, 2*k - 2*ll, ks.statistic, ks.pvalue

hasil, par_rows, fits = [], [], {}
for label, x in [("Utama: semua Return (n=649)", x_all), ("Sensitivitas: Return ≠ 0 (n=557)", x_nz),
                 ("Sensitivitas: tanpa 22 Jun 2026 (n=648)", x_no22)]:
    for nm, dist in DIST.items():
        p, ll, aic, ks, pks = fit(dist, x)
        hasil.append(dict(Analisis=label, Distribusi=nm, k=len(p), n=len(x), lnL=ll, AIC=aic, KS=ks, p_KS=pks))
        for pn, pv in zip(PNAMA[nm], p): par_rows.append(dict(Analisis=label, Distribusi=nm, Parameter=pn, Estimasi=pv))
        if label.startswith("Utama"): fits[nm] = p
hasil = pd.DataFrame(hasil); par = pd.DataFrame(par_rows)
for a in hasil.Analisis.unique():
    m = hasil.Analisis == a
    hasil.loc[m, "ΔAIC"] = hasil.loc[m, "AIC"] - hasil.loc[m, "AIC"].min()
    hasil.loc[m, "Keputusan KS (α=0,05)"] = np.where(hasil.loc[m, "p_KS"] <= 0.05, "Tolak H0", "Gagal tolak H0")

# ---------- 3. Probabilitas ekor dan kuantil: empiris vs model
tails = [("P(R < −10%)", lambda F: F(-0.10), lambda x: (x < -0.10).mean()),
         ("P(R > 10%)", lambda F: 1 - F(0.10), lambda x: (x > 0.10).mean()),
         ("P(|R| ≤ 0,5%)", lambda F: F(0.005) - F(-0.005), lambda x: (np.abs(x) <= 0.005).mean())]
tail = pd.DataFrame([{"Besaran": t, "Empiris": fe(x_all), "n empiris": int(round(fe(x_all)*len(x_all))),
                      **{nm: fm(lambda v, nm=nm: DIST[nm].cdf(v, *fits[nm])) for nm in DIST}} for t, fm, fe in tails])
kuant = pd.DataFrame([{"Kuantil": f"{q:.0%}", "Empiris": np.quantile(x_all, q), **{nm: DIST[nm].ppf(q, *fits[nm]) for nm in DIST}}
                      for q in [0.01, 0.99]])

# ---------- 4. AIC per tahun (pelengkap)
yr = []
for y, g in r.groupby(r.Date.dt.year):
    xv = g.Return.values; row = {"Tahun": y, "n": len(xv)}
    for nm, dist in DIST.items(): row[f"AIC {nm}"] = fit(dist, xv)[2]
    row["AIC terendah"] = min(DIST, key=lambda nm: row[f"AIC {nm}"]); yr.append(row)
yr = pd.DataFrame(yr)

with pd.ExcelWriter(OUT/"fase3_distribusi.xlsx") as xw:
    desk.to_excel(xw, sheet_name="Deskriptif", index=False); par.to_excel(xw, sheet_name="Parameter", index=False)
    hasil.to_excel(xw, sheet_name="Perbandingan_Fit", index=False); tail.to_excel(xw, sheet_name="Ekor", index=False)
    kuant.to_excel(xw, sheet_name="Kuantil", index=False); yr.to_excel(xw, sheet_name="Per_Tahun", index=False)
    pd.DataFrame(dict(Kunci=["file_sha256", "scipy"], Nilai=[hashlib.sha256(SRC.read_bytes()).hexdigest(),
                 __import__("scipy").__version__])).to_excel(xw, sheet_name="Metadata", index=False)

# ---------- 5. Visualisasi
plt.rcParams.update({"font.size": 9})
grid = np.linspace(-0.16, 0.24, 4001)
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4))
axs[0].hist(x_all*100, bins=np.arange(-15.25, 23.5, 0.5), density=True, color="#ccc", edgecolor="#999", label="Empiris (bin 0,5%)")
for nm in DIST: axs[0].plot(grid*100, DIST[nm].pdf(grid, *fits[nm])/100, color=WARNA[nm], lw=1.3, label=nm)
axs[0].set_xlim(-8, 8); axs[0].set_xlabel("Return harian (%)"); axs[0].set_ylabel("Densitas (per 1%)")
axs[0].set_title("Pusat distribusi (−8% s.d. 8%)"); axs[0].legend(fontsize=7)
axs[0].annotate(f"{(x_all==0).sum()} Return = 0\n({(x_all==0).mean():.1%})", xy=(1.0, 0.82), xycoords=("data", "axes fraction"), fontsize=7)
h, e = np.histogram(x_all, bins=np.arange(-0.16, 0.245, 0.01), density=True); c = (e[:-1] + e[1:])/2
axs[1].semilogy(c[h > 0]*100, h[h > 0]/100, "ko", ms=3, label="Empiris (bin 1%)")
for nm in DIST: axs[1].semilogy(grid*100, DIST[nm].pdf(grid, *fits[nm])/100, color=WARNA[nm], lw=1.3, label=nm)
axs[1].annotate("22 Jun 2026: +23,0%\n(batas harga disesuaikan)", xy=(22.6, 0.002), xytext=(9, 0.5), fontsize=7, arrowprops=dict(arrowstyle="->", lw=.7))
axs[1].set_ylim(1e-5, 1e2); axs[1].set_xlabel("Return harian (%)"); axs[1].set_ylabel("Densitas (per 1%, skala log)")
axs[1].set_title("Seluruh rentang, skala log (ekor)"); axs[1].legend(fontsize=7, loc="upper left")
fig.suptitle("G3.1 Histogram Return harian BYAN dan PDF hasil fitting MLE (n = 649)", fontsize=10)
fig.text(0.01, 0.01, SUMBER, fontsize=7, color="#555"); fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(OUT/"G3_1_histogram_pdf.png", dpi=160)

fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.6)); xs = np.sort(x_all); pp = (np.arange(1, len(xs) + 1) - 0.5)/len(xs)
for ax, nm in zip(axs, DIST):
    th = DIST[nm].ppf(pp, *fits[nm]); ax.plot(th*100, xs*100, ".", ms=3, color=WARNA[nm])
    lim = [-25, 25]; ax.plot(lim, lim, "k--", lw=.8); ax.set_xlim(lim); ax.set_ylim(lim)
    pk = hasil[(hasil.Analisis.str.startswith("Utama")) & (hasil.Distribusi == nm)].p_KS.iloc[0]
    ax.set_title(f"{nm} (p KS = {pk:.1e})"); ax.set_xlabel("Kuantil teoretis (%)")
axs[0].set_ylabel("Kuantil empiris Return (%)")
fig.suptitle("G3.2 Q-Q plot Return BYAN terhadap tiga distribusi hasil fitting (garis putus-putus = kecocokan sempurna)", fontsize=10)
fig.text(0.01, 0.01, SUMBER + ". Sumbu dipotong pada ±25%", fontsize=7, color="#555")
fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(OUT/"G3_2_qqplot.png", dpi=160)

pd.set_option("display.width", 250, "display.max_columns", 30)
for t in [desk, par, hasil.round(5), tail, kuant, yr]: print(t.to_string(index=False), "\n")
(OUT/"fase3_hasil.json").write_text(hasil.to_json(orient="records", force_ascii=False))
