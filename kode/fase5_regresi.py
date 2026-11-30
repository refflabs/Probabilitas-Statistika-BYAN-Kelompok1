"""
FASE 5 — Regresi |Return| dan log(Volume) BYAN   [revisi 29-11-2026]
Dataset : 3TIC_01_DataHistoris_EventRumorBYAN.xlsx (tidak diubah). Lag = hari bursa sebelumnya. Tidak ada random shuffle.
Model   : M1  |R_t| = b0 + b1 ln V_t + e_t   (regresi sederhana; deskriptif, dipakai untuk menunjukkan pelanggaran asumsi)
          M3  ln V_t = b0 + b1 |R_t| + f1..fp ln V_{t-1..t-p} + g Win_t + e_t   (MODEL UTAMA)
          Lag Y ditambahkan sesuai solusi autokorelasi pada modul. Orde p = lag terkecil (1..5) yang membuat
          DW berada di 1,5–2,5 DAN Breusch-Godfrey(5) p > 0,05.
Uji asumsi klasik (Roadmap/Modul): linearitas (plot residual + Harvey-Collier), multikolinearitas (VIF),
          heteroskedastisitas (Glejser; Breusch-Pagan sebagai pembanding), autokorelasi (Durbin-Watson),
          normalitas residual (Shapiro-Wilk). Uji hipotesis model: uji F (simultan), uji t (parsial), Adjusted R².
          SE: HAC Newey-West (maxlags = 6) karena heteroskedastisitas/autokorelasi; HC3 sebagai pembanding.
Revisi: M2, M2b, regresi median, Cook's distance, RESET, JB, dan long-run multiplier dihapus.
|R| dalam poin persen. Sensitivitas: tanpa Win, lag 1, lag 1–5, per tahun, tanpa 22 Juni 2026.
Pemakaian: python fase5_regresi.py <path_xlsx> <folder_output>
"""
import sys, json, hashlib, warnings
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan, acorr_breusch_godfrey, recursive_olsresiduals
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.stattools import acf
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
HAC_LAG = int(np.floor(4*(649/100)**(2/9)))      # aturan Newey-West: floor(4(n/100)^(2/9)) = 6
SUMBER = "Sumber: data historis BYAN (Yahoo Finance) 2 Jan 2024–1 Okt 2026, diolah Kelompok 1"

d = pd.read_excel(SRC, sheet_name="BYAN_Analysis").dropna(how="all").reset_index(drop=True)
d["t"] = np.arange(len(d))
d["absR"] = d.Return.abs()*100                   # |Return| dalam poin persen
d["lnV"]  = np.log(d.Volume)
for k in range(1, 6): d[f"lnV_l{k}"] = d.lnV.shift(k)     # lag k hari bursa
d["absR_l1"] = d.absR.shift(1)
d["Win"] = (d.Periode_Event != "Normal").astype(int)      # 1 = Pre/Event/Post

# Cek alignment lag: lnV_l1 pada baris t harus sama dengan lnV pada baris t-1
assert np.allclose(d.lnV_l1.values[1:], d.lnV.values[:-1]) and np.isnan(d.lnV_l1.iloc[0])

def harvey_collier(m, order=None):
    """Harvey-Collier: uji t satu sampel pada residual rekursif (H0: rata-rata = 0, hubungan linear).
    Dihitung manual karena fungsi statsmodels menghasilkan NaN bila 'skip' harus diperbesar (dummy Win)."""
    X, Y = m.model.exog, m.model.endog
    if order is not None: X, Y = X[order], Y[order]
    mm = sm.OLS(Y, X).fit(); k = X.shape[1]
    s0 = next(s for s in range(k + 1, len(X)) if np.linalg.matrix_rank(X[:s]) == k)
    rr = recursive_olsresiduals(mm, skip=s0)[3]; rr = rr[np.isfinite(rr)]
    return stats.ttest_1samp(rr, 0).pvalue
def glejser(m):
    g = sm.OLS(np.abs(m.resid), m.model.exog).fit(); return g.f_pvalue
def fit(y, X, df, nama):
    df = df.dropna(subset=[y] + X)
    m  = sm.OLS(df[y], sm.add_constant(df[X])).fit()
    h3 = m.get_robustcov_results("HC3"); hac = m.get_robustcov_results("HAC", maxlags=HAC_LAG)
    hc_p = harvey_collier(m); hc_f = harvey_collier(m, np.argsort(m.fittedvalues.values))
    diag = dict(Model=nama, n=int(m.nobs), R2=m.rsquared, R2_adj=m.rsquared_adj, F_HAC=float(np.squeeze(hac.fvalue)), F_HAC_p=float(np.squeeze(hac.f_pvalue)),
                F_OLS=m.fvalue, F_OLS_p=m.f_pvalue, AIC=m.aic,
                HarveyCollier_p=hc_p, HarveyCollier_urut_prediksi_p=hc_f, Glejser_p=glejser(m), BP_p=het_breuschpagan(m.resid, m.model.exog)[1],
                DW=durbin_watson(m.resid), BG5_p=acorr_breusch_godfrey(m, nlags=5)[1],
                Shapiro_p=stats.shapiro(m.resid).pvalue, Skew_resid=pd.Series(m.resid).skew(), ExKurt_resid=pd.Series(m.resid).kurt(),
                VIF_max=max([variance_inflation_factor(m.model.exog, i) for i in range(1, m.model.exog.shape[1])]) if len(X) > 1 else np.nan)
    co = pd.DataFrame({"Model": nama, "Variabel": m.params.index, "Koefisien": m.params.values,
                       "SE_OLS": m.bse.values, "p_OLS": m.pvalues.values, "SE_HC3": h3.bse, "p_HC3": h3.pvalues,
                       "SE_HAC": hac.bse, "t_HAC": hac.tvalues, "p_HAC": hac.pvalues,
                       "CI95_lo_HAC": hac.conf_int()[:, 0], "CI95_hi_HAC": hac.conf_int()[:, 1]})
    return m, df, diag, co

M = {}
M["M1"] = fit("absR", ["lnV"], d[d.t >= 1], "M1: |R_t| ~ lnV_t")
# Pemilihan orde lag M3 (sampel bersama t >= 5 agar sebanding)
sel = []
for p in range(1, 6):
    X = ["absR"] + [f"lnV_l{k}" for k in range(1, p+1)] + ["Win"]
    m_, _, dg, co_ = fit("lnV", X, d[d.t >= 5], f"p={p}")
    sel.append(dict(p=p, n=dg["n"], DW=dg["DW"], BG5_p=dg["BG5_p"], R2_adj=dg["R2_adj"],
                    b_absR=co_.set_index("Variabel").Koefisien["absR"], p_HAC_absR=co_.set_index("Variabel").p_HAC["absR"]))
sel = pd.DataFrame(sel); P = int(sel.loc[(sel.BG5_p > 0.05) & (sel.DW.between(1.5, 2.5)), "p"].min())
X3 = ["absR"] + [f"lnV_l{k}" for k in range(1, P+1)] + ["Win"]
M["M3"] = fit("lnV", X3, d, f"M3: lnV_t ~ |R_t| + lnV_lag1..{P} + Win_t")

sens = []
for nama, X, sub in [("M3 tanpa Win", ["absR"] + [f"lnV_l{k}" for k in range(1, P+1)], d),
                     ("M3 lag 1 saja", ["absR", "lnV_l1", "Win"], d),
                     ("M3 lag 1–5", ["absR"] + [f"lnV_l{k}" for k in range(1, 6)] + ["Win"], d),
                     ("M3 tanpa 22 Jun 2026", X3, d[d.Date != pd.Timestamp("2026-06-22")]),
                     ("M3 hanya 2024", X3, d[d.Date.dt.year == 2024]), ("M3 hanya 2025 (Win dihapus: tanpa event)", X3[:-1], d[d.Date.dt.year == 2025]),
                     ("M3 hanya 2026", X3, d[d.Date.dt.year == 2026])]:
    m_, df_, dg, co_ = fit("lnV", X, sub, nama); r = co_.set_index("Variabel").loc["absR"]
    sens.append(dict(Analisis=nama, n=dg["n"], b_absR=r.Koefisien, CI_lo=r.CI95_lo_HAC, CI_hi=r.CI95_hi_HAC, p_HAC=r.p_HAC, R2_adj=dg["R2_adj"], DW=dg["DW"]))
sens = pd.DataFrame(sens)

diag = pd.DataFrame([M[k][2] for k in M]); coef = pd.concat([M[k][3] for k in M], ignore_index=True)
m3, df3 = M["M3"][0], M["M3"][1]
b = m3.params
inter = pd.DataFrame([
    dict(Besaran="b1: perubahan lnV per +1 pp |R| (lain tetap)", Nilai=b["absR"]),
    dict(Besaran="Volume × exp(b1) per +1 pp |R|", Nilai=np.exp(b["absR"])),
    dict(Besaran="Volume × exp(5·b1) untuk |R| = 5% vs 0%", Nilai=np.exp(5*b["absR"])),
    dict(Besaran="Σ koefisien lag lnV (persistensi)", Nilai=sum(b[f"lnV_l{k}"] for k in range(1, P+1))),
    dict(Besaran="g: Win (Pre/Event/Post) → Volume × exp(g)", Nilai=np.exp(b["Win"])),
    dict(Besaran="Orde lag terpilih p", Nilai=P), dict(Besaran="HAC maxlags", Nilai=HAC_LAG)])
# Angka pendukung (sebelumnya dari pemeriksaan eksplorasi; dipindah ke skrip pada Fase 7)
m_noA = fit("lnV", [f"lnV_l{k}" for k in range(1, P+1)] + ["Win"], d.loc[df3.index], "M3 tanpa |R_t|")[0]
m_nolag = fit("lnV", ["absR"], d, "lnV ~ |R_t| tanpa lag")[0]
inter = pd.concat([inter, pd.DataFrame([dict(Besaran="R² M3 tanpa |R_t| (sampel sama)", Nilai=m_noA.rsquared),
                                        dict(Besaran="Durbin–Watson model lnV ~ |R_t| tanpa lag", Nilai=durbin_watson(m_nolag.resid))])], ignore_index=True)
pred = pd.DataFrame({"Date": d.loc[df3.index, "Date"].dt.date, "lnV_aktual": df3.lnV, "lnV_fitted": m3.fittedvalues, "Residual": m3.resid})
pred1 = pd.DataFrame({"Date": d.loc[M["M1"][1].index, "Date"].dt.date, "absR_aktual": M["M1"][1].absR, "absR_fitted": M["M1"][0].fittedvalues, "Residual": M["M1"][0].resid})

with pd.ExcelWriter(OUT/"fase5_regresi.xlsx") as xw:
    coef.to_excel(xw, sheet_name="Koefisien", index=False); diag.to_excel(xw, sheet_name="Diagnostik", index=False)
    sel.to_excel(xw, sheet_name="Pemilihan_Lag_M3", index=False); sens.to_excel(xw, sheet_name="Sensitivitas_M3", index=False)
    inter.to_excel(xw, sheet_name="Interpretasi_M3", index=False); pred.to_excel(xw, sheet_name="Prediksi_Residual_M3", index=False)
    pred1.to_excel(xw, sheet_name="Prediksi_Residual_M1", index=False)
    pd.DataFrame(dict(Kunci=["file_sha256", "HAC maxlags", "lag terpilih"], Nilai=[hashlib.sha256(SRC.read_bytes()).hexdigest(), HAC_LAG, P])).to_excel(xw, sheet_name="Metadata", index=False)
(OUT/"model_M3_summary.txt").write_text(str(m3.get_robustcov_results("HAC", maxlags=HAC_LAG).summary()))

# ---------- Visualisasi
plt.rcParams.update({"font.size": 9}); D3 = M["M3"][2]; D1 = M["M1"][2]
m1, df1 = M["M1"][0], M["M1"][1]; xs = np.linspace(df1.lnV.min(), df1.lnV.max(), 50)
fig, ax = plt.subplots(figsize=(7.5, 4.2)); ax.scatter(df1.lnV, df1.absR, s=7, alpha=.5, color="#777", label="Hari bursa")
ax.plot(xs, m1.params["const"] + m1.params["lnV"]*xs, color="#c0504d", label=f"OLS M1: |R| = {m1.params['const']:.2f} + {m1.params['lnV']:.3f}·lnV (R² = {m1.rsquared:.3f})")
ax.set_xlabel("ln(Volume)"); ax.set_ylabel("|Return| (poin persen)"); ax.legend(fontsize=7, loc="upper left")
ax.set_title(f"G5.1 Model M1: sebaran melebar ke kanan (Glejser p = {D1['Glejser_p']:.1e}; DW = {D1['DW']:.2f})", fontsize=10)
fig.text(0.01, 0.01, SUMBER + f". n = {int(m1.nobs)}", fontsize=7, color="#555"); fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(OUT/"G5_1_M1_scatter.png", dpi=160)
fig, axs = plt.subplots(2, 2, figsize=(10, 7))
axs[0, 0].scatter(m3.fittedvalues, m3.resid, s=6, alpha=.5, color="#555"); axs[0, 0].axhline(0, color="k", lw=.8)
axs[0, 0].set_xlabel("Nilai prediksi ln(Volume)"); axs[0, 0].set_ylabel("Residual"); axs[0, 0].set_title(f"Linearitas: residual vs prediksi (Harvey–Collier p = {D3['HarveyCollier_p']:.3f})")
axs[0, 1].scatter(m3.fittedvalues, np.abs(m3.resid), s=6, alpha=.5, color="#555"); axs[0, 1].set_xlabel("Nilai prediksi ln(Volume)"); axs[0, 1].set_ylabel("|Residual|")
axs[0, 1].set_title(f"Heteroskedastisitas: Glejser p = {D3['Glejser_p']:.4f}")
sm.qqplot(m3.resid, line="s", ax=axs[1, 0], markersize=2.5); axs[1, 0].set_title(f"Normalitas residual: Shapiro-Wilk p = {D3['Shapiro_p']:.3f}")
axs[1, 0].set_xlabel("Kuantil Normal teoretis"); axs[1, 0].set_ylabel("Kuantil residual")
ac = acf(m3.resid, nlags=20)[1:]; axs[1, 1].bar(range(1, 21), ac, color="#4f81bd"); ci_ = 1.96/np.sqrt(m3.nobs)
axs[1, 1].axhline(ci_, color="k", ls="--", lw=.8); axs[1, 1].axhline(-ci_, color="k", ls="--", lw=.8); axs[1, 1].set_xlabel("Lag (hari bursa)"); axs[1, 1].set_ylabel("Autokorelasi residual")
axs[1, 1].set_title(f"Autokorelasi: DW = {D3['DW']:.2f} (garis = ±1,96/√n)")
fig.suptitle(f"G5.2 Uji asumsi klasik model utama M3: ln V_t ~ |R_t| + ln V lag 1–{P} + Win_t (n = {int(m3.nobs)}; VIF maks = {D3['VIF_max']:.2f})", fontsize=10)
fig.text(0.01, 0.01, SUMBER, fontsize=7, color="#555"); fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(OUT/"G5_2_M3_diagnostik.png", dpi=160)
c3 = coef[coef.Model.str.startswith("M3") & (coef.Variabel == "absR")].iloc[0]
s_ = pd.concat([pd.DataFrame([dict(Analisis=f"M3 utama (lag 1–{P} + Win)", n=int(m3.nobs), b_absR=b["absR"], CI_lo=c3.CI95_lo_HAC, CI_hi=c3.CI95_hi_HAC)]), sens], ignore_index=True)
fig, ax = plt.subplots(figsize=(9, 4)); yy = np.arange(len(s_))[::-1]
ax.errorbar(s_.b_absR, yy, xerr=[s_.b_absR - s_.CI_lo, s_.CI_hi - s_.b_absR], fmt="o", color="#c0504d", ecolor="#555", capsize=3)
ax.axvline(0, color="k", lw=.8); ax.set_yticks(yy, [f"{a} (n={n})" for a, n in zip(s_.Analisis, s_.n)], fontsize=7.5)
ax.set_xlabel("Koefisien |R_t| (perubahan ln Volume per +1 poin persen |Return|), CI 95% HAC")
fig.suptitle("G5.3 Koefisien |Return| pada model volume menurut spesifikasi dan subperiode", fontsize=10)
fig.text(0.01, 0.01, SUMBER, fontsize=7, color="#555"); fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(OUT/"G5_3_stabilitas.png", dpi=160)

pd.set_option("display.width", 260, "display.max_columns", 30)
for t in [coef.round(5), diag.round(4), sel.round(4), sens.round(4), inter.round(4)]: print(t.to_string(index=False), "\n")
(OUT/"fase5_hasil.json").write_text(coef.to_json(orient="records") + diag.to_json(orient="records"))
