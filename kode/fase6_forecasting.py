"""
FASE 6 — Forecasting BYAN   [revisi 29-11-2026]
Revisi: d ARIMA ditentukan dengan ADF pada data latih saja; Ljung-Box residual data latih ditambahkan (modul);
        kategori kelayakan MASE/MAPE dari tabel modul; uji Diebold-Mariano, re-estimasi bergulir, dan ramalan 10 hari dihapus.
Target utama   : ln(Volume)  (persisten, dapat diramal);  target pembanding: Close (Rp).
Return TIDAK diramal (tidak berautokorelasi; 14% bernilai 0 sehingga MAPE tak terdefinisi) — lihat dokumen.
Horizon        : 1 hari bursa ke depan (one-step-ahead), origin bergulir pada data uji.
Split          : kronologis 80/20 (train = 520 hari pertama, test = 130 hari terakhir). TANPA shuffle.
Aturan anti-leakage: semua parameter (alpha, beta, orde & koefisien ARIMA) diestimasi HANYA dari train lalu DIBEKUKAN.
  Pada test, model hanya memakai nilai aktual sampai hari t untuk meramal t+1 (informasi yang memang tersedia).
  Label event / Periode_Event tidak dipakai sama sekali.
Model          : Naive, SES, Holt (hanya Close), ARIMA(p,d,q) dengan d dari uji ADF pada train dan (p,q) ∈ {0..3}² dipilih AIC pada train.
Pemakaian      : python fase6_forecasting.py <path_xlsx> <folder_output>
"""
import sys, json, hashlib, warnings, itertools
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
SUMBER = "Sumber: data historis BYAN (Yahoo Finance) 2 Jan 2024–1 Okt 2026, diolah Kelompok 1"
d = pd.read_excel(SRC, sheet_name="BYAN_Analysis").dropna(how="all").reset_index(drop=True)
SERI = {"lnV": np.log(d.Volume.values.astype(float)), "Close": d.Close.values.astype(float)}
DATES = d.Date.values

def pilih_d(y):
    """d = 0 jika ADF pada data latih menolak akar unit (p < 0,05); selain itu d = 1."""
    return 0 if adfuller(y)[1] < 0.05 else 1
def kat_mase(v): return "Sangat akurat" if v < 0.5 else "Baik" if v < 0.8 else "Cukup/wajar" if v < 1 else "Tidak akurat"
def kat_mape(v): return "" if not np.isfinite(v) else "Sangat akurat" if v < 10 else "Baik" if v <= 20 else "Cukup/wajar" if v <= 50 else "Tidak akurat"

def ses_path(y, alpha, l0):
    """Ramalan satu langkah SES: yhat[t] = level setelah melihat y[0..t-1]."""
    l, out = l0, np.empty(len(y))
    for t, v in enumerate(y): out[t] = l; l = alpha*v + (1 - alpha)*l
    return out
def holt_path(y, a, b, l0, b0):
    l, tr, out = l0, b0, np.empty(len(y))
    for t, v in enumerate(y):
        out[t] = l + tr; ln = a*v + (1 - a)*(l + tr); tr = b*(ln - l) + (1 - b)*tr; l = ln
    return out

def metrik(y, f, scale, positif):
    e = y - f; r = dict(MAE=np.mean(np.abs(e)), RMSE=np.sqrt(np.mean(e**2)), MASE=np.mean(np.abs(e))/scale, ME=np.mean(e))
    r["MAPE_%"] = np.mean(np.abs(e/y))*100 if positif else np.nan
    return r
def jalankan(target, frac):
    y = SERI[target]; n = len(y); ntr = int(round(frac*n)); tr, te = y[:ntr], y[ntr:]
    scale = np.mean(np.abs(np.diff(tr)))              # MAE naive in-sample (train) untuk MASE
    hasil, pred, info = {}, {"Date": DATES[ntr:], "Aktual": te}, {}
    # Naive: yhat[t] = y[t-1]
    pred["Naive"] = y[ntr-1:n-1]
    # SES (alpha & level awal diestimasi dari train)
    s = SimpleExpSmoothing(tr, initialization_method="estimated").fit()
    a, l0 = s.params["smoothing_level"], s.params["initial_level"]
    pred["SES"] = ses_path(y, a, l0)[ntr:]
    info["SES"] = dict(alpha=a, l0=l0, LB10_train_p=acorr_ljungbox(tr[1:] - ses_path(tr, a, l0)[1:], lags=[10]).lb_pvalue.iloc[0])
    # Holt (hanya Close: target dengan tren yang dapat dibenarkan)
    if target == "Close":
        h = ExponentialSmoothing(tr, trend="add", initialization_method="estimated").fit()
        pa = h.params; pred["Holt"] = holt_path(y, pa["smoothing_level"], pa["smoothing_trend"], pa["initial_level"], pa["initial_trend"])[ntr:]
        fh = holt_path(tr, pa["smoothing_level"], pa["smoothing_trend"], pa["initial_level"], pa["initial_trend"])
        info["Holt"] = dict(alpha=pa["smoothing_level"], beta=pa["smoothing_trend"], l0=pa["initial_level"], b0=pa["initial_trend"],
                            LB10_train_p=acorr_ljungbox(tr[1:] - fh[1:], lags=[10]).lb_pvalue.iloc[0])
    # ARIMA: d dari uji stasioneritas train; (p,q) dipilih AIC pada train
    dd = pilih_d(tr); grid = []
    for p, q in itertools.product(range(4), range(4)):
        try: grid.append((ARIMA(tr, order=(p, dd, q), trend="n" if dd else "c").fit().aic, p, q))
        except Exception: pass
    grid.sort(); _, p, q = grid[0]
    res = ARIMA(tr, order=(p, dd, q), trend="n" if dd else "c").fit()
    full = res.apply(y)                                     # parameter train DIBEKUKAN, diterapkan ke seluruh deret
    gp = full.get_prediction(start=ntr, end=n-1, dynamic=False)
    ci = np.asarray(gp.conf_int(alpha=0.05))
    pred["ARIMA"] = gp.predicted_mean
    pred["ARIMA_PI95_lo"], pred["ARIMA_PI95_hi"] = ci[:, 0], ci[:, 1]
    info["ARIMA"] = dict(order=(p, dd, q), aic=res.aic, params=dict(zip(res.param_names, np.round(res.params, 5))),
                         LB10_train_p=acorr_ljungbox(res.resid[dd:], lags=[10]).lb_pvalue.iloc[0],
                         PI95_cakupan_test=float(np.mean((te >= ci[:, 0]) & (te <= ci[:, 1]))),
                         grid_top5=[(round(g[0], 1), g[1], g[2]) for g in grid[:5]])
    pred = pd.DataFrame(pred)
    model = [c for c in pred.columns if c not in ("Date", "Aktual", "ARIMA_PI95_lo", "ARIMA_PI95_hi")]
    for m in model:
        e = te - pred[m].values
        hasil[m] = dict(Target=target, Split=f"{int(frac*100)}/{100-int(frac*100)}", Model=m, n_train=ntr, n_test=len(te),
                        **metrik(te, pred[m].values, scale, target == "Close"),
                        LB10_p_error=acorr_ljungbox(e, lags=[10]).lb_pvalue.iloc[0])
        hasil[m]["LB10_p_residual_train"] = (acorr_ljungbox(np.diff(tr), lags=[10]).lb_pvalue.iloc[0] if m == "Naive" else info[m]["LB10_train_p"])
        hasil[m]["Kategori_MASE"] = kat_mase(hasil[m]["MASE"]); hasil[m]["Kategori_MAPE"] = kat_mape(hasil[m]["MAPE_%"])
    return pd.DataFrame(hasil.values()), pred, info, res, ntr, dd

ALL, PRED, INFO = [], {}, {}
for tg in ["lnV", "Close"]:
    for fr in [0.8, 0.7]:
        m_, p_, i_, r_, ntr, dd = jalankan(tg, fr); ALL.append(m_)
        if fr == 0.8: PRED[tg], INFO[tg] = p_, (i_, r_, ntr, dd)
ALL = pd.concat(ALL, ignore_index=True)

# Pembanding (BUKAN dasar pemilihan): MAE satu langkah IN-SAMPLE pada train, untuk menunjukkan bahwa kecocokan train ≠ kinerja test
ins = []
for tg in ["lnV", "Close"]:
    y = SERI[tg]; ntr_ = INFO[tg][2]; tr = y[:ntr_]; r_ = INFO[tg][1]; sc = np.mean(np.abs(np.diff(tr)))
    ins.append(dict(Target=tg, Model="Naive", MAE_train=np.mean(np.abs(np.diff(tr))), MASE_train=1.0))
    fA = r_.get_prediction(start=1, end=ntr_-1, dynamic=False).predicted_mean
    ins.append(dict(Target=tg, Model="ARIMA", MAE_train=np.mean(np.abs(tr[1:] - fA)), MASE_train=np.mean(np.abs(tr[1:] - fA))/sc))
    a_ = INFO[tg][0]["SES"]; fS = ses_path(tr, a_["alpha"], a_["l0"])[1:]
    ins.append(dict(Target=tg, Model="SES", MAE_train=np.mean(np.abs(tr[1:] - fS)), MASE_train=np.mean(np.abs(tr[1:] - fS))/sc))
    sd = dict(Target=tg, Model="SD perubahan harian: train (kolom MAE_train) vs test (kolom MASE_train)", MAE_train=np.std(np.diff(tr)), MASE_train=np.std(np.diff(y[ntr_-1:])))
    ins.append(sd)
ins = pd.DataFrame(ins)

# Desain: uji stasioneritas & musiman pada train 80%
ntr = INFO["lnV"][2]; tr_d = d.iloc[:ntr]
des = []
for nm, x in [("lnV", SERI["lnV"][:ntr]), ("Close", SERI["Close"][:ntr]), ("Δ lnV", np.diff(SERI["lnV"][:ntr])), ("Δ Close", np.diff(SERI["Close"][:ntr]))]:
    des.append(dict(Seri=nm, ADF_p=adfuller(x)[1], ACF1=pd.Series(x).autocorr(1), ACF5=pd.Series(x).autocorr(5)))
des = pd.DataFrame(des)
mus = pd.DataFrame([dict(Uji="Kruskal–Wallis ln V menurut hari dalam minggu (train)", p=stats.kruskal(*[g.values for _, g in pd.Series(SERI['lnV'][:ntr]).groupby(tr_d.Date.dt.weekday.values)]).pvalue),
                    dict(Uji="Kruskal–Wallis Return menurut hari dalam minggu (train)", p=stats.kruskal(*[g.dropna().values for _, g in tr_d.Return.groupby(tr_d.Date.dt.weekday)]).pvalue),
                    dict(Uji="Ljung–Box Return lag 10 (train)", p=acorr_ljungbox(tr_d.Return.dropna(), lags=[10]).lb_pvalue.iloc[0])])

with pd.ExcelWriter(OUT/"fase6_forecasting.xlsx") as xw:
    des.to_excel(xw, sheet_name="Desain_Stasioneritas", index=False); mus.to_excel(xw, sheet_name="Desain_Musiman", index=False)
    ALL.to_excel(xw, sheet_name="Evaluasi", index=False); ins.to_excel(xw, sheet_name="InSample_Train", index=False)
    for tg in PRED: PRED[tg].assign(Date=pd.to_datetime(PRED[tg].Date).dt.date).to_excel(xw, sheet_name=f"Prediksi_{tg}", index=False)
    pd.DataFrame([dict(Target=tg, Model=m, **{k: str(v) for k, v in INFO[tg][0][m].items()}) for tg in INFO for m in INFO[tg][0]]).to_excel(xw, sheet_name="Parameter", index=False)
    pd.DataFrame(dict(Kunci=["file_sha256", "split utama", "n_train", "n_test", "awal test"],
                      Nilai=[hashlib.sha256(SRC.read_bytes()).hexdigest(), "80/20", ntr, len(d) - ntr, str(pd.Timestamp(DATES[ntr]).date())])).to_excel(xw, sheet_name="Metadata", index=False)

# ---------- Visualisasi
plt.rcParams.update({"font.size": 9}); WC = {"Naive": "#999", "SES": "#4f81bd", "Holt": "#9bbb59", "ARIMA": "#c0504d"}
ev_dates = d.Date[d.Event == 1].values
# G6.1 aktual vs prediksi pada test (kedua target)
fig, axs = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
for ax, tg, yl in [(axs[0], "lnV", "ln(Volume)"), (axs[1], "Close", "Close (Rp)")]:
    P = PRED[tg]; ax.plot(P.Date, P.Aktual, "k-", lw=1.2, label="Aktual")
    if "ARIMA_PI95_lo" in P.columns:
        ax.fill_between(P.Date, P.ARIMA_PI95_lo, P.ARIMA_PI95_hi, color=WC["ARIMA"], alpha=.16, label="PI 95% ARIMA")
    for m in [c for c in P.columns if c not in ("Date", "Aktual", "ARIMA_PI95_lo", "ARIMA_PI95_hi")]:
        mase = ALL.query("Target==@tg and Model==@m and Split=='80/20'").MASE.iloc[0]
        ax.plot(P.Date, P[m], color=WC[m], lw=.9, alpha=.85, label=f"{m} (MASE {mase:.3f})")
    for e_ in ev_dates:
        if e_ >= P.Date.iloc[0]: ax.axvline(e_, color="#e6a03c", lw=.7, ls=":")
    ax.set_ylabel(yl); ax.legend(fontsize=7, ncol=3, loc="upper left")
axs[0].set_title("ln(Volume)"); axs[1].set_title("Close")
fig.suptitle("G6.1 Aktual vs ramalan satu langkah pada data uji (13 Mar–1 Okt 2026, 130 hari) beserta PI 95% ARIMA; garis titik oranye = tanggal event", fontsize=9.5)
fig.text(0.01, 0.01, SUMBER + ". Parameter diestimasi dari train (520 hari) dan dibekukan", fontsize=7, color="#555"); fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(OUT/"G6_1_aktual_vs_ramalan.png", dpi=160)
# G6.2 Error ramalan ARIMA vs Naive pada test + ACF error ARIMA (lnV)
from statsmodels.tsa.stattools import acf
P = PRED["lnV"]; eA = P.Aktual - P.ARIMA; eN = P.Aktual - P.Naive
fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), gridspec_kw={"width_ratios": [2, 1, 1]})
axs[0].plot(P.Date, eN, color="#999", lw=.9, label="Naive"); axs[0].plot(P.Date, eA, color="#c0504d", lw=.9, label="ARIMA"); axs[0].axhline(0, color="k", lw=.6)
axs[0].set_ylabel("Error ln(Volume) = aktual − ramalan"); axs[0].legend(fontsize=7); axs[0].set_title("Error ramalan pada data uji"); axs[0].tick_params(axis="x", labelrotation=30)
ac = acf(eA, nlags=15)[1:]; axs[1].bar(range(1, 16), ac, color="#c0504d"); b_ = 1.96/np.sqrt(len(eA))
axs[1].axhline(b_, ls="--", color="k", lw=.7); axs[1].axhline(-b_, ls="--", color="k", lw=.7); axs[1].set_xlabel("Lag"); axs[1].set_ylabel("ACF error ARIMA")
lb = ALL.query("Target=='lnV' and Model=='ARIMA' and Split=='80/20'").LB10_p_error.iloc[0]; axs[1].set_title(f"ACF error ARIMA (LB10 p = {lb:.3f})")
stats.probplot(eA, plot=axs[2]); axs[2].set_title("Q-Q error ARIMA"); axs[2].set_xlabel("Kuantil Normal"); axs[2].set_ylabel("Kuantil error")
fig.suptitle("G6.2 Diagnostik error ramalan ln(Volume) pada data uji", fontsize=10)
fig.text(0.01, 0.01, SUMBER, fontsize=7, color="#555"); fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(OUT/"G6_2_error.png", dpi=160)
pd.set_option("display.width", 260, "display.max_columns", 30)
print(des.round(4).to_string(index=False)); print(mus.to_string(index=False)); print(ALL.round(4).to_string(index=False)); print(ins.round(4).to_string(index=False))
for tg in INFO: print(tg, json.dumps({k: {kk: str(vv) for kk, vv in v.items()} for k, v in INFO[tg][0].items()}, indent=1, ensure_ascii=False))
(OUT/"fase6_hasil.json").write_text(ALL.to_json(orient="records"))
