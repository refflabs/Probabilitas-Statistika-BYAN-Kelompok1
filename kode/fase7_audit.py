"""
FASE 7 — Audit independen  [revisi 29-11-2026: disesuaikan dengan metode dan laporan revisi].
Prinsip: angka kunci dihitung ULANG dari file Excel mentah dengan implementasi yang ditulis terpisah
(tidak mengimpor fungsi dari skrip Fase 1–6), lalu dibandingkan dengan (a) angka yang tertulis di dokumen
laporan dan (b) output Excel tiap fase. Status: 5 = Verified correct, 1 = Confirmed error, 2 = Potential error.
Status: "Verified correct" bila |laporan − hitung ulang| <= toleransi, selain itu "Confirmed error".
Bagian akhir memindai teks laporan (markdown) untuk metode yang sudah dihapus dan angka lama yang sudah dikoreksi.
Pemakaian: python fase7_audit.py <path_xlsx> <folder_out_fase (berisi f1..f6)> <folder_output> [folder_markdown_laporan]
"""
import sys, json, hashlib, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats, special, optimize
from statsmodels.stats.multitest import multipletests

SRC, ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
MD = Path(sys.argv[4]) if len(sys.argv) > 4 else None
X = pd.read_excel(SRC, sheet_name="BYAN_Analysis").dropna(how="all").reset_index(drop=True)
EV = pd.read_excel(SRC, sheet_name="Event_Rumor").dropna(how="all").dropna(axis=1, how="all")
rows = []
def cek(fase, lokasi, besaran, laporan, hitung, tol, ket=""):
    ok = (abs(float(laporan) - float(hitung)) <= tol) if np.isfinite(hitung) else False
    rows.append(dict(Fase=fase, Lokasi_laporan=lokasi, Besaran=besaran, Angka_laporan=laporan, Hitung_ulang=hitung,
                     Toleransi=tol, Status="Verified correct" if ok else "Confirmed error", Catatan=ket))

C = X.Close.values.astype(float); V = X.Volume.values.astype(float); n0 = len(X)
R = np.r_[np.nan, C[1:]/C[:-1] - 1]; A = np.abs(R); L = np.log(V)
r = R[1:]; a = A[1:]

# ======================= FASE 1
cek(1, "F1 §4 S2", "Jumlah baris", 650, n0, 0)
cek(1, "F1 §4 S4", "Missing Return", 1, int(X.Return.isna().sum()), 0)
cek(1, "F1 §4 F1", "Maks |Return Excel − hitung ulang|", 0, np.nanmax(np.abs(X.Return.values - R)), 1e-12)
viol = int(((X.High < X[["Open","Close"]].max(axis=1)) | (X.Low > X[["Open","Close"]].min(axis=1)) | (X.High < X.Low)).sum())
cek(1, "F1 §4 O2–O4", "Pelanggaran OHLC", 0, viol, 0)
# label periode — implementasi vektor (jarak ke event sebelumnya/berikutnya)
tau = np.array(sorted(int(np.flatnonzero(X.Date.values == np.datetime64(t))[0]) for t in EV.Tanggal)); idx = np.arange(n0)
dprev = np.array([min([i - t for t in tau if t <= i], default=10**6) for i in idx]); dnext = np.array([min([t - i for t in tau if t >= i], default=10**6) for i in idx])
lab = np.where(dprev == 0, "Event", np.where((dprev <= 5) & (dprev <= dnext), "Post", np.where(dnext <= 5, "Pre", "Normal")))
cek(1, "F1 §4 E3", "Perbedaan label vs Excel", 0, int((lab != X.Periode_Event.values).sum()), 0)
for p, v in zip(["Normal","Pre","Event","Post"], [580, 31, 8, 31]): cek(1, "F1 §4 E4", f"n {p}", v, int((lab == p).sum()), 0)
cover = np.zeros(n0, int)
for t in tau: cover[max(0, t-5):t+6] += 1
cek(1, "F1 §4 E5", "Hari dalam >1 jendela", 17, int((cover > 1).sum()), 0)
offg = ~((X[["Open","High","Low","Close"]] % 25 == 0).all(axis=1)).values
cek(1, "F1 §4 P1", "Baris di luar grid Rp25", 578, int(offg.sum()), 0)
cek(1, "F1 §4 P1", "Baris terakhir di luar grid = 19 Jun 2026 (indeks)", 577, int(np.flatnonzero(offg).max()), 0)
cek(1, "F1 §4 V1", "Volume bukan kelipatan 100", 0, int((V % 100 != 0).sum()), 0)
wk = pd.bdate_range(X.Date.min(), X.Date.max()).difference(pd.DatetimeIndex(X.Date))
cek(1, "F1 §4 T2", "Hari kerja hilang", 68, len(wk), 0)
# P4 — grid search independen dengan langkah lebih kasar lalu halus
b = 578; sub = X.iloc[b-60:b][["Open","High","Low","Close"]].values.astype(float)
fs = np.round(np.arange(0.95, 1.0, 0.0001), 4); sc = [np.mean(np.abs(sub/f/25 - np.round(sub/f/25)) < 0.02) for f in fs]
fh = fs[int(np.argmax(sc))]
cek(1, "F1 §4 P4", "Faktor penyesuaian f", 0.9757, fh, 0.00005)
cek(1, "Tabel 4.1", "Return mentah 22 Jun 2026 (%)", 20.01, (C[578]/(C[577]/fh) - 1)*100, 0.01)
cek(1, "Tabel 4.1/4.2", "Return data 22 Jun 2026 (%)", 23.00, R[578]*100, 0.005)
cek(1, "Tabel 4.1", "Close mentah 19 Jun 2026 (Rp)", 10999, C[577]/fh, 1.0)

# ======================= FASE 3 (Statistik Deskriptif Return — Tabel 4.2 Jalur B)
s_r = pd.Series(r)
cek(3, "Tabel 4.2", "n Return", 649, len(r), 0)
cek(3, "Tabel 4.2", "Rata-rata Return (%)", -0.04, s_r.mean()*100, 0.005)
cek(3, "Tabel 4.2", "Median Return (%)", 0.00, np.median(r)*100, 0.005)
cek(3, "Tabel 4.2", "Simpangan baku Return (%)", 2.73, s_r.std(ddof=1)*100, 0.005)
q1, q2, q3 = np.percentile(r, [25, 50, 75]); iq = q3 - q1
cek(3, "Tabel 4.2", "Q1 Return (%)", -0.66, q1*100, 0.005)
cek(3, "Tabel 4.2", "Q3 Return (%)", 0.29, q3*100, 0.005)
cek(3, "Tabel 4.2", "IQR Return (%)", 0.95, iq*100, 0.005)
cek(3, "Tabel 4.2", "Minimum Return (%)", -14.88, r.min()*100, 0.005)
cek(3, "Tabel 4.2", "Maksimum Return (%)", 23.00, r.max()*100, 0.005)
cek(3, "Tabel 4.2", "Pagar bawah IQR (%)", -2.08, (q1 - 1.5*iq)*100, 0.005)
cek(3, "Tabel 4.2", "Pagar atas IQR (%)", 1.72, (q3 + 1.5*iq)*100, 0.005)
cek(3, "Tabel 4.2", "Calon outlier IQR", 95, int(((r < q1 - 1.5*iq) | (r > q3 + 1.5*iq)).sum()), 0)
cek(3, "Tabel 4.2", "Skewness (sampel, pandas)", 2.78, s_r.skew(), 0.005)
cek(3, "Tabel 4.2", "Excess kurtosis terkoreksi", 27.66, s_r.kurt(), 0.005)
cek(3, "Tabel 4.2", "Skewness Bowley", -0.38, (q3 + q1 - 2*q2)/(q3 - q1), 0.005)
cek(3, "Tabel 4.2", "Skewness tanpa 5 terbesar", -0.69, pd.Series(np.sort(r)[:-5]).skew(), 0.005)
cek(3, "Tabel 4.2", "Skewness tanpa 22 Jun (sampel)", 2.24, pd.Series(np.delete(r, 577)).skew(), 0.01)
cek(3, "Tabel 4.2", "Excess kurtosis tanpa 22 Jun", 25.78, pd.Series(np.delete(r, 577)).kurt(), 0.005)
cek(3, "Tabel 4.2", "Hari Return = 0", 92, int((r == 0).sum()), 0)

# ======================= FASE 5 (OLS, HC3 & HAC dengan aljabar matriks sendiri — Tabel 4.3, 4.4, 4.5, 4.7)
df = pd.DataFrame({"y": L, "A": A*100, "L1": pd.Series(L).shift(1), "L2": pd.Series(L).shift(2), "L3": pd.Series(L).shift(3),
                   "W": (lab != "Normal").astype(float)}).dropna()
Xm = np.c_[np.ones(len(df)), df[["A","L1","L2","L3","W"]].values]; yv = df.y.values
beta = np.linalg.solve(Xm.T@Xm, Xm.T@yv); e = yv - Xm@beta; nM, k = Xm.shape
R2 = 1 - (e@e)/((yv - yv.mean())@(yv - yv.mean()))
cek(5, "Tabel 4.3", "n M3", 647, nM, 0)
cek(5, "Tabel 4.3", "R² M3", 0.688, R2, 0.0005)
cek(5, "Tabel 4.3", "Adjusted R² M3", 0.686, 1 - (1 - R2)*(nM - 1)/(nM - k), 0.0005)
cek(5, "Tabel 4.4", "β0 Konstanta", 2.265, beta[0], 0.0005)
cek(5, "Tabel 4.4", "β1 |R|", 0.137, beta[1], 0.0005)
cek(5, "Tabel 4.4", "φ1 lnV(t-1)", 0.438, beta[2], 0.0005)
cek(5, "Tabel 4.4", "φ2 lnV(t-2)", 0.157, beta[3], 0.0005)
cek(5, "Tabel 4.4", "φ3 lnV(t-3)", 0.182, beta[4], 0.0005)
cek(5, "Tabel 4.4", "γ Win", 0.157, beta[5], 0.0005)
def hc3_se(Xm, e):
    Bi = np.linalg.inv(Xm.T@Xm)
    h = np.sum((Xm @ Bi) * Xm, axis=1)
    u = e / (1 - h)
    Xu = Xm * u[:, None]
    return np.sqrt(np.diag(Bi @ (Xu.T @ Xu) @ Bi))
se_hc3 = hc3_se(Xm, e)
for nm, idx_b, v_hc3 in [("Konstanta", 0, 0.310), ("|R|", 1, 0.027), ("lnV_l1", 2, 0.039), ("lnV_l2", 3, 0.041), ("lnV_l3", 4, 0.038), ("Win", 5, 0.125)]:
    cek(5, "Tabel 4.4", f"SE HC3 {nm}", v_hc3, se_hc3[idx_b], 0.0005)
def hac(Xm, e, Lg=6, koreksi=True):
    Xe = Xm*e[:, None]; S = Xe.T@Xe
    for j in range(1, Lg+1): w = 1 - j/(Lg+1); G = Xe[j:].T@Xe[:-j]; S += w*(G + G.T)
    Bi = np.linalg.inv(Xm.T@Xm); Vc = Bi@S@Bi
    return Vc*(len(e)/(len(e) - Xm.shape[1]) if koreksi else 1)
se_nc, se_c = np.sqrt(np.diag(hac(Xm, e, koreksi=False))), np.sqrt(np.diag(hac(Xm, e, koreksi=True)))
for nm, idx_b, v_hac in [("Konstanta", 0, 0.318), ("|R|", 1, 0.032), ("lnV_l1", 2, 0.040), ("lnV_l2", 3, 0.042), ("lnV_l3", 4, 0.040), ("Win", 5, 0.143)]:
    cek(5, "Tabel 4.4", f"SE HAC {nm}", v_hac, se_nc[idx_b], 0.0005)
Xr = np.c_[np.ones(len(df)), df[["L1","L2","L3","W"]].values]; er = yv - Xr@np.linalg.lstsq(Xr, yv, rcond=None)[0]
cek(5, "Subbab 4.3", "R² tanpa |R|", 0.635, 1 - (er@er)/((yv - yv.mean())@(yv - yv.mean())), 0.0005)
d2 = pd.DataFrame({"y": L, "A": A*100}).dropna(); X2 = np.c_[np.ones(len(d2)), d2.A.values]; e2 = d2.y.values - X2@np.linalg.lstsq(X2, d2.y.values, rcond=None)[0]
cek(5, "Subbab 4.3.1", "DW model lnV ~ |R| tanpa lag", 0.59, np.sum(np.diff(e2)**2)/np.sum(e2**2), 0.005)
Fstat = (R2/(k-1))/((1 - R2)/(nM - k)); cek(5, "Tabel 4.3", "F OLS M3", 282.8, Fstat, 0.05)
cek(5, "Tabel 4.3", "DW M3", 2.02, np.sum(np.diff(e)**2)/(e@e), 0.005)
cek(5, "Tabel 4.3", "Shapiro p residual M3", 0.308, stats.shapiro(e).pvalue, 0.0005)
g_ = np.linalg.lstsq(Xm, np.abs(e), rcond=None)[0]; eg = np.abs(e) - Xm@g_; r2g = 1 - (eg@eg)/((np.abs(e) - np.abs(e).mean())@(np.abs(e) - np.abs(e).mean()))
cek(5, "Tabel 4.3", "Glejser p M3 < 0,001 (1 = ya)", 1, int(stats.f.sf((r2g/(k-1))/((1 - r2g)/(nM - k)), k-1, nM-k) < 0.001), 0)
bb = beta[1:]; Vs = hac(Xm, e, koreksi=False)[1:, 1:]; Fh = bb@np.linalg.solve(Vs, bb)/(k - 1)
cek(5, "Tabel 4.3", "F HAC M3", 357.6, Fh, 0.1)
D5 = pd.read_excel(ROOT/"f5/fase5_regresi.xlsx", sheet_name="Diagnostik").set_index("n")
cek(5, "Tabel 4.3", "Harvey–Collier urut waktu p M3 (kode)", 0.010, D5.HarveyCollier_p[647], 0.0005)
cek(5, "Tabel 4.3", "Harvey–Collier urut prediksi p M3 (kode)", 0.660, D5.HarveyCollier_urut_prediksi_p[647], 0.0005)
cek(5, "Tabel 4.3", "BG5 p M3 (kode)", 0.078, D5.BG5_p[647], 0.0005)
cek(5, "Tabel 4.3", "VIF maks M3 (kode)", 3.18, D5.VIF_max[647], 0.005)
cek(5, "Subbab 4.3.2", "e^β1", 1.146, np.exp(beta[1]), 0.0005); cek(5, "Subbab 4.3.2", "Σφ", 0.777, beta[2:5].sum(), 0.0005)

# ======================= FASE 6 (Forecasting & PI 95% — Tabel 4.6)
ntr = 520; scale = np.mean(np.abs(np.diff(L[:ntr]))); te = L[ntr:]; fN = L[ntr-1:-1]
cek(6, "Tabel 4.6", "MAE Naive lnV", 0.728, np.mean(np.abs(te - fN)), 0.0005); cek(6, "Tabel 4.6", "MASE Naive lnV", 1.057, np.mean(np.abs(te - fN))/scale, 0.0005)
cN = C[ntr-1:-1]; tc = C[ntr:]; cek(6, "Tabel 4.6", "MAE Naive Close", 328.6, np.mean(np.abs(tc - cN)), 0.05)
cek(6, "Tabel 4.6", "MAPE Naive Close %", 2.68, 100*np.mean(np.abs((tc - cN)/tc)), 0.005)
P6 = pd.read_excel(ROOT/"f6/fase6_forecasting.xlsx", sheet_name="Prediksi_lnV")
P6c = pd.read_excel(ROOT/"f6/fase6_forecasting.xlsx", sheet_name="Prediksi_Close")
cek(6, "Tabel 4.6", "Aktual pada sheet prediksi = data (maks selisih)", 0, np.max(np.abs(P6.Aktual.values - te)), 1e-9)
eA = te - P6.ARIMA.values; cek(6, "Tabel 4.6", "MAE ARIMA lnV (dari prediksi)", 0.821, np.mean(np.abs(eA)), 0.0005)
cek(6, "Tabel 4.6", "MASE ARIMA lnV", 1.192, np.mean(np.abs(eA))/scale, 0.0005)
cek(6, "Gambar 4.5", "Kolom PI 95% ARIMA tersedia (lnV & Close)", 1, int(("ARIMA_PI95_lo" in P6.columns) and ("ARIMA_PI95_lo" in P6c.columns)), 0)
cek(6, "Subbab 4.4.2", "SD perubahan harian Close train", 297.1, np.diff(C[:ntr]).std(ddof=0), 0.05, "SD populasi (ddof=0), sama dengan kode")
cek(6, "Subbab 4.4.2", "SD perubahan harian Close test", 598.8, np.diff(C[ntr-1:]).std(ddof=0), 0.05, "SD populasi (ddof=0), sama dengan kode")
# Rekursi ARIMA(1,1,1) manual dengan parameter beku -> bandingkan prediksi test
phi, th = 0.18486, -0.86032; dy = np.diff(L); epsv = np.zeros_like(dy); pred = np.full(n0, np.nan)
for t in range(1, len(dy)):
    m_ = phi*dy[t-1] + th*epsv[t-1]; pred[t+1] = L[t] + m_; epsv[t] = dy[t] - m_
cek(6, "Tabel 4.6", "Maks |prediksi ARIMA manual − kode| di test", 0, np.max(np.abs(pred[ntr:] - P6.ARIMA.values)), 0.005, "Rekursi manual dengan inisialisasi nol; selisih awal meluruh")
fS = np.empty(n0); lv = 11.169334548912582
for t in range(n0): fS[t] = lv; lv = 0.21728466216787407*L[t] + (1 - 0.21728466216787407)*lv
cek(6, "Tabel 4.6", "Maks |SES manual − kode| di test", 0, np.max(np.abs(fS[ntr:] - P6.SES.values)), 1e-7)

# ======================= Konsistensi dataset antar-fase (SHA-256 di metadata)
sha = hashlib.sha256(SRC.read_bytes()).hexdigest(); shas = {}
for fd in ["f1", "f3", "f5", "f6"]:
    f = next((ROOT/fd).glob("*.xlsx")); m = pd.read_excel(f, sheet_name="Metadata"); col = m.columns[0]
    v = m.loc[m[col].astype(str).str.contains("sha"), m.columns[1]].astype(str).values; shas[fd] = v[0] if len(v) else "-"
cek(0, "Semua fase Jalur B", "Jumlah fase Jalur B yang memakai file dengan SHA-256 sama", 4, sum(v == sha for v in shas.values()), 0)

# ======================= Pindai teks laporan: metode yang sudah dihapus & angka lama yang dikoreksi
if MD is not None and MD.exists():
    if MD.is_file() and MD.suffix.lower() == ".docx":
        import zipfile, xml.etree.ElementTree as ET
        with zipfile.ZipFile(MD) as z:
            root = ET.fromstring(z.read("word/document.xml"))
        teks = " ".join(n.text for n in root.iter() if n.tag.endswith("}t") and n.text)
    else:
        teks = "\n".join(p.read_text(encoding="utf-8") for p in sorted(MD.glob("p*.md")))
    for kata in ["NIG", "Normal-Inverse", "Diebold", "Anderson–Darling", "KPSS", "uji runs", "Jarque", "RESET", "jarak Cook", "regresi median", "bobot Akaike", "random walk (RQ6)", "Return pada data ≈ +20,01%"]:
        rows.append(dict(Fase=8, Lokasi_laporan="Teks laporan", Besaran=f"Sisa istilah/angka lama: '{kata}'", Angka_laporan=0, Hitung_ulang=teks.count(kata),
                         Toleransi=0, Status="Verified correct" if teks.count(kata) == 0 else "Potential error", Catatan=""))
    for kata in ["+23,00%", "0,686", "357,6", "Tidak akurat", "HC3"]:
        rows.append(dict(Fase=8, Lokasi_laporan="Teks laporan", Besaran=f"Angka/istilah revisi Jalur B tercantum: '{kata}'", Angka_laporan=1, Hitung_ulang=int(kata in teks),
                         Toleransi=0, Status="Verified correct" if kata in teks else "Confirmed error", Catatan=""))

T = pd.DataFrame(rows); T.to_excel(OUT/"fase7_audit_numerik.xlsx", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 60, "display.max_rows", 300)
print(T[["Fase","Lokasi_laporan","Besaran","Angka_laporan","Hitung_ulang","Status","Catatan"]].to_string(index=False))
print("\nRingkasan:", T.Status.value_counts().to_dict(), "\nSHA:", sha, shas)
