"""
FASE 1 — Validasi Data, Verifikasi Formula, Provenance, dan Reproducibility
Dataset : 3TIC_01_DataHistoris_EventRumorBYAN.xlsx (dataset final Kelompok 1)
Prinsip : file sumber TIDAK diubah. Semua temuan dicatat ke tabel audit, tidak diperbaiki diam-diam.
Pemakaian: python fase1_validasi.py <path_xlsx> <folder_output>
"""
import sys, json, hashlib, platform
from pathlib import Path
import numpy as np, pandas as pd, openpyxl, holidays, scipy, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
TOL = 1e-9          # toleransi numerik untuk perbandingan formula
audit = []          # setiap pemeriksaan -> satu baris tabel audit
def catat(kode, kelompok, pemeriksaan, kriteria, hasil, lolos, catatan=""):
    audit.append(dict(Kode=kode, Kelompok=kelompok, Pemeriksaan=pemeriksaan, Kriteria=kriteria,
                      Hasil=hasil, Status="PERLU VERIFIKASI" if lolos is None else ("LOLOS" if bool(lolos) else "TEMUAN"),
                      Catatan=catatan))

# ---------------------------------------------------------------- 0. Provenance file
sha = hashlib.sha256(SRC.read_bytes()).hexdigest()
d  = pd.read_excel(SRC, sheet_name="BYAN_Analysis").dropna(how="all")
ev = pd.read_excel(SRC, sheet_name="Event_Rumor").dropna(how="all").dropna(axis=1, how="all")
pr = pd.read_excel(SRC, sheet_name="Parameter").dropna(how="all")
W  = int(pr.loc[pr.Parameter.str.contains("jendela", case=False), "Nilai"].iloc[0])
wb = openpyxl.load_workbook(SRC)          # untuk membaca teks rumus Excel (bukan nilai)
ws = wb["BYAN_Analysis"]
rumus = {ws.cell(1, c).value: (ws.cell(3, c).value.text if hasattr(ws.cell(3, c).value, "text") else ws.cell(3, c).value)
         for c in range(7, 13)}

# ---------------------------------------------------------------- 1. Struktur & tipe data
kolom_wajib = ["Date","Open","High","Low","Close","Volume","Return","%ΔVolume","Event","Event_ID","Periode_Event","Rumor_Event"]
catat("S1","Struktur","Kolom sheet BYAN_Analysis","12 kolom sesuai Skala_Variabel",
      f"{d.shape[1]} kolom; hilang: {sorted(set(kolom_wajib)-set(d.columns)) or 'tidak ada'}", set(kolom_wajib) <= set(d.columns))
catat("S2","Struktur","Jumlah observasi","650 baris (sesuai laporan)", f"{len(d)} baris", len(d) == 650)
tipe_ok = pd.api.types.is_datetime64_any_dtype(d.Date) and all(pd.api.types.is_integer_dtype(d[c]) for c in ["Open","High","Low","Close","Volume"])
catat("S3","Struktur","Tipe data","Date = datetime; OHLC & Volume = integer; Return numerik",
      ", ".join(f"{c}:{d[c].dtype}" for c in ["Date","Open","Close","Volume","Return"]), tipe_ok)
miss = d[kolom_wajib].isna().sum(); miss = miss[miss > 0]
catat("S4","Struktur","Missing values","Hanya baris pertama Return & %ΔVolume (tidak ada hari sebelumnya)",
      ", ".join(f"{k}={v}" for k, v in miss.items()) or "tidak ada",
      set(miss.index) <= {"Return","%ΔVolume"} and (miss == 1).all() and pd.isna(d.Return.iloc[0]))
catat("S5","Struktur","Duplikasi record (seluruh kolom)","0", str(int(d.duplicated().sum())), d.duplicated().sum() == 0)
catat("S6","Struktur","Duplikasi tanggal","0", str(int(d.Date.duplicated().sum())), d.Date.duplicated().sum() == 0)
catat("S7","Struktur","Urutan tanggal","Naik monoton", str(d.Date.is_monotonic_increasing), d.Date.is_monotonic_increasing)

# ---------------------------------------------------------------- 2. Konsistensi hari bursa
wk = int((d.Date.dt.weekday >= 5).sum())
catat("T1","Hari bursa","Tanggal jatuh di Sabtu/Minggu","0", str(wk), wk == 0)
semua_hk = pd.bdate_range(d.Date.min(), d.Date.max())
hilang = semua_hk.difference(pd.DatetimeIndex(d.Date))
libur = holidays.Indonesia(years=range(2024, 2027))
gap = pd.DataFrame({"Tanggal": hilang.date, "Hari": hilang.day_name()})
gap["Libur nasional (pustaka holidays)"] = [libur.get(t, "") for t in hilang.date]
gap["Status"] = np.where(gap.iloc[:, 2] != "", "Terjelaskan libur nasional", "Belum terjelaskan (cek kalender BEI / cuti bersama)")
# Hari kerja yang hilang dikelompokkan bersama akhir pekan menjadi "blok tutup" kalender yang berurutan.
# Jika satu blok memuat libur nasional, hari lain di blok itu kemungkinan cuti bersama bursa.
tutup = set(hilang.date) | {t.date() for t in pd.date_range(d.Date.min(), d.Date.max()) if t.weekday() >= 5}
blok, cur = {}, []
for t in sorted(tutup):
    if cur and (t - cur[-1]).days > 1: cur = []
    cur.append(t); blok[t] = cur
punya_libur = [any(x in libur for x in blok[t]) for t in gap.Tanggal]
mask = (gap.Status != "Terjelaskan libur nasional").values & np.array(punya_libur)
gap.loc[mask, "Status"] = "Satu blok tutup dengan libur nasional (kemungkinan cuti bersama)"
gap.loc[[t.month == 12 and t.day == 31 for t in gap.Tanggal], "Status"] = "31 Desember (lazimnya bursa libur akhir tahun)"
n_unexp = int((gap.Status != "Terjelaskan libur nasional").sum())
n_isol = int(gap.Status.str.startswith("Belum").sum())
trade_on_hol = [t.date() for t in d.Date if t.date() in libur]
catat("T2","Hari bursa","Hari kerja (Senin–Jumat) yang tidak ada di data",
      "Setiap hari kerja yang hilang harus dapat dijelaskan sebagai hari libur bursa",
      f"{len(gap)} hari kerja tidak ada; {len(gap)-n_unexp} cocok libur nasional; {n_unexp-n_isol} satu blok tutup dengan libur nasional atau 31 Des; {n_isol} tidak terjelaskan",
      None if n_unexp else True, "Belum terjelaskan ≠ missing; kemungkinan cuti bersama BEI. Daftar di sheet Gap_Hari_Kerja")

catat("T3","Hari bursa","Ada transaksi pada tanggal libur nasional","0 (bursa tutup saat libur nasional)",
      ", ".join(map(str, trade_on_hol)) or "0", None if trade_on_hol else True,
      "Jika ada: pustaka holidays bisa berbeda dari kalender BEI; perlu verifikasi")

# ---------------------------------------------------------------- 3. OHLC & Volume
num = d[["Open","High","Low","Close","Volume"]]
c_pos = int((num <= 0).sum().sum())
c_hi  = int((d.High < d[["Open","Close"]].max(axis=1)).sum())
c_lo  = int((d.Low  > d[["Open","Close"]].min(axis=1)).sum())
c_hl  = int((d.High < d.Low).sum())
catat("O1","OHLC","Harga & volume positif","Semua > 0", f"{c_pos} pelanggaran", c_pos == 0)
catat("O2","OHLC","High ≥ max(Open, Close)","0 pelanggaran", str(c_hi), c_hi == 0)
catat("O3","OHLC","Low ≤ min(Open, Close)","0 pelanggaran", str(c_lo), c_lo == 0)
catat("O4","OHLC","High ≥ Low","0 pelanggaran", str(c_hl), c_hl == 0)
v100 = int((d.Volume % 100 != 0).sum())
catat("V1","Volume","Volume kelipatan 100","Jika satuan = lembar, semua kelipatan 100 (1 lot = 100 lembar)",
      f"{v100} baris bukan kelipatan 100", None,
      "Semua kelipatan 100 → konsisten dengan satuan LEMBAR, bukan lot seperti tertulis di Skala_Variabel. Perlu verifikasi ke sumber")
zero_vol = int((d.Volume == 0).sum())
catat("V2","Volume","Hari dengan Volume = 0","0 (log(Volume) terdefinisi)", str(zero_vol), zero_vol == 0)

# ---------------------------------------------------------------- 4. Verifikasi formula
r_py  = d.Close.pct_change()
dv_py = d.Volume.pct_change()
e_r, e_v = float((r_py - d.Return).abs().max()), float((dv_py - d["%ΔVolume"]).abs().max())
catat("F1","Formula","Return_t = (Close_t − Close_{t−1}) / Close_{t−1}", f"|selisih| ≤ {TOL}", f"maks selisih = {e_r:.2e}", e_r <= TOL,
      f"Rumus Excel: {rumus.get('Return')}")
catat("F2","Formula","%ΔVolume_t = (V_t − V_{t−1}) / V_{t−1}", f"|selisih| ≤ {TOL}", f"maks selisih = {e_v:.2e}", e_v <= TOL)
absr = d.Return.abs(); logv = np.log(d.Volume)
catat("F3","Formula","|Return|_t = |Return_t|","Non-negatif; |Return| = 0 ⇔ Return = 0",
      f"min = {absr.min():.4f}; nol = {int((absr==0).sum())} = Return nol {int((d.Return==0).sum())}",
      absr.min() >= 0 and (absr == 0).sum() == (d.Return == 0).sum(), "Tidak ada kolom di Excel; diturunkan dengan Python")
catat("F4","Formula","log(Volume)_t = ln(V_t)","Hingga terhingga; exp(ln V) = V",
      f"tak hingga = {int((~np.isfinite(logv)).sum())}; maks |exp(lnV) − V| = {float((np.exp(logv)-d.Volume).abs().max()):.2e}",
      bool(np.isfinite(logv).all()) and float((np.exp(logv)-d.Volume).abs().max()) < 1e-6,
      "Logaritma natural. Tidak ada kolom di Excel; diturunkan dengan Python")

# ---------------------------------------------------------------- 5. Event mapping & label periode (rekonstruksi independen)
pos = {e: int(np.flatnonzero(d.Date.values == np.datetime64(t))[0]) if (d.Date == t).any() else None
       for e, t in zip(ev.Event_ID, ev.Tanggal)}
tak_ada = [e for e, p in pos.items() if p is None]
catat("E1","Event","Tanggal event termasuk hari bursa di data","8 dari 8", f"{8-len(tak_ada)} dari 8", not tak_ada)
baris_ok = all(ev.set_index("Event_ID").Baris_Data_BYAN[e] == p + 2 for e, p in pos.items())
catat("E2","Event","Kolom Baris_Data_BYAN = baris tanggal event","Cocok semua", str(baris_ok), baris_ok)
ev_rows = sorted(pos.values()); eid = {p: e for e, p in pos.items()}
rum = ev.set_index("Event_ID")["Rumor (1=Rumor, 0=Non-Rumor)"]
def label(i):
    """Replikasi aturan Excel: hari event -> 'Event'. Selain itu pilih event sebelumnya terdekat jika
    jaraknya ≤ W dan ≤ jarak ke event berikutnya; jika tidak, event berikutnya jika jaraknya ≤ W."""
    if i in eid: return eid[i], "Event"
    prev = [p for p in ev_rows if p <= i]; nxt = [p for p in ev_rows if p >= i]
    dp = i - prev[-1] if prev else 10**6; dn = nxt[0] - i if nxt else 10**6
    if dp <= W and dp <= dn: return eid[prev[-1]], "Post"
    if dn <= W:              return eid[nxt[0]],  "Pre"
    return "-", "Normal"
rek = pd.DataFrame([label(i) for i in range(len(d))], columns=["Event_ID_py","Periode_py"])
rek["Event_py"] = rek.Periode_py.eq("Event").astype(int)
rek["Rumor_py"] = [str(rum[e]) if e != "-" else "-" for e in rek.Event_ID_py]
cmp = pd.concat([d[["Date","Event","Event_ID","Periode_Event","Rumor_Event"]], rek], axis=1)
beda = cmp[(cmp.Event != cmp.Event_py) | (cmp.Event_ID != cmp.Event_ID_py) |
           (cmp.Periode_Event != cmp.Periode_py) | (cmp.Rumor_Event.astype(str) != cmp.Rumor_py)]
catat("E3","Label","Event, Event_ID, Periode_Event, Rumor_Event direkonstruksi ulang (W = %d)" % W,
      "0 perbedaan dengan nilai Excel", f"{len(beda)} perbedaan dari {len(d)} baris", len(beda) == 0)
cnt = d.Periode_Event.value_counts().reindex(["Normal","Pre","Event","Post"])
catat("E4","Label","Jumlah hari per periode","Sesuai laporan: Normal 580, Pre 31, Event 8, Post 31",
      ", ".join(f"{k} {v}" for k, v in cnt.items()), list(cnt) == [580, 31, 8, 31])
# Overlap: hari yang secara kalender bursa berada dalam ±W dari >1 event
cover = {}
for e, p in pos.items():
    for j in range(max(0, p-W), min(len(d)-1, p+W)+1): cover.setdefault(j, []).append(e)
ov = pd.DataFrame([(d.Date[j].date(), "+".join(v), d.Event_ID[j], d.Periode_Event[j]) for j, v in sorted(cover.items()) if len(v) > 1],
                  columns=["Tanggal","Jendela yang mencakup","Event_ID dipakai","Periode dipakai"])
catat("E5","Label","Hari yang berada dalam jendela ±W lebih dari satu event","Dilaporkan (bukan kesalahan)",
      f"{len(ov)} hari; pasangan: {sorted(set(ov['Jendela yang mencakup']))}", None,
      "Excel memberi satu Event_ID per hari; efek dua event tercampur. Daftar di sheet Overlap")
per_ev = pd.crosstab(d.Event_ID, d.Periode_Event).reindex(columns=["Pre","Event","Post"], fill_value=0)
per_ev = per_ev.drop(index="-", errors="ignore")
pendek = per_ev[(per_ev.Pre < W) | (per_ev.Post < W)]
catat("E6","Label","Event dengan jendela Pre/Post < W hari","Dilaporkan",
      "; ".join(f"{e}: Pre {r.Pre}, Post {r.Post}" for e, r in pendek.iterrows()), None,
      "E05/E06 dan E07/E08 berbagi jendela; E08 juga terpotong akhir data (1 Okt 2026)")
st = ev.set_index("Event_ID")[["Status_Klarifikasi","Rumor (1=Rumor, 0=Non-Rumor)"]]
catat("E7","Label","Konsistensi label rumor vs status klarifikasi","Definisi rumor eksplisit",
      "; ".join(f"{e}: {r.iloc[0]}, rumor={r.iloc[1]}" for e, r in st.iterrows() if r.iloc[1] == 1), None,
      "E07 berlabel rumor tetapi status 'Dikonfirmasi'. Label tidak diubah; definisi rumor harus dinyatakan di Bab III")

# ---------------------------------------------------------------- 6. Plausibilitas & provenance harga
grid = (d[["Open","High","Low","Close"]] % 25 == 0).all(axis=1)
pindah = d.Date[grid.astype(int).diff().fillna(0) != 0].dt.date.tolist()
catat("P1","Provenance","OHLC berada pada fraksi harga Rp25 (harga ≥ Rp5.000)","Harga mentah BEI selalu kelipatan Rp25",
      f"{int((~grid).sum())} baris di luar grid; semua tanggal < {pindah[-1] if pindah else '-'}; sejak tanggal itu 100% di grid", None,
      "Indikasi harga disesuaikan (adjusted) untuk dividen sebelum tanggal tsb. Perlu verifikasi ke Yahoo Finance/BEI")
big = d.loc[d.Return.abs() > 0.20, ["Date","Close","Return"]]
catat("P2","Provenance","|Return| > 20%","Diperiksa terhadap batas auto-rejection",
      "; ".join(f"{r.Date.date()}: {r.Return:+.2%}" for r in big.itertuples()) or "tidak ada", None,
      "Terjadi tepat di batas grid (lihat P1); kemungkinan efek penyesuaian dividen, bukan kesalahan input")
# Estimasi faktor penyesuaian f: harga mentah = harga data / f harus jatuh di kelipatan Rp25.
# Dicari f pada 60 hari bursa sebelum batas grid yang memaksimalkan proporsi harga mentah di grid.
# Ini ESTIMASI pendukung, bukan fakta sumber.
if pindah:
    b = int(np.flatnonzero(d.Date.values == np.datetime64(pindah[-1]))[0]); sub = d.iloc[b-60:b]
    fs = np.round(np.arange(0.90, 1.0, 0.0001), 4)
    sc = [float((np.abs((sub[["Open","High","Low","Close"]].values / f) / 25 - np.round((sub[["Open","High","Low","Close"]].values / f) / 25)) < 0.02).mean()) for f in fs]
    f_hat = float(fs[int(np.argmax(sc))]); raw_prev = d.Close[b-1] / f_hat
    catat("P4","Provenance","Estimasi faktor penyesuaian sebelum batas grid",
          "Faktor yang membuat harga mentah kembali ke grid Rp25",
          f"f ≈ {f_hat} ({max(sc):.0%} harga 60 hari sebelumnya kembali ke grid; median seluruh f yang dicoba {float(np.median(sc)):.0%}); "
          f"Close mentah {d.Date[b-1].date()} ≈ Rp{raw_prev:,.0f}; Return mentah {d.Date[b].date()} ≈ {d.Close[b]/raw_prev-1:+.2%}", None,
          "Return mentah ≈ +20% sesuai batas ARA; selisih ke +23,0% konsisten dengan penyesuaian dividen ±2,4%. Perlu konfirmasi jadwal dividen BYAN")
catat("P3","Provenance","Sumber data terdokumentasi","Sumber, tanggal unduh, jenis harga (Close/Adj Close)",
      "Laporan: YahooFinance.com (harga) dan idx (keterbukaan informasi); tanggal unduh & jenis harga tidak dicatat", None)

# ---------------------------------------------------------------- 7. Reproduksi angka laporan sebelumnya
def flag(x):
    q1, q3 = x.quantile([.25, .75]); i = q3 - q1; return (x < q1-1.5*i) | (x > q3+1.5*i)
med = d.assign(A=d.Return.abs()).groupby("Periode_Event").agg(A=("A","median"), V=("Volume","median"))
fr, fv = flag(d.Return), flag(d.Volume)
rep = [  # (angka di laporan, nilai hasil hitung ulang, toleransi pembulatan laporan)
  ("Median |Return| Normal (%)", 0.43, med.A["Normal"]*100, .005), ("Median |Return| Pre (%)", 1.54, med.A["Pre"]*100, .005),
  ("Median |Return| Event (%)", 3.64, med.A["Event"]*100, .005), ("Median |Return| Post (%)", 1.60, med.A["Post"]*100, .005),
  ("Median Volume Normal", 44850, med.V["Normal"], .5), ("Median Volume Pre", 121900, med.V["Pre"], .5),
  ("Median Volume Event", 1054750, med.V["Event"], .5), ("Median Volume Post", 344600, med.V["Post"], .5),
  ("% Return ekstrem dalam jendela", 36.8, (d.Periode_Event[fr] != "Normal").mean()*100, .05),
  ("% Volume ekstrem dalam jendela", 45.3, (d.Periode_Event[fv] != "Normal").mean()*100, .05)]
repro = pd.DataFrame(rep, columns=["Angka","Laporan","Hitung ulang","Toleransi"])
repro["Cocok"] = (repro.Laporan - repro["Hitung ulang"]).abs() <= repro.Toleransi
catat("R1","Reproducibility","Angka kunci laporan deskriptif direproduksi dari data","10 dari 10 cocok (dalam pembulatan)",
      f"{int(repro.Cocok.sum())} dari {len(repro)} cocok", bool(repro.Cocok.all()))

# ---------------------------------------------------------------- 8. Simpan output
A = pd.DataFrame(audit)
meta = {"file": SRC.name, "sha256": sha, "baris": len(d), "W": W, "python": platform.python_version(),
        "pandas": pd.__version__, "numpy": np.__version__, "scipy": scipy.__version__, "holidays": holidays.__version__,
        "rumus_excel": rumus}
with pd.ExcelWriter(OUT/"fase1_audit.xlsx") as xw:
    A.to_excel(xw, "Audit", index=False); gap.to_excel(xw, "Gap_Hari_Kerja", index=False)
    ov.to_excel(xw, "Overlap", index=False); per_ev.to_excel(xw, "Jendela_per_Event")
    beda.to_excel(xw, "Beda_Label", index=False); repro.to_excel(xw, "Reproduksi_Laporan", index=False)
    pd.DataFrame(list(meta.items()), columns=["Kunci","Nilai"]).astype(str).to_excel(xw, "Metadata", index=False)
# Sidik jari hasil (untuk uji reproducibility antar-run): hash tabel audit
fp = hashlib.sha256(A.to_csv(index=False).encode()).hexdigest()
(OUT/"fase1_meta.json").write_text(json.dumps({**meta, "fingerprint_audit": fp}, indent=2, ensure_ascii=False))

# Visualisasi: harga Close dengan jendela event (overlap terlihat) dan batas grid harga
fig, ax = plt.subplots(figsize=(11, 4.2))
ax.plot(d.Date, d.Close, lw=1, color="#444", label="Close")
for e, p in pos.items():
    a, b = d.Date[max(0, p-W)], d.Date[min(len(d)-1, p+W)]
    ax.axvspan(a, b, color="tab:red" if rum[e] == 1 else "tab:blue", alpha=.15)
    ax.axvline(d.Date[p], color="tab:red" if rum[e] == 1 else "tab:blue", lw=.8)
    ax.text(d.Date[p], d.Close.max()*(1.02 if int(e[1:]) % 2 else 1.075), e, fontsize=8, ha="center", va="bottom")  # selang-seling agar label event berdekatan tidak bertumpuk
if pindah: ax.axvline(pd.Timestamp(pindah[-1]), color="k", ls="--", lw=.8); ax.text(pd.Timestamp(pindah[-1]), d.Close.min(), "  batas grid Rp25", fontsize=8)
ax.set_ylabel("Close (Rp)"); ax.set_title("Close BYAN dan jendela event ±%d hari bursa (biru = non-rumor, merah = rumor)" % W, fontsize=10)
ax.set_ylim(top=d.Close.max()*1.14); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.set_xlabel("Tanggal")
fig.text(0.01, 0.01, "Sumber: data historis BYAN (Yahoo Finance) 2 Jan 2024–1 Okt 2026 dan keterbukaan informasi IDX, diolah Kelompok 1", fontsize=7, color="#555")
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(OUT/"fase1_timeline_event.png", dpi=160)

pd.set_option("display.width", 250, "display.max_colwidth", 90)
print(A[["Kode","Pemeriksaan","Hasil","Status"]].to_string(index=False))
print("\nfingerprint", fp, "\nsha256", sha)
print(repro.to_string(index=False)); print(gap.to_string(index=False))
