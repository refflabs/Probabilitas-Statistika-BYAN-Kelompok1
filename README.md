# Analisis Regresi Linear Berganda, Diagnostik, dan Forecasting Volume Perdagangan Saham PT Bayan Resources Tbk (BYAN)

Proyek Akhir Mata Kuliah **Statistika dan Probabilitas** — Program Studi Teknik Informatika, Politeknik Caltex Riau (2026).

## Anggota Kelompok 1
- **Dzaky Murtadho Aghlab** (NIM. 2455301052)
- **Muhamad Fahrezy Arenby** (NIM. 2455301111)
- **Nadjmi Fitria Mumpuni** (NIM. 2455301135)
- **Reffael Evindonta Pardede** (NIM. 2455301165)

**Dosen Pengampu:** Mona Elviyenti, S.Si., M.Si.

---

## Struktur Repositori

```text
├── data/
│   └── 3TIC_01_DataHistoris_EventRumorBYAN.xlsx   # Dataset utama (650 hari bursa, 2 Jan 2024 – 1 Okt 2026)
└── kode/
    ├── BYAN_Probstat_Kelompok1.ipynb              # Notebook utama analisis Jalur B (sudah dieksekusi)
    ├── fase1_validasi.py                          # Tahap 1: Validasi data (32 pemeriksaan) & rekonstruksi jendela event
    ├── fase3_distribusi.py                        # Tahap 2: Eksplorasi & statistika deskriptif Return harian (Tabel 4.2)
    ├── fase5_regresi.py                           # Tahap 3: Estimasi OLS M1 & M3, diagnostik, HC3, HAC Newey-West, sensitivitas
    ├── fase6_forecasting.py                       # Tahap 4: Forecasting (Naive, SES, Holt, ARIMA) + Prediction Interval 95%
    ├── fase7_audit.py                             # Tahap 5: Audit independen angka laporan (102 Verified correct, 0 error)
    ├── out_f1.log, out_f3.log, out_f5.log, ...    # Log hasil eksekusi tiap tahap
    └── out/                                       # Hasil keluaran Excel (.xlsx), JSON, dan grafik (.png)
```

## Cara Menjalankan Ulang Skrip

Dari dalam folder `kode/`:

```bash
python fase1_validasi.py ../data/3TIC_01_DataHistoris_EventRumorBYAN.xlsx out/f1
python fase3_distribusi.py ../data/3TIC_01_DataHistoris_EventRumorBYAN.xlsx out/f3
python fase5_regresi.py ../data/3TIC_01_DataHistoris_EventRumorBYAN.xlsx out/f5
python fase6_forecasting.py ../data/3TIC_01_DataHistoris_EventRumorBYAN.xlsx out/f6
python fase7_audit.py ../data/3TIC_01_DataHistoris_EventRumorBYAN.xlsx out out/f7 "../laporan/Laporan_Akhir_Probstat_Kelompok1_BYAN_YA Allah Final.docx"
```
