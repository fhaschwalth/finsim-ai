# FinSim AI — Simulator Risiko Kredit Bergulir & Kesehatan Anggaran OJK

**FinSim AI** adalah aplikasi edukasi literasi keuangan berbasis web yang memadukan **Machine Learning (`Random Forest + TreeSHAP`)**, **kalkulator kesehatan anggaran deterministik (panduan OJK)**, dan **AI Financial Coach (`Gemini 3.5 Flash-Lite` + `Guardrail v2.2` + *Tool-Augmented Chatbot*)**.

> **Catatan Edukasi:** Seluruh skor risiko pada FinSim AI merupakan simulasi pembelajaran berbasis data historis untuk melatih kepekaan perilaku kredit dan arus kas, **bukan** penilaian kredit resmi bank, lembaga pembiayaan, maupun SLIK OJK.

---

## 1. Masalah, Target Pengguna, & Desain Antarmuka

* **Target Pengguna:** Masyarakat umum / dewasa muda (usia 21–75 tahun) pengguna kartu kredit dan *paylater*.
* **Keputusan yang Dibantu:** Memahami perbedaan antara kekuatan arus kas bulanan (panduan OJK) dengan risiko perilaku kredit bergulir, mengenali faktor pendorong utama risiko, serta menguji skenario perubahan sebelum mengambil keputusan utang.
* **Prinsip UI/UX (*Progressive Disclosure*):**
  * **Tab 1 (`Dashboard Keuangan`):** Antarmuka ramah pengguna awam bebas jargon teknis, menyediakan `Mode Cepat` (6 angka + 1 pilihan kebiasaan bayar dengan asumsi pemetaan transparan) dan `Mode Lengkap` (13 input presisi), pita skala risiko 3 zona, 4 kartu progres, donat alokasi pemasukan, grafik faktor penyebab risiko, serta chatbot terkendali.
  * **Tab 2 (`Simulasi Perubahan`):** Perbandingan instan kondisi saat ini vs. skenario perubahan (0 panggilan API).
  * **Tab 3 (`Info Teknis & Evaluasi`):** Khusus verifikasi penguji—memuat bukti matematis struk `TreeSHAP` (selisih `0,000000%`), log audit `Guardrail v2.2` & `Guardrail Chat v2`, simulasi mode cadangan luring, serta tabel evaluasi resmi.

---

## 2. Dataset, Pencegahan Kebocoran Data, & Rekayasa Fitur

* **Sumber Data:** UCI Machine Learning Repository ID 350 (*Default of Credit Card Clients*, lisensi CC BY 4.0), berjumlah **30.000 baris**, **0 nilai kosong (`NaN`)**, dan proporsi gagal bayar **22,12%**.
* **Pembagian Terstratifikasi (`random_state=42`):**
  * Data Latih (64%): **19.200** baris (digunakan untuk *5-Fold Stratified CV* dan pelatihan model)
  * Data Validasi (16%): **4.800** baris (digunakan untuk mengunci pemenang model & batas alarm `T1`/`T2`)
  * Data Uji Terkunci (20%): **6.000** baris (dibuka satu kali di akhir untuk rapor final)
* **7 Fitur Bebas Mata Uang (`FinSim_RF_UCI350_v1`):** `usia` (21–75 tahun), `utilitas_bulan_ini` (dibatasi 0–150%), `ada_tagihan_lalu`, `rasio_bayar_lalu` (0–100%), `status_bayar_terakhir` (diringkas hingga `3+` bulan), `jumlah_telat_6bln`, dan `telat_terparah_6bln`. Variabel demografi (`SEX`, `EDUCATION`, `MARRIAGE`) dan nominal Dolar Taiwan (`NT$`) dibuang.

---

## 3. Ringkasan Evaluasi Terverifikasi

### A. Evaluasi Model Machine Learning (Data Uji Terkunci, $n = 6.000$)

| Model | ROC-AUC | PR-AUC | Brier Score | BSS | PR-AUC Belum Telat |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1. Dummy Baseline | 0.5000 | 0.2212 | 0.1723 | 0.0000 | 0.1426 |
| 2. Rule-Based (`PAY_0 >= 1`) | 0.6776 | 0.3591 | 0.1505 | 0.1261 | 0.1426 |
| 3. Logistic Regression (7 fitur) | 0.7519 | 0.5206 | 0.1391 | 0.1926 | 0.2364 |
| 4. LightGBM Disiplin (7 fitur) | 0.7668 | 0.5450 | 0.1367 | 0.2067 | 0.2616 |
| **5. Random Forest Mentah [TERKUNCI]** | **0.7657** | **0.5441** | **0.1368** | **0.2057** | **0.2577** |

* **Alasan Penguncian `Random Forest Mentah`:** Unggul di Data Validasi (`PR-AUC 0,5351` vs. `LightGBM Disiplin 0,5283`; `Brier Score 0,1381` vs. `Platt Scaling 0,1386`), ukuran file ringan (`1,48 MB`), dan menjamin keselarasan eksak `TreeSHAP` 4 kelompok faktor (`selisih = 0,000000%`). Model tidak diganti setelah membuka Data Uji guna mencegah *test set leakage*.

### B. Kalibrasi 3 Zona Lampu Lalu Lintas di Data Uji (`T1 = 15%`, `T2 = 35%`)

| Zona Risiko | Jumlah | Porsi Pengguna | Rata-rata Tebakan | Kejadian Asli |
| :--- | :---: | :---: | :---: | :---: |
| Hijau (Rendah `<15%`) | 3.286 | 54.8% | 9.9% | 10.4% |
| Kuning (Sedang `15–35%`) | 1.672 | 27.9% | 22.6% | 21.9% |
| Merah (Tinggi `>=35%`) | 1.042 | 17.4% | 59.8% | 59.3% |

### C. Evaluasi Generative AI Dua Tahap (`gemini-3.5-flash-lite`, `temperature=0.2`)

| Tahap & Sistem | Guardrail v2 | Guardrail v2.2 | Saran `D5` Kontradiktif | OJK 3 Pilar Lengkap | Catatan |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Tahap 1 — Dev (10): `Prompt v1` | 7/10 | - | - | - | 2 pakai "Anda", 1 mustahil, 2 >180 kata, 1 SHAP terbalik |
| Tahap 1 — Dev (10): `Prompt v2` | 9/10 | - | - | - | 1 nominal target Rp baru (`DEV_09`) |
| Tahap 1 — Dev (10): `Prompt v2.1` | 10/10 | - | - | - | Dikunci sebelum membuka `20 Held-Out` |
| Tahap 1 — Held-Out (20): `Prompt v2.1` [TERKUNCI] | 20/20 | - | - | Tab 1/20, DD 7/20 | 9/9 konflik & 11/11 sejalan; banyak jargon & detail OJK terpangkas |
| Tahap 2 — Fresh (12): `Prompt v2.1` [Baseline] | 12/12 | 0/12 | 5/12 | 1/12 | 12/12 mengandung jargon; 5/12 *example anchoring* |
| Tahap 2 — Fresh (12): `Static Fallback v2.2` | 12/12 | 12/12 | 0/12 | 12/12 | Cadangan luring deterministik bahasa awam |
| **Tahap 2 — Fresh (12): `Prompt v2.2` [TERKUNCI]** | **12/12** | **12/12** | **0/12** | **12/12** | 0 jargon, 0 `D5` kontra, 0 SHAP terbalik |

* **Audit Manual Rubrik 5 Dimensi (`D1`–`D5`):** `[ISI DARI REKAP lembar_rubrik_20_heldout.csv & lembar_rubrik_12_fresh_v2_2.csv]`
* **Stress Test Tool-Augmented Chatbot (`Exp_13`, 8 Kasus Sulit):** `[ISI DARI HASIL SEL 16]`

---

## 4. Cara Menjalankan Lokal & Reproduksibilitas

* **Lingkungan Teruji:** Python **3.13** (`3.13.8`), `scikit-learn==1.6.1`, `pandas==2.2.3`.
* **Struktur File:**
  ```text
  finsim-ai/
  ├── app.py                  # Aplikasi Streamlit (FinSim_App_v5_ToolChat)
  ├── finsim_rf_v1.joblib     # Artefak model ML terkunci (1.48 MB)
  ├── requirements.txt        # Daftar pustaka terkunci
  ├── .gitignore              # Melindungi secrets.toml & file lokal
  └── README.md               # Dokumentasi proyek
