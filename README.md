# FinSim AI — Simulator Risiko Kredit Bergulir & Kesehatan Anggaran OJK

Aplikasi edukasi literasi keuangan berbasis **Machine Learning (Random Forest + TreeSHAP)** dan **Generative AI (Gemini + Guardrail deterministik)** untuk membantu pengguna awam memahami faktor pendorong risiko gagal bayar kartu kredit/paylater sekaligus mengecek kesehatan anggaran bulanan menurut panduan OJK.

> **Disclaimer Edukasi:** FinSim AI adalah alat simulasi latihan kepekaan risiko berbasis data historis, **bukan** penilaian kredit resmi bank, lembaga pembiayaan, maupun SLIK OJK.

- **Demo Aplikasi:** `https://finsim-ai-n2kymycn5txut2wyyu4f4a.streamlit.app/`
- **Artefak Model ML Terkunci:** `finsim_rf_v1.joblib` (`FinSim_RF_UCI350_v1`, 1,48 MB)
- **Model Generative AI:** `gemini-3.5-flash-lite` (`temperature=0.2`, `Prompt v2.2` + `Guardrail v2.2`)

---

## 1. Arsitektur Sistem (Progressive Disclosure)

1. **Tab 1 — Dashboard Keuangan (Pengguna Awam):**
   - **Lapisan ML:** Prediksi probabilitas risiko kredit 3 zona (`Hijau <15%`, `Kuning 15–35%`, `Merah >=35%`) dan grafik kontribusi 4 kelompok faktor (`TreeSHAP`, selisih matematis `0,000000%`).
   - **Lapisan OJK:** Perhitungan deterministik beban cicilan (`<=30%`), porsi tabungan (`>=10%`), dan target dana darurat (`3–6 bulan` tanpa tanggungan atau `6–12 bulan` dengan tanggungan).
   - **Input Ganda:** `Mode Cepat` (6 angka + 1 pilihan kebiasaan dengan asumsi pemetaan terbuka) dan `Mode Lengkap` (13 rincian manual).
   - **Asisten Keuangan AI:** Ringkasan awal terkunci (`Prompt v2.2` + `Guardrail v2.2`), cadangan luring otomatis (`Static Fallback v2.2`), serta ekstensi tanya-jawab terkendali (`Prompt Chat v1` + `Guardrail Chat v1`, batas 6 giliran/profil, reset otomatis saat data berubah).
2. **Tab 2 — Simulasi Perubahan:** Perbandingan instan kondisi saat ini vs. skenario perubahan (0 panggilan API).
3. **Tab 3 — Info Teknis & Evaluasi (Penguji):** Verifikasi struk `TreeSHAP`, inspeksi JSON & log *guardrail* sesi aktif, tombol uji mode cadangan luring, serta tabel rapor evaluasi ML dan GenAI.

---

## 2. Ringkasan Evaluasi Terukur

### A. Evaluasi Machine Learning — Data Uji Terkunci (6.000 Baris, 20%)
Dataset: UCI Machine Learning Repository ID 350 (*Default of Credit Card Clients*, 30.000 baris, 0 NaN, gagal bayar 22,12%), dibagi terstratifikasi `64/16/20` (`random_state=42`). Variabel `SEX`, `EDUCATION`, `MARRIAGE` serta nominal NT$ dibuang; model memakai 7 fitur rasio & perilaku dengan rentang usia `21–75` tahun.

| Model | ROC-AUC | PR-AUC | Brier Score | BSS | PR-AUC Belum Telat |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1. Dummy Baseline | 0.5000 | 0.2212 | 0.1723 | 0.0000 | 0.1426 |
| 2. Rule-Based (`PAY_0 >= 1`) | 0.6776 | 0.3591 | 0.1505 | 0.1261 | 0.1426 |
| 3. Logistic Regression (7 fitur) | 0.7519 | 0.5206 | 0.1391 | 0.1926 | 0.2364 |
| 4. LightGBM Disiplin (7 fitur) | 0.7668 | 0.5450 | 0.1367 | 0.2067 | 0.2616 |
| **5. Random Forest Mentah [TERKUNCI]** | **0.7657** | **0.5441** | **0.1368** | **0.2057** | **0.2577** |

*Keputusan metodologis:* `Random Forest Mentah` tetap dipertahankan karena dikunci sebagai pemenang pada Data Validasi (`PR-AUC 0.5351` vs. `LightGBM Disiplin 0.5283`; `Brier Score 0.1381` vs. `Platt Scaling 0.1386`) demi mencegah kebocoran Data Uji (*test set leakage*) dan menjaga dekomposisi eksak `TreeSHAP`.

### B. Kalibrasi 3 Zona Lampu Lalu Lintas di Data Uji (`T1 = 15%`, `T2 = 35%`)

| Zona | Jumlah | Porsi | Rata-rata Prediksi | Kejadian Asli |
| :--- | :---: | :---: | :---: | :---: |
| Hijau (Rendah `<15%`) | 3.286 | 54,8% | 9,9% | 10,4% |
| Kuning (Sedang `15–35%`) | 1.672 | 27,9% | 22,6% | 21,9% |
| Merah (Tinggi `>=35%`) | 1.042 | 17,4% | 59,8% | 59,3% |

### C. Evaluasi Generative AI Dua Tahap (`gemini-3.5-flash-lite`)

| Tahap & Sistem | Guardrail v2 | Guardrail v2.2 | Saran D5 Kontra | OJK 3 Pilar |
| :--- | :---: | :---: | :---: | :---: |
| Tahap 1 — Dev (10): `Prompt v1` $\rightarrow$ `v2` $\rightarrow$ `v2.1` | 7/10 $\rightarrow$ 9/10 $\rightarrow$ 10/10 | - | - | - |
| Tahap 1 — Held-Out (20): `Prompt v2.1 [TERKUNCI]` | 20/20 | - | - | Tab 1/20, DD 7/20 |
| Tahap 2 — Fresh (12): `Prompt v2.1 [Baseline]` | 12/12 | 0/12 | 5/12 | 1/12 |
| Tahap 2 — Fresh (12): `Static Fallback v2.2` | 12/12 | 12/12 | 0/12 | 12/12 |
| **Tahap 2 — Fresh (12): `Prompt v2.2 [TERKUNCI]`** | **12/12** | **12/12** | **0/12** | **12/12** |

---

## 3. Cara Menjalankan Secara Lokal

Prasyarat: **Python 3.13** (diselaraskan dengan lingkungan pelatihan `finsim_rf_v1.joblib`).

```bash
git clone <ISI_URL_REPO_GITHUB_KAMU>
cd finsim-ai
pip install -r requirements.txt
