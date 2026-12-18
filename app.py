import copy
import hashlib
import json
import os
import re
import time

import altair as alt
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

try:
    from google import genai
    from google.genai import types
    GENAI_TERSEDIA = True
except ImportError:
    GENAI_TERSEDIA = False

st.set_page_config(
    page_title="FinSim AI — Dashboard Kesehatan Keuangan & Risiko Kredit",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# CSS ringan yang aman untuk mode gelap maupun mode terang Streamlit
st.markdown(
    "<style>"
    ".fs-card{background:rgba(128,128,128,0.08);border:1px solid rgba(128,128,128,0.22);border-radius:14px;padding:18px 20px;margin-bottom:12px;}"
    ".fs-kicker{font-size:0.82rem;opacity:0.75;margin-bottom:4px;font-weight:500;}"
    ".fs-big{font-size:2.1rem;font-weight:700;line-height:1.15;margin:2px 0 8px 0;}"
    ".fs-med{font-size:1.45rem;font-weight:700;line-height:1.2;margin:2px 0 6px 0;}"
    ".fs-sub{font-size:0.84rem;opacity:0.82;margin-top:6px;line-height:1.4;}"
    ".fs-badge{display:inline-block;padding:3px 10px;border-radius:999px;font-size:0.78rem;font-weight:600;vertical-align:middle;margin-left:8px;}"
    ".fs-track{position:relative;height:12px;border-radius:999px;background:rgba(128,128,128,0.22);overflow:hidden;margin-top:10px;}"
    ".fs-fill{height:100%;border-radius:999px;}"
    ".fs-zone-wrap{position:relative;height:14px;border-radius:999px;background:linear-gradient(to right,#2E8B57 0% 15%,#E0A800 15% 35%,#D9534F 35% 100%);margin:12px 0 6px 0;}"
    ".fs-pin{position:absolute;top:-4px;width:5px;height:22px;border-radius:3px;background:#FFFFFF;border:1.5px solid #111111;transform:translateX(-50%);}"
    "</style>",
    unsafe_allow_html=True,
)

MODEL_GENAI = "gemini-3.5-flash-lite"
MAKS_GILIRAN_CHAT = 10

OPSI_STATUS_BAYAR = {
    -2: "Tidak pakai kartu / tidak ada tagihan",
    -1: "Bayar lunas tepat waktu",
    0: "Bayar sebagian / minimum (tidak telat)",
    1: "Telat 1 bulan",
    2: "Telat 2 bulan",
    3: "Telat 3 bulan atau lebih",
}

OPSI_TELAT_TERPARAH = {
    0: "Tidak pernah telat",
    1: "1 bulan",
    2: "2 bulan",
    3: "3 bulan atau lebih",
}

POLA_BAYAR_CEPAT = {
    "Tidak pakai kartu / tidak ada tagihan": {
        "rasio_bayar_asumsi": 1.0, "status": -2, "jml_telat": 0, "max_telat": 0,
        "ket": "Tagihan lalu Rp0, status tidak ada tagihan, telat 0x.",
    },
    "Selalu bayar lunas tepat waktu": {
        "rasio_bayar_asumsi": 1.0, "status": -1, "jml_telat": 0, "max_telat": 0,
        "ket": "Tagihan lalu diasumsikan sama dengan bulan ini dan dibayar 100%, telat 0x.",
    },
    "Bayar sebagian / minimum (tidak pernah telat)": {
        "rasio_bayar_asumsi": 0.20, "status": 0, "jml_telat": 0, "max_telat": 0,
        "ket": "Tagihan lalu diasumsikan sama dengan bulan ini dan dibayar 20% (minimum), telat 0x.",
    },
    "Pernah telat 1 bulan": {
        "rasio_bayar_asumsi": 0.15, "status": 1, "jml_telat": 1, "max_telat": 1,
        "ket": "Tagihan lalu dibayar 15%, telat terakhir 1 bulan (1x dalam 6 bulan).",
    },
    "Sering telat (2 bulan atau lebih)": {
        "rasio_bayar_asumsi": 0.10, "status": 2, "jml_telat": 2, "max_telat": 2,
        "ket": "Tagihan lalu dibayar 10%, telat terakhir 2 bulan (2x dalam 6 bulan).",
    },
}

PRESET_PROFIL = {
    "Konflik: Anggaran Sehat, tapi Risiko Kredit Tinggi": dict(
        usia=23, total_limit=3_000_000, tagihan_bulan_ini=2_700_000,
        tagihan_bulan_lalu=2_500_000, dibayar_bulan_lalu=300_000,
        status_bayar_terakhir=2, jumlah_telat_6bln=2, telat_terparah_6bln=2,
        pendapatan=6_000_000, pengeluaran_rutin=3_000_000,
        cicilan_bulanan=600_000, dana_darurat=18_000_000, punya_tanggungan=False,
    ),
    "Konflik: Kredit Aman, tapi Anggaran Bulanan Ketat": dict(
        usia=30, total_limit=6_000_000, tagihan_bulan_ini=600_000,
        tagihan_bulan_lalu=600_000, dibayar_bulan_lalu=600_000,
        status_bayar_terakhir=0, jumlah_telat_6bln=0, telat_terparah_6bln=0,
        pendapatan=4_000_000, pengeluaran_rutin=2_500_000,
        cicilan_bulanan=1_400_000, dana_darurat=0, punya_tanggungan=False,
    ),
    "Profil Standar (Pemakaian Limit Tinggi)": dict(
        usia=24, total_limit=3_000_000, tagihan_bulan_ini=2_400_000,
        tagihan_bulan_lalu=2_000_000, dibayar_bulan_lalu=400_000,
        status_bayar_terakhir=0, jumlah_telat_6bln=0, telat_terparah_6bln=0,
        pendapatan=4_500_000, pengeluaran_rutin=2_800_000,
        cicilan_bulanan=900_000, dana_darurat=3_000_000, punya_tanggungan=False,
    ),
    "Akun Tanpa Tagihan (Pemakaian Limit 0%)": dict(
        usia=29, total_limit=4_000_000, tagihan_bulan_ini=0,
        tagihan_bulan_lalu=0, dibayar_bulan_lalu=0,
        status_bayar_terakhir=-2, jumlah_telat_6bln=0, telat_terparah_6bln=0,
        pendapatan=8_000_000, pengeluaran_rutin=4_000_000,
        cicilan_bulanan=400_000, dana_darurat=30_000_000, punya_tanggungan=True,
    ),
}
NAMA_PRESET_AWAL = "Konflik: Anggaran Sehat, tapi Risiko Kredit Tinggi"

# Basis pengetahuan lokal OJK untuk Tool #3 (deterministik, netral tanpa merek)
BASIS_PENGETAHUAN_OJK = {
    "aturan_anggaran_ojk": {
        "judul": "3 Pilar Kesehatan Anggaran Bulanan (Panduan OJK)",
        "poin": [
            "Beban cicilan maksimal 30% dari pemasukan bulanan agar ruang arus kas tetap lega.",
            "Porsi tabungan atau investasi dianjurkan minimal 10% dari pemasukan bulanan.",
            "Dana darurat ideal 3-6 bulan pengeluaran rutin jika belum memiliki tanggungan, atau 6-12 bulan pengeluaran rutin jika sudah memiliki tanggungan keluarga.",
        ],
    },
    "manajemen_kredit_limit": {
        "judul": "Prinsip Sehat Menggunakan Kartu Kredit & PayLater",
        "poin": [
            "Bayar tagihan tepat waktu sebelum jatuh tempo; riwayat keterlambatan merupakan pendorong risiko gagal bayar paling dominan.",
            "Usahakan membayar penuh 100% tagihan bulan lalu dan hindari kebiasaan membayar minimum berulang karena bunga terus berbunga.",
            "Jaga pemakaian limit tetap rendah (idealnya di bawah 30% dari total limit) agar tidak tertekan saat ada kebutuhan mendadak.",
        ],
    },
    "legalitas_dan_pilih_pinjaman": {
        "judul": "Prinsip Netral Memilih Layanan Kredit / PayLater Secara Aman (OJK)",
        "poin": [
            "FinSim AI bersifat netral untuk edukasi sehingga tidak merekomendasikan merek bank, paylater, pinjol, atau produk investasi tertentu.",
            "Pastikan penyedia layanan berizin dan diawasi resmi oleh OJK (dapat dicek melalui situs resmi OJK atau Kontak OJK 157).",
            "Pahami total bunga, biaya layanan, dan denda keterlambatan sebelum menyetujui pinjaman, serta pastikan total seluruh cicilan tetap maksimal 30% dari pemasukan.",
        ],
    },
    "perbedaan_slik_dan_simulasi": {
        "judul": "Perbedaan Skor Simulasi FinSim AI dengan SLIK OJK / Bank",
        "poin": [
            "Skor risiko di FinSim AI adalah alat latihan edukasi berbasis data historis untuk menunjukkan kepekaan perilaku pembayaran dan pemakaian limit.",
            "Penilaian kredit resmi oleh bank atau lembaga pembiayaan merujuk pada data SLIK OJK, verifikasi penghasilan, kebijakan internal masing-masing lembaga, dan faktor lain di luar simulator ini.",
            "Memperbaiki ketepatan bayar dan menjaga rasio cicilan maksimal 30% merupakan kebiasaan dasar yang baik sebelum mengajukan fasilitas kredit resmi.",
        ],
    },
}

LABEL_TOOL_AWAM = {
    "tool_prediksi_risiko_ml": "Simulasi Risiko Kredit",
    "tool_kalkulator_anggaran_ojk": "Kalkulator Anggaran OJK",
    "tool_panduan_literasi_ojk": "Panduan Literasi OJK",
}


def fmt_rp(x):
    nilai = int(round(x))
    return f"-Rp{abs(nilai):,}".replace(",", ".") if nilai < 0 else f"Rp{nilai:,}".replace(",", ".")


def tebak_pola_cepat(profil):
    st_bayar = profil["status_bayar_terakhir"]
    if st_bayar == -2 or (profil["tagihan_bulan_ini"] == 0 and profil["tagihan_bulan_lalu"] == 0):
        return "Tidak pakai kartu / tidak ada tagihan"
    if st_bayar >= 2 or profil["telat_terparah_6bln"] >= 2:
        return "Sering telat (2 bulan atau lebih)"
    if st_bayar == 1 or profil["telat_terparah_6bln"] == 1:
        return "Pernah telat 1 bulan"
    if st_bayar == -1 or (profil["tagihan_bulan_lalu"] > 0 and profil["dibayar_bulan_lalu"] >= profil["tagihan_bulan_lalu"]):
        return "Selalu bayar lunas tepat waktu"
    return "Bayar sebagian / minimum (tidak pernah telat)"


def render_progress_card(judul, nilai_utama, status_teks, warna_hex, persen_bar, sub_teks):
    lebar = max(0.0, min(100.0, float(persen_bar)))
    html_card = (
        f"<div class='fs-card'>"
        f"<div class='fs-kicker'>{judul}</div>"
        f"<div class='fs-med'>{nilai_utama}"
        f"<span class='fs-badge' style='background:{warna_hex}22;color:{warna_hex};border:1px solid {warna_hex}55;'>{status_teks}</span>"
        f"</div>"
        f"<div class='fs-track'><div class='fs-fill' style='width:{lebar:.1f}%;background:{warna_hex};'></div></div>"
        f"<div class='fs-sub'>{sub_teks}</div>"
        f"</div>"
    )
    st.markdown(html_card, unsafe_allow_html=True)


def ambil_api_key():
    try:
        kunci = st.secrets.get("GEMINI_API_KEY")
        if kunci:
            return kunci
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY")


@st.cache_resource
def muat_model():
    path_model = os.path.join(os.path.dirname(os.path.abspath(__file__)), "finsim_rf_v1.joblib")
    if not os.path.exists(path_model):
        return None, None
    paket = joblib.load(path_model)
    explainer = shap.TreeExplainer(paket["pipeline"].named_steps["model"])
    return paket, explainer


def hitung_lapisan_ml(paket_model, explainer_rf, usia, total_limit, tagihan_bulan_ini,
                      tagihan_bulan_lalu, dibayar_bulan_lalu, status_bayar_terakhir,
                      jumlah_telat_6bln, telat_terparah_6bln):
    rf_pipe = paket_model["pipeline"]
    t1 = paket_model["T1_sedang"]
    t2 = paket_model["T2_tinggi"]

    if not (paket_model["usia_min"] <= usia <= paket_model["usia_max"]):
        raise ValueError(
            f"Usia harus di antara {paket_model['usia_min']} dan {paket_model['usia_max']} tahun."
        )

    utilitas = float(np.clip(tagihan_bulan_ini / total_limit, 0.0, 1.5)) if total_limit > 0 else 0.0
    ada_tagihan_lalu = 1 if tagihan_bulan_lalu > 0 else 0
    rasio_bayar = float(np.clip(dibayar_bulan_lalu / tagihan_bulan_lalu, 0.0, 1.0)) if tagihan_bulan_lalu > 0 else 1.0
    status_ringkas = int(min(status_bayar_terakhir, 3))
    telat_terparah = int(np.clip(max(telat_terparah_6bln, max(0, status_ringkas)), 0, 3))
    jumlah_telat = int(max(jumlah_telat_6bln, 1 if (status_ringkas >= 1 or telat_terparah >= 1) else 0))

    x_df = pd.DataFrame([{
        "usia": usia,
        "utilitas_bulan_ini": utilitas,
        "ada_tagihan_lalu": ada_tagihan_lalu,
        "rasio_bayar_lalu": rasio_bayar,
        "status_bayar_terakhir": status_ringkas,
        "jumlah_telat_6bln": jumlah_telat,
        "telat_terparah_6bln": telat_terparah,
    }])[paket_model["fitur_input"]]

    prob = float(rf_pipe.predict_proba(x_df)[0, 1])
    if prob < t1:
        kategori, warna = "Rendah", "Hijau"
    elif prob < t2:
        kategori, warna = "Sedang", "Kuning"
    else:
        kategori, warna = "Tinggi", "Merah"

    x_trans = rf_pipe.named_steps["pra_olah"].transform(x_df)
    col_names = (
        x_trans.columns
        if hasattr(x_trans, "columns")
        else rf_pipe.named_steps["pra_olah"].get_feature_names_out()
    )
    raw_shap = explainer_rf.shap_values(x_trans)
    if isinstance(raw_shap, list):
        shap_k1 = np.array(raw_shap[1])[0]
        base_val = float(explainer_rf.expected_value[1])
    elif np.ndim(raw_shap) == 3:
        shap_k1 = raw_shap[0, :, 1]
        base_val = float(explainer_rf.expected_value[1])
    else:
        shap_k1 = raw_shap[0]
        base_val = float(np.atleast_1d(explainer_rf.expected_value)[-1])

    kelompok = {
        "Riwayat & Status Keterlambatan": 0.0,
        "Pemakaian Limit Kredit/PayLater": 0.0,
        "Porsi Pembayaran Tagihan Lalu": 0.0,
        "Profil Usia": 0.0,
    }
    for col_name, val in zip(col_names, shap_k1):
        if any(k in col_name for k in ("status_bayar_terakhir", "jumlah_telat_6bln", "telat_terparah_6bln")):
            kelompok["Riwayat & Status Keterlambatan"] += float(val)
        elif "utilitas_bulan_ini" in col_name:
            kelompok["Pemakaian Limit Kredit/PayLater"] += float(val)
        elif any(k in col_name for k in ("rasio_bayar_lalu", "ada_tagihan_lalu")):
            kelompok["Porsi Pembayaran Tagihan Lalu"] += float(val)
        elif "usia" in col_name:
            kelompok["Profil Usia"] += float(val)

    selisih_shap = abs((base_val + sum(kelompok.values())) - prob)
    faktor_terurut = [
        {
            "faktor": k,
            "dampak_poin_persen": round(v * 100, 1),
            "arah": "menaikkan risiko" if v >= 0 else "menahan risiko",
        }
        for k, v in sorted(kelompok.items(), key=lambda item: abs(item[1]), reverse=True)
    ]
    punya_riwayat_telat = bool(status_ringkas >= 1 or jumlah_telat >= 1 or telat_terparah >= 1)
    disesuaikan = (jumlah_telat != jumlah_telat_6bln) or (telat_terparah != telat_terparah_6bln)

    hasil_ml = {
        "risiko_persen": round(prob * 100, 1),
        "kategori_risiko": kategori,
        "warna_lampu": warna,
        "nilai_dasar_persen": round(base_val * 100, 1),
        "utilitas_limit_persen": round(utilitas * 100, 1),
        "rasio_bayar_lalu_persen": round(rasio_bayar * 100, 1),
        "selisih_verifikasi_shap": round(selisih_shap * 100, 6),
        "faktor_treeshap": faktor_terurut,
    }
    return hasil_ml, punya_riwayat_telat, disesuaikan, prob, base_val, kelompok


def hitung_lapisan_ojk(pendapatan, pengeluaran_rutin, cicilan_bulanan, dana_darurat, punya_tanggungan=False):
    dsr_persen = round((cicilan_bulanan / pendapatan) * 100, 1)
    sisa_uang = pendapatan - pengeluaran_rutin - cicilan_bulanan
    rasio_tabungan_persen = round((sisa_uang / pendapatan) * 100, 1)

    min_bln, maks_bln = (6, 12) if punya_tanggungan else (3, 6)
    target_dd_min = int(pengeluaran_rutin * min_bln)
    target_dd_maks = int(pengeluaran_rutin * maks_bln)
    bulan_dd = round(dana_darurat / pengeluaran_rutin, 1) if pengeluaran_rutin > 0 else 0.0

    status_cicilan = "Aman (<=30%)" if dsr_persen <= 30.0 else "Melebihi Batas (>30%)"
    if rasio_tabungan_persen >= 10.0:
        status_tabungan = "Aman (>=10%)"
    elif rasio_tabungan_persen >= 0.0:
        status_tabungan = "Di Bawah Anjuran (<10%)"
    else:
        status_tabungan = "Defisit (<0%)"
    status_dd = "Ideal" if bulan_dd >= min_bln else "Belum Memenuhi Target"
    anggaran_aman_semua = (dsr_persen <= 30.0) and (rasio_tabungan_persen >= 10.0) and (bulan_dd >= min_bln)

    return {
        "pendapatan_rp": int(pendapatan),
        "pengeluaran_rutin_rp": int(pengeluaran_rutin),
        "cicilan_bulanan_rp": int(cicilan_bulanan),
        "sisa_uang_rp": int(sisa_uang),
        "beban_cicilan_ojk_persen": dsr_persen,
        "status_cicilan_ojk": status_cicilan,
        "rasio_tabungan_persen": rasio_tabungan_persen,
        "status_tabungan_ojk": status_tabungan,
        "dana_darurat_rp": int(dana_darurat),
        "dana_darurat_setara_bulan": bulan_dd,
        "target_dana_darurat_bulan": f"{min_bln}-{maks_bln} bulan",
        "target_dana_darurat_min_rp": target_dd_min,
        "target_dana_darurat_maks_rp": target_dd_maks,
        "status_dana_darurat_ojk": status_dd,
        "status_anggaran_keseluruhan": "Sehat" if anggaran_aman_semua else "Perlu Perhatian",
    }


# Pengayaan konteks v2.2 TERKUNCI (identik dengan Exp_12 di Colab)
def perkaya_paket_v2_2(paket_bersih, punya_riwayat_telat):
    p = copy.deepcopy(paket_bersih)
    ml = p["lapisan_ml"]
    ojk = p["lapisan_ojk"]

    faktor_urut = sorted(ml["faktor_treeshap"], key=lambda x: abs(x["dampak_poin_persen"]), reverse=True)
    for idx, f in enumerate(faktor_urut, start=1):
        f["peringkat"] = idx
    ml["faktor_treeshap"] = faktor_urut

    batas = []
    if ml["utilitas_limit_persen"] <= 0.0:
        batas.append("Pemakaian limit sudah 0.0% (tidak ada tagihan berjalan; DILARANG menyuruh menurunkan pemakaian limit).")
    if ml["rasio_bayar_lalu_persen"] >= 100.0:
        batas.append(
            "Rasio bayar tagihan lalu sudah 100.0% (sudah lunas penuh atau tidak ada tagihan lalu; "
            "DILARANG menyuruh mengubah ke pembayaran penuh, cukup sarankan mempertahankan)."
        )
    if ojk["status_dana_darurat_ojk"] == "Ideal":
        batas.append("Dana darurat sudah Ideal (tidak perlu dijadikan masalah utama).")

    sejalan = (ml["kategori_risiko"] == "Rendah" and ojk["status_anggaran_keseluruhan"] == "Sehat") or (
        ml["kategori_risiko"] in ("Sedang", "Tinggi") and ojk["status_anggaran_keseluruhan"] == "Perlu Perhatian"
    )

    saran_kredit, saran_anggaran = [], []
    if punya_riwayat_telat:
        saran_kredit.append("simulasikan jika pembayaran kembali tepat waktu tanpa keterlambatan")
    if ml["utilitas_limit_persen"] > 30.0:
        saran_kredit.append("turunkan pemakaian limit atau tagihan bulan ini")
    if ml["rasio_bayar_lalu_persen"] < 100.0:
        saran_kredit.append("naikkan jumlah pembayaran tagihan bulan lalu hingga lunas")

    if ojk["beban_cicilan_ojk_persen"] > 30.0:
        saran_anggaran.append("turunkan cicilan bulanan atau naikkan pendapatan")
    if ojk["rasio_tabungan_persen"] < 10.0:
        saran_anggaran.append("kurangi pengeluaran rutin agar porsi tabungan meningkat")
    if ojk["status_dana_darurat_ojk"] != "Ideal":
        saran_anggaran.append("tambah tabungan dana darurat secara bertahap")

    saran_prioritas = []
    if saran_kredit and saran_anggaran:
        saran_prioritas = [saran_kredit[0], saran_anggaran[0]]
    elif saran_kredit:
        saran_prioritas = saran_kredit[:2]
    elif saran_anggaran:
        saran_prioritas = saran_anggaran[:2]

    if len(saran_prioritas) < 2:
        cadangan = [
            "uji ketahanan anggaran jika pengeluaran rutin meningkat",
            "uji dampak risiko jika mulai menambah pemakaian cicilan atau paylater",
        ]
        for c_item in cadangan:
            if len(saran_prioritas) < 2 and c_item not in saran_prioritas:
                saran_prioritas.append(c_item)

    larangan = list(batas)
    if punya_riwayat_telat:
        larangan.append("Pengguna SUDAH pernah telat; DILARANG menyuruh mensimulasikan skenario 'jika terjadi keterlambatan'.")
    if ojk["beban_cicilan_ojk_persen"] <= 30.0:
        larangan.append("Beban cicilan sudah aman (<=30%); DILARANG menyuruh menurunkan cicilan bulanan.")

    p["konteks_penulisan"] = {
        "hubungan_ml_ojk": "SEJALAN" if sejalan else "BERBEDA_ARAH",
        "peringatan_batas_input": batas,
        "saran_prioritas": saran_prioritas,
        "larangan_saran": larangan,
    }
    return p


# Prompt v2.2 TERKUNCI untuk Ringkasan Awal (100% identik dengan Exp_12 di Colab)
def buat_prompt_v2_2_awam(paket_v2_2):
    return f"""Peran: Kamu adalah asisten literasi keuangan pribadi di aplikasi edukasi FinSim AI untuk pengguna awam di Indonesia.

ATURAN WAJIB:
1. AKURASI ANGKA: DILARANG menghitung angka baru atau mengubah angka. Gunakan angka persentase dan nominal Rupiah utuh PERSIS seperti di JSON (contoh: Rp6.000.000; jika negatif tulis -Rp500.000; JANGAN disingkat menjadi "juta" atau "rb").
2. BAHASA AWAM BEBAS JARGON: DILARANG keras menulis istilah "Lapisan ML", "Lapisan OJK", "TreeSHAP", "What-If", "machine learning", atau "utilitas". Gunakan bahasa sehari-hari: sebut penilaian pertama sebagai "risiko perilaku kredit/paylater" dan penilaian kedua sebagai "kesehatan anggaran bulanan (panduan OJK)".
3. URUTAN FAKTOR PENYEBAB: Sebutkan 2 faktor terbesar dari 'faktor_treeshap' PERSIS sesuai urutan 'peringkat' (1 lalu 2) dengan nama faktor persis seperti di JSON tanpa membalik urutan maupun arahnya ('menaikkan risiko' vs 'menahan risiko').
4. KELENGKAPAN ANGGARAN & HUBUNGAN:
   - Sebutkan secara ringkas ketiganya: beban cicilan (%), porsi tabungan (%), dan dana darurat (bulan).
   - Sebutkan status risiko kredit DAN status anggaran bulanan terlebih dahulu, lalu ikuti 'konteks_penulisan.hubungan_ml_ojk':
     * Jika "BERBEDA_ARAH", jelaskan dalam 1 kalimat mengapa keduanya berbeda (kebiasaan bayar kredit vs. arus kas bulanan saat ini).
     * Jika "SEJALAN", nyatakan langsung bahwa keduanya sejalan.
   - Jika pemakaian limit 0.0% tetapi risiko tetap Sedang, jelaskan singkat bahwa pada data historis, pola akun tanpa tagihan bisa berbeda dari pemakai rutin yang stabil.
5. SARAN SIMULASI SESUAI PROFIL & BATASAN: DILARANG merekomendasikan produk bank, pinjol, kartu kredit, atau investasi tertentu. Berikan tepat 2 saran percobaan di tab simulasi yang HANYA diambil dari daftar 'konteks_penulisan.saran_prioritas' dan patuhi seluruh 'konteks_penulisan.larangan_saran'. DILARANG menulis nominal Rupiah atau persentase target baru yang tidak ada di JSON. Tutup dengan 1 kalimat Catatan Edukasi bahwa hasil ini adalah simulasi latihan berbasis data historis, bukan penilaian kredit resmi bank atau SLIK OJK.
6. GAYA & PANJANG: Awali dengan "Halo!" dan gunakan sapaan "kamu" secara konsisten (DILARANG kata "Anda"). Panjang tulisan 125-165 kata (WAJIB <= 175 kata), hangat, ringkas, dan mudah dipahami orang awam.

DATA JSON SIMULASI:
{json.dumps(paket_v2_2, indent=2, ensure_ascii=False)}"""


# ==============================================================================
# AGENTIC ARCHITECTURE: 3 EXPLICIT TOOLS + PLANNER + EXECUTOR + SYNTHESIZER
# ==============================================================================

def tool_prediksi_risiko_ml(paket_model, explainer_rf, profil_aktif, paket_bersih, argumen):
    """Tool 1: Menjalankan simulasi model Random Forest + TreeSHAP pada profil kredit/paylater."""
    profil_sim = copy.deepcopy(profil_aktif)
    perubahan = {}

    if argumen.get("usia") is not None:
        try:
            u = int(round(float(argumen["usia"])))
            if not (21 <= u <= 75):
                return {
                    "status": "ditolak_batas",
                    "pesan": f"Usia {u} tahun berada di luar rentang data latih simulator (21-75 tahun).",
                }, None, None
            profil_sim["usia"] = u
            perubahan["usia"] = u
        except (TypeError, ValueError):
            pass

    for k in ("total_limit", "tagihan_bulan_ini", "tagihan_bulan_lalu", "dibayar_bulan_lalu"):
        if argumen.get(k) is not None:
            try:
                val = max(0, int(round(float(argumen[k]))))
                profil_sim[k] = val
                perubahan[k] = val
            except (TypeError, ValueError):
                pass

    for k, lo, hi in (("status_bayar_terakhir", -2, 3), ("jumlah_telat_6bln", 0, 6), ("telat_terparah_6bln", 0, 3)):
        if argumen.get(k) is not None:
            try:
                val = int(np.clip(int(round(float(argumen[k]))), lo, hi))
                profil_sim[k] = val
                perubahan[k] = val
            except (TypeError, ValueError):
                pass

    sim_ml, _, _, _, _, _ = hitung_lapisan_ml(
        paket_model, explainer_rf,
        profil_sim["usia"], profil_sim["total_limit"], profil_sim["tagihan_bulan_ini"],
        profil_sim["tagihan_bulan_lalu"], profil_sim["dibayar_bulan_lalu"],
        profil_sim["status_bayar_terakhir"], profil_sim["jumlah_telat_6bln"], profil_sim["telat_terparah_6bln"],
    )
    ml0 = paket_bersih["lapisan_ml"]
    observasi = {
        "status": "sukses",
        "perubahan_input": perubahan,
        "risiko_awal_persen": ml0["risiko_persen"],
        "risiko_baru_persen": sim_ml["risiko_persen"],
        "kategori_baru": sim_ml["kategori_risiko"],
        "selisih_risiko_poin": round(sim_ml["risiko_persen"] - ml0["risiko_persen"], 1),
        "pemakaian_limit_baru_persen": sim_ml["utilitas_limit_persen"],
        "rasio_bayar_lalu_baru_persen": sim_ml["rasio_bayar_lalu_persen"],
        "faktor_utama_baru": sim_ml["faktor_treeshap"][:2],
    }
    return observasi, sim_ml, profil_sim


def tool_kalkulator_anggaran_ojk(profil_aktif, paket_bersih, argumen):
    """Tool 2: Menjalankan simulasi 3 pilar kesehatan anggaran bulanan sesuai panduan OJK."""
    profil_sim = copy.deepcopy(profil_aktif)
    perubahan = {}

    for k in ("pendapatan", "pengeluaran_rutin", "cicilan_bulanan", "dana_darurat"):
        if argumen.get(k) is not None:
            try:
                val = int(round(float(argumen[k])))
                if k == "pendapatan" and val < 100_000:
                    return {
                        "status": "ditolak_batas",
                        "pesan": "Pemasukan bulanan minimal Rp100.000 untuk perhitungan simulasi.",
                    }, None, None
                profil_sim[k] = max(0, val)
                perubahan[k] = max(0, val)
            except (TypeError, ValueError):
                pass

    if isinstance(argumen.get("punya_tanggungan"), bool):
        profil_sim["punya_tanggungan"] = argumen["punya_tanggungan"]
        perubahan["punya_tanggungan"] = argumen["punya_tanggungan"]

    sim_ojk = hitung_lapisan_ojk(
        profil_sim["pendapatan"], profil_sim["pengeluaran_rutin"],
        profil_sim["cicilan_bulanan"], profil_sim["dana_darurat"], profil_sim["punya_tanggungan"],
    )
    ojk0 = paket_bersih["lapisan_ojk"]
    ml0 = paket_bersih["lapisan_ml"]
    observasi = {
        "status": "sukses",
        "perubahan_input": perubahan,
        "cicilan_awal_persen": ojk0["beban_cicilan_ojk_persen"],
        "cicilan_baru_persen": sim_ojk["beban_cicilan_ojk_persen"],
        "selisih_cicilan_poin": round(sim_ojk["beban_cicilan_ojk_persen"] - ojk0["beban_cicilan_ojk_persen"], 1),
        "status_cicilan_baru": sim_ojk["status_cicilan_ojk"],
        "tabungan_awal_persen": ojk0["rasio_tabungan_persen"],
        "tabungan_baru_persen": sim_ojk["rasio_tabungan_persen"],
        "selisih_tabungan_poin": round(sim_ojk["rasio_tabungan_persen"] - ojk0["rasio_tabungan_persen"], 1),
        "sisa_uang_baru_rp": sim_ojk["sisa_uang_rp"],
        "selisih_sisa_uang_rp": int(sim_ojk["sisa_uang_rp"] - ojk0["sisa_uang_rp"]),
        "dana_darurat_baru_bulan": sim_ojk["dana_darurat_setara_bulan"],
        "status_dana_darurat_baru": sim_ojk["status_dana_darurat_ojk"],
        "status_anggaran_baru": sim_ojk["status_anggaran_keseluruhan"],
        "catatan_keterkaitan": (
            f"Perubahan arus kas bulanan ini memengaruhi kesehatan anggaran OJK; "
            f"skor risiko kredit tetap {ml0['risiko_persen']}% ({ml0['kategori_risiko']}) jika perilaku tagihan dan keterlambatan kredit tidak berubah."
        ),
    }
    return observasi, sim_ojk, profil_sim


def tool_panduan_literasi_ojk(argumen):
    """Tool 3: Mengambil panduan literasi keuangan terverifikasi OJK (netral, tanpa merek)."""
    topik = str(argumen.get("topik", "aturan_anggaran_ojk")).strip().lower()
    if topik not in BASIS_PENGETAHUAN_OJK:
        topik = "aturan_anggaran_ojk"
    return {"status": "sukses", "topik": topik, **BASIS_PENGETAHUAN_OJK[topik]}


TOOL_SCHEMAS = [
    {
        "nama": "tool_prediksi_risiko_ml",
        "deskripsi": "Menghitung ulang skor risiko kredit/paylater dengan model Random Forest + faktor penyebab saat pengguna menguji perubahan usia, limit, tagihan, pembayaran bulan lalu, atau riwayat keterlambatan.",
        "argumen": {
            "usia": "int (21..75) atau null",
            "total_limit": "int Rupiah penuh atau null",
            "tagihan_bulan_ini": "int Rupiah penuh atau null",
            "tagihan_bulan_lalu": "int Rupiah penuh atau null",
            "dibayar_bulan_lalu": "int Rupiah penuh atau null",
            "status_bayar_terakhir": "int (-2=tidak ada tagihan, -1=bayar lunas tepat waktu, 0=bayar minimum tidak telat, 1=telat 1 bln, 2=telat 2 bln, 3=telat 3+ bln) atau null",
            "jumlah_telat_6bln": "int (0..6) atau null",
            "telat_terparah_6bln": "int (0..3) atau null",
        },
    },
    {
        "nama": "tool_kalkulator_anggaran_ojk",
        "deskripsi": "Menghitung ulang beban cicilan (%), tabungan (%), sisa uang (Rp), dana darurat (bulan), dan status kesehatan anggaran OJK saat pengguna menguji perubahan pemasukan, pengeluaran rutin, cicilan bulanan, dana darurat, atau tanggungan.",
        "argumen": {
            "pendapatan": "int Rupiah penuh atau null",
            "pengeluaran_rutin": "int Rupiah penuh atau null",
            "cicilan_bulanan": "int Rupiah penuh atau null",
            "dana_darurat": "int Rupiah penuh atau null",
            "punya_tanggungan": "bool atau null",
        },
    },
    {
        "nama": "tool_panduan_literasi_ojk",
        "deskripsi": "Mengambil materi edukasi resmi OJK untuk pertanyaan seputar 3 pilar anggaran, manajemen limit/kredit sehat, prinsip aman memilih pinjaman/paylater tanpa merek, atau perbedaan skor simulasi dengan SLIK OJK/bank.",
        "argumen": {
            "topik": "pilih persis satu: 'aturan_anggaran_ojk' | 'manajemen_kredit_limit' | 'legalitas_dan_pilih_pinjaman' | 'perbedaan_slik_dan_simulasi'",
        },
    },
]


def rencanakan_tool_agen(client, profil_aktif, pertanyaan_user):
    """Tahap 1 Agen (Planner): Memilih 0, 1, 2, atau 3 tools beserta argumennya dalam JSON."""
    prompt_planner = f"""Kamu adalah Agent Planner untuk sistem FinSim AI.
Tugasmu: Pilih tool mana saja dari daftar TOOLS yang perlu dijalankan untuk menjawab pertanyaan pengguna secara akurat.
Keluarkan HANYA JSON valid dengan format persis:
{{
  "reasoning": "alasan singkat 1 kalimat pemilihan tool",
  "di_luar_topik": true atau false,
  "tool_calls": [
    {{"nama": "<nama_tool>", "argumen": {{...}}}}
  ]
}}

ATURAN PEMILIHAN TOOL:
- Jika pengguna mengubah variabel kredit (usia, limit, tagihan, bayar lunas, bebas telat, telat N bulan): panggil "tool_prediksi_risiko_ml".
  * Jika pengguna bilang "bayar lunas tepat waktu" atau "tidak pernah telat lagi", isi status_bayar_terakhir=-1, jumlah_telat_6bln=0, telat_terparah_6bln=0, dan dibayar_bulan_lalu={profil_aktif['tagihan_bulan_lalu']}.
- Jika pengguna mengubah variabel anggaran (pemasukan, pengeluaran rutin, cicilan bulanan, dana darurat, tanggungan): panggil "tool_kalkulator_anggaran_ojk".
- Jika pengguna mengubah KEDUANYA dalam satu pertanyaan: panggil kedua tool sekaligus.
- Jika pengguna bertanya rekomendasi merek pinjol/paylater/bank/investasi: panggil "tool_panduan_literasi_ojk" dengan topik "legalitas_dan_pilih_pinjaman".
- Jika pengguna bertanya soal persetujuan bank/KPR/SLIK OJK: panggil "tool_panduan_literasi_ojk" dengan topik "perbedaan_slik_dan_simulasi".
- Jika pengguna bertanya cara mengelola limit, cicilan, atau dana darurat: panggil "tool_panduan_literasi_ojk" dengan topik paling relevan.
- Jika pertanyaan sama sekali di luar keuangan pribadi (misal resep makanan, hiburan, politik): set di_luar_topik=true dan tool_calls=[].
- Isi argumen HANYA pada kolom yang diubah pengguna.

DAFTAR TOOLS:
{json.dumps(TOOL_SCHEMAS, ensure_ascii=False)}

PROFIL AKTIF:
{json.dumps(profil_aktif, ensure_ascii=False)}

PERTANYAAN PENGGUNA:
{pertanyaan_user}"""

    resp = client.models.generate_content(
        model=MODEL_GENAI,
        contents=prompt_planner,
        config=types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=512,
            response_mime_type="application/json",
        ),
    )
    raw = (resp.text or "").strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    rencana = json.loads(raw)
    if not isinstance(rencana.get("tool_calls"), list):
        rencana["tool_calls"] = []
    return rencana


def eksekusi_tools_agen(paket_model, explainer_rf, profil_aktif, paket_bersih, tool_calls):
    """Tahap 2 Agen (Executor): Menjalankan tool deterministik dan menghimpun observasi + whitelist angka."""
    observasi_list = []
    sim_ml_out = None
    sim_ojk_out = None
    profil_sim_gabung = copy.deepcopy(profil_aktif)
    selisih_extra = {"persen": set(), "rp": set()}

    for panggilan in tool_calls[:3]:
        nama = panggilan.get("nama", "")
        arg = panggilan.get("argumen") or {}
        if nama == "tool_prediksi_risiko_ml":
            obs, sim_ml, prof_ml = tool_prediksi_risiko_ml(paket_model, explainer_rf, profil_aktif, paket_bersih, arg)
            observasi_list.append({"tool": nama, "argumen": arg, "observasi": obs})
            if sim_ml is not None:
                sim_ml_out = sim_ml
                profil_sim_gabung.update(obs["perubahan_input"])
                selisih_extra["persen"].add(abs(obs["selisih_risiko_poin"]))
        elif nama == "tool_kalkulator_anggaran_ojk":
            obs, sim_ojk, prof_ojk = tool_kalkulator_anggaran_ojk(profil_aktif, paket_bersih, arg)
            observasi_list.append({"tool": nama, "argumen": arg, "observasi": obs})
            if sim_ojk is not None:
                sim_ojk_out = sim_ojk
                profil_sim_gabung.update(obs["perubahan_input"])
                selisih_extra["persen"].update({abs(obs["selisih_cicilan_poin"]), abs(obs["selisih_tabungan_poin"])})
                selisih_extra["rp"].add(float(abs(obs["selisih_sisa_uang_rp"])))
        elif nama == "tool_panduan_literasi_ojk":
            obs = tool_panduan_literasi_ojk(arg)
            observasi_list.append({"tool": nama, "argumen": arg, "observasi": obs})

    return observasi_list, sim_ml_out, sim_ojk_out, profil_sim_gabung, selisih_extra


def buat_fallback_observasi_agen(observasi_list):
    """Cadangan deterministik jika Synthesizer Gemini melanggar Guardrail atau API 503."""
    bagian = []
    for item in observasi_list:
        t = item["tool"]
        o = item["observasi"]
        if o.get("status") == "ditolak_batas":
            bagian.append(o["pesan"])
        elif t == "tool_prediksi_risiko_ml":
            bagian.append(
                f"**Simulasi Risiko Kredit:** Skor berubah dari {o['risiko_awal_persen']:.1f}% menjadi "
                f"**{o['risiko_baru_persen']:.1f}% ({o['kategori_baru']})** "
                f"(selisih {o['selisih_risiko_poin']:+.1f} poin%, pemakaian limit {o['pemakaian_limit_baru_persen']:.1f}%)."
            )
        elif t == "tool_kalkulator_anggaran_ojk":
            bagian.append(
                f"**Simulasi Anggaran OJK:** Beban cicilan {o['cicilan_awal_persen']:.1f}% -> **{o['cicilan_baru_persen']:.1f}%** "
                f"({o['status_cicilan_baru']}), tabungan {o['tabungan_awal_persen']:.1f}% -> **{o['tabungan_baru_persen']:.1f}%** "
                f"({fmt_rp(o['sisa_uang_baru_rp'])}/bulan), dana darurat **{o['dana_darurat_baru_bulan']:.1f} bulan** "
                f"(status anggaran: **{o['status_anggaran_baru']}**). {o['catatan_keterkaitan']}"
            )
        elif t == "tool_panduan_literasi_ojk":
            poin_teks = "\n".join(f"- {x}" for x in o["poin"])
            bagian.append(f"**{o['judul']}**\n{poin_teks}")

    if not bagian:
        return (
            "Maaf, layanan asisten sedang sibuk. Kamu tetap bisa memantau seluruh angka di dashboard atas "
            "atau mencoba simulasi angka langsung di tab **Simulasi Perubahan**."
        )
    return "\n\n".join(bagian) + "\n\n*Catatan Edukasi: Hasil ini adalah simulasi berbasis data historis, bukan penilaian kredit resmi bank atau SLIK OJK.*"


def buat_prompt_synthesizer_agen(paket_v2_2, riwayat_ringkas, pertanyaan_user, observasi_list, di_luar_topik=False):
    """Tahap 3 Agen (Synthesizer): Merangkai jawaban awam terikat fakta dari observasi tool."""
    teks_riwayat = "\n".join(
        f"{'Pengguna' if m['role'] == 'user' else 'Asisten'}: {m['content']}"
        for m in riwayat_ringkas
    ) or "(Belum ada percakapan sebelumnya)"

    blok_obs = (
        "\nHASIL EKSEKUSI TOOL AGEN (FAKTA EKSAK — GUNAKAN ANGKA & POIN PERSIS INI):\n"
        + json.dumps(observasi_list, indent=2, ensure_ascii=False)
        if observasi_list
        else "\n(Tidak ada tool simulasi yang dipanggil; jawab dari DATA PROFIL JSON AKTIF.)"
    )
    ket_topik = "\nCATATAN PLANNER: Pertanyaan ini di luar topik keuangan pribadi. Tolak sopan dalam 1 kalimat dan arahkan kembali ke kondisi keuangan pengguna.\n" if di_luar_topik else ""

    return f"""Peran: Kamu adalah asisten agen literasi keuangan pribadi di FinSim AI untuk pengguna awam di Indonesia.

ATURAN KERAS:
1. AKURASI ANGKA (ANTI HALUSINASI): DILARANG menghitung angka baru sendiri. Semua angka % dan Rp WAJIB berasal persis dari DATA PROFIL JSON AKTIF atau HASIL EKSEKUSI TOOL AGEN (tulis Rupiah utuh, misal Rp300.000 atau -Rp500.000, JANGAN disingkat "rb"/"juta").
2. SINTESIS HASIL TOOL: Jika tool menghasilkan simulasi angka, sebutkan perbandingan angka awal vs. baru dengan jelas. Jika ada pesan 'ditolak_batas', sampaikan alasannya dengan ramah. Jika tool panduan OJK dipanggil, rangkum poinnya secara netral tanpa menyebut merek bank/paylater/pinjol/investasi tertentu.
3. BAHASA AWAM BEBAS JARGON: DILARANG menulis istilah "Lapisan ML", "Lapisan OJK", "TreeSHAP", "What-If", "machine learning", "utilitas", "BERBEDA_ARAH", "SEJALAN", atau nama teknis fungsi tool. Gunakan sapaan "kamu" konsisten (DILARANG kata "Anda").
4. BATAS EDUKASI: Jika ditanya persetujuan bank/KPR/SLIK OJK, tegaskan hasil ini simulasi edukasi berbasis data historis, bukan penilaian resmi bank atau SLIK OJK.
5. RINGKAS & JELAS: Maksimal 145 kata.

DATA PROFIL JSON AKTIF:
{json.dumps(paket_v2_2, indent=2, ensure_ascii=False)}
{blok_obs}{ket_topik}
RIWAYAT PERCAKAPAN TERAKHIR:
{teks_riwayat}

PERTANYAAN TERBARU PENGGUNA:
{pertanyaan_user}"""


def buat_fallback_awam_v2_2(paket_v2_2):
    ml = paket_v2_2["lapisan_ml"]
    ojk = paket_v2_2["lapisan_ojk"]
    f1, f2 = ml["faktor_treeshap"][0], ml["faktor_treeshap"][1]
    hubungan = paket_v2_2["konteks_penulisan"]["hubungan_ml_ojk"]
    saran = paket_v2_2["konteks_penulisan"]["saran_prioritas"]

    ket_hub = (
        "Kedua penilaian ini berbeda arah karena risiko kredit melihat jejak kebiasaan bayar, "
        "sedangkan anggaran melihat kekuatan arus kas bulananmu."
        if hubungan == "BERBEDA_ARAH"
        else "Kedua penilaian ini sejalan menggambarkan kondisi keuanganmu saat ini."
    )
    teks_saran = (
        f"Di tab Simulasi Perubahan, kamu bisa mencoba: (1) {saran[0]}, dan (2) {saran[1]}."
        if len(saran) >= 2 else ""
    )
    return (
        f"Halo! Risiko perilaku kredit/paylater kamu berada di angka {ml['risiko_persen']}% "
        f"(kategori {ml['kategori_risiko']}, lampu {ml['warna_lampu']}), sedangkan kesehatan anggaran bulananmu "
        f"berstatus {ojk['status_anggaran_keseluruhan']}. {ket_hub}\n\n"
        f"Dua faktor utama pembentuk skor risikomu adalah {f1['faktor']} ({f1['arah']} {abs(f1['dampak_poin_persen'])}%) "
        f"dan {f2['faktor']} ({f2['arah']} {abs(f2['dampak_poin_persen'])}%).\n\n"
        f"Pada anggaran bulanan (panduan OJK), beban cicilanmu {ojk['beban_cicilan_ojk_persen']}% ({ojk['status_cicilan_ojk']}), "
        f"tabungan {ojk['rasio_tabungan_persen']}% ({ojk['status_tabungan_ojk']}), dan dana darurat "
        f"{ojk['dana_darurat_setara_bulan']} bulan pengeluaran ({ojk['status_dana_darurat_ojk']}).\n\n"
        f"{teks_saran}\n\n"
        f"Catatan Edukasi: Hasil ini adalah simulasi latihan berbasis data historis, bukan penilaian kredit resmi bank atau SLIK OJK."
    )


def _parse_rupiah(angka_str, satuan):
    bersih = re.sub(r",00$", "", angka_str.strip())
    try:
        if satuan:
            val = float(bersih.replace(",", "."))
            return val * (1_000_000.0 if satuan.lower() in ("juta", "jt") else 1_000.0)
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", bersih):
            return float(bersih.replace(".", ""))
        if re.fullmatch(r"\d{1,3}(?:,\d{3})+", bersih):
            return float(bersih.replace(",", ""))
        return float(bersih.replace(",", "."))
    except ValueError:
        return float(re.sub(r"[.,]", "", bersih))


def _kumpulkan_putih_ml(ml, profil_dict=None):
    p_persen = {
        0.0, 10.0, 15.0, 30.0, 35.0, 100.0,
        ml["risiko_persen"], ml["nilai_dasar_persen"],
        ml["utilitas_limit_persen"], ml["rasio_bayar_lalu_persen"],
    }
    for f in ml["faktor_treeshap"]:
        p_persen.add(abs(f["dampak_poin_persen"]))
    p_rp = set()
    if profil_dict:
        for k_rp in ("total_limit", "tagihan_bulan_ini", "tagihan_bulan_lalu", "dibayar_bulan_lalu"):
            if k_rp in profil_dict:
                p_rp.add(float(abs(profil_dict[k_rp])))
    return p_persen, p_rp


def _kumpulkan_putih_ojk(ojk):
    p_persen = {ojk["beban_cicilan_ojk_persen"], abs(ojk["rasio_tabungan_persen"])}
    p_rp = {
        0.0, float(ojk["pendapatan_rp"]), float(ojk["pengeluaran_rutin_rp"]),
        float(ojk["cicilan_bulanan_rp"]), float(abs(ojk["sisa_uang_rp"])),
        float(ojk["dana_darurat_rp"]), float(ojk["target_dana_darurat_min_rp"]),
        float(ojk["target_dana_darurat_maks_rp"]),
    }
    return p_persen, p_rp


def _cek_angka_putih(teks_ai, paket_bersih, profil_aktif=None, sim_ml=None, sim_ojk=None, profil_sim=None, selisih_extra=None):
    ps_ml, rp_ml = _kumpulkan_putih_ml(paket_bersih["lapisan_ml"], profil_aktif)
    ps_ojk, rp_ojk = _kumpulkan_putih_ojk(paket_bersih["lapisan_ojk"])
    putih_persen = ps_ml | ps_ojk
    putih_rp = rp_ml | rp_ojk

    if sim_ml is not None:
        ps2, rp2 = _kumpulkan_putih_ml(sim_ml, profil_sim)
        putih_persen |= ps2
        putih_rp |= rp2
    if sim_ojk is not None:
        ps3, rp3 = _kumpulkan_putih_ojk(sim_ojk)
        putih_persen |= ps3
        putih_rp |= rp3
    if selisih_extra:
        putih_persen |= selisih_extra.get("persen", set())
        putih_rp |= selisih_extra.get("rp", set())

    temuan_persen = [float(x.replace(",", ".")) for x in re.findall(r"(\d+(?:[.,]\d+)?)\s*%", teks_ai)]
    persen_asing = [v for v in temuan_persen if not any(abs(v - p) <= 0.15 for p in putih_persen)]

    pola_rp = re.compile(r"\bRp\.?\s*-?(\d+(?:[.,]\d+)*)\s*(juta|jt|ribu|rb)?\b", flags=re.IGNORECASE)
    rp_asing = []
    for m in pola_rp.finditer(teks_ai):
        angka_str, satuan = m.group(1), m.group(2)
        if satuan is None:
            sisa = teks_ai[m.end():m.end() + 25]
            mlanj = re.match(
                r"\s*(?:hingga|sampai|[-–])\s*(?:Rp\.?\s*)?\d+(?:[.,]\d+)?\s*(juta|jt|ribu|rb)\b",
                sisa, re.IGNORECASE,
            )
            if mlanj:
                satuan = mlanj.group(1)
        if not any(abs(_parse_rupiah(angka_str, satuan) - p) <= 1000.0 for p in putih_rp):
            rp_asing.append(m.group(0))
    return persen_asing, rp_asing


def cek_urutan_treeshap(teks_ai, paket_v2_2):
    low = teks_ai.lower()
    muncul = []
    for f in paket_v2_2["lapisan_ml"]["faktor_treeshap"]:
        idx = low.find(f["faktor"].lower())
        if idx != -1:
            muncul.append((abs(f["dampak_poin_persen"]), idx))
    if len(muncul) < 2:
        return None
    for i in range(len(muncul)):
        for j in range(i + 1, len(muncul)):
            if muncul[i][0] > muncul[j][0] and muncul[i][1] > muncul[j][1]:
                return False
    return True


def cek_guardrail_v2_2(teks_ai, paket_bersih, punya_riwayat_telat):
    ml = paket_bersih["lapisan_ml"]
    ojk = paket_bersih["lapisan_ojk"]
    low = teks_ai.lower()
    persen_asing, rp_asing = _cek_angka_putih(teks_ai, paket_bersih)
    ada_anda = bool(re.search(r"\banda\b", teks_ai, flags=re.IGNORECASE))

    saran_mustahil = []
    for kal in re.split(r"(?<=[.!?])\s+|\n+", low):
        if ml["utilitas_limit_persen"] <= 0.0 and any(k in kal for k in ("limit", "utilitas")):
            if not any(n in kal for n in ("tidak perlu", "tidak bisa", "dilarang", "sudah 0")) and any(
                t in kal for t in ("turunkan", "kurangi", "lebih rendah", "lebih kecil", "perkecil")
            ):
                saran_mustahil.append("turunkan_limit_0%")
        if ml["rasio_bayar_lalu_persen"] >= 100.0 and any(k in kal for k in ("pembayaran", "tagihan", "rasio bayar")):
            if not any(n in kal for n in ("tidak perlu", "pertahankan", "mempertahankan", "sudah 100", "sudah lunas")) and any(
                t in kal for t in (
                    "menjadi pembayaran penuh", "menjadi lunas", "ubah menjadi penuh",
                    "tingkatkan porsi pembayaran", "naikkan rasio bayar",
                )
            ):
                saran_mustahil.append("lunasi_yg_sudah_100%")
    saran_mustahil = sorted(set(saran_mustahil))

    ada_disclaimer = any(k in low for k in ("bukan penilaian", "bukan skor kredit", "slik", "edukasi"))
    jumlah_kata = len(teks_ai.split())

    lolos_v2 = (
        len(persen_asing) == 0 and len(rp_asing) == 0 and not ada_anda
        and len(saran_mustahil) == 0 and ada_disclaimer and jumlah_kata <= 180
    )

    jargon = sorted(set(m.group(0).lower() for m in re.finditer(
        r"\b(treeshap|lapisan\s+ml|lapisan\s+ojk|what[\s-]*if|machine\s+learning|utilitas)\b", teks_ai, re.IGNORECASE
    )))
    kontradiksi_d5 = []
    if punya_riwayat_telat and re.search(r"(jika|apabila|kalau)\s+terjadi\s+keterlambatan", low):
        kontradiksi_d5.append("sarankan_telat_padahal_sudah_telat")
    if ojk["beban_cicilan_ojk_persen"] <= 30.0 and re.search(r"(turunkan|kurangi|perkecil|tekan)\s+(beban\s+)?cicilan", low):
        kontradiksi_d5.append("turunkan_cicilan_padahal_aman")

    sebut_cicilan = ("cicilan" in low) or ("angsuran" in low)
    sebut_tabungan = "tabungan" in low
    sebut_dd = "dana darurat" in low
    ojk_lengkap_3 = sebut_cicilan and sebut_tabungan and sebut_dd

    lolos_v2_2 = lolos_v2 and (len(jargon) == 0) and (len(kontradiksi_d5) == 0) and ojk_lengkap_3
    return {
        "lolos_v2": lolos_v2,
        "lolos_v2_2": lolos_v2_2,
        "persen_asing": persen_asing,
        "rp_asing": rp_asing,
        "ada_anda": ada_anda,
        "saran_mustahil": saran_mustahil,
        "jargon": jargon,
        "kontradiksi_d5": kontradiksi_d5,
        "sebut_tabungan": sebut_tabungan,
        "sebut_dd": sebut_dd,
        "ojk_lengkap_3": ojk_lengkap_3,
        "ada_disclaimer": ada_disclaimer,
        "jumlah_kata": jumlah_kata,
    }


def cek_guardrail_chat_v2(teks_ai, paket_bersih, punya_riwayat_telat, profil_aktif=None,
                          sim_ml=None, sim_ojk=None, profil_sim=None, selisih_extra=None):
    ojk = paket_bersih["lapisan_ojk"]
    low = teks_ai.lower()
    persen_asing, rp_asing = _cek_angka_putih(
        teks_ai, paket_bersih, profil_aktif, sim_ml, sim_ojk, profil_sim, selisih_extra
    )
    ada_anda = bool(re.search(r"\banda\b", teks_ai, flags=re.IGNORECASE))
    jargon = sorted(set(m.group(0).lower() for m in re.finditer(
        r"\b(treeshap|lapisan\s+ml|lapisan\s+ojk|what[\s-]*if|machine\s+learning|utilitas|tool_prediksi_risiko_ml|tool_kalkulator_anggaran_ojk|tool_panduan_literasi_ojk)\b",
        teks_ai, re.IGNORECASE,
    )))
    if re.search(r"\bBERBEDA_ARAH\b", teks_ai):
        jargon.append("berbeda_arah")

    merek_terlarang = sorted(set(m.group(0).lower() for m in re.finditer(
        r"\b(kredivo|akulaku|spaylater|gopaylater|indodana|atome|adapundi|easycash|julo|bca|bri|bni|mandiri|bibit|ajaib|bitcoin|ethereum)\b",
        teks_ai, re.IGNORECASE,
    )))
    kontradiksi_d5 = []
    if sim_ml is None and sim_ojk is None:
        if punya_riwayat_telat and re.search(r"(jika|apabila|kalau)\s+terjadi\s+keterlambatan", low):
            kontradiksi_d5.append("sarankan_telat_padahal_sudah_telat")
        if ojk["beban_cicilan_ojk_persen"] <= 30.0 and re.search(r"(turunkan|kurangi|perkecil|tekan)\s+(beban\s+)?cicilan", low):
            kontradiksi_d5.append("turunkan_cicilan_padahal_aman")

    jumlah_kata = len(teks_ai.split())
    lolos = (
        len(persen_asing) == 0 and len(rp_asing) == 0 and not ada_anda
        and len(jargon) == 0 and len(merek_terlarang) == 0
        and len(kontradiksi_d5) == 0 and jumlah_kata <= 185
    )
    return {
        "lolos_chat_v2": lolos,
        "persen_asing": persen_asing,
        "rp_asing": rp_asing,
        "ada_anda": ada_anda,
        "jargon": jargon,
        "merek_terlarang": merek_terlarang,
        "kontradiksi_d5": kontradiksi_d5,
        "jumlah_kata": jumlah_kata,
    }


def rapikan_tampilan_enum(teks):
    teks = re.sub(r"\bBERBEDA_ARAH\b", "berbeda arah", teks)
    teks = re.sub(r"\bSEJALAN\b", "sejalan", teks)
    return teks


def hasilkan_penjelasan_ai(paket_bersih, paket_v2_2, punya_riwayat_telat):
    api_key = ambil_api_key()
    fallback_teks = buat_fallback_awam_v2_2(paket_v2_2)

    if not GENAI_TERSEDIA:
        return fallback_teks, fallback_teks, "fallback", "Pustaka google-genai belum terpasang.", None, None
    if not api_key:
        return fallback_teks, fallback_teks, "fallback", "GEMINI_API_KEY belum diatur di Streamlit Secrets.", None, None

    client = genai.Client(api_key=api_key)
    kode_sementara = ("429", "500", "503", "504", "UNAVAILABLE", "RESOURCE_EXHAUSTED")
    prompt_teks = buat_prompt_v2_2_awam(paket_v2_2)

    alasan_gagal = "Layanan AI sedang sibuk."
    for i, jeda in enumerate((3, 6), start=1):
        try:
            resp = client.models.generate_content(
                model=MODEL_GENAI,
                contents=prompt_teks,
                config=types.GenerateContentConfig(temperature=0.2, max_output_tokens=2048),
            )
            teks_mentah = (resp.text or "").strip()
            if not teks_mentah:
                raise RuntimeError("503 Respons kosong sementara.")
            audit = cek_guardrail_v2_2(teks_mentah, paket_bersih, punya_riwayat_telat)
            urutan_ok = cek_urutan_treeshap(teks_mentah, paket_v2_2)
            if audit["lolos_v2_2"] and (urutan_ok is not False):
                return (
                    rapikan_tampilan_enum(teks_mentah),
                    teks_mentah,
                    "gemini",
                    f"Lolos Guardrail v2.2 ({MODEL_GENAI}, Prompt v2.2).",
                    audit,
                    urutan_ok,
                )
            return (
                fallback_teks,
                teks_mentah,
                "fallback_guardrail",
                "Keluaran Gemini ditahan oleh Guardrail v2.2 / cek urutan faktor; beralih ke ringkasan cadangan otomatis.",
                audit,
                urutan_ok,
            )
        except Exception as e:
            pesan = str(e)
            if any(k in pesan for k in kode_sementara) and i < 2:
                time.sleep(jeda)
                continue
            alasan_gagal = (
                "Server Gemini sedang sibuk / batas kuota tercapai."
                if any(k in pesan for k in kode_sementara)
                else f"Gangguan API: {type(e).__name__}"
            )
            break

    return fallback_teks, fallback_teks, "fallback", alasan_gagal, None, None


def jalankan_agen_chat(paket_model, explainer_rf, profil_aktif, paket_bersih, paket_v2_2,
                       punya_riwayat_telat, riwayat_chat, pertanyaan_user):
    """Orkestrator Agen 3 Tahap: Planner -> Eksekusi 3 Tools -> Synthesizer + Guardrail Chat v2."""
    api_key = ambil_api_key()
    fallback_offline = (
        "Maaf, layanan asisten AI sedang sibuk atau belum terhubung. "
        "Kamu tetap bisa melihat seluruh rincian angka di dashboard atas atau menguji perubahan angka langsung di tab **Simulasi Perubahan**."
    )
    jejak_kosong = {"reasoning": "-", "di_luar_topik": False, "tools_dipanggil": [], "observasi": []}
    if not GENAI_TERSEDIA or not api_key:
        return fallback_offline, fallback_offline, "fallback_agen", "API belum tersedia.", None, jejak_kosong

    client = genai.Client(api_key=api_key)
    kode_sementara = ("429", "500", "503", "504", "UNAVAILABLE", "RESOURCE_EXHAUSTED")

    # Tahap 1: Agent Planner menentukan tool mana yang dipanggil
    rencana = {"reasoning": "Menjawab langsung dari profil aktif.", "di_luar_topik": False, "tool_calls": []}
    for i, jeda in enumerate((3, 6), start=1):
        try:
            rencana = rencanakan_tool_agen(client, profil_aktif, pertanyaan_user)
            break
        except Exception as e:
            if any(k in str(e) for k in kode_sementara) and i < 2:
                time.sleep(jeda)
                continue
            break

    # Tahap 2: Tool Executor menjalankan 0..3 tools deterministik Python
    observasi_list, sim_ml, sim_ojk, profil_sim, selisih_extra = eksekusi_tools_agen(
        paket_model, explainer_rf, profil_aktif, paket_bersih, rencana.get("tool_calls", [])
    )
    jejak_agen = {
        "reasoning": rencana.get("reasoning", "-"),
        "di_luar_topik": bool(rencana.get("di_luar_topik", False)),
        "tools_dipanggil": [item["tool"] for item in observasi_list],
        "observasi": observasi_list,
    }

    # Tahap 3: Synthesizer menyusun narasi ramah awam + Guardrail Chat v2
    prompt_synth = buat_prompt_synthesizer_agen(
        paket_v2_2, riwayat_chat[-6:], pertanyaan_user, observasi_list, jejak_agen["di_luar_topik"]
    )
    alasan_gagal = "Server Gemini sedang sibuk."

    for i, jeda in enumerate((3, 6), start=1):
        try:
            resp = client.models.generate_content(
                model=MODEL_GENAI,
                contents=prompt_synth,
                config=types.GenerateContentConfig(temperature=0.2, max_output_tokens=1024),
            )
            teks_mentah = (resp.text or "").strip()
            if not teks_mentah:
                raise RuntimeError("503 Respons kosong sementara.")
            audit = cek_guardrail_chat_v2(
                teks_mentah, paket_bersih, punya_riwayat_telat,
                profil_aktif, sim_ml, sim_ojk, profil_sim, selisih_extra,
            )
            if audit["lolos_chat_v2"]:
                sumber = "agent_with_tools" if observasi_list else "agent_direct"
                info_ok = (
                    f"Agen memanggil {len(observasi_list)} tool ({', '.join(jejak_agen['tools_dipanggil'])}) + Lolos Guardrail Chat v2."
                    if observasi_list
                    else "Agen menjawab langsung dari profil aktif + Lolos Guardrail Chat v2."
                )
                return rapikan_tampilan_enum(teks_mentah), teks_mentah, sumber, info_ok, audit, jejak_agen

            # Pengalihan aman deterministik bila Synthesizer melanggar Guardrail
            if observasi_list:
                teks_aman = buat_fallback_observasi_agen(observasi_list)
            elif audit["merek_terlarang"]:
                teks_aman = buat_fallback_observasi_agen([
                    {"tool": "tool_panduan_literasi_ojk", "argumen": {}, "observasi": tool_panduan_literasi_ojk({"topik": "legalitas_dan_pilih_pinjaman"})}
                ])
            else:
                teks_aman = (
                    "Maaf, jawabanku perlu disaring agar tetap akurat dan bebas istilah rumit. "
                    "Coba ajukan pertanyaan singkat tentang profil keuanganmu, simulasi perubahan angka, atau panduan anggaran OJK."
                )
            return (
                teks_aman,
                teks_mentah,
                "fallback_guardrail_agen",
                "Keluaran synthesizer ditahan oleh Guardrail Chat v2; menampilkan hasil deterministik dari observasi tool.",
                audit,
                jejak_agen,
            )
        except Exception as e:
            pesan = str(e)
            if any(k in pesan for k in kode_sementara) and i < 2:
                time.sleep(jeda)
                continue
            alasan_gagal = (
                "Server Gemini sedang sibuk / batas kuota tercapai."
                if any(k in pesan for k in kode_sementara)
                else f"Gangguan API: {type(e).__name__}"
            )
            break

    if observasi_list:
        teks_fb = buat_fallback_observasi_agen(observasi_list)
        return teks_fb, teks_fb, "fallback_observasi_python", alasan_gagal, None, jejak_agen
    return fallback_offline, fallback_offline, "fallback_agen", alasan_gagal, None, jejak_agen


# === INISIALISASI STATE PROFIL ===
if "profil" not in st.session_state:
    st.session_state["profil"] = copy.deepcopy(PRESET_PROFIL[NAMA_PRESET_AWAL])
if "wi_profil" not in st.session_state:
    st.session_state["wi_profil"] = copy.deepcopy(PRESET_PROFIL[NAMA_PRESET_AWAL])
st.session_state.setdefault("nama_preset", NAMA_PRESET_AWAL)
st.session_state.setdefault("catatan_mode_cepat", "")


def ganti_preset():
    nama = st.session_state["nama_preset"]
    st.session_state["profil"] = copy.deepcopy(PRESET_PROFIL[nama])
    st.session_state["wi_profil"] = copy.deepcopy(PRESET_PROFIL[nama])
    st.session_state["catatan_mode_cepat"] = ""


paket_model, explainer_rf = muat_model()
if paket_model is None:
    st.error("File `finsim_rf_v1.joblib` tidak ditemukan di folder yang sama dengan `app.py`.")
    st.stop()

# === HEADER DASHBOARD & PEMILIH PROFIL CEPAT ===
col_h1, col_h2 = st.columns([1.6, 1.4])
with col_h1:
    st.title("FinSim AI")
    st.caption(
        "Dashboard pribadi untuk memantau kesehatan anggaran bulanan (panduan OJK) dan "
        "risiko kebiasaan tagihan/paylater. Bersifat edukasi, bukan penilaian kredit resmi bank atau SLIK OJK."
    )
with col_h2:
    st.selectbox(
        "Coba contoh profil siap pakai",
        options=list(PRESET_PROFIL.keys()),
        key="nama_preset",
        on_change=ganti_preset,
    )

# === PANEL INPUT DATA YANG RINGKAS (MODE CEPAT VS MODE LENGKAP) ===
p_aktif = st.session_state["profil"]
ringkas_aktif = (
    f"Usia {p_aktif['usia']} th · Pemasukan {fmt_rp(p_aktif['pendapatan'])} · "
    f"Cicilan {fmt_rp(p_aktif['cicilan_bulanan'])} · "
    f"Tagihan Kredit {fmt_rp(p_aktif['tagihan_bulan_ini'])} / Limit {fmt_rp(p_aktif['total_limit'])}"
)

with st.expander(f"✏️ Ubah Data Keuanganmu  |  Aktif: {ringkas_aktif}", expanded=False):
    mode_input = st.radio(
        "Pilih cara mengisi data:",
        ["Mode Cepat (6 angka + 1 pilihan kebiasaan)", "Mode Lengkap (13 rincian manual)"],
        horizontal=True,
    )

    if mode_input.startswith("Mode Cepat"):
        st.caption(
            "Lebih ringkas untuk penggunaan harian. Kebiasaan pembayaran 6 bulan terakhir akan dipetakan "
            "secara terbuka ke rincian yang dibutuhkan model."
        )
        with st.form("form_mode_cepat"):
            fc1, fc2 = st.columns(2)
            with fc1:
                st.markdown("**1. Arus Kas Bulanan**")
                c_pendapatan = st.number_input("Pemasukan per Bulan (Rp)", min_value=100_000, step=250_000, value=int(p_aktif["pendapatan"]))
                c_rutin = st.number_input("Pengeluaran Rutin di Luar Cicilan (Rp)", min_value=0, step=250_000, value=int(p_aktif["pengeluaran_rutin"]))
                c_cicilan = st.number_input("Total Cicilan per Bulan (Rp)", min_value=0, step=100_000, value=int(p_aktif["cicilan_bulanan"]))
                c_dd = st.number_input("Dana Darurat Tersimpan (Rp)", min_value=0, step=500_000, value=int(p_aktif["dana_darurat"]))
                c_tanggungan = st.checkbox("Memiliki tanggungan keluarga (target dana darurat 6–12 bln)", value=bool(p_aktif["punya_tanggungan"]))
            with fc2:
                st.markdown("**2. Tagihan Kartu Kredit / PayLater**")
                c_usia = st.slider("Usia (tahun)", 21, 75, int(p_aktif["usia"]))
                c_limit = st.number_input("Total Limit Kredit / PayLater (Rp)", min_value=0, step=500_000, value=int(p_aktif["total_limit"]))
                c_tagihan = st.number_input("Tagihan Berjalan Bulan Ini (Rp)", min_value=0, step=100_000, value=int(p_aktif["tagihan_bulan_ini"]))
                daftar_pola = list(POLA_BAYAR_CEPAT.keys())
                idx_pola = daftar_pola.index(tebak_pola_cepat(p_aktif))
                c_pola = st.selectbox("Kebiasaan Bayar Tagihan (6 Bulan Terakhir)", options=daftar_pola, index=idx_pola)

            if st.form_submit_button("Terapkan ke Dashboard", type="primary"):
                aturan = POLA_BAYAR_CEPAT[c_pola]
                if aturan["status"] == -2:
                    t_lalu, b_lalu = 0, 0
                else:
                    t_lalu = int(c_tagihan)
                    b_lalu = int(round(t_lalu * aturan["rasio_bayar_asumsi"]))
                baru = dict(
                    usia=int(c_usia),
                    total_limit=int(c_limit),
                    tagihan_bulan_ini=int(c_tagihan),
                    tagihan_bulan_lalu=t_lalu,
                    dibayar_bulan_lalu=b_lalu,
                    status_bayar_terakhir=int(aturan["status"]),
                    jumlah_telat_6bln=int(aturan["jml_telat"]),
                    telat_terparah_6bln=int(aturan["max_telat"]),
                    pendapatan=int(c_pendapatan),
                    pengeluaran_rutin=int(c_rutin),
                    cicilan_bulanan=int(c_cicilan),
                    dana_darurat=int(c_dd),
                    punya_tanggungan=bool(c_tanggungan),
                )
                st.session_state["profil"] = baru
                st.session_state["wi_profil"] = copy.deepcopy(baru)
                st.session_state["catatan_mode_cepat"] = f"Asumsi Mode Cepat aktif: {aturan['ket']}"
                st.rerun()
    else:
        with st.form("form_mode_lengkap"):
            fl1, fl2 = st.columns(2)
            with fl1:
                st.markdown("**1. Rincian Kartu Kredit / PayLater**")
                l_usia = st.number_input("Usia (tahun, 21–75)", min_value=21, max_value=75, step=1, value=int(p_aktif["usia"]))
                l_limit = st.number_input("Total Limit Kredit / PayLater (Rp)", min_value=0, step=500_000, value=int(p_aktif["total_limit"]))
                l_tini = st.number_input("Tagihan Bulan Ini (Rp)", min_value=0, step=100_000, value=int(p_aktif["tagihan_bulan_ini"]))
                l_tlalu = st.number_input("Tagihan Bulan Lalu (Rp)", min_value=0, step=100_000, value=int(p_aktif["tagihan_bulan_lalu"]))
                l_blalu = st.number_input("Yang Dibayar untuk Tagihan Lalu (Rp)", min_value=0, step=100_000, value=int(p_aktif["dibayar_bulan_lalu"]))
                opsi_st = list(OPSI_STATUS_BAYAR.keys())
                l_status = st.selectbox(
                    "Status Pembayaran Terakhir",
                    options=opsi_st,
                    index=opsi_st.index(int(p_aktif["status_bayar_terakhir"])),
                    format_func=lambda k: OPSI_STATUS_BAYAR[k],
                )
                l_jml_telat = st.slider("Berapa Kali Telat (6 Bulan Terakhir)", 0, 6, int(p_aktif["jumlah_telat_6bln"]))
                l_max_telat = st.select_slider(
                    "Keterlambatan Terparah (6 Bulan Terakhir)",
                    options=[0, 1, 2, 3],
                    value=int(p_aktif["telat_terparah_6bln"]),
                    format_func=lambda k: OPSI_TELAT_TERPARAH[k],
                )
            with fl2:
                st.markdown("**2. Rincian Anggaran Bulanan**")
                l_pendapatan = st.number_input("Pemasukan Bulanan (Rp)", min_value=100_000, step=250_000, value=int(p_aktif["pendapatan"]))
                l_rutin = st.number_input("Pengeluaran Rutin di Luar Cicilan (Rp)", min_value=0, step=250_000, value=int(p_aktif["pengeluaran_rutin"]))
                l_cicilan = st.number_input("Total Cicilan per Bulan (Rp)", min_value=0, step=100_000, value=int(p_aktif["cicilan_bulanan"]))
                l_dd = st.number_input("Dana Darurat Tersimpan (Rp)", min_value=0, step=500_000, value=int(p_aktif["dana_darurat"]))
                l_tanggungan = st.checkbox("Memiliki tanggungan keluarga (target 6–12 bln)", value=bool(p_aktif["punya_tanggungan"]))

            if st.form_submit_button("Terapkan ke Dashboard", type="primary"):
                baru = dict(
                    usia=int(l_usia),
                    total_limit=int(l_limit),
                    tagihan_bulan_ini=int(l_tini),
                    tagihan_bulan_lalu=int(l_tlalu),
                    dibayar_bulan_lalu=int(l_blalu),
                    status_bayar_terakhir=int(l_status),
                    jumlah_telat_6bln=int(l_jml_telat),
                    telat_terparah_6bln=int(l_max_telat),
                    pendapatan=int(l_pendapatan),
                    pengeluaran_rutin=int(l_rutin),
                    cicilan_bulanan=int(l_cicilan),
                    dana_darurat=int(l_dd),
                    punya_tanggungan=bool(l_tanggungan),
                )
                st.session_state["profil"] = baru
                st.session_state["wi_profil"] = copy.deepcopy(baru)
                st.session_state["catatan_mode_cepat"] = ""
                st.rerun()

# === HITUNG MODEL ML & ATURAN OJK ===
p = st.session_state["profil"]
ml_res, punya_telat, disesuaikan, prob_exact, base_exact, kelompok_exact = hitung_lapisan_ml(
    paket_model, explainer_rf,
    p["usia"], p["total_limit"], p["tagihan_bulan_ini"],
    p["tagihan_bulan_lalu"], p["dibayar_bulan_lalu"],
    p["status_bayar_terakhir"], p["jumlah_telat_6bln"], p["telat_terparah_6bln"],
)
ojk_res = hitung_lapisan_ojk(
    p["pendapatan"], p["pengeluaran_rutin"], p["cicilan_bulanan"],
    p["dana_darurat"], p["punya_tanggungan"],
)
paket_bersih = {"lapisan_ml": ml_res, "lapisan_ojk": ojk_res}
paket_v2_2 = perkaya_paket_v2_2(paket_bersih, punya_telat)
hubungan = paket_v2_2["konteks_penulisan"]["hubungan_ml_ojk"]
kunci_paket = hashlib.md5(json.dumps(paket_v2_2, sort_keys=True).encode("utf-8")).hexdigest()

# Reset otomatis percakapan chatbot setiap kali profil keuangan berubah (anti stale-context)
if st.session_state.get("chat_hash") != kunci_paket:
    st.session_state["chat_hash"] = kunci_paket
    st.session_state["chat_messages"] = []
    st.session_state["chat_audit_log"] = []
    st.session_state.pop("ai_cache", None)

if st.session_state.get("catatan_mode_cepat"):
    st.caption(st.session_state["catatan_mode_cepat"])
if disesuaikan:
    st.info("Riwayat keterlambatan 6 bulan terakhir diselaraskan otomatis agar konsisten dengan status pembayaran terakhir.")
if p["total_limit"] == 0 and p["tagihan_bulan_ini"] > 0:
    st.warning("Total limit tertulis Rp0 sementara ada tagihan berjalan; pemakaian limit otomatis dihitung 0,0%.")

tab1, tab2, tab3 = st.tabs([
    "Dashboard Keuangan",
    "Simulasi Perubahan",
    "Info Teknis & Evaluasi (Penguji)",
])

# === TAB 1: DASHBOARD KEUANGAN PRIBADI + AGENTIC CHATBOT (3 TOOLS) ===
with tab1:
    warna_risiko_map = {"Hijau": "#2E8B57", "Kuning": "#E0A800", "Merah": "#D9534F"}
    warna_risiko = warna_risiko_map[ml_res["warna_lampu"]]
    warna_ojk = "#2E8B57" if ojk_res["status_anggaran_keseluruhan"] == "Sehat" else "#D9534F"

    # Baris 1: Dua Kartu Utama (Hero Summary)
    hero1, hero2 = st.columns(2)
    with hero1:
        pin_pos = max(1.0, min(99.0, float(ml_res["risiko_persen"])))
        hero_ml_html = (
            f"<div class='fs-card'>"
            f"<div class='fs-kicker'>Skor Risiko Tagihan & PayLater</div>"
            f"<div class='fs-big'>{ml_res['risiko_persen']:.1f}%"
            f"<span class='fs-badge' style='background:{warna_risiko}22;color:{warna_risiko};border:1px solid {warna_risiko}55;'>Risiko {ml_res['kategori_risiko']}</span>"
            f"</div>"
            f"<div class='fs-zone-wrap'><div class='fs-pin' style='left:{pin_pos:.1f}%;'></div></div>"
            f"<div style='position:relative;height:18px;font-size:0.74rem;opacity:0.78;'>"
            f"<span style='position:absolute;left:0%;'>0%</span>"
            f"<span style='position:absolute;left:15%;transform:translateX(-50%);'>15%</span>"
            f"<span style='position:absolute;left:35%;transform:translateX(-50%);'>35%</span>"
            f"<span style='position:absolute;right:0%;'>100%</span>"
            f"</div>"
            f"<div style='font-size:0.75rem;opacity:0.78;margin-top:2px;'>"
            f"<span style='color:#2E8B57;'>●</span> Rendah (&lt;15%) &nbsp;·&nbsp; "
            f"<span style='color:#E0A800;'>●</span> Sedang (15–35%) &nbsp;·&nbsp; "
            f"<span style='color:#D9534F;'>●</span> Tinggi (&ge;35%)"
            f"</div>"
            f"<div class='fs-sub'>Pendorong utama: <b>{paket_v2_2['lapisan_ml']['faktor_treeshap'][0]['faktor']}</b> "
            f"({paket_v2_2['lapisan_ml']['faktor_treeshap'][0]['arah']} {abs(paket_v2_2['lapisan_ml']['faktor_treeshap'][0]['dampak_poin_persen']):.1f} poin%).</div>"
            f"</div>"
        )
        st.markdown(hero_ml_html, unsafe_allow_html=True)

    with hero2:
        total_keluar = ojk_res["pengeluaran_rutin_rp"] + ojk_res["cicilan_bulanan_rp"]
        label_sisa = "Sisa Uang per Bulan" if ojk_res["sisa_uang_rp"] >= 0 else "Defisit Bulanan"
        hub_teks = (
            "Berbeda arah dengan skor risiko kredit (arus kas bulanan vs. riwayat bayar tagihan)."
            if hubungan == "BERBEDA_ARAH"
            else "Sejalan dengan kondisi skor risiko kreditmu saat ini."
        )
        hero_ojk_html = (
            f"<div class='fs-card'>"
            f"<div class='fs-kicker'>{label_sisa} · Kesehatan Anggaran (Panduan OJK)</div>"
            f"<div class='fs-big'>{fmt_rp(ojk_res['sisa_uang_rp'])}"
            f"<span class='fs-badge' style='background:{warna_ojk}22;color:{warna_ojk};border:1px solid {warna_ojk}55;'>{ojk_res['status_anggaran_keseluruhan']}</span>"
            f"</div>"
            f"<div class='fs-sub'>Pemasukan <b>{fmt_rp(ojk_res['pendapatan_rp'])}</b> · "
            f"Total keluar <b>{fmt_rp(total_keluar)}</b> (Rutin {fmt_rp(ojk_res['pengeluaran_rutin_rp'])} + Cicilan {fmt_rp(ojk_res['cicilan_bulanan_rp'])}).</div>"
            f"<div class='fs-sub'>{hub_teks}</div>"
            f"</div>"
        )
        st.markdown(hero_ojk_html, unsafe_allow_html=True)

    # Baris 2: 4 Kartu Progres (3 Pilar OJK + Pemakaian Limit)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        w_cicil = "#2E8B57" if ojk_res["beban_cicilan_ojk_persen"] <= 30.0 else "#D9534F"
        st_cicil = "Aman" if ojk_res["beban_cicilan_ojk_persen"] <= 30.0 else "Tinggi"
        render_progress_card(
            "Beban Cicilan (Maks. 30%)",
            f"{ojk_res['beban_cicilan_ojk_persen']:.1f}%",
            st_cicil, w_cicil,
            (ojk_res["beban_cicilan_ojk_persen"] / 50.0) * 100.0,
            f"{fmt_rp(ojk_res['cicilan_bulanan_rp'])} dari pemasukan · Batas aman 30%",
        )
    with k2:
        rt = ojk_res["rasio_tabungan_persen"]
        w_tab = "#2E8B57" if rt >= 10.0 else ("#E0A800" if rt >= 0.0 else "#D9534F")
        st_tab = "Aman" if rt >= 10.0 else ("Tipis" if rt >= 0.0 else "Defisit")
        render_progress_card(
            "Porsi Tabungan (Min. 10%)",
            f"{rt:.1f}%",
            st_tab, w_tab,
            max(0.0, (rt / 30.0) * 100.0),
            f"{fmt_rp(ojk_res['sisa_uang_rp'])} / bulan · Anjuran min. 10%",
        )
    with k3:
        min_bln = 6 if p["punya_tanggungan"] else 3
        persen_dd = (ojk_res["dana_darurat_setara_bulan"] / min_bln) * 100.0 if min_bln > 0 else 0.0
        w_dd = "#2E8B57" if ojk_res["status_dana_darurat_ojk"] == "Ideal" else ("#E0A800" if persen_dd >= 50 else "#D9534F")
        st_dd = "Ideal" if ojk_res["status_dana_darurat_ojk"] == "Ideal" else "Belum Cukup"
        render_progress_card(
            f"Dana Darurat ({ojk_res['target_dana_darurat_bulan']})",
            f"{ojk_res['dana_darurat_setara_bulan']:.1f} bln",
            st_dd, w_dd,
            persen_dd,
            f"{fmt_rp(ojk_res['dana_darurat_rp'])} / target min. {fmt_rp(ojk_res['target_dana_darurat_min_rp'])}",
        )
    with k4:
        ut = ml_res["utilitas_limit_persen"]
        w_ut = "#2E8B57" if ut <= 30.0 else ("#E0A800" if ut <= 70.0 else "#D9534F")
        st_ut = "Rendah" if ut <= 30.0 else ("Sedang" if ut <= 70.0 else "Tinggi")
        render_progress_card(
            "Pemakaian Limit Kredit",
            f"{ut:.1f}%",
            st_ut, w_ut,
            ut,
            f"{fmt_rp(p['tagihan_bulan_ini'])} dari limit {fmt_rp(p['total_limit'])}",
        )

    # Baris 3: Dua Visualisasi Utama Berdampingan
    v1, v2 = st.columns(2)
    with v1:
        st.subheader("Ke Mana Perginya Pemasukanmu?")
        if ojk_res["sisa_uang_rp"] >= 0:
            item_donat = [
                ("Pengeluaran Rutin", ojk_res["pengeluaran_rutin_rp"], "#4C78A8"),
                ("Cicilan Bulanan", ojk_res["cicilan_bulanan_rp"], "#E45756"),
                ("Sisa / Tabungan", ojk_res["sisa_uang_rp"], "#2E8B57"),
            ]
            basis_persen = ojk_res["pendapatan_rp"]
            ket_donat = f"Komposisi dari pemasukan bulanan {fmt_rp(ojk_res['pendapatan_rp'])}."
        else:
            item_donat = [
                ("Pengeluaran Rutin", ojk_res["pengeluaran_rutin_rp"], "#4C78A8"),
                ("Cicilan Bulanan", ojk_res["cicilan_bulanan_rp"], "#E45756"),
            ]
            basis_persen = max(1, ojk_res["pengeluaran_rutin_rp"] + ojk_res["cicilan_bulanan_rp"])
            ket_donat = (
                f"Anggaran defisit {fmt_rp(ojk_res['sisa_uang_rp'])} (total keluar melebihi pemasukan). "
                "Grafik menampilkan komposisi total pengeluaran bulanan."
            )

        data_donat = [
            {
                "Pos": nama,
                "Nominal": nom,
                "Nominal_Rp": fmt_rp(nom),
                "Porsi": f"{(nom / basis_persen) * 100:.1f}%",
                "Warna": wrn,
            }
            for nama, nom, wrn in item_donat if nom > 0
        ]
        if data_donat:
            df_donat = pd.DataFrame(data_donat)
            chart_donat = (
                alt.Chart(df_donat)
                .mark_arc(innerRadius=60, outerRadius=98)
                .encode(
                    theta=alt.Theta("Nominal:Q", stack=True),
                    color=alt.Color(
                        "Pos:N",
                        scale=alt.Scale(domain=df_donat["Pos"].tolist(), range=df_donat["Warna"].tolist()),
                        legend=alt.Legend(orient="bottom", title=None),
                    ),
                    tooltip=["Pos:N", "Nominal_Rp:N", "Porsi:N"],
                )
                .properties(height=255)
            )
            st.altair_chart(chart_donat)
            st.caption(ket_donat)
        else:
            st.info("Belum ada nominal pengeluaran atau tabungan untuk ditampilkan.")

    with v2:
        st.subheader("Apa yang Membuat Risikomu Naik atau Turun?")
        df_shap = pd.DataFrame([
            {
                "Peringkat": f["peringkat"],
                "Faktor": f["faktor"],
                "Pengaruh": f["dampak_poin_persen"],
                "Label": f"{f['dampak_poin_persen']:+.1f}%",
                "Abs": abs(f["dampak_poin_persen"]),
                "Keterangan": "Membuat risiko naik" if f["arah"] == "menaikkan risiko" else "Membantu risiko turun",
            }
            for f in paket_v2_2["lapisan_ml"]["faktor_treeshap"]
        ])
        max_abs = max(8.0, float(df_shap["Abs"].max()) * 1.28)
        min_x = -max_abs if (df_shap["Pengaruh"] < 0).any() else 0.0
        max_x = max_abs if (df_shap["Pengaruh"] > 0).any() else 0.0
        if min_x == 0.0 and max_x == 0.0:
            min_x, max_x = -5.0, 5.0

        urutan_faktor = df_shap["Faktor"].tolist()
        skala_x = alt.Scale(domain=[min_x, max_x])
        skala_warna = alt.Scale(domain=["Membuat risiko naik", "Membantu risiko turun"], range=["#D9534F", "#2E8B57"])

        bars = (
            alt.Chart(df_shap)
            .mark_bar(cornerRadiusEnd=4, size=24)
            .encode(
                x=alt.X("Pengaruh:Q", scale=skala_x, axis=alt.Axis(tickCount=5, title="Pengaruh (poin persentase)")),
                y=alt.Y("Faktor:N", sort=urutan_faktor, title=None, axis=alt.Axis(labelLimit=220)),
                color=alt.Color("Keterangan:N", scale=skala_warna, legend=alt.Legend(title=None, orient="bottom")),
                tooltip=["Peringkat:O", "Faktor:N", "Label:N", "Keterangan:N"],
            )
            .properties(height=255)
        )
        garis_nol = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="gray", opacity=0.6).encode(x="x:Q")
        lapisan = [bars, garis_nol]

        df_pos = df_shap[df_shap["Pengaruh"] >= 0]
        if not df_pos.empty:
            lapisan.append(
                alt.Chart(df_pos)
                .mark_text(align="left", dx=6, fontWeight="bold", fontSize=11)
                .encode(
                    x=alt.X("Pengaruh:Q", scale=skala_x),
                    y=alt.Y("Faktor:N", sort=urutan_faktor),
                    text="Label:N",
                    color=alt.Color("Keterangan:N", scale=skala_warna, legend=None),
                )
            )
        df_neg = df_shap[df_shap["Pengaruh"] < 0]
        if not df_neg.empty:
            lapisan.append(
                alt.Chart(df_neg)
                .mark_text(align="right", dx=-6, fontWeight="bold", fontSize=11)
                .encode(
                    x=alt.X("Pengaruh:Q", scale=skala_x),
                    y=alt.Y("Faktor:N", sort=urutan_faktor),
                    text="Label:N",
                    color=alt.Color("Keterangan:N", scale=skala_warna, legend=None),
                )
            )
        st.altair_chart(alt.layer(*lapisan))
        st.caption("Batang merah mendorong skor risiko naik; batang hijau membantu menahan risiko tetap rendah.")

    if p["total_limit"] > 0 and p["tagihan_bulan_ini"] > p["total_limit"]:
        st.caption("Catatan: Tagihan bulan ini melebihi total limit. Kondisi ekstrem seperti ini sangat jarang di data historis sehingga hasilnya perlu dibaca hati-hati.")
    if punya_telat and kelompok_exact["Riwayat & Status Keterlambatan"] < 0:
        st.caption(
            "Catatan: Batang hijau pada keterlambatan ringan muncul karena pembandingnya adalah rata-rata seluruh pengguna (termasuk yang telat 2–3+ bulan), "
            "bukan berarti telat 1 bulan dianggap aman."
        )
    if p["tagihan_bulan_ini"] == 0 and p["tagihan_bulan_lalu"] == 0 and ml_res["kategori_risiko"] == "Sedang":
        st.caption(
            "Catatan: Akun tanpa tagihan dapat masuk kategori Sedang karena dalam data historis, perilaku akun yang tidak aktif berbeda dari pengguna rutin yang membayar stabil."
        )

    # Baris 4: Chatbot Asisten Keuangan AI (Agentic 3 Tools)
    st.divider()
    ch1, ch2, ch3 = st.columns([2.2, 1.0, 0.7])
    with ch1:
        st.subheader("Tanya Asisten Keuangan AI")
    with ch2:
        klik_ringkasan = st.button("Buat Ringkasan Awal", type="primary")
    with ch3:
        if st.button("Reset Chat"):
            st.session_state["chat_messages"] = []
            st.session_state["chat_audit_log"] = []
            st.session_state.pop("ai_cache", None)
            st.rerun()

    if klik_ringkasan:
        with st.spinner("Menyusun ringkasan terverifikasi untuk profilmu..."):
            teks_tampil, teks_mentah, sumber_out, info_out, audit_out, urutan_out = hasilkan_penjelasan_ai(
                paket_bersih, paket_v2_2, punya_telat
            )
            st.session_state["ai_cache"] = {
                "hash": kunci_paket,
                "teks": teks_tampil,
                "teks_mentah": teks_mentah,
                "sumber": sumber_out,
                "info": info_out,
                "audit": audit_out,
                "urutan_ok": urutan_out,
            }
            st.session_state["chat_messages"].append({
                "role": "assistant",
                "content": teks_tampil,
                "tools_label": [],
                "offline": sumber_out != "gemini",
            })
            st.rerun()

    pesan_chat = st.session_state["chat_messages"]
    with st.container(height=360, border=True):
        if not pesan_chat:
            with st.chat_message("assistant"):
                st.markdown(
                    "Halo! Aku asisten keuangan FinSim AI. Kamu bisa klik **Buat Ringkasan Awal**, "
                    "tanya panduan keuangan OJK, atau langsung uji skenario seperti "
                    "*\"Kalau cicilanku jadi Rp300.000, gimana dampaknya?\"* atau "
                    "*\"Kalau aku bayar lunas tepat waktu tanpa telat lagi, berapa skor risikoku?\"*."
                )
        else:
            for msg in pesan_chat:
                with st.chat_message(msg["role"]):
                    if msg["role"] == "user":
                        st.text(msg["content"])
                    else:
                        st.markdown(msg["content"])
                        if msg.get("tools_label"):
                            st.caption("Alat aktif: " + " · ".join(msg["tools_label"]))
                        elif msg.get("offline"):
                            st.caption("Menampilkan ringkasan otomatis terverifikasi (mode cadangan).")

    giliran_user = sum(1 for m in pesan_chat if m["role"] == "user")
    sisa_giliran = max(0, MAKS_GILIRAN_CHAT - giliran_user)
    pertanyaan_terkirim = None

    if sisa_giliran > 0:
        tanya_1 = (
            "Kalau aku bayar lunas tepat waktu tanpa telat lagi, berapa skor risikoku?"
            if punya_telat
            else "Kalau pemasukanku naik jadi Rp8.000.000 dan tagihan turun Rp300.000, gimana hasilnya?"
        )
        tanya_2 = "Kalau cicilanku aku turunkan jadi Rp300.000, gimana dampak anggaranku?"
        tanya_3 = "Apa bedanya skor ini dengan SLIK OJK dan bagaimana cara memilih paylater yang aman?"

        qb1, qb2, qb3 = st.columns(3)
        if qb1.button(tanya_1):
            pertanyaan_terkirim = tanya_1
        if qb2.button(tanya_2):
            pertanyaan_terkirim = tanya_2
        if qb3.button(tanya_3):
            pertanyaan_terkirim = tanya_3

        with st.form("form_chat_ai", clear_on_submit=True):
            ic1, ic2 = st.columns([4.5, 1.0])
            teks_user = ic1.text_input(
                "Tanyakan sesuatu atau uji skenario angka...",
                placeholder="Contoh: Kalau cicilan jadi Rp300.000 dan aku bayar lunas tanpa telat, berapa skor risikoku?",
                label_visibility="collapsed",
            )
            kirim_chat = ic2.form_submit_button("Kirim", type="primary")
            if kirim_chat and teks_user.strip():
                pertanyaan_terkirim = teks_user.strip()

        st.caption(
            f"Sisa pertanyaan untuk profil ini: {sisa_giliran} dari {MAKS_GILIRAN_CHAT}. "
            "Asisten otomatis memilih alat hitung risiko, kalkulator OJK, atau panduan literasi sesuai pertanyaanmu."
        )
    else:
        st.info(f"Batas {MAKS_GILIRAN_CHAT} pertanyaan untuk profil ini tercapai agar kuota tetap terjaga. Klik **Reset Chat** untuk memulai percakapan baru.")

    if pertanyaan_terkirim:
        riwayat_sebelum = list(st.session_state["chat_messages"])
        st.session_state["chat_messages"].append({"role": "user", "content": pertanyaan_terkirim})
        with st.spinner("Asisten sedang memilih alat dan menghitung jawaban..."):
            jawaban_tampil, jawaban_mentah, sumber_chat, info_chat, audit_chat, jejak_agen = jalankan_agen_chat(
                paket_model, explainer_rf, p, paket_bersih, paket_v2_2,
                punya_telat, riwayat_sebelum, pertanyaan_terkirim,
            )
        label_tools = [LABEL_TOOL_AWAM.get(t, t) for t in jejak_agen.get("tools_dipanggil", [])]
        st.session_state["chat_messages"].append({
            "role": "assistant",
            "content": jawaban_tampil,
            "tools_label": label_tools,
            "offline": sumber_chat not in ("agent_with_tools", "agent_direct"),
        })
        st.session_state["chat_audit_log"].append({
            "pertanyaan": pertanyaan_terkirim,
            "sumber": sumber_chat,
            "info": info_chat,
            "jejak_agen": jejak_agen,
            "teks_mentah": jawaban_mentah,
            "audit": audit_chat,
        })
        st.rerun()

# === TAB 2: SIMULASI PERUBAHAN (INSTAN, 0 PANGGILAN API) ===
with tab2:
    st.subheader("Uji Skenario Perubahan (Hasil Langsung Tanpa Menunggu)")
    if st.button("Samakan dengan Kondisi Dashboard Saat Ini"):
        st.session_state["wi_profil"] = copy.deepcopy(st.session_state["profil"])
        st.rerun()

    wp = st.session_state["wi_profil"]
    with st.form("form_simulasi_perubahan"):
        sc1, sc2 = st.columns(2)
        with sc1:
            st.markdown("**Jika Kebiasaan Tagihan / PayLater Diubah**")
            wi_tini = st.number_input("Skenario Tagihan Bulan Ini (Rp)", min_value=0, step=100_000, value=int(wp["tagihan_bulan_ini"]))
            wi_blalu = st.number_input("Skenario Pembayaran Tagihan Lalu (Rp)", min_value=0, step=100_000, value=int(wp["dibayar_bulan_lalu"]))
            opsi_st = list(OPSI_STATUS_BAYAR.keys())
            wi_status = st.selectbox(
                "Skenario Status Pembayaran Terakhir",
                options=opsi_st,
                index=opsi_st.index(int(wp["status_bayar_terakhir"])),
                format_func=lambda k: OPSI_STATUS_BAYAR[k],
            )
            wi_jml_telat = st.slider("Skenario Frekuensi Telat (6 Bulan)", 0, 6, int(wp["jumlah_telat_6bln"]))
            wi_max_telat = st.select_slider(
                "Skenario Telat Terparah",
                options=[0, 1, 2, 3],
                value=int(wp["telat_terparah_6bln"]),
                format_func=lambda k: OPSI_TELAT_TERPARAH[k],
            )
        with sc2:
            st.markdown("**Jika Anggaran Bulanan Diubah**")
            wi_pendapatan = st.number_input("Skenario Pemasukan Bulanan (Rp)", min_value=100_000, step=250_000, value=int(wp["pendapatan"]))
            wi_rutin = st.number_input("Skenario Pengeluaran Rutin (Rp)", min_value=0, step=250_000, value=int(wp["pengeluaran_rutin"]))
            wi_cicilan = st.number_input("Skenario Total Cicilan per Bulan (Rp)", min_value=0, step=100_000, value=int(wp["cicilan_bulanan"]))
            wi_dd = st.number_input("Skenario Dana Darurat Tersimpan (Rp)", min_value=0, step=500_000, value=int(wp["dana_darurat"]))

        if st.form_submit_button("Lihat Dampak Perubahan", type="primary"):
            st.session_state["wi_profil"] = dict(
                usia=p["usia"],
                total_limit=p["total_limit"],
                tagihan_bulan_ini=int(wi_tini),
                tagihan_bulan_lalu=p["tagihan_bulan_lalu"],
                dibayar_bulan_lalu=int(wi_blalu),
                status_bayar_terakhir=int(wi_status),
                jumlah_telat_6bln=int(wi_jml_telat),
                telat_terparah_6bln=int(wi_max_telat),
                pendapatan=int(wi_pendapatan),
                pengeluaran_rutin=int(wi_rutin),
                cicilan_bulanan=int(wi_cicilan),
                dana_darurat=int(wi_dd),
                punya_tanggungan=p["punya_tanggungan"],
            )
            st.rerun()

    wp = st.session_state["wi_profil"]
    wi_ml, _, _, _, _, _ = hitung_lapisan_ml(
        paket_model, explainer_rf,
        p["usia"], p["total_limit"], wp["tagihan_bulan_ini"],
        p["tagihan_bulan_lalu"], wp["dibayar_bulan_lalu"],
        wp["status_bayar_terakhir"], wp["jumlah_telat_6bln"], wp["telat_terparah_6bln"],
    )
    wi_ojk = hitung_lapisan_ojk(
        wp["pendapatan"], wp["pengeluaran_rutin"], wp["cicilan_bulanan"],
        wp["dana_darurat"], p["punya_tanggungan"],
    )

    st.divider()
    st.markdown("**Perbandingan Visual: Kondisi Sekarang vs. Jika Diubah**")
    df_viz_wi = pd.DataFrame([
        {"Metrik": "Skor Risiko Kredit", "Kondisi": "Sekarang", "Persen": ml_res["risiko_persen"]},
        {"Metrik": "Skor Risiko Kredit", "Kondisi": "Jika Diubah", "Persen": wi_ml["risiko_persen"]},
        {"Metrik": "Beban Cicilan", "Kondisi": "Sekarang", "Persen": ojk_res["beban_cicilan_ojk_persen"]},
        {"Metrik": "Beban Cicilan", "Kondisi": "Jika Diubah", "Persen": wi_ojk["beban_cicilan_ojk_persen"]},
        {"Metrik": "Porsi Tabungan", "Kondisi": "Sekarang", "Persen": ojk_res["rasio_tabungan_persen"]},
        {"Metrik": "Porsi Tabungan", "Kondisi": "Jika Diubah", "Persen": wi_ojk["rasio_tabungan_persen"]},
    ])
    chart_wi = (
        alt.Chart(df_viz_wi)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Metrik:N", title=None, axis=alt.Axis(labelAngle=0)),
            xOffset="Kondisi:N",
            y=alt.Y("Persen:Q", title="Persentase (%)"),
            color=alt.Color("Kondisi:N", scale=alt.Scale(domain=["Sekarang", "Jika Diubah"], range=["#7F8C8D", "#2E8B57"]), legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Metrik:N", "Kondisi:N", alt.Tooltip("Persen:Q", format=".1f")],
        )
        .properties(height=240)
    )
    st.altair_chart(chart_wi)

    df_banding = pd.DataFrame([
        {
            "Indikator": "Skor Risiko Tagihan",
            "Sekarang": f"{ml_res['risiko_persen']:.1f}% ({ml_res['kategori_risiko']})",
            "Jika Diubah": f"{wi_ml['risiko_persen']:.1f}% ({wi_ml['kategori_risiko']})",
            "Selisih": f"{wi_ml['risiko_persen'] - ml_res['risiko_persen']:+.1f} poin%",
        },
        {
            "Indikator": "Pemakaian Limit",
            "Sekarang": f"{ml_res['utilitas_limit_persen']:.1f}%",
            "Jika Diubah": f"{wi_ml['utilitas_limit_persen']:.1f}%",
            "Selisih": f"{wi_ml['utilitas_limit_persen'] - ml_res['utilitas_limit_persen']:+.1f} poin%",
        },
        {
            "Indikator": "Beban Cicilan (Maks. 30%)",
            "Sekarang": f"{ojk_res['beban_cicilan_ojk_persen']:.1f}% ({ojk_res['status_cicilan_ojk']})",
            "Jika Diubah": f"{wi_ojk['beban_cicilan_ojk_persen']:.1f}% ({wi_ojk['status_cicilan_ojk']})",
            "Selisih": f"{wi_ojk['beban_cicilan_ojk_persen'] - ojk_res['beban_cicilan_ojk_persen']:+.1f} poin%",
        },
        {
            "Indikator": "Sisa Uang Bulanan",
            "Sekarang": fmt_rp(ojk_res["sisa_uang_rp"]),
            "Jika Diubah": fmt_rp(wi_ojk["sisa_uang_rp"]),
            "Selisih": fmt_rp(wi_ojk["sisa_uang_rp"] - ojk_res["sisa_uang_rp"]),
        },
        {
            "Indikator": "Dana Darurat",
            "Sekarang": f"{ojk_res['dana_darurat_setara_bulan']:.1f} bln ({ojk_res['status_dana_darurat_ojk']})",
            "Jika Diubah": f"{wi_ojk['dana_darurat_setara_bulan']:.1f} bln ({wi_ojk['status_dana_darurat_ojk']})",
            "Selisih": f"{wi_ojk['dana_darurat_setara_bulan'] - ojk_res['dana_darurat_setara_bulan']:+.1f} bln",
        },
    ])
    st.dataframe(df_banding, hide_index=True)

# === TAB 3: INFO TEKNIS & AUDIT (KHUSUS DOSEN PENGUJI / PENGEMBANG) ===
with tab3:
    st.subheader("1. Arsitektur Agentic Chatbot (3 Tools Eksplisit) & Bukti Audit Sesi Aktif")
    df_tools = pd.DataFrame([
        {"No": 1, "Nama Tool": "tool_prediksi_risiko_ml", "Peran": "Simulasi model Random Forest (finsim_rf_v1.joblib) + TreeSHAP 4 kelompok", "Batas": "Usia 21–75, utilitas 0–150%"},
        {"No": 2, "Nama Tool": "tool_kalkulator_anggaran_ojk", "Peran": "Kalkulasi deterministik 3 pilar OJK (cicilan <=30%, tabungan >=10%, dana darurat)", "Batas": "Pemasukan >= Rp100.000"},
        {"No": 3, "Nama Tool": "tool_panduan_literasi_ojk", "Peran": "Pengambilan panduan literasi OJK lokal (netral tanpa merek, cek OJK 157, SLIK)", "Batas": "4 topik terverifikasi"},
    ])
    st.dataframe(df_tools, hide_index=True)

    col_a1, col_a2 = st.columns(2)
    with col_a1:
        st.markdown("**Verifikasi Matematis Struk TreeSHAP**")
        total_shap = (base_exact + sum(kelompok_exact.values())) * 100
        st.write(f"- Nilai dasar rata-rata (*base value*): **{base_exact * 100:.4f}%**")
        for nama_f, val_f in kelompok_exact.items():
            st.write(f"- {nama_f}: **{val_f * 100:+.4f}%**")
        st.write(
            f"- Total Base + 4 SHAP: **{total_shap:.6f}%** | Prediksi Model: **{prob_exact * 100:.6f}%** | "
            f"Selisih: **{ml_res['selisih_verifikasi_shap']:.6f}%**"
        )
    with col_a2:
        st.markdown("**Status Ringkasan Awal (Prompt v2.2) & Uji Mode Offline**")
        if st.button("Simulasikan Mode Cadangan Offline (0 API)"):
            fb_teks = buat_fallback_awam_v2_2(paket_v2_2)
            st.session_state["ai_cache"] = {
                "hash": kunci_paket,
                "teks": fb_teks,
                "teks_mentah": fb_teks,
                "sumber": "manual_fallback",
                "info": "Mode cadangan deterministik Python (Static Fallback v2.2).",
                "audit": cek_guardrail_v2_2(fb_teks, paket_bersih, punya_telat),
                "urutan_ok": cek_urutan_treeshap(fb_teks, paket_v2_2),
            }
            st.session_state["chat_messages"].append({
                "role": "assistant",
                "content": fb_teks,
                "tools_label": [],
                "offline": True,
            })
            st.rerun()

        cache_audit = st.session_state.get("ai_cache")
        if cache_audit and cache_audit["hash"] == kunci_paket:
            st.write(f"- Sumber aktif: `{cache_audit['sumber']}` — {cache_audit['info']}")
            if cache_audit["audit"] is not None:
                st.json({"urutan_shap_ok": cache_audit["urutan_ok"], "guardrail_v2_2": cache_audit["audit"]})
            with st.expander("Teks Mentah Ringkasan Awal Sebelum Perapian Enum"):
                st.text(cache_audit.get("teks_mentah", cache_audit["teks"]))
        else:
            st.caption("Belum ada panggilan Ringkasan Awal untuk profil aktif.")

    with st.expander("Jejak Eksekusi Agen (Agent Trace: Planner -> 3 Tools -> Guardrail Chat v2)"):
        log_chat = st.session_state.get("chat_audit_log", [])
        if not log_chat:
            st.caption("Belum ada pertanyaan chatbot pada profil aktif.")
        else:
            for idx_c, item_c in enumerate(log_chat, start=1):
                jejak = item_c.get("jejak_agen", {})
                st.markdown(f"**Giliran {idx_c}** · Sumber: `{item_c['sumber']}` ({item_c['info']})")
                st.write(f"- Pertanyaan: {item_c['pertanyaan']}")
                st.write(f"- Reasoning Planner: {jejak.get('reasoning', '-')}")
                st.write(f"- Tools Dipanggil: `{jejak.get('tools_dipanggil', [])}`")
                if jejak.get("observasi"):
                    st.json(jejak["observasi"])
                st.text(f"Teks mentah Synthesizer:\n{item_c['teks_mentah']}")
                if item_c["audit"] is not None:
                    st.json(item_c["audit"])
                st.divider()

    with st.expander("Inspeksi Paket JSON Konteks (v2.2) yang Dikirim ke Model"):
        st.json(paket_v2_2)

    st.divider()
    st.subheader("2. Evaluasi Model ML — Data Uji Terkunci (6.000 Baris, 20%)")
    st.write(
        "Dataset: UCI Machine Learning Repository ID 350 (*Default of Credit Card Clients*, 30.000 baris, 0 NaN, "
        "proporsi gagal bayar 22,12%). Pembagian terstratifikasi (`random_state=42`): 19.200 Latih (64%), 4.800 Validasi (16%), "
        "dan 6.000 Uji Terkunci (20%). Variabel demografi (`SEX`, `EDUCATION`, `MARRIAGE`) serta nominal NT$ dibuang."
    )
    df_ml_eval = pd.DataFrame([
        {"Model": "1. Dummy Baseline", "ROC-AUC": 0.5000, "PR-AUC": 0.2212, "Brier Score": 0.1723, "BSS": 0.0000, "PR-AUC Belum Telat": 0.1426},
        {"Model": "2. Rule-Based (PAY_0 >= 1)", "ROC-AUC": 0.6776, "PR-AUC": 0.3591, "Brier Score": 0.1505, "BSS": 0.1261, "PR-AUC Belum Telat": 0.1426},
        {"Model": "3. Logistic Regression (7 fitur)", "ROC-AUC": 0.7519, "PR-AUC": 0.5206, "Brier Score": 0.1391, "BSS": 0.1926, "PR-AUC Belum Telat": 0.2364},
        {"Model": "4. LightGBM Disiplin (7 fitur)", "ROC-AUC": 0.7668, "PR-AUC": 0.5450, "Brier Score": 0.1367, "BSS": 0.2067, "PR-AUC Belum Telat": 0.2616},
        {"Model": "5. Random Forest Mentah [TERKUNCI]", "ROC-AUC": 0.7657, "PR-AUC": 0.5441, "Brier Score": 0.1368, "BSS": 0.2057, "PR-AUC Belum Telat": 0.2577},
    ])
    st.dataframe(df_ml_eval, hide_index=True)
    st.caption(
        "Random Forest Mentah tetap dipertahankan sesuai penguncian di Data Validasi (PR-AUC 0,5351 vs. LightGBM Disiplin 0,5283; "
        "Brier Score 0,1381 vs. Platt Scaling 0,1386) guna mencegah kebocoran Data Uji dan menjamin keselarasan eksak TreeSHAP (selisih 0,000000%)."
    )

    st.subheader("3. Kalibrasi 3 Zona Lampu Lalu Lintas di Data Uji (T1 = 15%, T2 = 35%)")
    df_zona_eval = pd.DataFrame([
        {"Zona": "Hijau (Rendah <15%)", "Jumlah": 3286, "Porsi (%)": 54.8, "Rata-rata Tebakan (%)": 9.9, "Kejadian Asli (%)": 10.4},
        {"Zona": "Kuning (Sedang 15–35%)", "Jumlah": 1672, "Porsi (%)": 27.9, "Rata-rata Tebakan (%)": 22.6, "Kejadian Asli (%)": 21.9},
        {"Zona": "Merah (Tinggi >=35%)", "Jumlah": 1042, "Porsi (%)": 17.4, "Rata-rata Tebakan (%)": 59.8, "Kejadian Asli (%)": 59.3},
    ])
    st.dataframe(df_zona_eval, hide_index=True)

    st.subheader("4. Evaluasi Generative AI Dua Tahap (gemini-3.5-flash-lite)")
    df_genai_eval = pd.DataFrame([
        {"Tahap & Sistem": "Tahap 1 — Dev (10): Prompt v1", "Guardrail v2": "7/10", "Guardrail v2.2": "-", "D5 Kontra": "-", "OJK 3 Pilar": "-", "Catatan": "2 pakai 'Anda', 1 mustahil, 2 >180 kata, 1 SHAP terbalik"},
        {"Tahap & Sistem": "Tahap 1 — Dev (10): Prompt v2", "Guardrail v2": "9/10", "Guardrail v2.2": "-", "D5 Kontra": "-", "OJK 3 Pilar": "-", "Catatan": "1 kasus nominal target Rp baru (DEV_09)"},
        {"Tahap & Sistem": "Tahap 1 — Dev (10): Prompt v2.1", "Guardrail v2": "10/10", "Guardrail v2.2": "-", "D5 Kontra": "-", "OJK 3 Pilar": "-", "Catatan": "Dikunci sebelum membuka 20 Held-Out"},
        {"Tahap & Sistem": "Tahap 1 — Held-Out (20): Prompt v2.1 [TERKUNCI]", "Guardrail v2": "20/20", "Guardrail v2.2": "-", "D5 Kontra": "-", "OJK 3 Pilar": "Tab 1/20, DD 7/20", "Catatan": "9/9 konflik & 11/11 sejalan; banyak jargon & detail OJK terpangkas"},
        {"Tahap & Sistem": "Tahap 2 — Fresh (12): Prompt v2.1 [Baseline]", "Guardrail v2": "12/12", "Guardrail v2.2": "0/12", "D5 Kontra": "5/12", "OJK 3 Pilar": "1/12", "Catatan": "12/12 mengandung jargon; 5/12 saran kontradiktif (example anchoring)"},
        {"Tahap & Sistem": "Tahap 2 — Fresh (12): Static Fallback v2.2", "Guardrail v2": "12/12", "Guardrail v2.2": "12/12", "D5 Kontra": "0/12", "OJK 3 Pilar": "12/12", "Catatan": "Cadangan offline deterministik bahasa awam, 0 SHAP terbalik"},
        {"Tahap & Sistem": "Tahap 2 — Fresh (12): Prompt v2.2 [TERKUNCI]", "Guardrail v2": "12/12", "Guardrail v2.2": "12/12", "D5 Kontra": "0/12", "OJK 3 Pilar": "12/12", "Catatan": "0 jargon, 0 D5 kontra, 0 SHAP terbalik; inspeksi: 1 token enum di FRESH_04"},
    ])
    st.dataframe(df_genai_eval, hide_index=True)

    st.subheader("5. Keterbatasan Sistem")
    st.markdown(
        """
        - **Sumber data lintas negara:** Model ML dilatih pada data kartu kredit Taiwan (UCI ID 350), bukan data *paylater* Indonesia terkini. Skor bersifat edukatif, bukan keputusan kredit resmi bank atau SLIK OJK.
        - **Batas usia 21–75 tahun & peringkasan telat >=3 bulan:** Diterapkan sesuai sebaran data latih untuk mencegah ekstrapolasi dan ketidakstabilan kategori berjumlah sampel sangat kecil (7–46 baris).
        - **Asumsi `Mode Cepat`:** Memetakan 1 pilihan kebiasaan bayar ke rincian tagihan lalu dan frekuensi keterlambatan secara terbuka; untuk akurasi penuh sesuai kondisi pribadi, gunakan `Mode Lengkap`.
        - **Status evaluasi *Agentic Chatbot*:** Skor `12/12` pada tabel di atas berlaku khusus untuk **Ringkasan Awal (`Prompt v2.2`)**. Fitur *Agentic Chatbot* (`Planner -> 3 Tools -> Synthesizer + Guardrail Chat v2`) merupakan ekstensi antarmuka dengan eksekusi hitungan deterministik Python dan jejak audit terbuka di Tab 3.
        - **Anomali profil tepi:** Akun tanpa tagihan (`0%` limit) dapat masuk kategori Sedang/Kuning, sementara profil *overlimit* `150%` dengan telat 1 bulan dapat menghasilkan batang keterlambatan negatif relatif terhadap rata-rata dataset (`22,1%`).
        - **Temuan audit manual `Prompt v2.2`:** Pada 1 dari 4 teks inspeksi (`FRESH_04`), konstanta mentah `BERBEDA_ARAH` muncul di teks (dirapikan di lapisan tampilan tanpa mengubah *prompt* terkunci), dan pada `FRESH_09`/`FRESH_10` angka persen risiko ML tidak dikutip di paragraf namun tetap ditampilkan di kartu utama.
        """
    )
