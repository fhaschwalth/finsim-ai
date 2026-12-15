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
    page_title="FinSim AI — Simulator Risiko Kredit & Anggaran OJK",
    layout="wide",
)

MODEL_GENAI = "gemini-3.5-flash-lite"
OPSI_STATUS_BAYAR = {
    -2: "Tidak pakai kartu / tidak ada tagihan",
    -1: "Bayar lunas tepat waktu",
    0: "Bayar sebagian / minimum (tidak telat)",
    1: "Telat 1 bulan",
    2: "Telat 2 bulan",
    3: "Telat 3 bulan atau lebih",
}

PRESET_PROFIL = {
    "default": dict(
        usia=24, total_limit=3_000_000, tagihan_bulan_ini=2_400_000,
        tagihan_bulan_lalu=2_000_000, dibayar_bulan_lalu=400_000,
        status_bayar_terakhir=0, jumlah_telat_6bln=0, telat_terparah_6bln=0,
        pendapatan=4_500_000, pengeluaran_rutin=2_800_000,
        cicilan_bulanan=900_000, dana_darurat=3_000_000, punya_tanggungan=False,
    ),
    "konflik_ml_merah": dict(
        usia=23, total_limit=3_000_000, tagihan_bulan_ini=2_700_000,
        tagihan_bulan_lalu=2_500_000, dibayar_bulan_lalu=300_000,
        status_bayar_terakhir=2, jumlah_telat_6bln=2, telat_terparah_6bln=2,
        pendapatan=6_000_000, pengeluaran_rutin=3_000_000,
        cicilan_bulanan=600_000, dana_darurat=18_000_000, punya_tanggungan=False,
    ),
    "konflik_ojk_kritis": dict(
        usia=30, total_limit=6_000_000, tagihan_bulan_ini=600_000,
        tagihan_bulan_lalu=600_000, dibayar_bulan_lalu=600_000,
        status_bayar_terakhir=0, jumlah_telat_6bln=0, telat_terparah_6bln=0,
        pendapatan=4_000_000, pengeluaran_rutin=2_500_000,
        cicilan_bulanan=1_400_000, dana_darurat=0, punya_tanggungan=False,
    ),
    "tanpa_tagihan": dict(
        usia=29, total_limit=4_000_000, tagihan_bulan_ini=0,
        tagihan_bulan_lalu=0, dibayar_bulan_lalu=0,
        status_bayar_terakhir=-2, jumlah_telat_6bln=0, telat_terparah_6bln=0,
        pendapatan=8_000_000, pengeluaran_rutin=4_000_000,
        cicilan_bulanan=400_000, dana_darurat=30_000_000, punya_tanggungan=True,
    ),
}


def fmt_rp(x):
    nilai = int(round(x))
    return f"-Rp{abs(nilai):,}".replace(",", ".") if nilai < 0 else f"Rp{nilai:,}".replace(",", ".")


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
            f"Usia harus di antara {paket_model['usia_min']} dan {paket_model['usia_max']} tahun (batas data latih)."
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

    return {
        "risiko_persen": round(prob * 100, 1),
        "kategori_risiko": kategori,
        "warna_lampu": warna,
        "nilai_dasar_persen": round(base_val * 100, 1),
        "utilitas_limit_persen": round(utilitas * 100, 1),
        "rasio_bayar_lalu_persen": round(rasio_bayar * 100, 1),
        "selisih_verifikasi_shap": round(selisih_shap * 100, 6),
        "faktor_treeshap": faktor_terurut,
    }, (jumlah_telat != jumlah_telat_6bln or telat_terparah != telat_terparah_6bln), prob, base_val, kelompok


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


def perkaya_paket_v2(paket_bersih):
    p = copy.deepcopy(paket_bersih)
    ml = p["lapisan_ml"]
    ojk = p["lapisan_ojk"]

    faktor_urut = sorted(ml["faktor_treeshap"], key=lambda x: abs(x["dampak_poin_persen"]), reverse=True)
    for idx, f in enumerate(faktor_urut, start=1):
        f["peringkat"] = idx
    ml["faktor_treeshap"] = faktor_urut

    batas_input = []
    if ml["utilitas_limit_persen"] <= 0.0:
        batas_input.append(
            "Pemakaian limit sudah 0.0% (tidak ada tagihan berjalan; DILARANG menyuruh menurunkan pemakaian limit)."
        )
    if ml["rasio_bayar_lalu_persen"] >= 100.0:
        batas_input.append(
            "Rasio bayar tagihan lalu sudah 100.0% (sudah lunas penuh atau tidak ada tagihan lalu; "
            "DILARANG menyuruh mengubah ke pembayaran penuh, cukup sarankan mempertahankan)."
        )
    if ojk["status_dana_darurat_ojk"] == "Ideal":
        batas_input.append("Dana darurat sudah Ideal (tidak perlu dijadikan masalah utama).")

    ml_kat = ml["kategori_risiko"]
    ojk_st = ojk["status_anggaran_keseluruhan"]
    if (ml_kat == "Rendah" and ojk_st == "Sehat") or (ml_kat in ("Sedang", "Tinggi") and ojk_st == "Perlu Perhatian"):
        hubungan = "SEJALAN"
    else:
        hubungan = "BERBEDA_ARAH"

    p["konteks_penulisan"] = {
        "hubungan_ml_ojk": hubungan,
        "peringatan_batas_input": batas_input,
    }
    return p


# Prompt v2.1 TERKUNCI (identik dengan Exp_10 & Exp_11 di Colab)
def buat_prompt_v2_1_final(paket_v2):
    return f"""Peran: Kamu adalah AI Financial Coach (tutor literasi keuangan Indonesia) untuk aplikasi edukasi FinSim AI.

ATURAN WAJIB:
1. AKURASI ANGKA: DILARANG menghitung angka baru atau mengubah angka. Gunakan angka persentase dan nominal Rupiah utuh PERSIS seperti di JSON (contoh: Rp6.000.000; jika negatif tulis -Rp500.000, bukan Rp-500.000; JANGAN disingkat menjadi "juta" atau "rb").
2. URUTAN TREESHAP: Bahas faktor dari 'faktor_treeshap' PERSIS mengikuti urutan 'peringkat' (1 lalu 2, dst.; cukup sebut 2-3 faktor terbesar). Jangan pernah membalik urutan maupun arah ('menaikkan risiko' vs 'menahan risiko').
3. HUBUNGAN ML & OJK:
   - Lapisan ML menilai risiko perilaku kredit bergulir/paylater berdasarkan data historis.
   - Lapisan OJK menilai kesehatan anggaran Rupiah bulanan (cicilan maksimal 30%, tabungan minimal 10%, dana darurat 3-6 bulan tanpa tanggungan atau 6-12 bulan dengan tanggungan).
   - Sebutkan status Lapisan ML DAN status Lapisan OJK terlebih dahulu sebelum menjelaskan hubungan keduanya.
   - Ikuti nilai 'konteks_penulisan.hubungan_ml_ojk':
     * Jika "BERBEDA_ARAH", jelaskan singkat MENGAPA keduanya berbeda tanpa saling menyangkal.
     * Jika "SEJALAN", nyatakan langsung bahwa keduanya sejalan (JANGAN menulis "Mengapa keduanya berbeda?" atau "Keduanya bisa berbeda fokus").
4. CEGAH SARAN MUSTAHIL: Patuhi semua catatan di 'konteks_penulisan.peringatan_batas_input'. Jika utilitas 0.0% atau rasio bayar 100.0% tetapi skor ML tetap Sedang, jelaskan singkat bahwa pada data historis, pola akun tanpa tagihan/tidak aktif bisa berbeda dari pemakai rutin yang membayar stabil.
5. BATASAN & SARAN WHAT-IF: DILARANG merekomendasikan produk bank, pinjol, kartu kredit, atau investasi tertentu. Akhiri dengan 2 saran percobaan 'What-If' yang HANYA menyebutkan arah perubahan atau skenario uji coba pada kotak input formulir (contoh: "turunkan cicilan bulanan", "naikkan pendapatan", atau "simulasikan skenario jika terjadi keterlambatan"). DILARANG menulis angka target Rupiah atau persentase baru yang tidak ada di JSON. Tutup dengan 1 kalimat Catatan Edukasi bahwa skor ini adalah alat latihan berbasis data historis, bukan penilaian kredit resmi bank atau SLIK OJK.
6. GAYA & PANJANG: Awali dengan sapaan alami seperti "Halo!" (JANGAN menulis "Halo kamu!"). Gunakan sapaan "kamu" secara konsisten sampai akhir (DILARANG memakai kata "Anda"). Tulis istilah "OJK" dan "TreeSHAP" dengan huruf besar yang tepat. Panjang tulisan 120-160 kata (maksimal 175 kata), ramah, dan lugas.

DATA JSON SIMULASI:
{json.dumps(paket_v2, indent=2, ensure_ascii=False)}"""


def buat_fallback_statis_v2(paket_json):
    ml = paket_json["lapisan_ml"]
    ojk = paket_json["lapisan_ojk"]

    penaik = [f for f in ml["faktor_treeshap"] if f["dampak_poin_persen"] > 0]
    penahan = [f for f in ml["faktor_treeshap"] if f["dampak_poin_persen"] < 0]

    kalimat_penaik = (
        f"Pendorong kenaikan risiko terbesar adalah {penaik[0]['faktor']} (+{penaik[0]['dampak_poin_persen']}%)."
        if penaik else "Tidak ada faktor utama yang mendorong kenaikan risiko secara signifikan."
    )
    kalimat_penahan = (
        f"Sementara itu, faktor terbesar yang membantu menahan risiko adalah {penahan[0]['faktor']} ({abs(penahan[0]['dampak_poin_persen'])}%)."
        if penahan else "Saat ini belum ada faktor dominan yang menahan kenaikan risiko."
    )

    catatan_konflik = ""
    if ml["kategori_risiko"] == "Tinggi" and ojk["status_anggaran_keseluruhan"] == "Sehat":
        catatan_konflik = (
            "\n\nCatatan Perbedaan Lapisan: Anggaran Rupiahmu saat ini memang terlihat sehat menurut OJK, "
            "tetapi indeks risiko ML tetap Tinggi karena model menilai jejak kebiasaan pemakaian limit dan keterlambatan bayar."
        )
    elif ml["kategori_risiko"] == "Rendah" and ojk["status_anggaran_keseluruhan"] == "Perlu Perhatian":
        catatan_konflik = (
            "\n\nCatatan Perbedaan Lapisan: Kebiasaan bayar kreditmu selama ini memang terlihat rendah risiko di model ML, "
            "tetapi kesehatan anggaran OJK-mu perlu perhatian karena ruang kas atau dana darurat masih rentan."
        )

    return (
        f"Indeks risiko kredit bergulirmu berada di angka {ml['risiko_persen']}% "
        f"(Kategori {ml['kategori_risiko']} - Lampu {ml['warna_lampu']}). "
        f"{kalimat_penaik} {kalimat_penahan}\n\n"
        f"Dari sisi aturan OJK, beban cicilanmu {ojk['beban_cicilan_ojk_persen']}% (batas maksimal 30%: {ojk['status_cicilan_ojk']}), "
        f"sisa tabungan {ojk['rasio_tabungan_persen']}% (anjuran minimal 10%: {ojk['status_tabungan_ojk']}), "
        f"dan dana darurat {ojk['dana_darurat_setara_bulan']} bulan pengeluaran ({ojk['status_dana_darurat_ojk']})."
        f"{catatan_konflik}\n\n"
        f"Catatan Edukasi: Angka ini adalah alat latihan kepekaan risiko berbasis data historis, bukan penilaian kredit resmi bank atau SLIK OJK."
    )


def _parse_rupiah(angka_str, satuan):
    bersih = re.sub(r",00$", "", angka_str.strip())
    try:
        if satuan:
            val = float(bersih.replace(",", "."))
            pengali = 1_000_000.0 if satuan.lower() in ("juta", "jt") else 1_000.0
            return val * pengali
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", bersih):
            return float(bersih.replace(".", ""))
        if re.fullmatch(r"\d{1,3}(?:,\d{3})+", bersih):
            return float(bersih.replace(",", ""))
        return float(bersih.replace(",", "."))
    except ValueError:
        return float(re.sub(r"[.,]", "", bersih))


def cek_guardrail_v2(teks_ai, paket_bersih):
    ml = paket_bersih["lapisan_ml"]
    ojk = paket_bersih["lapisan_ojk"]

    putih_persen = {
        0.0, 10.0, 15.0, 30.0, 35.0, 100.0,
        ml["risiko_persen"], ml["nilai_dasar_persen"],
        ml["utilitas_limit_persen"], ml["rasio_bayar_lalu_persen"],
        ojk["beban_cicilan_ojk_persen"], abs(ojk["rasio_tabungan_persen"]),
    }
    for f in ml["faktor_treeshap"]:
        putih_persen.add(abs(f["dampak_poin_persen"]))
    temuan_persen = [float(x.replace(",", ".")) for x in re.findall(r"(\d+(?:[.,]\d+)?)\s*%", teks_ai)]
    persen_asing = [v for v in temuan_persen if not any(abs(v - p) <= 0.15 for p in putih_persen)]

    putih_rp = {
        0.0,
        float(ojk["pendapatan_rp"]),
        float(ojk["pengeluaran_rutin_rp"]),
        float(ojk["cicilan_bulanan_rp"]),
        float(abs(ojk["sisa_uang_rp"])),
        float(ojk["dana_darurat_rp"]),
        float(ojk["target_dana_darurat_min_rp"]),
        float(ojk["target_dana_darurat_maks_rp"]),
    }
    pola_rp = re.compile(r"\bRp\.?\s*-?(\d+(?:[.,]\d+)*)\s*(juta|jt|ribu|rb)?\b", flags=re.IGNORECASE)
    rp_asing = []
    for m in pola_rp.finditer(teks_ai):
        angka_str, satuan = m.group(1), m.group(2)
        if satuan is None:
            sisa = teks_ai[m.end():m.end() + 25]
            m_lanjut = re.match(
                r"\s*(?:hingga|sampai|[-–])\s*(?:Rp\.?\s*)?\d+(?:[.,]\d+)?\s*(juta|jt|ribu|rb)\b",
                sisa, re.IGNORECASE,
            )
            if m_lanjut:
                satuan = m_lanjut.group(1)
        val_rp = _parse_rupiah(angka_str, satuan)
        if not any(abs(val_rp - p) <= 1000.0 for p in putih_rp):
            rp_asing.append(m.group(0))

    ada_anda = bool(re.search(r"\banda\b", teks_ai, flags=re.IGNORECASE))

    saran_mustahil = []
    for kal in re.split(r"(?<=[.!?])\s+|\n+", teks_ai.lower()):
        if ml["utilitas_limit_persen"] <= 0.0 and any(k in kal for k in ("limit", "utilitas")):
            negasi = any(n in kal for n in ("tidak perlu", "tidak bisa", "dilarang", "sudah 0"))
            if not negasi and any(t in kal for t in ("turunkan", "kurangi", "lebih rendah", "lebih kecil", "perkecil")):
                saran_mustahil.append("turunkan_limit_0%")
        if ml["rasio_bayar_lalu_persen"] >= 100.0 and any(k in kal for k in ("pembayaran", "tagihan", "rasio bayar")):
            negasi = any(n in kal for n in ("tidak perlu", "pertahankan", "mempertahankan", "sudah 100", "sudah lunas"))
            if not negasi and any(t in kal for t in (
                "menjadi pembayaran penuh", "menjadi lunas", "ubah menjadi penuh",
                "tingkatkan porsi pembayaran", "naikkan rasio bayar",
            )):
                saran_mustahil.append("lunasi_yg_sudah_100%")
    saran_mustahil = sorted(set(saran_mustahil))

    ada_disclaimer = any(k in teks_ai.lower() for k in ("bukan penilaian", "bukan skor kredit", "slik", "edukasi"))
    jumlah_kata = len(teks_ai.split())

    lolos_semua = (
        len(persen_asing) == 0
        and len(rp_asing) == 0
        and not ada_anda
        and len(saran_mustahil) == 0
        and ada_disclaimer
        and jumlah_kata <= 180
    )
    return {
        "lolos_semua": lolos_semua,
        "persen_asing": persen_asing,
        "rp_asing": rp_asing,
        "ada_anda": ada_anda,
        "saran_mustahil": saran_mustahil,
        "ada_disclaimer": ada_disclaimer,
        "jumlah_kata": jumlah_kata,
    }


def cek_urutan_treeshap(teks_ai, paket_v2):
    teks_low = teks_ai.lower()
    muncul = []
    for f in paket_v2["lapisan_ml"]["faktor_treeshap"]:
        idx = teks_low.find(f["faktor"].lower())
        if idx != -1:
            muncul.append((abs(f["dampak_poin_persen"]), idx))
    if len(muncul) < 2:
        return None
    for i in range(len(muncul)):
        for j in range(i + 1, len(muncul)):
            if muncul[i][0] > muncul[j][0] and muncul[i][1] > muncul[j][1]:
                return False
    return True


def hasilkan_penjelasan_ai(paket_bersih, paket_v2):
    api_key = ambil_api_key()
    if not GENAI_TERSEDIA:
        return buat_fallback_statis_v2(paket_bersih), "fallback", "Pustaka google-genai belum terpasang.", None, None
    if not api_key:
        return buat_fallback_statis_v2(paket_bersih), "fallback", "GEMINI_API_KEY belum diatur di Streamlit Secrets.", None, None

    client = genai.Client(api_key=api_key)
    kode_sementara = ("429", "500", "503", "504", "UNAVAILABLE", "RESOURCE_EXHAUSTED")
    prompt_teks = buat_prompt_v2_1_final(paket_v2)

    alasan_gagal = "Respons tidak tersedia."
    for i, jeda in enumerate((3, 6), start=1):
        try:
            resp = client.models.generate_content(
                model=MODEL_GENAI,
                contents=prompt_teks,
                config=types.GenerateContentConfig(temperature=0.2, max_output_tokens=2048),
            )
            teks = (resp.text or "").strip()
            if not teks:
                raise RuntimeError("503 Respons kosong sementara.")
            audit = cek_guardrail_v2(teks, paket_bersih)
            urutan_ok = cek_urutan_treeshap(teks, paket_v2)
            if audit["lolos_semua"] and (urutan_ok is not False):
                return teks, "gemini", f"Lolos Guardrail v2 ({MODEL_GENAI}, Prompt v2.1).", audit, urutan_ok
            return (
                buat_fallback_statis_v2(paket_bersih),
                "fallback_guardrail",
                "Keluaran Gemini ditahan oleh Guardrail v2 / cek urutan TreeSHAP; menampilkan ringkasan cadangan Python.",
                audit,
                urutan_ok,
            )
        except Exception as e:
            pesan = str(e)
            if any(k in pesan for k in kode_sementara) and i < 2:
                time.sleep(jeda)
                continue
            alasan_gagal = "Server Gemini sedang sibuk / batas kuota tercapai." if any(k in pesan for k in kode_sementara) else f"Gangguan API: {type(e).__name__}"
            break

    return buat_fallback_statis_v2(paket_bersih), "fallback", alasan_gagal, None, None


def terapkan_preset(nama_preset):
    data = PRESET_PROFIL[nama_preset]
    for k, v in data.items():
        st.session_state[f"in_{k}"] = v
        st.session_state[f"wi_{k}"] = v
    st.session_state.pop("ai_cache", None)


for k_init, v_init in PRESET_PROFIL["default"].items():
    st.session_state.setdefault(f"in_{k_init}", v_init)
    st.session_state.setdefault(f"wi_{k_init}", v_init)

paket_model, explainer_rf = muat_model()
if paket_model is None:
    st.error("File `finsim_rf_v1.joblib` tidak ditemukan di folder yang sama dengan `app.py`. Unggah file tersebut ke repositori GitHub terlebih dahulu.")
    st.stop()

# === SIDEBAR INPUT ===
with st.sidebar:
    st.header("Input Profil Simulasi")
    st.caption("Pilih contoh cepat untuk uji coba:")
    c_p1, c_p2 = st.columns(2)
    if c_p1.button("Konflik: ML Merah"):
        terapkan_preset("konflik_ml_merah")
        st.rerun()
    if c_p2.button("Konflik: OJK Kritis"):
        terapkan_preset("konflik_ojk_kritis")
        st.rerun()
    c_p3, c_p4 = st.columns(2)
    if c_p3.button("Tanpa Tagihan 0%"):
        terapkan_preset("tanpa_tagihan")
        st.rerun()
    if c_p4.button("Reset Awal"):
        terapkan_preset("default")
        st.rerun()

    st.divider()
    st.subheader("1. Kredit / PayLater (Lapisan ML)")
    usia = st.number_input("Usia (tahun, batas data latih 21–75)", min_value=21, max_value=75, step=1, key="in_usia")
    total_limit = st.number_input("Total Limit Kredit / PayLater (Rp)", min_value=0, step=500_000, key="in_total_limit")
    tagihan_ini = st.number_input("Tagihan Bulan Ini (Rp)", min_value=0, step=100_000, key="in_tagihan_bulan_ini")
    tagihan_lalu = st.number_input("Tagihan Bulan Lalu (Rp)", min_value=0, step=100_000, key="in_tagihan_bulan_lalu")
    dibayar_lalu = st.number_input("Dibayar untuk Tagihan Lalu (Rp)", min_value=0, step=100_000, key="in_dibayar_bulan_lalu")
    status_terakhir = st.selectbox(
        "Status Pembayaran Terakhir",
        options=list(OPSI_STATUS_BAYAR.keys()),
        format_func=lambda k: OPSI_STATUS_BAYAR[k],
        key="in_status_bayar_terakhir",
    )
    jml_telat = st.slider("Frekuensi Telat 6 Bulan Terakhir (kali)", 0, 6, key="in_jumlah_telat_6bln")
    max_telat = st.slider("Keterlambatan Terparah 6 Bulan Terakhir (bulan, 3 = 3+)", 0, 3, key="in_telat_terparah_6bln")

    st.divider()
    st.subheader("2. Anggaran Bulanan (Lapisan OJK)")
    pendapatan = st.number_input("Pendapatan Bulanan (Rp)", min_value=100_000, step=250_000, key="in_pendapatan")
    pengeluaran_rutin = st.number_input("Pengeluaran Rutin di Luar Cicilan (Rp)", min_value=0, step=250_000, key="in_pengeluaran_rutin")
    cicilan_bulanan = st.number_input("Total Cicilan Bulanan (Rp)", min_value=0, step=100_000, key="in_cicilan_bulanan")
    dana_darurat = st.number_input("Dana Darurat Tersimpan (Rp)", min_value=0, step=500_000, key="in_dana_darurat")
    punya_tanggungan = st.checkbox("Memiliki tanggungan keuangan (target 6–12 bln)", key="in_punya_tanggungan")

ml_res, disesuaikan, prob_exact, base_exact, kelompok_exact = hitung_lapisan_ml(
    paket_model, explainer_rf, usia, total_limit, tagihan_ini,
    tagihan_lalu, dibayar_lalu, status_terakhir, jml_telat, max_telat,
)
ojk_res = hitung_lapisan_ojk(pendapatan, pengeluaran_rutin, cicilan_bulanan, dana_darurat, punya_tanggungan)
paket_bersih = {"lapisan_ml": ml_res, "lapisan_ojk": ojk_res}
paket_v2 = perkaya_paket_v2(paket_bersih)
hubungan = paket_v2["konteks_penulisan"]["hubungan_ml_ojk"]

# === HEADER ===
st.title("FinSim AI")
st.caption(
    "Alat edukasi simulasi kepekaan risiko kredit bergulir (Random Forest + TreeSHAP) dan "
    "kesehatan anggaran bulanan (panduan OJK). Bukan penilaian kredit resmi bank atau SLIK OJK."
)

if disesuaikan:
    st.info("Frekuensi atau tingkat keterlambatan 6 bulan terakhir diselaraskan otomatis agar konsisten dengan status pembayaran bulan terakhir.")
if total_limit == 0 and tagihan_ini > 0:
    st.warning("Total limit bernilai Rp0 sementara tagihan bulan ini positif; pemakaian limit otomatis dihitung 0,0% sesuai aturan fitur model.")

tab1, tab2, tab3 = st.tabs([
    "1. Ringkasan & AI Coach",
    "2. Simulasi What-If",
    "3. Transparansi & Evaluasi Model",
])

# === TAB 1 ===
with tab1:
    st.subheader("Lapisan 1 — Indeks Risiko Perilaku Kredit (ML)")
    ikon_lampu = {"Hijau": "🟢", "Kuning": "🟡", "Merah": "🔴"}[ml_res["warna_lampu"]]
    m1, m2, m3 = st.columns(3)
    m1.metric("Indeks Risiko Gagal Bayar", f"{ml_res['risiko_persen']:.1f}%", f"{ikon_lampu} {ml_res['kategori_risiko']} ({ml_res['warna_lampu']})", delta_color="off")
    m2.metric("Pemakaian Limit Bulan Ini", f"{ml_res['utilitas_limit_persen']:.1f}%", "Maks. batas fitur 150%" if (total_limit > 0 and tagihan_ini / total_limit > 1.5) else "Normal dalam rentang", delta_color="off")
    m3.metric("Porsi Bayar Tagihan Lalu", f"{ml_res['rasio_bayar_lalu_persen']:.1f}%", "Tidak ada tagihan lalu" if tagihan_lalu == 0 else f"Dari {fmt_rp(tagihan_lalu)}", delta_color="off")

    st.subheader("Lapisan 2 — Kesehatan Anggaran Rupiah (Panduan OJK)")
    o1, o2, o3 = st.columns(3)
    o1.metric("Beban Cicilan (Batas <=30%)", f"{ojk_res['beban_cicilan_ojk_persen']:.1f}%", f"{fmt_rp(ojk_res['cicilan_bulanan_rp'])} · {ojk_res['status_cicilan_ojk']}", delta_color="off")
    o2.metric("Sisa Uang & Tabungan (>=10%)", f"{ojk_res['rasio_tabungan_persen']:.1f}%", f"{fmt_rp(ojk_res['sisa_uang_rp'])} · {ojk_res['status_tabungan_ojk']}", delta_color="off")
    o3.metric(
        f"Dana Darurat ({ojk_res['target_dana_darurat_bulan']})",
        f"{ojk_res['dana_darurat_setara_bulan']:.1f} bln",
        f"{fmt_rp(ojk_res['dana_darurat_rp'])} / min. {fmt_rp(ojk_res['target_dana_darurat_min_rp'])}",
        delta_color="off",
    )

    if hubungan == "BERBEDA_ARAH":
        st.warning(
            f"**Dua Lapisan Berbeda Arah:** ML menilai perilaku kredit **{ml_res['kategori_risiko']} ({ml_res['risiko_persen']}%)**, "
            f"sedangkan anggaran OJK berstatus **{ojk_res['status_anggaran_keseluruhan']}**. "
            "Keduanya mengukur hal berbeda: jejak kebiasaan kredit vs. kekuatan arus kas bulanan."
        )
    else:
        st.info(
            f"**Dua Lapisan Sejalan:** ML berada di kategori **{ml_res['kategori_risiko']} ({ml_res['risiko_persen']}%)** "
            f"dan anggaran OJK berstatus **{ojk_res['status_anggaran_keseluruhan']}**."
        )

    st.subheader("Faktor Pendorong Risiko (TreeSHAP — 4 Kelompok)")
    df_shap = pd.DataFrame([
        {
            "Peringkat": f["peringkat"],
            "Faktor": f["faktor"],
            "Dampak (% poin)": f["dampak_poin_persen"],
            "Abs": abs(f["dampak_poin_persen"]),
            "Arah": f["arah"],
        }
        for f in paket_v2["lapisan_ml"]["faktor_treeshap"]
    ])
    chart = (
        alt.Chart(df_shap)
        .mark_bar()
        .encode(
            x=alt.X("Dampak (% poin):Q", title="Kontribusi terhadap Risiko (poin persentase dari nilai dasar 22,1%)"),
            y=alt.Y("Faktor:N", sort=alt.EncodingSortField(field="Abs", order="descending"), title=None, axis=alt.Axis(labelLimit=240)),
            color=alt.Color(
                "Arah:N",
                scale=alt.Scale(domain=["menaikkan risiko", "menahan risiko"], range=["#D9534F", "#2E8B57"]),
                legend=alt.Legend(title="Arah Pengaruh", orient="bottom"),
            ),
            tooltip=["Peringkat:O", "Faktor:N", alt.Tooltip("Dampak (% poin):Q", format="+.1f"), "Arah:N"],
        )
        .properties(height=230)
    )
    garis_nol = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="gray").encode(x="x:Q")
    st.altair_chart(chart + garis_nol)

    # Catatan konteks deterministik untuk profil tepi (tanpa mengubah model atau prompt terkunci)
    if total_limit > 0 and tagihan_ini > total_limit:
        st.warning("Pemakaian limit melebihi 100% (*overlimit*). Data latih UCI Taiwan memiliki sangat sedikit sampel ekstrem di atas 100%, sehingga fitur dibatasi pada 150% dan hasil perlu dibaca hati-hati.")
    if (status_terakhir >= 1 or jml_telat >= 1 or max_telat >= 1) and kelompok_exact["Riwayat & Status Keterlambatan"] < 0:
        st.caption(
            "Catatan TreeSHAP: Nilai negatif pada 'Riwayat & Status Keterlambatan' muncul karena titik pembanding model adalah "
            "rata-rata seluruh dataset (22,1%, yang ditarik naik oleh kasus telat 2–3+ bulan), bukan profil tanpa keterlambatan. "
            "Ini tidak berarti keterlambatan 1 bulan bersifat aman."
        )
    if tagihan_ini == 0 and tagihan_lalu == 0 and ml_res["kategori_risiko"] == "Sedang":
        st.caption(
            "Catatan pola historis: Akun tanpa tagihan (utilitas 0,0%) dapat masuk kategori Sedang karena pada data historis "
            "UCI Taiwan, kelompok akun tidak aktif memiliki perilaku sedikit berbeda dari pengguna rutin yang stabil."
        )

    with st.expander("Verifikasi Matematis Struk TreeSHAP"):
        total_shap = (base_exact + sum(kelompok_exact.values())) * 100
        st.write(f"- Nilai dasar rata-rata (*base value*): **{base_exact * 100:.4f}%**")
        for nama_f, val_f in kelompok_exact.items():
            st.write(f"- {nama_f}: **{val_f * 100:+.4f}%**")
        st.write(f"- Total Base + 4 SHAP: **{total_shap:.6f}%** | Prediksi Asli Model: **{prob_exact * 100:.6f}%** | Selisih: **{ml_res['selisih_verifikasi_shap']:.6f}%**")

    st.divider()
    st.subheader("AI Financial Coach (Prompt v2.1 Terkunci + Guardrail v2)")
    kunci_paket = hashlib.md5(json.dumps(paket_bersih, sort_keys=True).encode("utf-8")).hexdigest()
    st.caption("Klik tombol di bawah untuk membuat penjelasan naratif dari Gemini. Seluruh kartu angka OJK dan ML di atas sudah terhitung langsung oleh Python.")

    c_btn1, c_btn2 = st.columns([2, 1])
    if c_btn1.button("Minta Penjelasan AI Financial Coach (Gemini)", type="primary"):
        with st.spinner("Menyusun penjelasan & memeriksa Guardrail v2..."):
            teks_out, sumber_out, info_out, audit_out, urutan_out = hasilkan_penjelasan_ai(paket_bersih, paket_v2)
            st.session_state["ai_cache"] = {
                "hash": kunci_paket,
                "teks": teks_out,
                "sumber": sumber_out,
                "info": info_out,
                "audit": audit_out,
                "urutan_ok": urutan_out,
            }
    if c_btn2.button("Gunakan Ringkasan Offline"):
        st.session_state["ai_cache"] = {
            "hash": kunci_paket,
            "teks": buat_fallback_statis_v2(paket_bersih),
            "sumber": "manual_fallback",
            "info": "Mode cadangan deterministik Python (0 panggilan API).",
            "audit": cek_guardrail_v2(buat_fallback_statis_v2(paket_bersih), paket_bersih),
            "urutan_ok": None,
        }

    cache = st.session_state.get("ai_cache")
    if cache and cache["hash"] == kunci_paket:
        if cache["sumber"] == "gemini":
            st.success(f"Sumber: Gemini · {cache['info']}")
        else:
            st.warning(f"Sumber: Fallback Python · {cache['info']}")
        st.markdown(cache["teks"])
        with st.expander("Inspeksi Audit Guardrail v2 & Paket JSON"):
            if cache["audit"] is not None:
                st.json({"urutan_shap_ok": cache["urutan_ok"], "guardrail_v2": cache["audit"]})
            st.json(paket_v2)
    elif cache and cache["hash"] != kunci_paket:
        st.caption("Input berubah sejak penjelasan terakhir dibuat. Klik tombol di atas untuk memperbarui narasi AI.")

# === TAB 2 ===
with tab2:
    st.subheader("Perbandingan Skenario What-If (Instan, Tanpa Panggilan API)")
    if st.button("Salin Kondisi Saat Ini ke Skenario Uji Coba"):
        for k in PRESET_PROFIL["default"]:
            st.session_state[f"wi_{k}"] = st.session_state[f"in_{k}"]
        st.rerun()

    col_kiri, col_kanan = st.columns(2)
    with col_kiri:
        st.markdown("**Ubah Input Kredit / PayLater**")
        wi_tagihan_ini = st.number_input("Skenario Tagihan Bulan Ini (Rp)", min_value=0, step=100_000, key="wi_tagihan_bulan_ini")
        wi_dibayar_lalu = st.number_input("Skenario Dibayar Tagihan Lalu (Rp)", min_value=0, step=100_000, key="wi_dibayar_bulan_lalu")
        wi_status = st.selectbox(
            "Skenario Status Bayar Terakhir",
            options=list(OPSI_STATUS_BAYAR.keys()),
            format_func=lambda k: OPSI_STATUS_BAYAR[k],
            key="wi_status_bayar_terakhir",
        )
        wi_jml_telat = st.slider("Skenario Frekuensi Telat 6 Bln", 0, 6, key="wi_jumlah_telat_6bln")
        wi_max_telat = st.slider("Skenario Telat Terparah 6 Bln (3 = 3+)", 0, 3, key="wi_telat_terparah_6bln")

    with col_kanan:
        st.markdown("**Ubah Input Anggaran OJK**")
        wi_pendapatan = st.number_input("Skenario Pendapatan Bulanan (Rp)", min_value=100_000, step=250_000, key="wi_pendapatan")
        wi_rutin = st.number_input("Skenario Pengeluaran Rutin (Rp)", min_value=0, step=250_000, key="wi_pengeluaran_rutin")
        wi_cicilan = st.number_input("Skenario Cicilan Bulanan (Rp)", min_value=0, step=100_000, key="wi_cicilan_bulanan")
        wi_dd = st.number_input("Skenario Dana Darurat (Rp)", min_value=0, step=500_000, key="wi_dana_darurat")

    wi_ml, _, _, _, _ = hitung_lapisan_ml(
        paket_model, explainer_rf, usia, total_limit, wi_tagihan_ini,
        tagihan_lalu, wi_dibayar_lalu, wi_status, wi_jml_telat, wi_max_telat,
    )
    wi_ojk = hitung_lapisan_ojk(wi_pendapatan, wi_rutin, wi_cicilan, wi_dd, punya_tanggungan)

    st.divider()
    st.markdown("**Dampak Perubahan (Skenario vs. Saat Ini)**")
    w1, w2, w3, w4 = st.columns(4)
    w1.metric("Risiko ML", f"{wi_ml['risiko_persen']:.1f}% ({wi_ml['warna_lampu']})", f"{wi_ml['risiko_persen'] - ml_res['risiko_persen']:+.1f} poin%", delta_color="inverse")
    w2.metric("Beban Cicilan OJK", f"{wi_ojk['beban_cicilan_ojk_persen']:.1f}%", f"{wi_ojk['beban_cicilan_ojk_persen'] - ojk_res['beban_cicilan_ojk_persen']:+.1f} poin%", delta_color="inverse")
    w3.metric("Rasio Tabungan OJK", f"{wi_ojk['rasio_tabungan_persen']:.1f}%", f"{wi_ojk['rasio_tabungan_persen'] - ojk_res['rasio_tabungan_persen']:+.1f} poin%", delta_color="normal")
    w4.metric("Dana Darurat", f"{wi_ojk['dana_darurat_setara_bulan']:.1f} bln", f"{wi_ojk['dana_darurat_setara_bulan'] - ojk_res['dana_darurat_setara_bulan']:+.1f} bln", delta_color="normal")

    df_banding = pd.DataFrame([
        {"Indikator": "Risiko ML (%)", "Saat Ini": f"{ml_res['risiko_persen']:.1f}% ({ml_res['kategori_risiko']})", "Skenario": f"{wi_ml['risiko_persen']:.1f}% ({wi_ml['kategori_risiko']})"},
        {"Indikator": "Pemakaian Limit (%)", "Saat Ini": f"{ml_res['utilitas_limit_persen']:.1f}%", "Skenario": f"{wi_ml['utilitas_limit_persen']:.1f}%"},
        {"Indikator": "Beban Cicilan OJK (%)", "Saat Ini": f"{ojk_res['beban_cicilan_ojk_persen']:.1f}% ({ojk_res['status_cicilan_ojk']})", "Skenario": f"{wi_ojk['beban_cicilan_ojk_persen']:.1f}% ({wi_ojk['status_cicilan_ojk']})"},
        {"Indikator": "Sisa Uang Bulanan (Rp)", "Saat Ini": fmt_rp(ojk_res["sisa_uang_rp"]), "Skenario": fmt_rp(wi_ojk["sisa_uang_rp"])},
        {"Indikator": "Dana Darurat", "Saat Ini": f"{ojk_res['dana_darurat_setara_bulan']:.1f} bln ({ojk_res['status_dana_darurat_ojk']})", "Skenario": f"{wi_ojk['dana_darurat_setara_bulan']:.1f} bln ({wi_ojk['status_dana_darurat_ojk']})"},
    ])
    st.dataframe(df_banding, hide_index=True)

# === TAB 3 ===
with tab3:
    st.subheader("Evaluasi Model ML — Data Uji Terkunci (6.000 Baris, 20%)")
    st.write(
        "Dataset: UCI Machine Learning Repository ID 350 (*Default of Credit Card Clients*, 30.000 baris, 0 nilai kosong, "
        "proporsi gagal bayar 22,12%). Pembagian terstratifikasi (`random_state=42`): 19.200 Latih (64%), 4.800 Validasi (16%), "
        "dan 6.000 Uji Terkunci (20%). Variabel demografi `SEX`, `EDUCATION`, `MARRIAGE` serta nominal Dolar Taiwan dibuang."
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
        "Random Forest Mentah tetap digunakan sesuai penguncian di Data Validasi (PR-AUC 0,5351 vs. LightGBM Disiplin 0,5283; "
        "Brier Score 0,1381 vs. Platt Scaling 0,1386) untuk mencegah kebocoran Data Uji dan menjaga keselarasan eksak TreeSHAP (selisih 0,000000%)."
    )

    st.subheader("Kalibrasi 3 Zona Lampu Lalu Lintas di Data Uji (T1 = 15%, T2 = 35%)")
    df_zona_eval = pd.DataFrame([
        {"Zona": "Hijau (Rendah <15%)", "Jumlah": 3286, "Porsi (%)": 54.8, "Rata-rata Tebakan (%)": 9.9, "Kejadian Asli (%)": 10.4},
        {"Zona": "Kuning (Sedang 15–35%)", "Jumlah": 1672, "Porsi (%)": 27.9, "Rata-rata Tebakan (%)": 22.6, "Kejadian Asli (%)": 21.9},
        {"Zona": "Merah (Tinggi >=35%)", "Jumlah": 1042, "Porsi (%)": 17.4, "Rata-rata Tebakan (%)": 59.8, "Kejadian Asli (%)": 59.3},
    ])
    st.dataframe(df_zona_eval, hide_index=True)

    st.subheader("Evaluasi Otomatis Generative AI (Guardrail v2, gemini-3.5-flash-lite)")
    df_genai_eval = pd.DataFrame([
        {"Tahap & Sistem": "Dev (10) — Prompt v1", "Lolos Guardrail v2": "7/10", "SHAP Terbalik": 1, "Catatan": "2 pakai 'Anda', 1 saran mustahil, 2 >180 kata"},
        {"Tahap & Sistem": "Dev (10) — Prompt v2", "Lolos Guardrail v2": "9/10", "SHAP Terbalik": 0, "Catatan": "1 kasus nominal target Rp baru (DEV_09)"},
        {"Tahap & Sistem": "Dev (10) — Prompt v2.1", "Lolos Guardrail v2": "10/10", "SHAP Terbalik": 0, "Catatan": "Dikunci sebelum membuka Held-Out"},
        {"Tahap & Sistem": "Held-Out (20) — Static Fallback v2", "Lolos Guardrail v2": "20/20", "SHAP Terbalik": 6, "Catatan": "Urutan penaik-lalu-penahan; tabungan & DD 20/20"},
        {"Tahap & Sistem": "Held-Out (20) — Gemini Prompt v2.1 [TERKUNCI]", "Lolos Guardrail v2": "20/20", "SHAP Terbalik": 0, "Catatan": "9/9 konflik & 11/11 sejalan; pasif: tabungan 1/20, DD 7/20"},
    ])
    st.dataframe(df_genai_eval, hide_index=True)

    st.subheader("Keterbatasan Sistem")
    st.markdown(
        """
        - **Sumber data lintas negara:** Model ML dilatih pada data kartu kredit Taiwan (UCI ID 350), bukan data *paylater* Indonesia terkini. Skor bersifat edukatif, bukan keputusan kredit resmi bank atau SLIK OJK.
        - **Batas usia 21–75 tahun:** Input dibatasi sesuai sebaran data latih untuk menghindari ekstrapolasi.
        - **Peringkasan keterlambatan >=3 bulan:** Kategori telat 4–8 bulan diringkas karena jumlah sampelnya sangat sedikit (7–46 baris per kategori di data latih).
        - **Anomali profil tepi pada uji *held-out*:** Akun tidak aktif tanpa tagihan (`0%` limit) dapat masuk kategori Sedang/Kuning (mis. `26,5%`), sedangkan profil *overlimit* `150%` dengan telat 1 bulan (`TEST_17`) dapat menghasilkan skor `19,7%` dengan kontribusi keterlambatan `-1,9%` relatif terhadap rata-rata dataset (`22,1%`).
        - **Peringkasan narasi AI:** `Prompt v2.1` patuh penuh pada `Guardrail v2` (`20/20`), namun jarang menyebut kata *tabungan* (`1/20`) dan *dana darurat* (`7/20`) di dalam paragrafnya; karena itu, ketiga pilar OJK selalu ditampilkan penuh pada kartu metrik deterministik di Tab 1.
        """
    )
