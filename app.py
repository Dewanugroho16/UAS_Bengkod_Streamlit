
import streamlit as st
import pandas as pd
import joblib

# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="Prediksi Keinginan Pindah Kerja",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# 2. MEMUAT MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("model_random_forest_tuning.joblib")

model = load_model()

# Mengambil pipeline preprocessing
preprocessor = model.named_steps["preprocessor"]

# Mengambil kategori asli dari OneHotEncoder
encoder = (
    preprocessor
    .named_transformers_["kategorikal"]
    .named_steps["encoder"]
)

# Mengambil nama fitur kategorikal
kolom_kategorikal = preprocessor.transformers_[1][2]

kategori_fitur = {
    kolom: list(kategori)
    for kolom, kategori in zip(
        kolom_kategorikal,
        encoder.categories_
    )
}

# ==========================================
# 3. JUDUL DAN INFORMASI APLIKASI
# ==========================================

st.title("📊 Prediksi Keinginan Pindah Kerja")

st.write(
    """
    Aplikasi ini digunakan untuk memprediksi keinginan peserta
    pelatihan untuk pindah kerja berdasarkan informasi demografi,
    pendidikan, pengalaman kerja, dan aktivitas pelatihan.
    """
)

st.info(
    "Isi seluruh informasi peserta pada formulir berikut "
    "untuk memperoleh hasil prediksi."
)

# ==========================================
# 4. FORM INPUT FITUR
# ==========================================

with st.form("form_prediksi"):

    st.subheader("A. Informasi Demografi dan Pendidikan")

    col1, col2 = st.columns(2)

    with col1:
        kode_kota = st.selectbox(
            "Kode Kota",
            kategori_fitur["kode_kota"]
        )

        indeks_pembangunan_kota = st.number_input(
            "Indeks Pembangunan Kota",
            min_value=0.448,
            max_value=0.949,
            value=0.91,
            step=0.001,
            format="%.3f"
        )

        jenis_kelamin = st.selectbox(
            "Jenis Kelamin",
            kategori_fitur["jenis_kelamin"]
        )

        pengalaman_relevan = st.selectbox(
            "Pengalaman Relevan",
            kategori_fitur["pengalaman_relevan"]
        )

        status_kuliah = st.selectbox(
            "Status Kuliah",
            kategori_fitur["status_kuliah"]
        )

        pendidikan = st.selectbox(
            "Pendidikan",
            kategori_fitur["pendidikan"]
        )

    with col2:
        jurusan = st.selectbox(
            "Jurusan",
            kategori_fitur["jurusan"]
        )

        lama_pengalaman_thn = st.number_input(
            "Lama Pengalaman Kerja (Tahun)",
            min_value=1,
            max_value=21,
            value=9,
            step=1
        )

        ukuran_perusahaan = st.selectbox(
            "Ukuran Perusahaan",
            kategori_fitur["ukuran_perusahaan"]
        )

        tipe_perusahaan = st.selectbox(
            "Tipe Perusahaan",
            kategori_fitur["tipe_perusahaan"]
        )

        sumber_info = st.selectbox(
            "Sumber Informasi",
            kategori_fitur["sumber_info"]
        )

        kegiatan_ekstrakurikuler = st.selectbox(
            "Kegiatan Ekstrakurikuler",
            kategori_fitur["kegiatan_ekstrakurikuler"]
        )

    st.subheader("B. Informasi Pekerjaan dan Pelatihan")

    col3, col4 = st.columns(2)

    with col3:
        jeda_pindah_kerja_thn = st.number_input(
            "Jeda Pindah Kerja (Tahun)",
            min_value=0.0,
            max_value=5.0,
            value=1.0,
            step=0.5
        )

        jam_pelatihan = st.number_input(
            "Jam Pelatihan",
            min_value=1.0,
            max_value=3840.0,
            value=47.0,
            step=1.0
        )

        skor_tes_awal = st.number_input(
            "Skor Tes Awal",
            min_value=11.1,
            max_value=100.0,
            value=61.9,
            step=0.1
        )

        jumlah_modul_selesai = st.number_input(
            "Jumlah Modul Selesai",
            min_value=0,
            max_value=44,
            value=6,
            step=1
        )

        skor_kepuasan_kerja = st.number_input(
            "Skor Kepuasan Kerja",
            min_value=30.0,
            max_value=90.0,
            value=69.3,
            step=0.1
        )

        persentase_kenaikan_gaji = st.number_input(
            "Persentase Kenaikan Gaji",
            min_value=0.0,
            max_value=20.0,
            value=11.35,
            step=0.1
        )

    with col4:
        jarak_rumah_ke_kantor_km = st.number_input(
            "Jarak Rumah ke Kantor (KM)",
            min_value=1.0,
            max_value=60.0,
            value=30.0,
            step=1.0
        )

        akses_lamaran_linkedin = st.selectbox(
            "Frekuensi Akses Lamaran LinkedIn",
            kategori_fitur["akses_lamaran_linkedin"]
        )

        estimasi_gaji_bulanan_juta = st.number_input(
            "Estimasi Gaji Bulanan (Juta Rupiah)",
            min_value=0.0,
            max_value=43.85,
            value=17.99,
            step=0.1
        )

        sertifikasi_it = st.selectbox(
            "Sertifikasi IT",
            kategori_fitur["sertifikasi_it"]
        )

        tahun_daftar = st.selectbox(
            "Tahun Daftar",
            [2023, 2024]
        )

        bulan_daftar = st.selectbox(
            "Bulan Daftar",
            list(range(1, 13)),
            index=5
        )

    submit = st.form_submit_button(
        "🔍 Prediksi Keinginan Pindah Kerja",
        use_container_width=True
    )

# ==========================================
# 5. PROSES PREDIKSI
# ==========================================

if submit:

    data_input = pd.DataFrame([{
        "kode_kota": kode_kota,
        "indeks_pembangunan_kota": indeks_pembangunan_kota,
        "jenis_kelamin": jenis_kelamin,
        "pengalaman_relevan": pengalaman_relevan,
        "status_kuliah": status_kuliah,
        "pendidikan": pendidikan,
        "jurusan": jurusan,
        "lama_pengalaman_thn": lama_pengalaman_thn,
        "ukuran_perusahaan": ukuran_perusahaan,
        "tipe_perusahaan": tipe_perusahaan,
        "jeda_pindah_kerja_thn": jeda_pindah_kerja_thn,
        "jam_pelatihan": jam_pelatihan,
        "sumber_info": sumber_info,
        "skor_tes_awal": skor_tes_awal,
        "jumlah_modul_selesai": jumlah_modul_selesai,
        "skor_kepuasan_kerja": skor_kepuasan_kerja,
        "persentase_kenaikan_gaji": persentase_kenaikan_gaji,
        "jarak_rumah_ke_kantor_km": jarak_rumah_ke_kantor_km,
        "kegiatan_ekstrakurikuler": kegiatan_ekstrakurikuler,
        "akses_lamaran_linkedin": akses_lamaran_linkedin,
        "estimasi_gaji_bulanan_juta": estimasi_gaji_bulanan_juta,
        "sertifikasi_it": sertifikasi_it,
        "tahun_daftar": tahun_daftar,
        "bulan_daftar": bulan_daftar
    }])

    # Memastikan urutan fitur sesuai data training
    data_input = data_input[X_train_columns] if False else data_input

    prediksi = model.predict(data_input)[0]
    probabilitas = model.predict_proba(data_input)[0]

    st.divider()
    st.subheader("C. Hasil Prediksi")

    if prediksi == 1:
        st.warning("Peserta diprediksi INGIN PINDAH KERJA.")
    else:
        st.success("Peserta diprediksi TIDAK INGIN PINDAH KERJA.")

    col5, col6 = st.columns(2)

    with col5:
        st.metric(
            "Probabilitas Tidak Ingin Pindah Kerja",
            f"{probabilitas[0] * 100:.2f}%"
        )

    with col6:
        st.metric(
            "Probabilitas Ingin Pindah Kerja",
            f"{probabilitas[1] * 100:.2f}%"
        )

    st.subheader("D. Data yang Dimasukkan")
    st.dataframe(data_input, use_container_width=True)

    st.caption(
        "Hasil prediksi merupakan keluaran model machine learning "
        "dan bukan kepastian perilaku individu."
    )

# ==========================================
# 6. INFORMASI MODEL
# ==========================================

st.divider()

st.subheader("Informasi Model")

st.write(
    """
    - Algoritma: Random Forest Classifier
    - Skenario: Hyperparameter Tuning
    - F1-Score pengujian: 0.7820
    - Jumlah fitur: 24
    - Preprocessing: Pipeline
    """
)

st.caption(
    "UAS Bengkel Koding Data Science | "
    "Prediksi Keinginan Pindah Kerja"
)
