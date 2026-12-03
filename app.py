
import pandas as pd
import streamlit as st
import url_features as uf

st.set_page_config(
    page_title="Detektor URL Phishing (PhiUSIIL)",
    page_icon="🛡️",
    layout="wide"
)


# =====================================================
# LOAD MODEL DAN DATASET
# =====================================================

@st.cache_resource
def get_bundle():
    return uf.load_bundle("phishing_model.joblib")


@st.cache_resource
def get_lookup():
    return uf.load_lookup("url_lookup.joblib")


bundle, lk = get_bundle(), get_lookup()
m = bundle["metrics"]

THRESHOLD = 0.50


# =====================================================
# CSS: DARK MODE DAN RESPONSIVE DESIGN
# =====================================================

st.markdown("""
<style>

/* =================================
   BACKGROUND DAN AREA UTAMA
================================= */

.stApp {
    background-color: #0e1117;
    color: #f1f5f9;
}

.block-container {
    max-width: 1100px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
    padding-left: 3rem;
    padding-right: 3rem;
}

/* =================================
   HEADER
================================= */

h1 {
    font-size: 2.4rem !important;
    font-weight: 750 !important;
    text-align: center;
    color: #f8fafc !important;
    margin-bottom: 0.5rem !important;
}

.stApp [data-testid="stCaptionContainer"] {
    text-align: center;
    font-size: 1rem;
    line-height: 1.7;
    color: #aab4c3 !important;
    margin-bottom: 2rem;
}

/* =================================
   TAB - SEJAJAR DENGAN INPUT URL
================================= */

.stTabs [data-baseweb="tab-list"] {
    display: flex;
    justify-content: flex-start;
    gap: 15px;

    max-width: 71.43%;
    margin-left: auto;
    margin-right: auto;

    border-bottom: 1px solid #303846;
}

.stTabs [data-baseweb="tab"] {
    height: 55px;
    padding: 0 15px;
    font-size: 1.05rem;
    font-weight: 650;
    color: #cbd5e1;
    white-space: nowrap;
}

.stTabs [aria-selected="true"] {
    color: #60a5fa !important;
}

.stTabs [data-baseweb="tab-panel"] {
    padding-top: 2rem;
}

/* =================================
   INPUT URL
================================= */

.stTextInput label {
    font-size: 1.05rem !important;
    font-weight: 650 !important;
    color: #f1f5f9 !important;
}

.stTextInput input {
    min-height: 52px;
    font-size: 1.05rem !important;
    background-color: #1c2330 !important;
    color: #ffffff !important;
    border: 1px solid #475569 !important;
    border-radius: 9px;
}

.stTextInput input::placeholder {
    color: #94a3b8 !important;
}

/* =================================
   TOMBOL
================================= */

.stButton > button {
    min-height: 48px;
    padding: 0.5rem 1.5rem;
    font-size: 1.02rem !important;
    font-weight: 650;
    border-radius: 9px;
    background-color: #2563eb;
    color: #ffffff !important;
    border: none;
}

.stButton > button:hover {
    background-color: #1d4ed8;
    color: #ffffff !important;
    border: none;
}

/* =================================
   TEKS DAN JUDUL
================================= */

.stMarkdown p {
    color: #e2e8f0;
    font-size: 1rem;
    line-height: 1.7;
}

.stMarkdown h3 {
    color: #f8fafc !important;
    font-size: 1.35rem !important;
    font-weight: 700;
}

/* =================================
   HASIL PREDIKSI
================================= */

[data-testid="stAlert"] {
    border-radius: 10px;
    font-size: 1.05rem;
}

.stProgress {
    margin-top: 0.5rem;
    margin-bottom: 1.5rem;
}

/* =================================
   METRIC PENGUJIAN
================================= */

[data-testid="stMetric"] {
    background-color: #1c2330;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #303846;
    margin: 1rem 0 1.5rem 0;
}

[data-testid="stMetricLabel"] {
    color: #cbd5e1 !important;
    font-size: 1rem;
}

[data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-size: 2rem;
}

/* =================================
   TABEL DATA
================================= */

[data-testid="stDataFrame"] {
    border: 1px solid #303846;
    border-radius: 10px;
}

/* =================================
   GARIS PEMISAH
================================= */

hr {
    border-color: #303846 !important;
}

/* =================================
   RESPONSIVE UNTUK HP
================================= */

@media (max-width: 768px) {

    .block-container {
        padding: 1.5rem 1rem;
    }

    h1 {
        font-size: 1.8rem !important;
    }

    .stTabs [data-baseweb="tab-list"] {
        max-width: 100%;
        gap: 5px;
    }

    .stTabs [data-baseweb="tab"] {
        padding: 0 8px;
        font-size: 0.85rem;
    }

    .stMarkdown p {
        font-size: 0.95rem;
    }
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# HEADER
# =====================================================

st.title("🛡️ Detektor URL Phishing")

st.caption(
    "Website ini hanya memproses URL yang ada di dataset "
    "PhiUSIIL. Tidak mencakup pemblokiran URL maupun "
    "deteksi secara realtime."
)


# =====================================================
# FUNGSI MENAMPILKAN HASIL PREDIKSI
# =====================================================

def show_result(row):

    p = float(row["proba_phishing"])

    if row["prediksi"] == "PHISHING":

        st.error(
            f"⚠️ **PHISHING** — probabilitas {p:.1%}"
        )

    else:

        st.success(
            f"✅ **LEGITIMATE** — probabilitas phishing {p:.1%}"
        )

    st.progress(
        min(max(p, 0.0), 1.0)
    )


# =====================================================
# TAB APLIKASI
# =====================================================

tab1, tab2 = st.tabs([
    "Cek satu URL",
    "Uji dengan URL dataset PhiUSIIL"
])


# =====================================================
# TAB 1: CEK SATU URL
# =====================================================

with tab1:

    # Membuat konten tetap berada di tengah
    left, center, right = st.columns([1, 5, 1])

    with center:

        url = st.text_input(
            "Masukkan URL yang ada di dataset PhiUSIIL",
            placeholder="https://www.example.com"
        )

        if st.button(
            "Periksa",
            type="primary",
            use_container_width=True
        ) and url.strip():

            r = uf.predict_dataset_urls(
                [url],
                bundle,
                lk,
                THRESHOLD
            ).iloc[0]

            if not r["ditemukan"]:

                st.error(
                    "URL tidak ditemukan di dataset PhiUSIIL, "
                    "sehingga tidak diproses."
                )

                sug = uf.suggest_urls(url, lk, 5)

                if sug:

                    st.write("URL dataset yang mirip:")

                    for s in sug:
                        st.code(s, language=None)

            else:

                st.markdown("---")

                # HASIL PREDIKSI
                st.markdown("### Hasil Prediksi")

                show_result(r)

                # INFORMASI DAN STATUS KESESUAIAN
                if bool(r["sesuai"]):

                    status_color = "#20A45A"
                    status_text = "PREDIKSI SESUAI ✅"

                else:

                    status_color = "#E05252"
                    status_text = "PREDIKSI TIDAK SESUAI ❌"

                st.markdown(
                    f"""
                    <div style="
                        font-size: 16px;
                        line-height: 1.5;
                        margin-top: 12px;
                    ">

                        <p style="
                            color: #f1f5f9;
                            margin: 0 0 5px 0;
                        ">
                            <b>Prediksi Aplikasi:</b>
                            {r['prediksi']}
                        </p>

                        <p style="
                            color: #f1f5f9;
                            margin: 0 0 5px 0;
                        ">
                            <b>Label Dataset:</b>
                            {r['label_dataset']}
                        </p>

                        <p style="
                            color: {status_color};
                            font-size: 16px;
                            font-weight: 750;
                            margin: 0;
                            line-height: 1.5;
                        ">
                            {status_text}
                        </p>

                    </div>
                    """,
                    unsafe_allow_html=True
                )


# =====================================================
# TAB 2: UJI DENGAN URL DATASET PHIUSIIL
# =====================================================

with tab2:

    # Membuat konten tetap berada di tengah
    left, center, right = st.columns([1, 5, 1])

    with center:

        st.write(
            "Sampel acak dari **data uji** PhiUSIIL "
            "(tidak dipakai saat melatih model)."
        )

        if st.button(
            "🎲 Uji 20 Sampel Acak",
            type="primary",
            use_container_width=True
        ):

            # MENGAMBIL 20 URL ACAK DARI DATA UJI
            out = uf.predict_dataset_urls(
                uf.sample_test_urls(lk, 20),
                bundle,
                lk,
                THRESHOLD
            )

            # MENGHITUNG KESESUAIAN PREDIKSI
            ok = out["sesuai"].astype(bool)

            st.metric(
                "Kesesuaian prediksi dengan label dataset",
                f"{ok.mean():.2%}",
                f"{int(ok.sum())}/{len(out)} URL"
            )

            # MENYIAPKAN TABEL HASIL
            view = out[
                [
                    "url_dataset",
                    "proba_phishing",
                    "prediksi",
                    "label_dataset",
                    "sesuai"
                ]
            ].rename(
                columns={
                    "url_dataset": "url"
                }
            )

            # TABEL HASIL PEMERIKSAAN
            st.markdown("### Hasil Pemeriksaan")

            st.dataframe(
                view,
                use_container_width=True,
                hide_index=True
            )
