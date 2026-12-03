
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


bundle = get_bundle()
lk = get_lookup()

THRESHOLD = 0.50


# =====================================================
# CSS: DARK MODE DAN RESPONSIVE DESIGN
# =====================================================

st.markdown("""
<style>

/* =====================================
   BACKGROUND
===================================== */

.stApp {
    background-color: #0e1117;
    color: #f1f5f9;
}

/* =====================================
   AREA UTAMA
===================================== */

[data-testid="stMainBlockContainer"] {
    max-width: 100% !important;
    width: 100% !important;
    padding: 2.5rem 1.5rem 3rem 1.5rem !important;
    box-sizing: border-box !important;
}

/* =====================================
   HEADER
===================================== */

h1 {
    font-size: 2.4rem !important;
    font-weight: 750 !important;
    text-align: center;
    color: #f8fafc !important;
    margin-bottom: 1rem !important;
}

/* =====================================
   PEMBUNGKUS SELURUH KONTEN
===================================== */

[class*="st-key-content_wrapper"] {
    display: block !important;
    width: 100% !important;
    max-width: 900px !important;
    margin-left: auto !important;
    margin-right: auto !important;
    box-sizing: border-box !important;
}

/* Semua elemen dalam pembungkus */
[class*="st-key-content_wrapper"] > div {
    width: 100%;
    max-width: 100%;
    box-sizing: border-box;
}

/* =====================================
   DESKRIPSI
===================================== */

.stApp [data-testid="stCaptionContainer"] {
    text-align: left !important;
    font-size: 1rem;
    line-height: 1.7;
    color: #aab4c3 !important;
    margin-bottom: 1.5rem;
}

/* =====================================
   TAB
===================================== */

[class*="st-key-content_wrapper"] .stTabs {
    width: 100% !important;
}

[class*="st-key-content_wrapper"] .stTabs [data-baseweb="tab-list"] {
    display: flex;
    justify-content: flex-start;
    gap: 12px;
    width: 100% !important;
    border-bottom: 1px solid #303846;
}

[class*="st-key-content_wrapper"] .stTabs [data-baseweb="tab"] {
    height: 55px;
    padding: 0 15px;
    font-size: 1.05rem;
    font-weight: 650;
    color: #cbd5e1;
    white-space: nowrap;
}

[class*="st-key-content_wrapper"] .stTabs [aria-selected="true"] {
    color: #60a5fa !important;
}

/* KONTEN TAB */
[class*="st-key-content_wrapper"] .stTabs [data-baseweb="tab-panel"] {
    width: 100% !important;
    max-width: 100% !important;
    padding-top: 1.5rem;
    box-sizing: border-box !important;
}

/* ISI TAB */
[class*="st-key-content_wrapper"] .stTabs [data-baseweb="tab-panel"] > div {
    width: 100% !important;
    max-width: 100% !important;
    box-sizing: border-box !important;
}

/* =====================================
   LABEL INPUT
===================================== */

.stTextInput label {
    font-size: 1.05rem !important;
    font-weight: 650 !important;
    color: #f1f5f9 !important;
}

/* =====================================
   INPUT URL
===================================== */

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

/* =====================================
   TOMBOL
===================================== */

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
}

/* =====================================
   TEKS DAN JUDUL
===================================== */

.stMarkdown p {
    color: #e2e8f0;
    font-size: 1rem;
    line-height: 1.5;
    margin-bottom: 0.85rem;
}

.stMarkdown h3 {
    color: #f8fafc !important;
    font-size: 1.35rem !important;
    font-weight: 700;
}

/* =====================================
   HASIL PREDIKSI
===================================== */

[data-testid="stAlert"] {
    border-radius: 10px;
    font-size: 1.05rem;
}

.stProgress {
    margin-top: 0.5rem;
    margin-bottom: 1.5rem;
}

/* =====================================
   METRIC
===================================== */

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

/* =====================================
   TABEL
===================================== */

[data-testid="stDataFrame"] {
    width: 100%;
    border: 1px solid #303846;
    border-radius: 10px;
}

/* =====================================
   GARIS PEMISAH
===================================== */

hr {
    border-color: #303846 !important;
}

/* =====================================
   RESPONSIVE HP
===================================== */

@media (max-width: 768px) {

    [data-testid="stMainBlockContainer"] {
        padding: 1.5rem 1rem !important;
    }

    [class*="st-key-content_wrapper"] {
        max-width: 100% !important;
    }

    h1 {
        font-size: 1.8rem !important;
    }

    [class*="st-key-content_wrapper"] .stTabs [data-baseweb="tab-list"] {
        gap: 3px;
    }

    [class*="st-key-content_wrapper"] .stTabs [data-baseweb="tab"] {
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


# =====================================================
# PEMBUNGKUS UTAMA
# SELURUH KONTEN MENGGUNAKAN LEBAR YANG SAMA
# =====================================================

with st.container(key="content_wrapper"):

    # DESKRIPSI
    st.caption(
        "Website ini hanya memproses URL yang ada di dataset "
        "PhiUSIIL. Tidak mencakup pemblokiran URL maupun "
        "deteksi secara realtime."
    )

    # MENU TAB
    tab1, tab2 = st.tabs([
        "Cek satu URL",
        "Uji dengan URL dataset PhiUSIIL"
    ])


    # =================================================
    # TAB 1: CEK SATU URL
    # =================================================

    with tab1:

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

                # HASIL PREDIKSI
                st.markdown("### Hasil Prediksi")

                probability = float(
                    r["proba_phishing"]
                )

                if r["prediksi"] == "PHISHING":

                    st.error(
                        f"⚠️ **PHISHING** — probabilitas "
                        f"{probability:.1%}"
                    )

                else:

                    st.success(
                        f"✅ **LEGITIMATE** — probabilitas "
                        f"phishing {probability:.1%}"
                    )

                # PROGRESS BAR
                st.progress(
                    min(max(probability, 0.0), 1.0)
                )

                # STATUS KESESUAIAN
                if bool(r["sesuai"]):

                    status = ":green[**PREDIKSI SESUAI ✅**]"

                else:

                    status = ":red[**PREDIKSI TIDAK SESUAI ❌**]"

                # INFORMASI HASIL PREDIKSI
                st.markdown(
                    f"""
                    **Prediksi Aplikasi:** {r['prediksi']}

                    **Label Dataset:** {r['label_dataset']}

                    {status}
                    """
                )


    # =================================================
    # TAB 2: UJI DENGAN URL DATASET PHIUSIIL
    # =================================================

    with tab2:

        st.write(
            "Sampel acak dari **data uji** PhiUSIIL "
            "(tidak dipakai saat melatih model)."
        )

        if st.button(
            "🎲 Uji 20 Sampel Acak",
            type="primary",
            use_container_width=True
        ):

            # MENGAMBIL 20 URL ACAK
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

            # MENYIAPKAN TABEL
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

            # HASIL PEMERIKSAAN
            st.markdown("### Hasil Pemeriksaan")

            st.dataframe(
                view,
                use_container_width=True,
                hide_index=True
            )
