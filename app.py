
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
# CSS: TAMPILAN WEBSITE
# =====================================================

st.markdown("""
<style>

/* Background dan area utama */
.stApp {
    background-color: #f7f9fc;
}

.block-container {
    max-width: 1100px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
    padding-left: 3rem;
    padding-right: 3rem;
}

/* Header */
h1 {
    font-size: 2.4rem !important;
    font-weight: 750 !important;
    text-align: center;
    margin-bottom: 0.5rem !important;
}

.stApp [data-testid="stCaptionContainer"] {
    text-align: center;
    font-size: 1rem;
    line-height: 1.7;
    margin-bottom: 2rem;
}

/* Tab */
.stTabs [data-baseweb="tab-list"] {
    display: flex;
    justify-content: center;
    gap: 15px;
    border-bottom: 1px solid #dce2ea;
}

.stTabs [data-baseweb="tab"] {
    height: 55px;
    padding: 0 28px;
    font-size: 1.05rem;
    font-weight: 650;
}

.stTabs [data-baseweb="tab-panel"] {
    padding-top: 2rem;
}

/* Label input */
.stTextInput label {
    font-size: 1.05rem !important;
    font-weight: 650 !important;
}

/* Input URL */
.stTextInput input {
    min-height: 52px;
    font-size: 1.05rem !important;
    border-radius: 9px;
}

/* Tombol */
.stButton > button {
    min-height: 48px;
    padding: 0.5rem 1.5rem;
    font-size: 1.02rem !important;
    font-weight: 650;
    border-radius: 9px;
}

/* Teks biasa */
.stMarkdown p {
    font-size: 1rem;
    line-height: 1.7;
}

/* Hasil prediksi */
[data-testid="stAlert"] {
    font-size: 1.05rem;
    border-radius: 10px;
}

/* Progress bar */
.stProgress {
    margin-top: 0.5rem;
    margin-bottom: 1.5rem;
}

/* Metric */
[data-testid="stMetric"] {
    background: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
    margin: 1rem 0 1.5rem 0;
}

[data-testid="stMetricLabel"] {
    font-size: 1rem;
}

[data-testid="stMetricValue"] {
    font-size: 2rem;
}

/* Responsif untuk HP */
@media (max-width: 768px) {

    .block-container {
        padding: 1.5rem 1rem;
    }

    h1 {
        font-size: 1.8rem !important;
    }

    .stTabs [data-baseweb="tab"] {
        padding: 0 12px;
        font-size: 0.85rem;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 5px;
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

    # Membuat area konten tetap di tengah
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

                # INFORMASI PREDIKSI DAN LABEL DATASET
                st.markdown(
                    f"**Prediksi Aplikasi:** {r['prediksi']}"
                )

                st.markdown(
                    f"**Label Dataset:** {r['label_dataset']}"
                )

                # STATUS KESESUAIAN
                if bool(r["sesuai"]):

                    status_color = "#20A45A"
                    status_text = "PREDIKSI SESUAI ✅"

                else:

                    status_color = "#E05252"
                    status_text = "PREDIKSI TIDAK SESUAI ❌"

                st.markdown(
                    f"""
                    <p style="
                        color: {status_color};
                        font-size: 18px;
                        font-weight: 750;
                        margin-top: 18px;
                    ">
                        {status_text}
                    </p>
                    """,
                    unsafe_allow_html=True
                )


# =====================================================
# TAB 2: UJI DENGAN URL DATASET PHIUSIIL
# =====================================================

with tab2:

    # Membuat area konten tetap di tengah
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
