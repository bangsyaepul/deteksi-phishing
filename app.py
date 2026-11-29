
import pandas as pd
import streamlit as st
import url_features as uf

st.set_page_config(
    page_title="Detektor URL Phishing (PhiUSIIL)",
    page_icon="🛡️",
    layout="centered"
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

    url = st.text_input(
        "Masukkan URL yang ada di dataset PhiUSIIL",
        placeholder="https://www.example.com"
    )

    if st.button("Periksa", type="primary") and url.strip():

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

            # -----------------------------------------
            # HASIL PREDIKSI DAN PROBABILITAS
            # -----------------------------------------

            show_result(r)

            # -----------------------------------------
            # INFORMASI PREDIKSI DAN LABEL DATASET
            # -----------------------------------------

            st.markdown(
                f"**Prediksi Aplikasi :** {r['prediksi']}"
            )

            st.markdown(
                f"**Label Dataset :** {r['label_dataset']}"
            )

            # -----------------------------------------
            # STATUS KESESUAIAN TANPA BOX
            # -----------------------------------------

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
                    font-size: 16px;
                    font-weight: 700;
                    margin: 0;
                    padding: 0;
                ">
                    {status_text}
                </p>
                """,
                unsafe_allow_html=True
            )

            # -----------------------------------------
            # JARAK SEBELUM TABEL
            # -----------------------------------------

            st.markdown(
                "<div style='margin-bottom: 20px;'></div>",
                unsafe_allow_html=True
            )

            # -----------------------------------------
            # DETAIL FITUR MODEL
            # -----------------------------------------

            with st.expander(
                "Lihat fitur yang diberikan ke model"
            ):

                i = lk["index"][r["url_dataset"]]

                st.dataframe(
                    pd.Series(
                        lk["features"][i],
                        index=lk["columns"]
                    )[
                        bundle["feature_names"]
                    ].rename("nilai").to_frame(),
                    use_container_width=True
                )


# =====================================================
# TAB 2: UJI DENGAN URL DATASET PHIUSIIL
# =====================================================

with tab2:

    st.write(
        "Sampel acak dari **data uji** PhiUSIIL "
        "(tidak dipakai saat melatih model)."
    )

    if st.button("🎲 Uji 20 Sampel Acak"):

        # -----------------------------------------
        # MENGAMBIL 20 URL ACAK DARI DATA UJI
        # -----------------------------------------

        out = uf.predict_dataset_urls(
            uf.sample_test_urls(lk, 20),
            bundle,
            lk,
            THRESHOLD
        )

        # -----------------------------------------
        # MENGHITUNG KESESUAIAN PREDIKSI
        # -----------------------------------------

        ok = out["sesuai"].astype(bool)

        st.metric(
            "Kesesuaian prediksi dengan label dataset",
            f"{ok.mean():.2%}",
            f"{int(ok.sum())}/{len(out)} URL"
        )

        # -----------------------------------------
        # MENYIAPKAN TABEL HASIL
        # -----------------------------------------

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

        # -----------------------------------------
        # TABEL HASIL PEMERIKSAAN
        # -----------------------------------------

        st.markdown("### Hasil Pemeriksaan")

        st.dataframe(
            view,
            use_container_width=True,
            hide_index=True
        )
