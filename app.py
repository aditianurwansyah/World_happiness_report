from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


# -----------------------------------------------------------------------------
# Konfigurasi aplikasi
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "WHR2023.csv"
MODEL_PATH = BASE_DIR / "whr2023_regression_pipeline.joblib"

FEATURES = [
    "Logged GDP per capita",
    "Social support",
    "Healthy life expectancy",
    "Freedom to make life choices",
    "Generosity",
    "Perceptions of corruption",
]
TARGET = "Ladder score"
COUNTRY = "Country name"
RANDOM_STATE = 42

FEATURE_LABELS = {
    "Logged GDP per capita": "GDP per kapita (log)",
    "Social support": "Dukungan sosial",
    "Healthy life expectancy": "Harapan hidup sehat",
    "Freedom to make life choices": "Kebebasan menentukan pilihan",
    "Generosity": "Kedermawanan",
    "Perceptions of corruption": "Persepsi korupsi",
}

st.set_page_config(
    page_title="World Happiness Analysis",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -----------------------------------------------------------------------------
# Data dan model
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner="Memuat dataset World Happiness Report...")
def load_data(path_string: str) -> pd.DataFrame:
    data = pd.read_csv(path_string)
    required = [COUNTRY, TARGET] + FEATURES
    missing_columns = [column for column in required if column not in data.columns]
    if missing_columns:
        raise ValueError(f"Kolom wajib tidak ditemukan dalam CSV: {missing_columns}")

    for column in [TARGET] + FEATURES:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    return data


@st.cache_resource(show_spinner="Memuat model prediksi...")
def load_model(path_string: str):
    # Model ini merupakan pipeline scikit-learn yang menyertakan imputasi,
    # scaling, dan estimator. Versi scikit-learn sebaiknya disamakan dengan
    # versi saat file joblib dibuat.
    return joblib.load(path_string)


@st.cache_data(show_spinner="Menghitung kelompok negara...")
def build_cluster_results(data: pd.DataFrame):
    x = data[FEATURES].copy()
    x = x.apply(pd.to_numeric, errors="coerce")

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x_imputed = imputer.fit_transform(x)
    x_scaled = scaler.fit_transform(x_imputed)

    candidate_rows = []
    max_k = min(6, len(data) - 1)
    for k in range(2, max_k + 1):
        candidate = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
        labels = candidate.fit_predict(x_scaled)
        candidate_rows.append(
            {
                "Jumlah cluster": k,
                "Silhouette score": silhouette_score(x_scaled, labels),
            }
        )

    score_table = pd.DataFrame(candidate_rows).sort_values(
        "Silhouette score", ascending=False
    )
    best_k = int(score_table.iloc[0]["Jumlah cluster"])

    final_kmeans = KMeans(
        n_clusters=best_k, n_init=20, random_state=RANDOM_STATE
    )
    labels = final_kmeans.fit_predict(x_scaled)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coordinates = pca.fit_transform(x_scaled)

    result = data[[COUNTRY, TARGET]].copy()
    result["Cluster"] = labels.astype(int)
    result["PCA 1"] = coordinates[:, 0]
    result["PCA 2"] = coordinates[:, 1]

    profiles = data[FEATURES].copy()
    profiles["Cluster"] = labels
    profiles[TARGET] = data[TARGET]
    profiles = profiles.groupby("Cluster").mean(numeric_only=True).reset_index()

    return result, score_table.sort_values("Jumlah cluster"), profiles, best_k, pca.explained_variance_ratio_.sum()


# -----------------------------------------------------------------------------
# Validasi file
# -----------------------------------------------------------------------------
if not DATA_PATH.exists():
    st.error(
        "File WHR2023.csv tidak ditemukan. Letakkan file CSV satu folder dengan app.py."
    )
    st.stop()
if not MODEL_PATH.exists():
    st.error(
        "File whr2023_regression_pipeline.joblib tidak ditemukan. "
        "Letakkan file model satu folder dengan app.py."
    )
    st.stop()

try:
    df = load_data(str(DATA_PATH))
    model = load_model(str(MODEL_PATH))
except Exception as exc:
    st.error(f"Aplikasi gagal memuat data atau model: {exc}")
    st.stop()

# Untuk tampilan peringkat, hanya baris dengan negara dan target yang tersedia.
score_df = df.dropna(subset=[COUNTRY, TARGET]).copy()


# -----------------------------------------------------------------------------
# Sidebar / navigasi
# -----------------------------------------------------------------------------
st.sidebar.title("🌍 World Happiness")
st.sidebar.caption("Analisis data dan prediksi skor kebahagiaan negara")
page = st.sidebar.radio(
    "Navigasi",
    [
        "Dashboard",
        "Eksplorasi Data (EDA)",
        "Prediksi Skor",
        "Clustering Negara",
        "Metodologi",
    ],
)
st.sidebar.divider()
st.sidebar.caption("Sumber data: World Happiness Report 2023")
st.sidebar.caption(f"Data tersedia: {len(score_df)} negara")


# -----------------------------------------------------------------------------
# Dashboard
# -----------------------------------------------------------------------------
if page == "Dashboard":
    st.title("🌍 Dashboard Kebahagiaan Dunia")
    st.write(
        "Ringkasan skor evaluasi kehidupan (*Ladder score*) dan indikator sosial-ekonomi "
        "pada negara-negara dalam dataset World Happiness Report 2023."
    )

    highest = score_df.loc[score_df[TARGET].idxmax()]
    lowest = score_df.loc[score_df[TARGET].idxmin()]
    average_score = score_df[TARGET].mean()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Jumlah negara", f"{len(score_df):,}")
    m2.metric("Rata-rata skor", f"{average_score:.3f} / 10")
    m3.metric("Skor tertinggi", f"{highest[COUNTRY]}", f"{highest[TARGET]:.3f}")
    m4.metric("Skor terendah", f"{lowest[COUNTRY]}", f"{lowest[TARGET]:.3f}")

    st.subheader("Persebaran skor kebahagiaan dunia")
    try:
        map_fig = px.choropleth(
            score_df,
            locations=COUNTRY,
            locationmode="country names",
            color=TARGET,
            hover_name=COUNTRY,
            hover_data={TARGET: ":.3f"},
            color_continuous_scale="RdYlGn",
            labels={TARGET: "Ladder score"},
            projection="natural earth",
        )
        map_fig.update_layout(height=520, margin=dict(l=0, r=0, t=20, b=0))
        st.plotly_chart(map_fig, use_container_width=True)
    except Exception as exc:
        st.warning(f"Peta belum dapat ditampilkan: {exc}")

    left, right = st.columns(2)
    with left:
        st.subheader("10 negara dengan skor tertinggi")
        top10 = score_df.nlargest(10, TARGET).sort_values(TARGET)
        fig_top = px.bar(
            top10,
            x=TARGET,
            y=COUNTRY,
            orientation="h",
            text=TARGET,
            labels={TARGET: "Ladder score", COUNTRY: "Negara"},
        )
        fig_top.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        fig_top.update_layout(height=430, yaxis_title="", xaxis_range=[0, 10])
        st.plotly_chart(fig_top, use_container_width=True)

    with right:
        st.subheader("10 negara dengan skor terendah")
        bottom10 = score_df.nsmallest(10, TARGET).sort_values(TARGET, ascending=False)
        fig_bottom = px.bar(
            bottom10,
            x=TARGET,
            y=COUNTRY,
            orientation="h",
            text=TARGET,
            labels={TARGET: "Ladder score", COUNTRY: "Negara"},
        )
        fig_bottom.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        fig_bottom.update_layout(height=430, yaxis_title="", xaxis_range=[0, 10])
        st.plotly_chart(fig_bottom, use_container_width=True)

    with st.expander("Lihat tabel seluruh negara"):
        st.dataframe(
            score_df[[COUNTRY, TARGET] + FEATURES]
            .sort_values(TARGET, ascending=False)
            .rename(columns=FEATURE_LABELS),
            use_container_width=True,
            hide_index=True,
        )


# -----------------------------------------------------------------------------
# Exploratory Data Analysis
# -----------------------------------------------------------------------------
elif page == "Eksplorasi Data (EDA)":
    st.title("📊 Eksplorasi Data (EDA)")
    st.write(
        "Gunakan bagian ini untuk memahami distribusi indikator, nilai ekstrem, "
        "serta hubungan antarvariabel sebelum menarik kesimpulan."
    )

    with st.expander("Ringkasan kualitas data", expanded=True):
        quality = pd.DataFrame(
            {
                "Tipe data": df.dtypes.astype(str),
                "Missing value": df.isna().sum(),
                "Persentase missing (%)": (df.isna().mean() * 100).round(2),
                "Jumlah nilai unik": df.nunique(dropna=True),
            }
        )
        st.dataframe(quality, use_container_width=True)
        st.caption(
            "Missing value pada fitur prediktor akan ditangani oleh imputer di dalam pipeline. "
            "Baris tanpa Ladder score tidak dapat digunakan sebagai target analisis prediksi."
        )

    all_numeric = [TARGET] + FEATURES
    selected = st.selectbox(
        "Pilih indikator untuk melihat distribusinya",
        all_numeric,
        format_func=lambda value: "Ladder score" if value == TARGET else FEATURE_LABELS[value],
    )
    clean_values = df[selected].dropna()
    hist_fig = px.histogram(
        x=clean_values,
        nbins=18,
        labels={"x": selected, "y": "Jumlah negara"},
        title=f"Distribusi {selected}",
    )
    hist_fig.update_layout(height=380)
    st.plotly_chart(hist_fig, use_container_width=True)

    st.subheader("Deteksi awal nilai ekstrem")
    box_col = st.selectbox(
        "Pilih variabel untuk boxplot",
        FEATURES,
        format_func=lambda value: FEATURE_LABELS[value],
        key="box_feature",
    )
    box_fig = px.box(
        df,
        x=box_col,
        points="all",
        hover_name=COUNTRY,
        labels={box_col: FEATURE_LABELS[box_col]},
        title=f"Boxplot {FEATURE_LABELS[box_col]}",
    )
    box_fig.update_layout(height=370)
    st.plotly_chart(box_fig, use_container_width=True)
    st.caption(
        "Titik yang berada jauh dari mayoritas data perlu diperiksa. Outlier tidak otomatis "
        "merupakan kesalahan dan tidak boleh dihapus tanpa alasan substantif."
    )

    st.subheader("Hubungan antarindikator")
    corr = df[all_numeric].corr(method="pearson")
    corr.index = ["Ladder score" if x == TARGET else FEATURE_LABELS[x] for x in corr.index]
    corr.columns = ["Ladder score" if x == TARGET else FEATURE_LABELS[x] for x in corr.columns]
    heat_fig = px.imshow(
        corr,
        text_auto=".2f",
        zmin=-1,
        zmax=1,
        color_continuous_scale="RdBu_r",
        aspect="auto",
        title="Matriks korelasi Pearson",
    )
    heat_fig.update_layout(height=600)
    st.plotly_chart(heat_fig, use_container_width=True)

    st.subheader("Hubungan indikator dengan Ladder score")
    selected_feature = st.selectbox(
        "Pilih indikator",
        FEATURES,
        format_func=lambda value: FEATURE_LABELS[value],
        key="scatter_feature",
    )
    scatter_data = df[[COUNTRY, selected_feature, TARGET]].dropna()
    scatter_fig = px.scatter(
        scatter_data,
        x=selected_feature,
        y=TARGET,
        hover_name=COUNTRY,
        trendline="ols",
        labels={
            selected_feature: FEATURE_LABELS[selected_feature],
            TARGET: "Ladder score",
        },
        title=f"{FEATURE_LABELS[selected_feature]} dan Ladder score",
    )
    scatter_fig.update_layout(height=440)
    st.plotly_chart(scatter_fig, use_container_width=True)
    st.info(
        "Korelasi dan garis tren menunjukkan pola hubungan pada data, bukan bukti bahwa "
        "suatu indikator menyebabkan kenaikan atau penurunan kebahagiaan."
    )


# -----------------------------------------------------------------------------
# Prediksi
# -----------------------------------------------------------------------------
elif page == "Prediksi Skor":
    st.title("🧠 Prediksi Skor Kebahagiaan")
    st.write(
        "Masukkan enam indikator untuk mendapatkan estimasi Ladder score dari model "
        "Ridge Regression yang dilatih melalui notebook CRISP-DM."
    )

    st.info(
        "Masukkan nilai dengan definisi dan satuan yang sama seperti dataset WHR 2023. "
        "Kontrol input dibatasi pada rentang nilai yang tersedia dalam dataset."
    )

    model_name = type(model.steps[-1][1]).__name__ if hasattr(model, "steps") else type(model).__name__
    st.caption(f"Estimator pada pipeline: {model_name}. Imputasi dan scaling ditangani oleh pipeline.")

    with st.form("prediction_form"):
        left, right = st.columns(2)
        input_values = {}
        for index, feature in enumerate(FEATURES):
            source_values = df[feature].dropna()
            min_value = float(source_values.min())
            max_value = float(source_values.max())
            default_value = float(source_values.median())
            step = 0.1 if feature == "Healthy life expectancy" else 0.01
            target_col = left if index % 2 == 0 else right
            with target_col:
                input_values[feature] = st.number_input(
                    FEATURE_LABELS[feature],
                    min_value=min_value,
                    max_value=max_value,
                    value=default_value,
                    step=step,
                    format="%.3f",
                    help=f"Rentang dataset: {min_value:.3f} sampai {max_value:.3f}",
                )
        submitted = st.form_submit_button("Prediksi Ladder score", type="primary", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([input_values], columns=FEATURES)
        try:
            prediction = float(model.predict(input_df)[0])
            st.success("Prediksi berhasil dihitung.")
            st.metric("Estimasi Ladder score", f"{prediction:.3f} / 10")

            reference_min = float(score_df[TARGET].min())
            reference_max = float(score_df[TARGET].max())
            gauge_fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prediction,
                    number={"valueformat": ".3f"},
                    gauge={
                        "axis": {"range": [0, 10]},
                        "bar": {"color": "#2E86AB"},
                        "steps": [
                            {"range": [0, reference_min], "color": "#F2F2F2"},
                            {"range": [reference_min, reference_max], "color": "#DCEFE3"},
                            {"range": [reference_max, 10], "color": "#F2F2F2"},
                        ],
                    },
                    title={"text": "Skala Ladder score (0–10)"},
                )
            )
            gauge_fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=10))
            st.plotly_chart(gauge_fig, use_container_width=True)
            st.caption(
                "Area berwarna menunjukkan rentang skor aktual yang tercatat di dataset ini. "
                "Prediksi merupakan estimasi pola statistik, bukan pengukuran resmi atau "
                "penilaian kausal terhadap suatu negara."
            )
            with st.expander("Lihat nilai input yang digunakan"):
                readable = pd.DataFrame(
                    [{FEATURE_LABELS[key]: value for key, value in input_values.items()}]
                )
                st.dataframe(readable, use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(f"Prediksi gagal dilakukan: {exc}")


# -----------------------------------------------------------------------------
# Clustering
# -----------------------------------------------------------------------------
elif page == "Clustering Negara":
    st.title("🧩 Pengelompokan Profil Negara")
    st.write(
        "K-Means mengelompokkan negara berdasarkan kemiripan enam indikator. "
        "Ladder score tidak digunakan untuk membentuk cluster; skor hanya ditambahkan "
        "untuk membantu mendeskripsikan kelompok setelah proses clustering."
    )

    try:
        cluster_result, silhouette_table, cluster_profiles, best_k, pca_variance = build_cluster_results(df)
    except Exception as exc:
        st.error(f"Analisis clustering gagal: {exc}")
        st.stop()

    selected_score = float(
        silhouette_table.loc[silhouette_table["Jumlah cluster"] == best_k, "Silhouette score"].iloc[0]
    )
    c1, c2 = st.columns(2)
    c1.metric("Jumlah cluster terpilih", str(best_k))
    c2.metric("Silhouette score", f"{selected_score:.3f}")

    st.subheader("Menentukan jumlah cluster")
    sil_fig = px.line(
        silhouette_table,
        x="Jumlah cluster",
        y="Silhouette score",
        markers=True,
        title="Perbandingan silhouette score untuk kandidat k",
    )
    sil_fig.update_layout(height=350)
    st.plotly_chart(sil_fig, use_container_width=True)

    st.subheader("Peta kelompok negara dalam dua dimensi")
    st.caption(
        f"PCA merangkum enam indikator menjadi dua sumbu untuk visualisasi. "
        f"Dua komponen ini menjelaskan sekitar {pca_variance:.1%} variasi data terstandardisasi."
    )
    cluster_plot = cluster_result.copy()
    cluster_plot["Nama cluster"] = cluster_plot["Cluster"].map(lambda value: f"Cluster {value}")
    pca_fig = px.scatter(
        cluster_plot,
        x="PCA 1",
        y="PCA 2",
        color="Nama cluster",
        hover_name=COUNTRY,
        hover_data={TARGET: ":.3f", "PCA 1": False, "PCA 2": False},
        title="Profil negara berdasarkan PCA",
    )
    pca_fig.update_layout(height=520)
    st.plotly_chart(pca_fig, use_container_width=True)

    st.subheader("Ringkasan setiap cluster")
    summary = cluster_result.groupby("Cluster").agg(
        Jumlah_negara=(COUNTRY, "count"),
        Rata_rata_Ladder_score=(TARGET, "mean"),
        Skor_minimum=(TARGET, "min"),
        Skor_maksimum=(TARGET, "max"),
    ).reset_index()
    st.dataframe(summary.round(3), use_container_width=True, hide_index=True)

    st.subheader("Profil rata-rata indikator")
    display_profiles = cluster_profiles.rename(columns=FEATURE_LABELS).copy()
    display_profiles["Cluster"] = display_profiles["Cluster"].astype(int)
    st.dataframe(display_profiles.round(3), use_container_width=True, hide_index=True)

    selected_cluster = st.selectbox(
        "Pilih cluster untuk melihat daftar negara",
        sorted(cluster_result["Cluster"].unique()),
        format_func=lambda value: f"Cluster {value}",
    )
    country_list = cluster_result.loc[
        cluster_result["Cluster"] == selected_cluster,
        [COUNTRY, TARGET],
    ].sort_values(TARGET, ascending=False)
    st.dataframe(country_list.round(3), use_container_width=True, hide_index=True)

    st.warning(
        "Silhouette score yang rendah atau sedang berarti batas antarcluster belum terlalu tegas. "
        "Gunakan cluster sebagai ringkasan kemiripan profil, bukan label mutlak tentang "
        "negara yang bahagia atau tidak bahagia."
    )


# -----------------------------------------------------------------------------
# Metodologi / penjelasan
# -----------------------------------------------------------------------------
else:
    st.title("📘 Metodologi dan batasan")
    st.markdown(
        """
        ### Alur pengembangan
        Aplikasi ini mengikuti kerangka **CRISP-DM**:

        1. **Business Understanding** — memahami tujuan analisis skor kebahagiaan negara.
        2. **Data Understanding** — memeriksa struktur, statistik, dan kualitas WHR 2023.
        3. **Data Preparation** — menggunakan enam indikator sebagai fitur dan `Ladder score` sebagai target.
        4. **Modeling** — pipeline regresi yang dipilih melalui validasi silang pada data latih.
        5. **Evaluation** — performa model dievaluasi pada data uji di notebook.
        6. **Deployment** — pipeline yang sudah dilatih digunakan kembali pada aplikasi ini.

        ### Model prediksi
        - Target: `Ladder score`.
        - Fitur: GDP per kapita, dukungan sosial, harapan hidup sehat, kebebasan, kedermawanan, dan persepsi korupsi.
        - Pipeline: imputasi median, standardisasi fitur, lalu estimator regresi tersimpan.

        ### Clustering
        - Algoritma: K-Means.
        - Input clustering: enam fitur yang sama.
        - `Ladder score` tidak dipakai untuk membentuk kelompok.
        - PCA digunakan hanya untuk menampilkan hasil clustering dalam dua dimensi.

        ### Batasan interpretasi
        - Dataset menggambarkan satu edisi laporan (2023), bukan tren beberapa tahun.
        - Jumlah observasi negara relatif kecil.
        - Prediksi tidak membuktikan sebab-akibat.
        - Hasil model berlaku dalam konteks pola dan rentang data pelatihan.
        - File model `joblib` harus dijalankan dengan versi scikit-learn yang kompatibel dengan versi saat model disimpan.
        """
    )
    st.subheader("Kolom yang dipakai model")
    st.dataframe(
        pd.DataFrame(
            {
                "Nama kolom": FEATURES,
                "Nama tampilan": [FEATURE_LABELS[x] for x in FEATURES],
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

st.divider()
st.caption(
    "Aplikasi analisis World Happiness Report 2023 · Hasil prediksi dan clustering "
    "merupakan alat bantu eksplorasi, bukan kesimpulan sebab-akibat."
)
