# World Happiness Report 2023

## Analisis dan Prediksi Tingkat Kebahagiaan Negara Menggunakan Machine Learning

## Deskripsi Proyek

Proyek ini bertujuan untuk melakukan analisis dan prediksi tingkat kebahagiaan negara berdasarkan dataset **World Happiness Report 2023**.

Analisis dilakukan untuk memahami hubungan antara beberapa indikator sosial dan ekonomi dengan tingkat kebahagiaan suatu negara. Selain itu, proyek ini mengembangkan model Machine Learning untuk memprediksi nilai kebahagiaan serta mengelompokkan negara berdasarkan kemiripan karakteristiknya.

Proses pengembangan mengikuti tahapan **CRISP-DM (Cross-Industry Standard Process for Data Mining)**, mulai dari pemahaman masalah hingga evaluasi model.

## Tujuan Proyek

1. Memahami karakteristik dan kualitas dataset World Happiness Report 2023.
2. Menganalisis hubungan antara indikator sosial-ekonomi dengan tingkat kebahagiaan negara.
3. Mengidentifikasi faktor-faktor yang memiliki hubungan kuat dengan skor kebahagiaan.
4. Mengembangkan model Machine Learning untuk memprediksi tingkat kebahagiaan negara.
5. Mengelompokkan negara berdasarkan kemiripan indikator kebahagiaan.
6. Menyajikan hasil analisis dalam bentuk visualisasi yang mudah dipahami.

## Dataset

Dataset yang digunakan adalah World Happiness Report 2023.

**Karakteristik dataset:**

- Jumlah observasi awal: 137 negara.
- Jumlah atribut: 19 kolom.
- Variabel target: `Ladder score`.

**Fitur yang digunakan dalam pemodelan:**

| Fitur | Deskripsi |
|---|---|
| Logged GDP per capita | Indikator ekonomi per kapita |
| Social support | Dukungan sosial |
| Healthy life expectancy | Harapan hidup sehat |
| Freedom to make life choices | Kebebasan menentukan pilihan hidup |
| Generosity | Kedermawanan |
| Perceptions of corruption | Persepsi terhadap korupsi |

**Target:**

- `Ladder score`: skor tingkat kebahagiaan negara.

## Metodologi

Pengembangan proyek mengikuti tahapan CRISP-DM:

### 1. Business Understanding

Menentukan tujuan analisis dan permasalahan yang ingin diselesaikan berdasarkan indikator kebahagiaan negara.

### 2. Data Understanding

Melakukan pemeriksaan dataset, meliputi:

- Melihat struktur dan tipe data.
- Memeriksa statistik deskriptif.
- Mengidentifikasi missing values.
- Memeriksa data duplikat.
- Memahami karakteristik setiap variabel.

### 3. Exploratory Data Analysis (EDA)

Melakukan eksplorasi data menggunakan:

- Histogram untuk melihat distribusi data.
- Boxplot untuk mengidentifikasi outlier.
- Correlation heatmap untuk melihat hubungan antarvariabel.
- Scatter plot untuk menganalisis hubungan indikator dengan Ladder Score.

### 4. Data Preparation

Melakukan persiapan data sebelum pemodelan, meliputi:

- Seleksi fitur dan target.
- Penanganan missing values.
- Standardisasi fitur.
- Pembagian data training dan testing.
- Penerapan preprocessing menggunakan pipeline.

### 5. Modeling

Algoritma yang digunakan:

**Regresi:**

- Ridge Regression.
- Linear Regression.
- Random Forest Regressor.

Tujuan pemodelan regresi adalah memprediksi nilai Ladder Score berdasarkan enam indikator yang telah ditentukan.

**Clustering:**

- K-Means Clustering.

K-Means digunakan untuk mengelompokkan negara berdasarkan kemiripan enam indikator kebahagiaan.

### 6. Evaluation

Evaluasi model regresi dilakukan menggunakan:

- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- R-squared (R²).
- Cross-validation.

Evaluasi clustering dilakukan menggunakan Silhouette Score.

### 7. Model Interpretation

Melakukan interpretasi model melalui permutation importance dan visualisasi hasil analisis.

## Hasil Evaluasi Model

Berdasarkan eksperimen awal pada notebook:

**Evaluasi Ridge Regression menggunakan cross-validation:**

| Metrik | Hasil |
|---|---:|
| MAE | 0.391 |
| RMSE | 0.513 |
| R² | 0.764 |

**Evaluasi pada data testing:**

| Metrik | Hasil |
|---|---:|
| MAE | 0.381 |
| RMSE | 0.485 |
| R² | 0.810 |

Ridge Regression memperoleh hasil terbaik berdasarkan MAE cross-validation di antara algoritma regresi yang diuji.

Nilai R² menunjukkan proporsi variasi target yang dapat dijelaskan oleh model, bukan persentase akurasi prediksi.

**Hasil Clustering:**

K-Means diuji menggunakan dua cluster dengan Silhouette Score sekitar 0.342. Hasil tersebut digunakan untuk eksplorasi kemiripan karakteristik negara dan masih memerlukan interpretasi lebih lanjut.

*Catatan: hasil evaluasi merupakan hasil eksperimen pada konfigurasi notebook saat ini dan dapat berubah apabila pembagian data atau konfigurasi model diubah.*

## Visualisasi

Visualisasi yang dikembangkan dalam proyek ini meliputi:

- Distribusi skor kebahagiaan negara.
- Distribusi indikator sosial dan ekonomi.
- Analisis outlier.
- Correlation heatmap.
- Hubungan GDP per capita dengan Ladder Score.
- Hubungan Social Support dengan Ladder Score.
- Perbandingan hasil prediksi dengan nilai aktual.
- Feature importance.
- Visualisasi hasil clustering menggunakan PCA.

## Teknologi dan Library

Proyek ini dikembangkan menggunakan Python dengan beberapa library:

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook

## Struktur Repository

```text
World-Happiness-Report/
│
├── README.md
│
├── WHR2023.csv
│
├── World_Happiness_Report_CRISP_DM.ipynb
│
├── requirements_whr.txt
│
└── whr2023_regression_pipeline.joblib
```

## Cara Menjalankan Proyek

### 1. Clone Repository

```bash
git clone https://github.com/USERNAME/REPOSITORY.git
```

### 2. Masuk ke Direktori Proyek

```bash
cd REPOSITORY
```

### 3. Install Dependencies

```bash
pip install -r requirements_whr.txt
```

### 4. Jalankan Jupyter Notebook

```bash
jupyter notebook World_Happiness_Report_CRISP_DM.ipynb
```

### 5. Jalankan Notebook

Jalankan setiap cell secara berurutan mulai dari tahap Business Understanding hingga Results and Conclusion.

## Batasan Penelitian

1. Dataset hanya mencakup data World Happiness Report 2023.
2. Jumlah observasi relatif terbatas, yaitu 137 negara.
3. Analisis tidak digunakan untuk membuktikan hubungan sebab-akibat.
4. Hasil prediksi bergantung pada karakteristik data dan konfigurasi model.
5. Hasil clustering merupakan pengelompokan berdasarkan kemiripan indikator, bukan kategori kebahagiaan resmi.

## Kesimpulan

Proyek ini mengimplementasikan pendekatan Data Science menggunakan CRISP-DM untuk menganalisis dan memprediksi tingkat kebahagiaan negara.

Penggunaan algoritma regresi dan clustering diharapkan dapat memberikan pemahaman mengenai hubungan indikator sosial-ekonomi dengan tingkat kebahagiaan serta kemiripan karakteristik antarnegara.

## Author

**Nama:** [Nama Anda]

**GitHub:** [Link Profil GitHub]

**Project:** World Happiness Report 2023
