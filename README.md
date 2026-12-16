# Analisis dan Prediksi CGPA Mahasiswa Menggunakan Metode Regresi

## Gambaran Umum

Proyek ini merupakan implementasi analisis data dan pemodelan regresi untuk memprediksi nilai Cumulative Grade Point Average (CGPA) mahasiswa berdasarkan beberapa karakteristik mahasiswa.

Penelitian ini berfokus pada perbandingan tiga metode regresi, yaitu Ordinary Least Squares (OLS), Ridge Regression, dan Stepwise Regression, untuk mengetahui metode yang memberikan performa prediksi terbaik.

Selain membangun model prediksi, proyek ini juga mencakup tahapan pengolahan data, pemeriksaan kualitas data, pengujian asumsi regresi, analisis statistik, serta evaluasi dan perbandingan performa model.

## Tujuan Proyek

Tujuan dari proyek ini adalah:

1. Menganalisis karakteristik mahasiswa yang digunakan sebagai variabel prediktor CGPA.
2. Menerapkan metode regresi linear berganda menggunakan OLS.
3. Menerapkan Ridge Regression untuk mengendalikan besarnya koefisien regresi.
4. Menerapkan Stepwise Regression untuk melakukan seleksi variabel.
5. Melakukan pengujian diagnostik dan asumsi model regresi.
6. Membandingkan performa ketiga metode berdasarkan metrik evaluasi.
7. Menentukan metode dengan performa terbaik berdasarkan hasil pengujian.

## Dataset

Dataset yang digunakan adalah `Student_Depression_Dataset.csv`. yang bersumber dari Kaggle (https://www.kaggle.com/datasets/mkhoirulmustaqim/student-depression-detection-dataset)

Setelah menghapus observasi dengan nilai CGPA yang kosong, diperoleh sebanyak 4.464 observasi.

### Variabel Prediktor

Variabel yang digunakan untuk membangun model meliputi:

- Gender
- Age
- Family_background
- Relationship_status
- Marital_status
- Living_style
- Current_semester
- friend_circle
- Health_condition
- Cost_without_study

### Variabel Target

- CGPA: Nilai indeks prestasi kumulatif mahasiswa yang menjadi target prediksi.

Kolom ID dan Depression tidak digunakan sebagai variabel prediktor.

## Tahapan Analisis

### 1. Pengumpulan dan Pembacaan Data

Membaca dataset menggunakan Pandas dan melakukan pemeriksaan awal terhadap struktur serta karakteristik data.

### 2. Eksplorasi dan Pemeriksaan Data

Melakukan pemeriksaan terhadap:

- Struktur dataset.
- Tipe data setiap variabel.
- Missing value.
- Outlier menggunakan metode Interquartile Range (IQR).

### 3. Prapemrosesan Data

Tahapan prapemrosesan meliputi:

- Pembagian data menjadi 80% data pelatihan dan 20% data pengujian.
- Penanganan missing value menggunakan imputasi.
- Standardisasi variabel numerik menggunakan StandardScaler.
- Transformasi variabel kategorikal menggunakan One-Hot Encoding.

### 4. Pembangunan Model Regresi

Tiga metode regresi diterapkan dan dibandingkan:

**Ordinary Least Squares (OLS)**

Metode regresi linear berganda yang digunakan sebagai model dasar untuk menganalisis hubungan antara variabel prediktor dan CGPA.

**Ridge Regression**

Metode regresi dengan regularisasi L2 yang bertujuan mengendalikan besarnya koefisien regresi.

**Stepwise Regression**

Metode seleksi variabel secara bertahap menggunakan pendekatan Forward Stepwise dengan kriteria Akaike Information Criterion (AIC).

### 5. Pengujian Diagnostik Model

Pengujian yang dilakukan meliputi:

- Uji Jarque-Bera.
- Uji Breusch-Pagan.
- Variance Inflation Factor (VIF).
- Uji Durbin-Watson.
- Uji t.
- Uji F.
- Uji Ramsey RESET.

### 6. Evaluasi Model

Performa model dibandingkan menggunakan tiga metrik:

- R-squared (R²).
- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).

## Hasil Perbandingan Model

Berdasarkan hasil evaluasi pada notebook, diperoleh:

| Metode | R² | MAE | RMSE |
|---|---:|---:|---:|
| OLS | 0,01732 | 0,31220 | 0,37759 |
| Ridge Regression | 0,01744 | 0,31219 | 0,37756 |
| Stepwise Regression | 0,02036 | 0,31182 | 0,37700 |

### Metode Terbaik

Berdasarkan ketiga metrik evaluasi, Stepwise Regression memberikan hasil terbaik dibandingkan OLS dan Ridge Regression.

Hasil evaluasinya adalah:

- R²: 0,02036.
- MAE: 0,31182.
- RMSE: 0,37700.

Meskipun memperoleh hasil terbaik, nilai R² menunjukkan bahwa model hanya mampu menjelaskan sekitar 2,04% variasi CGPA pada data pengujian. Hal ini menunjukkan bahwa kemampuan prediksi model masih terbatas.

## Teknologi dan Library

Proyek ini menggunakan:

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Scikit-learn
- Statsmodels
- SciPy
- Matplotlib
- Seaborn

## Struktur Proyek

```text
Prediksi-IPK-CGPA-mahasiswa-dengan-Linear-Regression-Ridge-regression-Stepwise-Regression/
│
├── README.md
│
├── notebooks/
│   └── UAS_ANMUL__FIXipynb.ipynb
│
├── data/
│   └── raw/
│       └── Student_Depression_Dataset_fix.csv
│
├── results/
│   ├── figures/
│   └── tables/
│
├── requirements.txt
│
├── .gitignore
│
└── LICENSE```

## Cara Menjalankan Proyek

### 1. Kloning Repository

```bash
git clone https://github.com/USERNAME/analisis-regresi-prediksi-cgpa.git
```

### 2. Masuk ke Direktori Proyek

```bash
cd analisis-regresi-prediksi-cgpa
```

### 3. Instal Library

```bash
pip install -r requirements.txt
```

### 4. Siapkan Dataset

Letakkan file dataset pada direktori:

```text
data/mentah/Student_Depression_Dataset_fix.csv
```

Sesuaikan lokasi pembacaan dataset pada notebook jika diperlukan.

### 5. Jalankan Notebook

```bash
jupyter notebook
```

Buka file `analisis_regresi_cgpa.ipynb`, kemudian jalankan setiap sel secara berurutan.

## Keterbatasan Proyek

- Nilai R² ketiga model masih relatif rendah.
- Variabel prediktor yang digunakan belum mampu menjelaskan sebagian besar variasi CGPA.
- Analisis menggunakan pembagian data pelatihan dan pengujian.
- Masih terdapat peluang untuk meningkatkan performa melalui pengembangan fitur, penambahan variabel, dan penyempurnaan model.

## Kesimpulan

Proyek ini menunjukkan penerapan dan perbandingan tiga metode regresi untuk memprediksi CGPA mahasiswa.

Berdasarkan hasil evaluasi, Stepwise Regression memperoleh performa terbaik dibandingkan OLS dan Ridge Regression. Namun, kemampuan prediksi ketiga model masih terbatas sehingga diperlukan pengembangan dan analisis lebih lanjut.

---

**Kategori:** Analisis Data, Statistika, Regresi, dan Pembelajaran Mesin.

**Jenis Proyek:** Tugas Akhir Semester (UAS) Analisis Numerik.
