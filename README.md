# Analisis Ketepatan Jawaban Siswa Menggunakan Heterogeneous Graph Neural Network Berdasarkan Riwayat Interaksi dan Relasi Konsep 

# Analisis Ketepatan Jawaban Siswa Menggunakan Model HGNN dengan Arsitektur HGAT

Proyek ini bertujuan memprediksi ketepatan jawaban siswa pada interaksi berikutnya dengan memanfaatkan riwayat interaksi dan relasi konsep pembelajaran. Permasalahan yang digunakan adalah Node Prediction dengan model Heterogeneous Graph Neural Network (HGNN) berarsitektur Heterogeneous Graph Attention Network (HGAT).

## Dataset

Menggunakan [Multi-Subject Student Knowledge Tracing Dataset](https://www.kaggle.com/datasets/weyoungopenlab/multi-subject-student-knowledge-tracing) dari Kaggle.

Dataset mencakup tiga mata pelajaran, yaitu Matematika, Fisika, dan Bahasa Inggris.

Dataset terdiri dari enam file CSV:

| File | Keterangan |
|---|---|
| students.csv | Data siswa |
| interactions.csv | Riwayat interaksi siswa |
| questions.csv | Data soal |
| concepts.csv | Data konsep pembelajaran |
| question_concept_map.csv | Relasi soal dan konsep |
| concept_concept_edges.csv | Relasi antarkonsep |

Jumlah data:
- 4.939 siswa
- 1.058.034 interaksi
- 8.240 soal
- 436 konsep

## Struktur Graf

Graf heterogen dibangun menggunakan empat jenis node:
- Student
- Interaction
- Question
- Concept

Relasi yang digunakan:

| Relasi | Keterangan |
|---|---|
| takes | Student – Interaction |
| solves | Interaction – Question |
| involves | Interaction – Concept |
| maps_to | Question – Concept |
| cc_co | Hubungan co-occurrence antarkonsep |
| cc_pre | Hubungan prasyarat antarkonsep |

Relasi tertentu dilengkapi dengan reverse edges untuk merepresentasikan hubungan arah balik.

## Model

Model yang digunakan adalah HGNN dengan arsitektur HGAT, yang diimplementasikan menggunakan HeteroConv dan GATConv dari PyTorch Geometric.

Konfigurasi model pada pengujian saat ini:

| Parameter | Nilai |
|---|---:|
| Hidden Channels | 64 |
| Jumlah HGAT Layer | 2 |
| Attention Heads | 4 |
| Channels per Head | 16 |
| Dropout | 0,1 |
| Classifier | 64 → 32 → 1 |
| Optimizer | Adam |
| Loss Function | BCEWithLogitsLoss |
| Learning Rate | 0,001 |
| Batch Size | 256 |
| Maximum Epochs | 5 |

## Hasil Pengujian Sementara

Pengujian awal model HGAT pada data test menghasilkan nilai berikut:

| Metrik | Nilai |
|---|---:|
| Accuracy | 0,501411 |
| Precision | 0,691936 |
| Recall | 0,375718 |
| F1-Score | 0,486998 |
| ROC-AUC | 0,551178 |

Hasil tersebut diperoleh dari konfigurasi awal model dengan threshold 0,5. Nilai ini masih bersifat sementara dan dapat berubah setelah dilakukan percobaan serta pengembangan model lebih lanjut.

## Teknologi

- Python
- PyTorch
- PyTorch Geometric
- Pandas
- NumPy
- Scikit-learn
- NetworkX
- Matplotlib

## Cara Menjalankan

1. Clone repository:

   ```bash
   git clone https://github.com/cintiyaagustinnareswari/uas-graf-sains-data-heterogeneous-gnn-knowledge-tracing.git
   ```

2. Unduh dataset dari [Kaggle](https://www.kaggle.com/datasets/weyoungopenlab/multi-subject-student-knowledge-tracing).

3. Siapkan library yang dibutuhkan, termasuk PyTorch dan PyTorch Geometric.

4. Sesuaikan lokasi file dataset pada notebook.

5. Jalankan notebook secara berurutan mulai dari preprocessing hingga evaluasi model.

## Rencana Pengembangan

Beberapa percobaan lanjutan yang direncanakan:
- Menguji model tanpa penggunaan `pos_weight`.
- Melakukan threshold tuning berdasarkan data validation.
- Mencoba penambahan jumlah layer HGAT.
- Melakukan hyperparameter tuning.
- Mencoba beberapa variasi model untuk melihat kemungkinan konfigurasi dengan hasil yang lebih baik.

## Referensi Dataset

Weyoung OpenLab. *Multi-Subject Student Knowledge Tracing Dataset*. Kaggle.

https://www.kaggle.com/datasets/weyoungopenlab/multi-subject-student-knowledge-tracing
