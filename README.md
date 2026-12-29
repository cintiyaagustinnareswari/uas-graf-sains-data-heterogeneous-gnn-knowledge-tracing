# Analisis Ketepatan Jawaban Siswa Menggunakan Heterogeneous Graph Neural Network Berdasarkan Riwayat Interaksi dan Relasi Konsep

Proyek ini bertujuan memprediksi ketepatan jawaban siswa pada interaksi berikutnya dengan memanfaatkan riwayat interaksi dan relasi konsep pembelajaran. Permasalahan graf yang digunakan adalah Node Prediction dengan model Heterogeneous Graph Neural Network (HGNN) berarsitektur Heterogeneous Graph Attention Network (HGAT).

## Dataset

Dataset yang digunakan adalah [Multi-Subject Student Knowledge Tracing Dataset](https://www.kaggle.com/datasets/weyoungopenlab/multi-subject-student-knowledge-tracing) dari Kaggle.

Dataset mencakup tiga mata pelajaran, yaitu Matematika, Fisika, dan Bahasa Inggris, dengan periode pengumpulan September 2023 hingga April 2024.

Dataset terdiri dari enam file CSV:

| **File** | **Keterangan** |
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
- 436 konsep pembelajaran

Pembagian data dilakukan berdasarkan urutan waktu (*temporal split*) dengan proporsi sekitar 70% training, 15% validation, dan 15% testing.

| **Pembagian Data** | **Jumlah Interaksi** |
|---|---:|
| Training | 740.624 |
| Validation | 158.704 |
| Testing | 158.706 |

## Struktur Graf

Graf heterogen dibangun menggunakan empat jenis node:

- Student
- Interaction
- Question
- Concept

Relasi utama yang digunakan:

| **Relasi** | **Keterangan** |
|---|---|
| takes | Student - Interaction |
| solves | Interaction - Question |
| involves | Interaction - Concept |
| maps_to | Question - Concept |
| cc_co | Hubungan co-occurrence antarkonsep |
| cc_pre | Hubungan prasyarat antarkonsep |

Relasi tertentu dilengkapi dengan reverse edges untuk merepresentasikan hubungan arah balik. Secara keseluruhan, graf menggunakan 11 jenis relasi berarah.

Untuk proses prediksi, dibentuk temporal ego-subgraph pada setiap interaksi target dengan mengambil riwayat berdasarkan pengaturan Recent-K, yaitu 10 interaksi siswa, 8 interaksi soal, dan 5 interaksi konsep.

Fitur pascajawaban pada interaksi target di-mask agar informasi jawaban yang sedang diprediksi tidak digunakan sebagai masukan model. Label correct disimpan secara terpisah sebagai target prediksi.

## Model

Model yang digunakan adalah HGNN dengan arsitektur HGAT, yang diimplementasikan menggunakan HeteroConv dan GATConv dari PyTorch Geometric.

HGAT mempelajari hubungan antarjenis node dan relasi dalam graf melalui mekanisme attention. Representasi node Interaction pada interaksi target kemudian digunakan oleh lapisan klasifikasi MLP untuk menghasilkan probabilitas jawaban benar atau salah.

Konfigurasi model final:

| **Parameter** | **Nilai** |
|---|---|
| Hidden Channels | 64 |
| Jumlah HGAT Layer | 2 |
| Attention Heads | 4 |
| Channels per Head | 16 |
| Agregasi | Mean |
| Dropout | 0,1 |
| Classifier | 64 - 32 - 1 |
| Optimizer | Adam |
| Loss Function | BCEWithLogitsLoss |
| Learning Rate | 0,001 |
| Weight Decay | 0,0001 |
| Batch Size | 256 |
| Maximum Epochs | 5 |
| Early Stopping Patience | 2 |
| Gradient Clipping | 1,0 |

Pelatihan final menggunakan BCEWithLogitsLoss() tanpa pembobotan kelas (pos_weight). Checkpoint terbaik diperoleh pada epoch ke-2 dengan validation loss sebesar 0,653590. Proses training berhenti pada epoch ke-4 melalui mekanisme early stopping.

## Hasil Pengujian

Evaluasi akhir dilakukan menggunakan 158.706 data test dengan threshold sebesar 0,60. Hasil pengujian model HGAT adalah sebagai berikut:

| **Metrik** | **Nilai** |
|---|---:|
| Test Loss | 0,654469 |
| Accuracy | 0,576141 |
| Precision | 0,649499 |
| Recall | 0,710502 |
| F1-Score | 0,678632 |
| Macro-F1 | 0,528148 |
| ROC-AUC | 0,550956 |

Hasil tersebut menunjukkan bahwa model mampu menghasilkan prediksi ketepatan jawaban siswa berdasarkan riwayat interaksi dan relasi konsep pembelajaran. Namun, kemampuan model dalam membedakan jawaban benar dan salah masih terbatas, sehingga kinerjanya masih dapat dikembangkan lebih lanjut.

## Teknologi

Teknologi dan library yang digunakan dalam proyek ini meliputi:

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

4. Siapkan enam file CSV dataset sesuai dengan struktur yang digunakan dalam notebook.

5. Sesuaikan lokasi file dataset pada konfigurasi notebook.

6. Buka dan jalankan notebook secara berurutan mulai dari proses preprocessing, pembentukan graf, pelatihan model, hingga evaluasi.

## Referensi Dataset

Weyoung OpenLab. *Multi-Subject Student Knowledge Tracing Dataset*. Kaggle.

https://www.kaggle.com/datasets/weyoungopenlab/multi-subject-student-knowledge-tracing
](https://github.com/cintiyaagustinnareswari/uas-graf-sains-data-heterogeneous-gnn-knowledge-tracing.git)
