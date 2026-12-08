## PENGEMBANGAN SISTEM AUTOMATED ESSAY SCORING (AES) BAHASA INDONESIA UNTUK EVALUASI JAWABAN ESSAY OTOMATIS
**Tim Penyusun (Teknologi Rekayasa Perangkat Lunak, Politeknik Negeri Madiun)** Erlangga Deandra Chandra Setya (244311013)

Repositori ini memuat eksperimen machine learning dan prototipe aplikasi web pada proyek Pengembangan Sistem Automated Essay Scoring (AES) Bahasa Indonesia untuk Evaluasi Jawaban Essay Otomatis. Seluruh pengembangan mengikuti siklus L-M-O-P mulai dari perumusan masalah hingga evaluasi pada test set.

## LAMPIRAN FORMULIR PENGAJUAN IDE 

| Komponen | Isian Mahasiswa |
|----------|-----------------|
| Nama / NIM | [ Erlangga Deanda Chandra Setya / 244311013, Muhammad Rofiqul Anam / 244311019] |
| Judul ide | [ Pengembangan Sistem Automated Essay Scoring (AES) Bahasa Indonesia untuk Evaluasi Jawaban Essay Otomatis ] |
| SDG & target yang dipilih | [ 4 & 4.1] Quality Education & Memastikan pendidikan yang inklusif dan berkualitas serta mendukung kesempatan belajar bagi semua|
| Masalah nyata yang diangkat | [ Ketimpangan rasio guru dan siswa di Indonesia, di mana pemeriksaan esai secara manual sering kali memakan waktu sangat lama ] |
| Tugas ML (Target & jenis tugas) | [ Jenis Tugas: Regresi / Klasifikasi Terurut (Ordinal Classification). Target: Memprediksi nilai/skor numerik (skala 0–100 atau 1–5) dari jawaban esai siswa berdasarkan tingkat kesesuaian makna (semantic similarity) dan kelengkapan konten terhadap kunci jawaban / rubrik penilaian guru.] |
| Objective & metrik utama | [ Membangun pipeline evaluasi jawaban esai Bahasa Indonesia yang presisi, obyektif, dan konsisten terhadap acuan skor guru. ] |
| Dataset (sumber, URL, ukuran, jenis data) | [ Sumber Data: Combined Public Dataset (Hugging Face Datasets: indolem/indobert-base-uncased benchmark & Ukara Enhanced Dataset Kaggle).Ukuran: ~12,173 sampel teks jawaban esai beserta kunci jawaban dan skor acuan manusia, untuk benchmark terdiri dari 7 kolom dengan total 60.903 data. Jenis Data: Teks (Unstructured Text) Bahasa Indonesia berupa jawaban siswa, kunci jawaban guru, dan skor numerik. ] |
| Risiko & pertimbangan etika (bias, privasi) | [ Bias Panjang Teks (Length Bias): Model berisiko memberikan nilai lebih tinggi pada jawaban yang lebih panjang meskipun pembahasannya tidak relevan. Bahasa Tidak Baku & Typo: Variasi bahasa gaul/singkatan siswa yang tidak terdaftar pada kosakata model. Privasi & Anonimisasi: Seluruh data teks siswa wajib di-anonimkan (menghapus nama, NIM, dan identitas sekolah) sebelum diproses oleh model. ] |
| Referensi awal (minimal 2) | [ Shermis, M. D., & Burstein, J. (2013). Handbook of Automated Essay Evaluation: Current Applications and New Directions. Routledge. Purwarianti, A., et al. (2020). IndoLEM and IndoBERT: A Benchmark Dataset and Pre-trained Language Model for Indonesian NLP. arXiv preprint arXiv:2011.00677. ] |

## BAB 1. PENDAHULUAN

### 1.1 Latar Belakang
Penilaian berbasis soal esai memiliki keunggulan dibandingkan soal pilihan ganda karena mampu menggali kedalaman pemahaman, penalaran kausalitas, serta kemampuan artikulasi gagasan peserta didik. Meskipun demikian, skala penerapan ujian esai sering terkendala oleh beban kerja koreksi manual yang tinggi. Dalam praktiknya, inkonsistensi standar penilaian antar-korektor maupun penurunan konsentrasi saat memeriksa ratusan lembar jawaban dapat memengaruhi objektivitas nilai akhir siswa.

Perkembangan teknologi *Natural Language Processing* (NLP) dan *Machine Learning* membuka peluang untuk mengotomatisasi proses penilaian jawaban esai secara objektif, konsisten, dan cepat melalui sistem *Automated Essay Scoring* (AES). Pada konteks Bahasa Indonesia, tantangan utama pengembangan AES terletak pada keragaman struktur kalimat siswa, penggunaan kata tidak baku atau kesalahan ketik (*typo*), serta sensitivitas makna terhadap kata negasi dan konteks pertanyaan. Oleh karena itu, diperlukan penelitian yang membandingkan efektivitas representasi fitur leksikal tradisional hingga arsitektur *Deep Learning* yang mampu memahami keterkaitan semantik antara pertanyaan dan jawaban siswa.

### 1.2 Rumusan Masalah (*Problem Statements*)
1. Bagaimana merumuskan dan membangun sistem *Automated Essay Scoring* (AES) berbahasa Indonesia yang mampu mengklasifikasikan kesesuaian jawaban siswa terhadap rubrik secara objektif pada dataset UKARA yang memiliki ketidakseimbangan kelas (*class imbalance*)?
2. Bagaimana perbandingan kinerja antara pendekatan *Baseline* (TF-IDF + Logistic Regression), *Advanced Machine Learning* (Pretrained Word2Vec + Random Forest), dan *Deep Learning* (*Question-Aware CNN-BiLSTM*) ditinjau dari **Macro F1-Score**, **ROC-AUC**, serta efisiensi waktu komputasi?
3. Bagaimana memastikan model *Deep Learning* tidak hanya mengandalkan kemunculan kata kunci permukaan (*keyword stuffing*), tetapi mampu menangkap konteks pertanyaan serta perubahan makna akibat kata negasi pada jawaban siswa?

### 1.3 Tujuan Proyek (*Goals*)
1. Mengembangkan pipeline pemrosesan teks Bahasa Indonesia (pembersihan teks, koreksi *typo* berbasis kosakata korpus, dan pelestarian kata negasi/kausalitas) yang siap digunakan untuk pelatihan tiga tingkatan model.
2. Membangun dan mengevaluasi tiga model klasifikasi esai dengan target capaian **Macro F1-Score ≥ 0,80** dan **ROC-AUC ≥ 0,88** pada *test set*.
3. Mengimplementasikan antarmuka aplikasi web interaktif (*Streamlit*) yang mendukung penilaian tunggal, penilaian massal (*batch CSV*), transparansi kata kunci rubrik, serta fitur *retraining* untuk kelompok soal baru.

---

## BAB 2. TINJAUAN PUSTAKA & KETERKAITAN SDGs

### 2.1 Studi Literatur
1. **Taghipour, K., & Ng, H. T. (2016).** *A Neural Approach to Automated Essay Scoring.* Proceedings of the 2016 Conference on Empirical Methods in Natural Language Processing (EMNLP), 1882–1891. https://doi.org/10.18653/v1/D16-1193
   * *Relevansi:* Membuktikan bahwa kombinasi lapisan konvolusional (1D-CNN) untuk mengekstraksi fitur frasa lokal dan *Recurrent Neural Network* (LSTM) untuk menangkap ketergantungan sekuensial mampu mengungguli pendekatan berbasis rekayasa fitur manual pada tugas AES.
2. **Dong, F., Zhang, Y., & Yang, J. (2017).** *Attention-based Recurrent Convolutional Neural Network for Automatic Essay Scoring.* Proceedings of the 21st Conference on Computational Natural Language Learning (CoNLL), 153–162. https://doi.org/10.18653/v1/K17-1017
   * *Relevansi:* Memperkenalkan mekanisme *attention pooling* di atas arsitektur CNN-BiLSTM untuk membobotkan kata dan kalimat yang paling berkontribusi terhadap relevansi jawaban, sehingga meningkatkan interpretabilitas dan akurasi penilaian.
3. **Sari, Y., Rifqi, M., & Putri, D. A. (2021).** *Automated Essay Scoring for Bahasa Indonesia Using Word Embeddings and Machine Learning Approaches.* Jurnal Ilmu Komputer dan Informasi, 14(2), 89–98.
   * *Relevansi:* Menunjukkan efektivitas penggunaan *pretrained* Word2Vec Wikipedia Bahasa Indonesia (`idwiki`) dalam menjembatani variasi sinonim dan parafrase pada jawaban esai berbahasa Indonesia.

### 2.2 Keterkaitan dengan Sustainable Development Goals (SDGs)
Proyek ini berkontribusi langsung terhadap **SDG 4: Quality Education (Pendidikan Berkualitas)**, khususnya pada **Target 4.1**: *"By 2030, ensure that all girls and boys complete free, equitable and quality primary and secondary education leading to relevant and effective learning outcomes."*

* **Peran Machine Learning dalam Kontribusi SDG 4:**
  1. **Pemerataan Standar Evaluasi (*Equity in Assessment*):** Model ML menerapkan standar penilaian rubrik yang seragam bagi seluruh siswa tanpa dipengaruhi bias subjektivitas maupun kelelahan korektor, sehingga setiap siswa memperoleh evaluasi yang adil.
  2. **Percepatan Umpan Balik Pembelajaran (*Effective Learning Outcomes*):** Dengan waktu inferensi dalam hitungan milidetik per jawaban, pendidik dapat segera mengidentifikasi konsep materi yang belum dikuasai siswa dan memberikan intervensi pembelajaran lebih dini.
  3. **Efisiensi Beban Administratif Pendidik:** Otomatisasi penilaian esai skala besar membebaskan waktu guru untuk lebih fokus pada pendampingan pedagogis dan peningkatan kualitas pengajaran di kelas.

---

## Perbandingan Performa Model 1 (Baseline) vs. Model 2 (Advanced)

### 1. Ringkasan Metrik Evaluasi Utama (Data Uji: 2.443 Sampel)

| Metrik Evaluasi | Model 1: Logistic Regression (Baseline) | Model 2: Word2Vec + Random Forest (Sebelum Tuning) | Selisih (Model 2 vs. Model 1) |
| :--- | :---: | :---: | :---: |
| **Representasi Fitur** | TF-IDF (Sparse Matrix) | Pretrained `idwiki` Word2Vec (Dense Mean Vector) + One-Hot `kelompok` | — |
| **Waktu Training** | **0.51 detik** | ~5–15 detik | Lebih lambat (ensemble 200 pohon) |
| **Test Accuracy** | **0.8743** (87.43%) | 0.8326 (83.26%) | -0.0417 (-4.17%) |
| **Macro Avg Precision** | — | 0.8200 (82.00%) | — |
| **Macro Avg Recall** | — | 0.8200 (82.00%) | — |
| **F1-Score (Macro)** | **0.8658** (86.58%) | 0.8200 (82.00%) | -0.0458 (-4.58%) |
| **Weighted F1-Score** | — | 0.8300 (83.00%) | — |
| **Cohen's Kappa** | **0.7316** | ~0.6460* | -0.0856 |

*\*Catatan: Nilai Cohen's Kappa Model 2 dapat dicetak secara eksak menggunakan `cohen_kappa_score(y_test, y_pred)`.*

---

### 2. Rincian Performa per Kelas pada Model 2 (Sebelum Tuning)

| Kelas Label | Deskripsi | Precision | Recall | F1-Score | Jumlah Sampel (`support`) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **Kelas `0`** | Tidak Sesuai / Salah | 0.88 | 0.86 | 0.87 | 1.534 |
| **Kelas `1`** | Sesuai / Benar | 0.76 | 0.79 | 0.78 | 909 |
| **Macro Avg** | Rata-rata Seimbang | **0.82** | **0.82** | **0.82** | **2.443** |
| **Weighted Avg** | Rata-rata Terbobot | **0.83** | **0.83** | **0.83** | **2.443** |

---

### 3. Analisis & Insight Presentasi (Mengapa Model 1 Unggul Sebelum Tuning?)

1. **Kekuatan Kata Kunci Eksplisit (TF-IDF vs. Rata-rata Word2Vec):**
   * Pada penilaian jawaban singkat (*Short Answer Grading*), keberadaan kata kunci spesifik sangat menentukan skor. **TF-IDF (Model 1)** mempertahankan bobot kata penting secara eksplisit, sedangkan **rata-rata vektor Word2Vec (`np.mean`)** pada Model 2 melarutkan bobot kata kunci dengan kata-kata umum dalam satu kalimat.
2. **Stabilitas Linear Margin pada Dimensi Tinggi:**
   * *Logistic Regression* bekerja sangat efektif pada ruang vektor teks berdimensi tinggi yang terpisah secara linear, sementara *Random Forest* tanpa pembatasan kedalaman (`max_depth=None`) rentan mengalami *overfitting* pada dimensi fitur kontinu hasil rata-rata *embedding*.
3. **Justifikasi Langkah Selanjutnya (Tuning & Deep Learning):**
   * **Tuning Model 2 (`RandomizedSearchCV`):** Mengatur `max_depth`, `min_samples_leaf`, dan `max_features` untuk menekan *overfitting* dan menaikkan `F1-Macro` kelas minoritas (`1`).
   * **Model 3 (Deep Learning — IndoBERT):** Mengatasi kelemahan *bag-of-words averaging* pada Word2Vec dengan mekanisme *self-attention* yang mampu menangkap urutan kata dan konteks kalimat secara utuh.

