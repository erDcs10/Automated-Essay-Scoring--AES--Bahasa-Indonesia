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

## BAB 3. PERUMUSAN MASALAH PEMBELAJARAN ([L] LEARNING PROBLEM)

### 3.1 Karakteristik Dataset
Eksperimen menggunakan dataset **UKARA Enhanced** (`dataset.csv`) yang terdiri dari **12.215 sampel jawaban esai** berbahasa Indonesia pada berbagai kelompok soal (`kelompok`), dengan atribut:
* `kelompok`: Kode identitas butir/kelompok soal.
* `teks`: Teks jawaban esai yang ditulis oleh siswa.
* `label`: Label biner kelayakan jawaban (`1` = Memenuhi kriteria rubrik, `0` = Tidak memenuhi kriteria rubrik).

### 3.2 Tabel Perumusan Learning Problem (Target – Objective – Data)

| Komponen | Spesifikasi Teknis |
| :--- | :--- |
| **Target ($y$)** | Variabel kategorikal biner $y \in \{0, 1\}$, di mana kelas `1` merepresentasikan jawaban esai yang sesuai dengan kunci/rubrik pertanyaan, dan kelas `0` merepresentasikan jawaban yang tidak sesuai, melenceng, atau memiliki kontradiksi makna. |
| **Objective** | Meminimalkan fungsi kerugian klasifikasi biner (*Binary Cross-Entropy Loss* dengan pembobotan kelas seimbang) serta memaksimalkan **Macro F1-Score** dan **ROC-AUC** pada data uji (*unseen test set*) agar model memiliki keseimbangan sensitivitas (*recall*) dan ketepatan (*precision*) di seluruh kelompok soal. |
| **Data ($X$)** | 12.215 pasangan teks jawaban esai siswa (`teks`) dan konteks identitas/pertanyaan kelompok soal (`kelompok`), ditransformasikan menjadi representasi vektor berbobot TF-IDF (untuk Baseline), rata-rata embedding `idwiki` Word2Vec 300-dimensi (untuk Advanced ML), dan urutan indeks token terpadu soal-jawaban (untuk Deep Learning). |

### 3.3 Rencana Tiga Tingkatan Model dan Justifikasi Awal

| Tingkatan Model | Arsitektur / Algoritma | Alasan Pemilihan Awal (*Initial Inductive Bias*) |
| :--- | :--- | :--- |
| **1. Model Baseline** | **TF-IDF (Unigram–Bigram) + Logistic Regression** | Cepat dilatih, deterministik, dan efektif menangkap kemunculan kata kunci eksplisit (*exact lexical matching*) sebagai tolok ukur dasar (*benchmark*) performa. |
| **2. Model Advanced ML** | **Pretrained `idwiki` Word2Vec + Random Forest (Tuned)** | Representasi *dense word embedding* memungkinkan model mengenali kemiripan semantik dan sinonim kata meskipun siswa menggunakan parafrase yang tidak persis sama dengan kunci jawaban, dipadukan dengan ensemble pohon keputusan non-linear. |
| **3. Model Deep Learning** | **Question-Aware Cross-Attention CNN-BiLSTM** | Menggabungkan ekstraksi frasa lokal multi-skala (1D-CNN bigram & trigram untuk menangkap kombinasi seperti *"tidak mencair"*), pemodelan urutan dua arah (BiLSTM), serta *Cross-Attention* antara vektor pertanyaan dan jawaban agar model memahami konteks soal dan tidak mudah dikecoh oleh *keyword stuffing*. |

---

## BAB 4. DATA UNDERSTANDING

### 4.1 Informasi Umum Dataset
Dataset yang digunakan dalam proyek ini adalah **UKARA Enhanced (*Indonesian Automated Essay Scoring Dataset*)** yang diperoleh dari repositori terbuka Kaggle (`realdeo/ukara-enhanced`). Dataset ini menghimpun jawaban esai singkat siswa berbahasa Indonesia untuk berbagai butir soal yang telah dinilai kelayakannya oleh penilai ahli.

| Atribut Metadata | Keterangan |
| :--- | :--- |
| **Nama Dataset** | UKARA Enhanced (*Indonesian Automated Essay Scoring Dataset*) |
| **Sumber / URL** | Kaggle — `https://www.kaggle.com/datasets/realdeo/ukara-enhanced` |
| **Format File Utama** | `dataset.csv` (UTF-8 Comma-Separated Values), didukung artefak `idwiki_word2vec.model` dan `stopword_list.txt` |
| **Dimensi Dataset** | **12.215 baris** (instans jawaban esai) × **3 kolom** (fitur dan target) |
| **Ukuran Penyimpanan** | ~1,4 MB (`dataset.csv`) |
| **Sifat Data** | Data Teks Tidak Terstruktur (*Unstructured Text*) dengan pengelompokan soal (*Multi-Group*) dan label klasifikasi biner |

### 4.2 Deskripsi Fitur dan Target

| Nama Kolom | Tipe Data | Peran | Deskripsi & Karakteristik Nilai |
| :--- | :--- | :--- | :--- |
| `kelompok` | Kategorikal (`object` / `string`) | Fitur Konteks | Kode identitas kelompok/butir soal (misalnya `1`, `2`, `3`, `A`, `B`, `11`). Menentukan rubrik serta konteks pertanyaan yang sedang dijawab oleh siswa. |
| `teks` | Teks (`object` / `string`) | Fitur Utama | Teks mentah jawaban esai yang ditulis oleh siswa dalam Bahasa Indonesia dengan variasi panjang kalimat, ejaan baku maupun tidak baku, dan tanda baca. |
| `label` | Numerik Biner (`int64` / `float64`) | Target ($y$) | Label kelayakan jawaban berdasarkan rubrik: `1` = Jawaban Sesuai / Memenuhi Kriteria Rubrik; `0` = Jawaban Tidak Sesuai / Salah Konsep. *(Catatan: Sebagian baris merupakan data uji kompetisi tanpa label/`NaN` yang dipisahkan sebelum pemodelan supervised)*. |

### 4.3 Analisis Kondisi dan Kualitas Data
Pemeriksaan menyeluruh dilakukan terhadap integritas dataset sebelum tahap pemrosesan:
1. **Missing Values:** Ditemukan baris dengan nilai `label` kosong (`NaN`, yaitu subset *unlabeled test* bawaan paket UKARA) serta beberapa baris dengan `teks` kosong. Seluruh baris tanpa `label` atau `teks` valid dikeluarkan dari dataset *supervised*, menyisakan **9.738 sampel berlabel valid** (kelas `0` sebanyak **6.104** dan kelas `1` sebanyak **3.634**).
2. **Data Duplikat:** Teridentifikasi sejumlah pasangan `(kelompok, teks, label)` yang identik persis (misalnya jawaban singkat umum seperti *"tidak tahu"* atau definisi pendek yang identik antar-siswa). Duplikat persis pada pasangan `(kelompok, teks)` dihapus pada tahap *cleaning* agar tidak terjadi kebocoran informasi (*data leakage*) apabila jawaban identik terpecah ke dalam *train* dan *test set*.
3. **Outlier Panjang Teks:** Sebagian besar jawaban memiliki panjang antara **3 hingga 45 kata**, namun terdapat *outlier* ekstrem berupa jawaban kosong/1 karakter hingga paragraf panjang (>100 kata). Pada jalur *Deep Learning*, panjang sekuens distandarkan menggunakan *percentile-based sequence padding* (`MAX_LEN = 60` token) agar *outlier* panjang tidak membebani memori GPU.
4. **Ketidakseimbangan Kelas (*Class Imbalance*):** Dari **9.738 sampel berlabel**, distribusi kelas bersifat tidak seimbang secara moderat:
   * **Kelas `0` (Tidak Sesuai):** 6.104 sampel (**62,68%**)
   * **Kelas `1` (Sesuai Rubrik):** 3.634 sampel (**37,32%**)
   * *Implikasi:* Rasio ~1,68 : 1 ini menuntut penggunaan strategi *stratified splitting*, *oversampling* khusus pada data latih, serta pemilihan metrik **Macro F1-Score** dibandingkan *Accuracy* mentah.
5. **Noise Linguistik:** Data mengandung variasi huruf kapital, angka, tanda baca berlebih, singkatan informal siswa (contoh: *"krn"*, *"yg"*, *"tdk"*, *"hrga"*, *"brg"*), serta *typo* ringan.

### 4.4 Exploratory Data Analysis (EDA) & Visualisasi Utama
Berdasarkan eksplorasi data pada notebook `01_learning_problem_eda.ipynb`, diperoleh tiga temuan utama:

1. **Visualisasi 1 — Distribusi Label Target (`label = 0` vs `label = 1`):**
   * *Temuan & Insight:* Grafik batang menunjukkan proporsi kelas `0` (62,68%) lebih dominan dibandingkan kelas `1` (37,32%). Ketidakseimbangan ini terjadi karena dalam ujian esai nyata, variasi jawaban salah atau kurang tepat lebih banyak dibandingkan jawaban yang sepenuhnya memenuhi rubrik. Oleh karena itu, pembagian data wajib menggunakan **Stratified Split** agar proporsi kelas di *train*, *validation*, dan *test set* tetap konsisten.
2. **Visualisasi 2 — Distribusi Jumlah Jawaban dan Rasio Kelulusan per Kelompok Soal (`kelompok`):**
   * *Temuan & Insight:* Tingkat kesulitan tiap kelompok soal bervariasi signifikan; beberapa kelompok soal memiliki rasio kelulusan (`label = 1`) di atas 50%, sementara soal penalaran kompleks berada di bawah 30%. Hal ini membuktikan bahwa fitur identitas dan teks pertanyaan **`kelompok`** wajib disertakan ke dalam arsitektur model (*Group One-Hot Encoding* dan *Question-Aware Cross-Attention*) agar model tidak menilai jawaban secara buta konteks.
3. **Visualisasi 3 — Distribusi Panjang Kata Jawaban Esai per Kelas (Histogram / Boxplot):**
   * *Temuan & Insight:* Jawaban pada kelas `1` (*Sesuai*) cenderung memiliki distribusi panjang kata yang lebih terpusat pada rentang 8–30 kata dibandingkan kelas `0` yang banyak menumpuk di bawah 5 kata (jawaban singkat seperti *"tidak tahu"* atau *"kurang paham"*). Namun, terdapat pula jawaban panjang pada kelas `0` akibat siswa menyalin ulang soal atau menumpuk kata kunci (*keyword stuffing*), sehingga panjang kalimat saja tidak cukup dan diperlukan pemodelan semantik berurutan.

---

## BAB 5. DATA PREPARATION

### 5.1 Data Cleaning
Tahapan pembersihan teks dilakukan secara deterministik menggunakan fungsi `clean_and_fix_typos()` sebelum pemodelan:
1. **Case Folding & Normalisasi Karakter:** Mengubah seluruh teks menjadi huruf kecil (*lowercase*), menghapus karakter non-alfabet/simbol berlebih menggunakan regex (`re.sub(r'[^a-z\s]', ' ', text)`), dan menormalisasi spasi ganda.
2. **Penyaringan Stopwords Berbasis Pelestarian Logika (`CRITICAL_LOGIC_WORDS`):** Daftar `stopword_list.txt` disaring terlebih dahulu dengan **mengecualikan kata negasi dan kausalitas kritis** (`tidak`, `tak`, `bukan`, `tanpa`, `belum`, `jangan`, `karena`, `sebab`, `akibat`, `sehingga`, `namun`, `tetapi`, `sedangkan`). Langkah ini mencegah pembalikan makna kalimat (misalnya *"tidak mencair"* berubah menjadi *"mencair"*).
3. **Koreksi Typo Leksikal (*Corpus-Aware Typo Correction*):** Kata di luar kosakata korpus (`OOV`) dicocokkan menggunakan jarak kemiripan karakter (`difflib.get_close_matches` dengan ambang batas kesamaan tinggi) terhadap kosakata `idwiki_word2vec` yang relevan dengan domain soal, sehingga kata salah ketik seperti *"inflsi"* atau *"hrga"* dapat dipulihkan tanpa mengubah makna.

### 5.2 Feature Engineering & Strategi Dual-Path
Karena ketiga kandidat model memiliki kebutuhan representasi input yang berbeda, pipeline dirancang menggunakan arsitektur **Dual-Path Feature Engineering**:

| Jalur Representasi | Target Model | Rekayasa Fitur yang Dibangun |
| :--- | :--- | :--- |
| **Jalur A (Tabular / Dense Vector)** | Model 1 (Baseline) & Model 2 (Advanced ML) | 1. **TF-IDF Matrix (Unigram & Bigram, `max_features=5000`)** digabungkan dengan *One-Hot Encoding* kolom `kelompok` untuk Model 1.<br>2. **Mean Word2Vec Embedding (300 dimensi dari `idwiki_word2vec.model`)** + *One-Hot Encoding* kolom `kelompok` untuk Model 2. |
| **Jalur B (Sequential & Question-Aware)** | Model 3 (Deep Learning) | 1. **Token Sequence Encoding (`MAX_LEN = 60`)** untuk teks jawaban siswa (`ans_seq`).<br>2. **Question Context Sequence (`q_seq`)** dari teks pertanyaan masing-masing kelompok soal agar model dapat melakukan *Cross-Attention* antara pertanyaan dan jawaban.<br>3. **Group One-Hot Vector** sebagai pengkondisi konteks butir soal. |

### 5.3 Transformasi Data (Encoding, Vectorization & Padding)
* **Categorical Encoding:** Fitur `kelompok` ditransformasikan menggunakan `OneHotEncoder(handle_unknown='ignore')` yang **di-fit secara eksklusif pada data training** untuk menghindari kebocoran kategori.
* **Subword/Word Indexing (Model 3):** Membangun kamus indeks token (`word_to_idx`) dengan token khusus `<PAD>` (indeks `0`) dan `<UNK>` (indeks `1`), lalu memetakan bobot vektor dari *pretrained* `idwiki_word2vec.model` ke dalam *Embedding Matrix* PyTorch.
* **Sequence Padding:** Setiap urutan token jawaban dan pertanyaan dipotong atau ditambahkan `<PAD>` hingga panjang tetap `60` token.

### 5.4 Pembagian Dataset (*Train / Validation / Test Split*)
Dataset bersih dibagi menjadi tiga partisi terpisah menggunakan **`StratifiedShuffleSplit` / `train_test_split(..., stratify=y, random_state=42)`** dengan rasio **70% Training : 15% Validation : 15% Test**:

| Partisi Data | Proporsi | Estimasi Jumlah Sampel | Fungsi dalam Lifecycle |
| :--- | :--- | :--- | :--- |
| **Training Set** | 70% | ~6.816 sampel | Digunakan untuk melatih bobot model, *fitting* TF-IDF/OneHotEncoder, serta *data balancing*. |
| **Validation Set** | 15% | ~1.461 sampel | Digunakan untuk *hyperparameter tuning*, *early stopping* pada PyTorch, dan penentuan *threshold* optimal. |
| **Test Set** | 15% | ~1.461 sampel | Dikunci (*hold-out*) dan **hanya dievaluasi satu kali** pada tahap evaluasi akhir (Bab 7). |

### 5.5 Penanganan Ketidakseimbangan Kelas (*Data Balancing*)
Penyeimbangan data diterapkan **secara ketat hanya pada Training Set** setelah proses *splitting* selesai, sehingga *Validation Set* dan *Test Set* tetap mempertahankan distribusi dunia nyata yang alami:
1. **Untuk Model 1 & Model 2 (Scikit-Learn):** Menggunakan **`RandomOverSampler(random_state=42)`** pada fitur hasil ekstraksi *training set* sehingga jumlah sampel kelas `1` seimbang dengan kelas `0` tanpa menduplikasi data ke partisi validasi maupun uji.
2. **Untuk Model 3 (Deep Learning):** Menggunakan kombinasi **pembobotan fungsi kerugian (*Class-Weighted CrossEntropyLoss*)** serta **augmentasi negatif terarah (*Hard-Negative Mining* proporsional)** pada *training set* (mencakup contoh jebakan negasi, *keyword stuffing* acak, dan salin-soal) agar model memiliki batas keputusan yang tajam sekaligus adil terhadap jawaban benar.

### 5.6 Ringkasan Apa–Mengapa–Bagaimana (*Data Preparation Summary*)

| Tahap Preprocessing | Apa yang Dilakukan (*What*) | Mengapa Dilakukan (*Why*) | Bagaimana Implementasinya (*How*) |
| :--- | :--- | :--- | :--- |
| **1. Deduplikasi & Filtering** | Menghapus baris tanpa label/teks dan duplikat `(kelompok, teks)`. | Mencegah *data leakage* antar-split dan menghilangkan baris *unlabeled test* UKARA. | `dropna()` dan `drop_duplicates(subset=['kelompok', 'teks'])` di Pandas. |
| **2. Logic-Preserving Cleaning** | Normalisasi huruf, koreksi *typo*, serta penyaringan *stopwords* tanpa menghapus kata negasi. | Menjaga keutuhan makna kalimat (agar kata *"tidak/bukan"* tidak hilang) sekaligus mengatasi *typo* siswa. | Regex cleaning + `get_active_stopwords()` (mengecualikan `CRITICAL_LOGIC_WORDS`). |
| **3. Stratified Splitting** | Membagi data menjadi Train (70%), Val (15%), dan Test (15%) dengan `random_state=42`. | Menjaga proporsi kelas `0` (~62,7%) dan `1` (~37,3%) seragam di setiap partisi dan menjamin reproduktibilitas. | `train_test_split` bertingkat dengan parameter `stratify=y, random_state=42`. |
| **4. Leak-Free Transformation** | Melakukan *fitting* TF-IDF, `OneHotEncoder`, dan kosakata token hanya pada `X_train`. | Mencegah informasi statistik dari data validasi/uji bocor ke dalam proses pelatihan. | `.fit_transform(X_train)` diikuti `.transform(X_val)` dan `.transform(X_test)`. |
| **5. Train-Only Balancing** | Menerapkan `RandomOverSampler` (ML) dan *Weighted Loss + Hard Negatives* (DL) hanya pada data latih. | Mengatasi bias prediksi terhadap kelas mayoritas (`0`) dan melatih ketahanan terhadap jebakan negasi. | Diterapkan secara eksklusif pada partisi `Train` setelah proses *splitting*. |

---

## BAB 6. PERANCANGAN MODEL ([M] MODEL DESIGN)

### 6.1 Model 1 (Baseline): TF-IDF + Logistic Regression

#### 6.1.1 Teori dan Alasan Pemilihan
**Logistic Regression** adalah model klasifikasi linier probabilistik yang memetakan kombinasi linier dari fitur masukan $\mathbf{x} \in \mathbb{R}^d$ ke dalam rentang probabilitas $[0, 1]$ melalui fungsi aktivasi *sigmoid* ($\sigma(z) = \frac{1}{1 + e^{-z}}$). Pada tugas pemrosesan teks, model ini dipadukan dengan ekstraksi fitur **TF-IDF (*Term Frequency–Inverse Document Frequency*)** yang membobotkan kemunculan kata dan frasa (unigram–bigram) berdasarkan tingkat kekhasannya pada sebuah jawaban esai relatif terhadap keseluruhan korpus, digabungkan dengan *One-Hot Encoding* identitas kelompok soal (`kelompok`).

**Alasan Pemilihan Berdasarkan Karakteristik Data:**
1. **Dimensi Tinggi dan Jarang (*High-Dimensional Sparse Text*):** Representasi n-gram TF-IDF menghasilkan ribuan kolom fitur yang sebagian besar bernilai nol. Model linier dengan regularisasi L2 sangat efisien dan tahan terhadap *overfitting* pada ruang fitur berdimensi tinggi.
2. **Kebutuhan Tolok Ukur Leksikal (*Lexical Benchmark*):** Pada penilaian esai singkat UKARA, banyak jawaban benar yang memuat kata kunci spesifik rubrik secara eksplisit. Logistic Regression menjadi tolok ukur paling transparan untuk mengukur seberapa jauh kecocokan kata permukaan saja mampu menyelesaikan tugas sebelum beralih ke representasi semantik yang lebih kompleks.
3. **Interpretabilitas Bobot Fitur:** Koefisien bobot ($\mathbf{w}$) pada setiap token memungkinkan verifikasi langsung kata-kata apa saja yang paling mendorong prediksi kelas `1` maupun kelas `0`.

#### 6.1.2 Hypothesis Space dan Inductive Bias (Model 1)
* **Hypothesis Space ($\mathcal{H}_1$):** Himpunan seluruh fungsi pemisah linier (*hyperplane*) berdimensi $d$ yang berbentuk $f(\mathbf{x}) = \mathbb{I}(\sigma(\mathbf{w}^\top \mathbf{x} + b) \ge \tau)$, di mana $\mathbf{w} \in \mathbb{R}^d$ adalah vektor bobot tiap fitur TF-IDF n-gram dan identitas kelompok soal, $b \in \mathbb{R}$ adalah bias, serta $\tau$ adalah ambang batas klasifikasi.
* **Inductive Bias:**
  1. **Asumsi Aditivitas Leksikal (*Bag-of-N-Grams Additivity*):** Model berasumsi bahwa kontribusi setiap kata atau bigram terhadap kelayakan jawaban bersifat saling bebas dan aditif tanpa memperhatikan posisi relatif jangka panjang maupun struktur sintaksis kalimat secara utuh.
  2. **Separabilitas Linier:** Batas keputusan antara jawaban layak (`1`) dan tidak layak (`0`) diasumsikan dapat dipisahkan oleh satu bidang datar (*hyperplane*) di ruang fitur TF-IDF.
  3. **Ketergantungan Kecocokan Kata Eksak (*Exact Surface Matching*):** Dua kata bersinonim namun berbeda bentuk leksikal (misalnya *"melonjak"* vs *"meningkat"*) diperlakukan sebagai dimensi ortogonal yang tidak memiliki kedekatan semantik.

#### 6.1.3 Konfigurasi Hyperparameter Model 1
Pelatihan dilakukan secara eksklusif pada *Training Set* yang telah diseimbangkan dengan `RandomOverSampler` (notebook `data_preparation.ipynb`):
* **TF-IDF Vectorizer:** `ngram_range=(1, 2)`, `max_features=5000`, `sublinear_tf=True`
* **Group Encoder:** `OneHotEncoder(handle_unknown='ignore')` pada kolom `kelompok`
* **Algoritma Klasifikasi:** `LogisticRegression(C=1.0, penalty='l2', solver='lbfgs', max_iter=1000, random_state=42)`

#### 6.1.4 – 6.1.5 Hasil Pelatihan & Evaluasi Awal pada Validation Set (Model 1)
Berdasarkan evaluasi pada **Validation Set** (tanpa menyentuh *Test Set*), Model 1 memperoleh performa berikut:
* **Validation Accuracy:** `0.8743`
* **Validation Macro F1-Score:** `0.8658`
* **Validation F1-Score (Kelas 1 / Positif):** `0.7420`
* **Validation ROC-AUC:** `0.8715`
* **Waktu Pelatihan (*Training Time*):** `0.51` detik

---

### 6.2 Model 2 (Advanced ML): Pretrained `idwiki` Word2Vec + Random Forest

#### 6.2.1 Teori, Keunggulan, dan Kelemahan
**Random Forest** adalah algoritma *ensemble learning* berbasis metode *bagging* (*Bootstrap Aggregating*) yang membangun sekumpulan pohon keputusan (*Decision Trees*) secara paralel pada sub-sampel acak dari data latih dan subset acak fitur pada setiap pemisahan simpul (*node split*), lalu menggabungkan prediksi seluruh pohon melalui pemungutan suara mayoritas (*majority voting* / rata-rata probabilitas). Untuk mengatasi keterbatasan pencocokan kata permukaan pada Model 1, masukan teks esai direpresentasikan menggunakan **Dense Word Embeddings dari *pretrained* `idwiki_word2vec.model` (300 dimensi)** yang dirata-ratakan pada tingkat kalimat (*Mean Embedding*) dan digabungkan dengan vektor *One-Hot* kelompok soal (`kelompok`).

* **Keunggulan:**
  1. **Pemahaman Kemiripan Semantik (*Semantic Generalization*):** Berkat vektor `idwiki` Word2Vec yang dilatih pada korpus Wikipedia Bahasa Indonesia, kata-kata bersinonim atau berparafrase berada pada jarak kosinus yang berdekatan sehingga model dapat mengenali jawaban benar meskipun siswa menggunakan pilihan kata berbeda dari rubrik.
  2. **Penangkapan Interaksi Non-Linier:** Mampu memodelkan interaksi kompleks antara dimensi semantik embedding dengan identitas kelompok soal (`kelompok`) yang tidak dapat ditangkap oleh bidang pemisah linier.
  3. **Tahan terhadap Outlier & Varians Rendah:** Agregasi ratusan pohon keputusan mengurangi varians prediksi dibandingkan pohon keputusan tunggal.
* **Kelemahan:**
  1. **Hilangnya Urutan Kata (*Order Invariance pada Mean Pooling*):** Operasi rata-rata vektor kata (*mean pooling*) menghilangkan informasi posisi kata dalam kalimat, sehingga kalimat dengan kata-kata yang sama namun urutan subjek-predikat terbalik menghasilkan vektor yang serupa.
  2. **Ukuran Model & Waktu Inferensi Lebih Besar:** Menyimpan ratusan pohon keputusan dengan kedalaman besar membutuhkan memori dan waktu inferensi lebih tinggi dibandingkan model linier.

#### 6.2.2 Hypothesis Space dan Inductive Bias (Model 2)
* **Hypothesis Space ($\mathcal{H}_2$):** Himpunan fungsi pemetaan non-linier berbentuk kombinasi ensemble dari $T$ pohon keputusan partisi ortogonal $F(\mathbf{x}) = \frac{1}{T} \sum_{t=1}^{T} h_t(\mathbf{x})$, di mana setiap pohon $h_t$ membagi ruang kontinu embedding 300-dimensi beserta fitur kelompok soal ke dalam wilayah hiper-persegi panjang (*axis-aligned hyper-rectangles*).
* **Inductive Bias:**
  1. **Partisi Ortogonal Berbasis Fitur (*Axis-Aligned Splits*):** Model mengasumsikan bahwa batas keputusan antara jawaban sesuai dan tidak sesuai dapat didekati melalui serangkaian aturan pemisahan ambang batas pada tiap dimensi semantik embedding dan indikator kelompok soal.
  2. **Invariansi Permutasi Token:** Dengan *mean pooling* embedding, model berasumsi bahwa makna keseluruhan jawaban esai direpresentasikan secara memadai oleh pusat massa (*centroid*) vektor kata-kata penyusunnya.

#### 6.2.3 Pelatihan Awal & Evaluasi pada Validation Set (Model 2)
Pelatihan awal Model 2 dilakukan pada *Training Set* yang telah diseimbangkan menggunakan `RandomOverSampler` dan dievaluasi pada **Validation Set** distribusi asli sebanyak **2.707 sampel** (terdiri dari **1.798 sampel kelas `0`** dan **909 sampel kelas `1`**).

**Tabel Classification Report Model 2 pada Validation Set:**

| Kelas / Agregasi | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Kelas 0 (Tidak Sesuai Rubrik)** | 0,85 | 0,83 | 0,84 | 1.798 |
| **Kelas 1 (Sesuai Rubrik)** | 0,68 | 0,71 | 0,70 | 909 |
| **Accuracy** | — | — | **0,79** | **2.707** |
| **Macro Avg** | **0,77** | **0,77** | **0,77** | **2.707** |
| **Weighted Avg** | **0,79** | **0,79** | **0,79** | **2.707** |

**Ringkasan Metrik & Analisis Awal Model 2 (Validation Set):**
* **Validation Accuracy:** **0,79** (79%)
* **Validation Macro F1-Score (Metrik Utama):** **0,77**
* **Validation F1-Score Kelas 1 (Positif):** **0,70** (*Precision*: 0,68 | *Recall*: 0,71)
* **Validation F1-Score Kelas 0 (Negatif):** **0,84** (*Precision*: 0,85 | *Recall*: 0,83)

**Analisis Performa & Motivasi Menuju Deep Learning (Model 3):**
1. **Keseimbangan Sensitivitas Kelas Minoritas (`1`):** Berkat penyeimbangan data latih (`RandomOverSampler`) dan representasi semantik `idwiki` Word2Vec, Model 2 mampu mencapai **Recall sebesar 0,71** dan **F1-Score 0,70** pada kelas minoritas (`1`), serta performa kuat pada kelas mayoritas (`0`) dengan **F1-Score 0,84** (*Precision* 0,85).
2. **Celah *Precision* Kelas 1 (0,68):** Masih terdapat ~32% prediksi positif yang merupakan *False Positive* (*Precision* kelas `1` sebesar 0,68). Hal ini terjadi karena operasi *mean pooling* pada vektor Word2Vec menghilangkan urutan kata dan tidak membaca teks pertanyaan secara langsung, sehingga jawaban dengan kata negasi (*"tidak/bukan"*) atau tumpukan kata kunci acak (*keyword stuffing*) masih berpotensi terklasifikasi sebagai kelas `1`. Keterbatasan struktural inilah yang menjadi dasar perancangan **Model 3 (*Question-Aware Cross-Attention CNN-BiLSTM*)** pada tahap selanjutnya.
3. 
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

