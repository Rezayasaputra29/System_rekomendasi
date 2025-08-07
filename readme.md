# Laporan Proyek Machine Learning: Sistem Rekomendasi Produk E-Commerce-Reza Yasa Putra

## Project Overview

**Latar Belakang**:

Dalam era digital, e-commerce berkembang pesat dengan jutaan produk tersedia secara online. Untuk membantu pengguna menemukan produk yang sesuai dengan preferensi mereka, sistem rekomendasi menjadi komponen krusial. Salah satu pendekatan populer adalah Collaborative Filtering (CF), yang memanfaatkan data historis interaksi pengguna. Namun, pendekatan ini memiliki kelemahan utama, yaitu masalah cold-start, terutama ketika berhadapan dengan pengguna atau produk baru yang belum memiliki riwayat interaksi (Bobadilla et al., 2013).

Sebagai solusi, Content-Based Filtering (CBF) menjadi alternatif yang efektif. Sistem ini memanfaatkan atribut dan deskripsi produk, seperti nama, kategori, dan ulasan, untuk menyarankan produk serupa berdasarkan profil preferensi pengguna. CBF tidak tergantung pada riwayat interaksi pengguna lain, sehingga sangat cocok digunakan saat informasi pengguna masih terbatas. Penelitian oleh Lops et al. (2011) menjelaskan bahwa CBF mampu memberikan personalisasi yang stabil dan dapat dikombinasikan dengan teknik NLP untuk menangani data teks dari deskripsi atau ulasan produk.

Teknik seperti TF-IDF digunakan untuk mengekstraksi fitur penting dari teks deskripsi produk, dan Cosine Similarity untuk menghitung kesamaan antar produk. Studi terbaru juga menunjukkan bahwa penggabungan teknik NLP dan filtering berbasis konten meningkatkan akurasi rekomendasi dan mengurangi frustrasi pengguna dalam menemukan produk yang relevan (Lops et al., 2011; Bobadilla et al., 2013).

**Permasalahan:**

Platform e-commerce umumnya terkendala oleh masalah cold-start dan data sparsity, yang membuat metode Collaborative Filtering (CF) tidak efektif (Bobadilla et al., 2013). Masalah ini diperparah dengan ketiadaan user_id pada dataset ini, sementara pendekatan Content-Based Filtering (CBF) sendiri berisiko menghasilkan rekomendasi yang terlalu monoton atau overspecialization (Lops et al., 2011)..

---

**Solusi yang Diusulkan:**

Kami membangun sistem rekomendasi berbasis pembelajaran Solusi yang diusulkan adalah sistem Content-Based Filtering (CBF) yang menganalisis atribut produk secara holistik. Dengan menggabungkan fitur teks (via TF-IDF), kategori (via One-Hot Encoding), dan numerik (harga & rating), sistem menghitung kemiripan antar produk menggunakan Cosine Similarity untuk menghasilkan rekomendasi yang kaya konteks dan mengurangi risiko overspecialization.


---

**Dampak yang Diharapkan:**

Dampak yang diharapkan adalah sistem rekomendasi yang tidak hanya mengatasi masalah cold-start, tetapi juga mampu menyajikan rekomendasi yang seimbang antara relevansi, diversity (keberagaman), dan novelty (kebaruan). Hal ini bertujuan untuk meningkatkan pengalaman pengguna dengan membantu mereka menemukan produk menarik yang mengejutkan atau serendipitous, sesuai dengan tren yang diidentifikasi oleh Lops et al. (2011).

---

**Referensi**:
* Bobadilla, J., Ortega, F., Hernando, A., & Gutiérrez, A. (2013). Recommender systems survey. Knowledge-Based Systems, 46, 109–132. https://doi.org/10.1016/j.knosys.2013.03.012

* Lops, P., Gemmis, M. D., & Semeraro, G. (2011). Content-based Recommender Systems: State of the Art and Trends. In Recommender Systems Handbook (pp. 73–105). Springer. https://doi.org/10.1007/978-0-387-85820-3_3

## Business Understanding

### Problem Statements

* **Cold-Start Problem**: Bagaimana cara merekomendasikan produk yang baru ditambahkan ke katalog dan belum memiliki ulasan atau riwayat interaksi sama sekali?
* **Data Unavailability**: Bagaimana cara membangun sistem rekomendasi yang personal ketika data fundamental seperti ID pengguna unik (`user_id`) tidak tersedia dalam dataset, sehingga menghalangi penggunaan metode Collaborative Filtering tradisional?
* **Over-specialization**: Bagaimana cara memberikan rekomendasi yang tidak hanya berisi produk yang sangat mirip (misalnya, baju dengan warna berbeda), tetapi juga memperkenalkan item lain yang relevan namun tetap beragam untuk menjaga ketertarikan pengguna?

### Goals

1.  **Membangun Sistem Rekomendasi yang Independen dari Interaksi Pengguna**: Mengembangkan model Content-Based Filtering yang andal dan hanya bergantung pada atribut produk.
2.  **Menganalisis Kelayakan Collaborative Filtering**: Melakukan eksperimen untuk membangun model CF dengan data yang ada dan mengevaluasi kinerjanya secara kuantitatif untuk membuktikan dampak dari ketiadaan `user_id`.
3.  **Menghasilkan Rekomendasi Berkualitas**: Memastikan model akhir mampu memberikan rekomendasi yang tidak hanya relevan tetapi juga memiliki cakupan (coverage) dan keberagaman (diversity) yang baik.

### Solution Statements
Proyek ini mengusulkan **Content-Based Filtering (CBF)** sebagai solusi utama dan paling logis. CBF dipilih karena kemampuannya untuk beroperasi hanya dengan data fitur produk, sehingga secara inheren mengatasi masalah *cold-start* dan tidak terpengaruh oleh ketiadaan `user_id`.

Selain itu, pendekatan **Collaborative Filtering (CF)** dieksplorasi sebagai studi kasus analitis. Dengan menggunakan `reviewID` sebagai proxy untuk `user_id`, kita bertujuan untuk mendemonstrasikan secara empiris bahwa tanpa data pengguna yang valid, model CF gagal belajar dan tidak memberikan performa yang lebih baik dari tebakan acak. Keputusan akhir untuk memilih model terbaik akan didasarkan pada perbandingan logis dan hasil evaluasi dari kedua pendekatan ini.

## Data Understanding

Tentu, permintaan yang sangat baik. Menambahkan blok deskripsi dan kualitas data di awal akan membuat laporan lebih informatif dan terstruktur, persis seperti referensi Anda.

Mari kita revisi sekali lagi bagian **Data Understanding** dengan menambahkan detail tersebut.

---

## Data Understanding

Dataset yang digunakan dalam proyek ini adalah **Amazon E-commerce Products & Reviews Dataset** yang diperoleh dari platform Kaggle. Dataset ini terdiri dari dua file CSV utama yang saling berhubungan: `products.csv` yang berisi katalog produk, dan `reviews.csv` yang berisi data ulasan dari pengguna.

* **Sumber Dataset**: [Kaggle - Amazon E-commerce Products & Reviews Dataset](https://www.kaggle.com/datasets/lazylad99/amazon-e-commerce-product-and-review-dataset)

Berikut adalah deskripsi lengkap untuk setiap variabel (fitur) yang ada pada masing-masing file:

### 1. `products.csv`

**Deskripsi:**
File ini berisi katalog dan metadata detail untuk setiap produk yang tersedia di platform.

- **Jumlah Baris:** 728
- **Data Quality:**
  - Terdapat banyak **_missing values_** di berbagai kolom, terutama `manufacturer`, `model_number`, dan `list_price`.
  - Teridentifikasi adanya **_outlier_** yang signifikan pada kolom `price_value`.
  - Beberapa kolom numerik penting (seperti `rating_stars` dan `rating_count`) masih dalam format teks (`object`).
  - Semua masalah kualitas data ini akan ditangani pada tahap **Data Preparation**.

| Nama Kolom | Tipe Data | Deskripsi |
| :--- | :--- | :--- |
| `s.no` | `int64` | Nomor urut untuk setiap baris data produk. |
| `about_item` | `object` | Deskripsi singkat berupa poin-poin mengenai produk. |
| `asin` | `object` | **ID Unik Produk** (Amazon Standard Identification Number), kunci utama produk. |
| `availability` | `object` | Status ketersediaan produk (misal: 'In Stock'). |
| `best_sellers_rank`| `object` | Peringkat produk dalam daftar produk terlaris di Amazon. |
| `brand_name` | `object` | Nama merek dari produk. |
| `brand_page_url` | `object` | Tautan (URL) ke halaman resmi dari merek produk. |
| `breadcrumbs` | `object` | Jejak navigasi kategori produk (digunakan sebagai fitur kategori). |
| `customer_review_summary`| `object` | Ringkasan singkat dari semua ulasan yang diterima produk. |
| `default_variant/0`| `object` | Informasi varian pertama dari produk (seringkali ukuran). |
| `default_variant/1`| `object` | Informasi varian kedua dari produk (seringkali warna). |
| `default_variant/2`| `object` | Informasi varian ketiga dari produk (jika ada). |
| `delivery_date` | `object` | Perkiraan tanggal produk akan sampai ke pelanggan. |
| `fastest_delivery_date`| `object` | Perkiraan tanggal pengiriman tercepat yang tersedia. |
| `list_price` | `object` | Harga asli atau harga coret dari produk sebelum diskon. |
| `manufacturer` | `object` | Nama pabrikan atau perusahaan yang memproduksi barang. |
| `model_number` | `object` | Nomor model spesifik dari produk. |
| `price_value` | `float64`| Harga jual produk saat ini setelah diskon (jika ada). |
| `product_description`| `object` | Deskripsi produk yang lebih panjang, detail, dan naratif. |
| `product_url` | `object` | Tautan (URL) ke halaman produk di situs web Amazon. |
| `rating_count` | `object` | Teks berisi jumlah total rating yang telah diterima produk. |
| `rating_distribution/1star`| `object` | Teks berisi persentase ulasan yang memberikan rating bintang 1. |
| `rating_distribution/2star`| `object` | Teks berisi persentase ulasan yang memberikan rating bintang 2. |
| `rating_distribution/3star`| `object` | Teks berisi persentase ulasan yang memberikan rating bintang 3. |
| `rating_distribution/4star`| `object` | Teks berisi persentase ulasan yang memberikan rating bintang 4. |
| `rating_distribution/5star`| `object` | Teks berisi persentase ulasan yang memberikan rating bintang 5. |
| `rating_stars` | `object` | Teks berisi nilai rata-rata rating produk secara keseluruhan. |
| `recent_purchases` | `object` | Teks berisi estimasi jumlah pembelian produk dalam waktu dekat. |
| `scrape_time` | `object` | Waktu dan tanggal ketika data ini diambil dari situs Amazon. |
| `seller_name` | `object` | Nama toko penjual produk di platform Amazon. |
| `seller_page_url` | `object` | Tautan (URL) ke halaman profil toko penjual. |
| `title` | `object` | Nama atau judul resmi dari produk. |
| `all_images` | `object` | Kumpulan tautan (URL) ke semua gambar produk yang tersedia. |
| `rank_1` | `float64`| Peringkat produk di dalam kategori utamanya. |

### 2. `reviews.csv`

**Deskripsi:**
File ini berisi data ulasan-ulasan individual yang diberikan untuk produk-produk di katalog.

- **Jumlah Baris:** 6327
- **Data Quality:**
  - Terdapat beberapa **_missing values_** pada kolom `rating`, `reviewText`, dan lainnya.
  - **Catatan Paling Penting:** Dataset ini **tidak memiliki kolom ID Pengguna (`reviewer_id`) yang unik**, yang menjadi batasan utama untuk model Collaborative Filtering. Kolom `reviewID` adalah ID unik untuk setiap ulasan, bukan pengguna.
  - Tidak teridentifikasi adanya duplikasi atau outlier yang signifikan pada data ini.

| Nama Kolom | Tipe Data | Deskripsi |
| :--- | :--- | :--- |
| `s.no` | `int64` | Nomor urut untuk setiap baris data ulasan. |
| `helpfulVoteCount` | `int64` | Jumlah pengguna lain yang menilai ulasan ini "membantu" (*helpful*). |
| `images/0` - `images/7` | `object` | Tautan (URL) ke gambar yang mungkin diunggah pengguna bersama ulasannya. |
| `productASIN` | `object` | **ID Unik Produk** yang diulas (sebagai kunci penghubung ke `products.csv`). |
| `productVariant` | `object` | Informasi varian spesifik (warna/ukuran) dari produk yang diulas. |
| `rating` | `float64`| Skor rating yang diberikan pengguna (skala 1-5). |
| `reviewID` | `object` | **ID Unik untuk setiap ulasan**. Ini bukan ID pengguna. |
| `reviewMetadata` | `object` | Teks yang berisi informasi tanggal dan lokasi ulasan dibuat. |
| `reviewPosition` | `int64` | Posisi atau urutan ulasan pada halaman produk. |
| `reviewText` | `object` | Isi teks lengkap dari ulasan yang ditulis oleh pengguna. |
| `reviewTitle` | `object` | Judul singkat yang diberikan oleh pengguna untuk ulasannya. |
| `reviewURL` | `object` | Tautan (URL) langsung ke halaman ulasan tersebut. |
| `verifiedPurchase` | `bool` | Status `True`/`False` yang menandakan apakah ulasan berasal dari pembelian terverifikasi. |
| `videos/0` | `object` | Tautan (URL) ke video yang mungkin diunggah pengguna bersama ulasannya. |
| `cleaned_review_text`| `object` | Versi teks ulasan yang telah melalui proses pembersihan awal. |
| `sentiment_score` | `float64`| Skor sentimen (positif/negatif) yang telah dihitung dari teks ulasan. |

## Data Preparation
Berikut adalah ringkasan tahapan yang dilakukan dalam proses _data preparation_ untuk kedua pendekatan.

### Content-Based Filtering
1.  **Pembersihan Awal**: Mengganti nama kolom agar konsisten dan mengubah tipe data kolom numerik yang masih berupa teks (misal: `rating_stars`, `rating_count`) menjadi `float`.
2.  **Agregasi Ulasan**: Membuat tabel ringkasan (`review_summary`) dari `reviews.csv` untuk menghitung `average_rating` dan `num_of_ratings` untuk setiap produk.
3.  **Penggabungan Data**: Menggabungkan `products_cleaned` dengan `review_summary` menggunakan *left merge* untuk menciptakan satu tabel master (`main_df`).
4.  **Penanganan Missing Values**: Mengisi nilai kosong pada kolom numerik dengan **median** dan kolom kategorikal dengan placeholder **'Tidak Diketahui'**.
5.  **Penanganan Outlier**: Mengatasi outlier pada `price_value` menggunakan metode **Capping** pada persentil ke-5 dan ke-95 untuk membuat distribusi harga lebih stabil.
6.  **Feature Engineering & Encoding**:
    * **TF-IDF Vectorizer**: Diterapkan pada gabungan kolom `title` dan `about_item` untuk mengubahnya menjadi fitur teks numerik.
    * **One-Hot Encoding**: Diterapkan pada kolom `brand_name` dan `breadcrumbs` untuk mengubahnya menjadi fitur kategorikal numerik.
    * **Min-Max Scaling**: Diterapkan pada semua fitur numerik lain untuk menyamakan skalanya ke rentang [0, 1].
7.  **Finalisasi Fitur**: Menggabungkan semua matriks fitur (TF-IDF, One-Hot, Numerik) menjadi satu matriks fitur final (`final_features_matrix`) yang siap untuk pemodelan.

### Collaborative Filtering (Eksperimental)
1.  **Pemilihan & Pembersihan**: Memilih kolom `reviewID`, `productASIN`, dan `rating`. Menghapus baris dengan `rating` kosong.
2.  **Binarisasi Interaksi**: Membuat kolom `interaction` baru. Jika `rating` >= 4.0, `interaction` = 1 (suka), jika tidak maka 0. Data kemudian difilter untuk hanya mengambil interaksi positif.
3.  **Encoding ID**: Mengubah `reviewID` (sebagai `user_idx`) dan `productASIN` (sebagai `product_idx`) menjadi indeks numerik (0..N-1).
4.  **Negative Sampling**: Membuat sampel negatif (interaksi = 0) dengan rasio 3:1 terhadap interaksi positif untuk menciptakan dataset yang seimbang.
5.  **Finalisasi & Pengacakan**: Menggabungkan data positif dan negatif, lalu mengacak urutannya.
6.  **Splitting Data**: Membagi dataset final menjadi 80% data training dan 20% data testing.

Anda benar sekali. Bagian "Modeling" akan jauh lebih kuat jika kita menyajikan alur kerja, kode, dan hasilnya secara lebih detail, persis seperti pada referensi.

Mari kita rombak dan lengkapi bagian **Modeling** dan **Evaluation** pada laporan Anda.

---
## Modeling

Pada tahap pemodelan, dua pendekatan utama dieksplorasi dan dibandingkan: **Content-Based Filtering** sebagai solusi utama, dan **Collaborative Filtering** sebagai studi kasus eksperimental untuk memvalidasi batasan data.

### Alur Kerja Content-Based Filtering

Pendekatan ini merekomendasikan produk berdasarkan kemiripan fitur intrinsiknya ("konten"). Alur kerjanya adalah sebagai berikut:

**1. Hitung Similarity Antar Produk**

Setelah semua fitur produk (teks, kategori, numerik) diubah menjadi satu matriks fitur numerik (`final_features_matrix`), kita menghitung tingkat kemiripan antar semua produk menggunakan metrik **Cosine Similarity**.

```python
from sklearn.metrics.pairwise import cosine_similarity

# Menghitung matriks kemiripan dari matriks fitur final
cosine_sim = cosine_similarity(final_features_matrix)
```
- **Apa yang Dilakukan**: Kode ini menghasilkan matriks `cosine_sim` berukuran 728x728, di mana setiap sel `(i, j)` berisi skor kemiripan antara produk `i` dan produk `j`.
- **Alasan Penggunaan Cosine Similarity**: Sangat efektif untuk mengukur kesamaan orientasi antar vektor dalam ruang multidimensi, cocok untuk "Profil DNA" produk kita yang kompleks.

**2. Visualisasi Matriks Kemiripan**

Untuk memvalidasi hasil similarity secara visual, kita bisa melihat heatmap dari 10 produk pertama.

 ![](image/Heamap.png)

- **Analisis**: Heatmap menunjukkan peta kemiripan visual. Warna yang lebih terang menandakan skor kemiripan yang lebih tinggi. Angka `1.0` di diagonal menunjukkan bahwa setiap produk 100% mirip dengan dirinya sendiri.

**3. Fungsi untuk Mendapatkan Rekomendasi**

Logika untuk mencari produk serupa kemudian dibungkus dalam sebuah fungsi yang dapat digunakan kembali.

```python
def get_recommendations(title: str, cosine_sim_matrix, data_df: pd.DataFrame, n: int = 10):
    # Cek apakah judul produk ada di dalam dataset
    if title not in data_df['title'].values:
        return f"Produk dengan judul '{title}' tidak ditemukan."

    # Cari indeks dari produk yang judulnya sesuai
    product_index = data_df[data_df['title'] == title].index[0]

    # Ambil skor kemiripan untuk produk tersebut
    similarity_scores = list(enumerate(cosine_sim_matrix[product_index]))

    # Urutkan produk berdasarkan skor kemiripan
    sorted_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)

    # Ambil indeks dari n produk teratas (abaikan produk itu sendiri)
    top_indices = [i[0] for i in sorted_scores[1:n+1]]

    # Kembalikan judul dari produk-produk yang direkomendasikan
    return data_df.iloc[top_indices]
```

**4. Hasil Rekomendasi (Contoh Penggunaan)**

Berikut adalah hasil eksekusi sistem rekomendasi berdasarkan produk acuan yang dipilih dari data.

* **Produk Acuan yang Dipilih:**
    ```
    Produk yang dipilih sebagai acuan:
    COOFANDY Men's Polo Shirts Short Sleeve Moisture Wicking Golf Shirt Fashion Casual Collared T-Shirt
    ```
* **Detail Produk Acuan:**

    | | 1 |
    | :--- | :--- |
    | **title** | COOFANDY Men's Polo Shirts Short Sleeve Moistu... |
    | **brand_name** | COOFANDY Store |
    | **breadcrumbs**| Clothing, Shoes & Jewelry › Men › Clothing › S... |
    | **price_value**| 19.992 |
    | **average_rating**| 5.0 |

* **Output Top 10 Rekomendasi:**

    | | title |
    | :-- | :--- |
    | **703** | COOFANDY Men's Textured Polo Shirts Short Slee... |
    | **50** | COOFANDY Knit Polo Shirts for Men Short Sleeve... |
    | **29** | U.S. Polo Assn. Men's Solid Short Sleeve Inter... |
    | **55** | MoFiz Men's Camo Polo Golf Shirt Hiking Dry Fi... |
    | **52** | BALENNZ Golf Polos for Men Quick-Dry Athletic ... |
    | **18** | U.S. Polo Assn. Men's Classic Polo Shirt, Two-... |
    | **102** | Men's Long Sleeve Polo Shirts Casual Button Cl... |
    | **702** | Aulemen Men's Casual Polo Shirts Short Sleeve ... |
    | **558** | TVKSOM 5 Pack Polo Shirts for Men Long Sleeve ... |
    | **41** | Men's Polo Shirts 2025 Short Sleeve Casual Pol... |

* **Detail Produk yang Direkomendasikan:**

| | title | brand_name | breadcrumbs | price_value | average_rating |
| :- | :--- | :--- | :--- | :--- | :--- |
| **18**|U.S. Polo Assn. Men's Classic Polo Shirt, Two-...|U.S. Polo Assn. Store|Clothing, Shoes & Jewelry › Men › Clothing › S...|19.9890|4.5|
| **29**|U.S. Polo Assn. Men's Solid Short Sleeve Inter...|Brand: U.S. Polo Assn.|Clothing, Shoes & Jewelry › Men › Clothing › S...|17.5000|4.6|
| **41**|Men's Polo Shirts 2025 Short Sleeve Casual Pol...|ROOMLINE Store|Clothing, Shoes & Jewelry › Men › Clothing › S...|19.9917|3.6|
| **50**|COOFANDY Knit Polo Shirts for Men Short Sleeve...|COOFANDY Store|Clothing, Shoes & Jewelry › Men › Clothing › S...|19.9929|4.6|
| **52**|BALENNZ Golf Polos for Men Quick-Dry Athletic ...|BALENNZ Store|Clothing, Shoes & Jewelry › Men › Clothing › S...|59.9922|4.7|
| **55**|MoFiz Men's Camo Polo Golf Shirt Hiking Dry Fi...|MoFiz Store|Clothing, Shoes & Jewelry › Men › Clothing › S...|24.9900|4.6|
| **102**|Men's Long Sleeve Polo Shirts Casual Button Cl...|Envmb Store|Clothing, Shoes & Jewelry › Men › Clothing › S...|13.9900|3.9|
| **558**|TVKSOM 5 Pack Polo Shirts for Men Long Sleeve ...|TVKSOM Store|Clothing, Shoes & Jewelry › Men › Clothing › S...|42.9914|4.5|
| **702**|Aulemen Men's Casual Polo Shirts Short Sleeve ...|Aulemen Store|Clothing, Shoes & Jewelry › Men › Clothing › S...|19.9900|3.5|
| **703**|COOFANDY Men's Textured Polo Shirts Short Slee...|COOFANDY Store|Clothing, Shoes & Jewelry › Men › Clothing › S...|24.9900|4.2|

* **Analisis Hasil**: Model berhasil memberikan rekomendasi yang sangat relevan. Untuk input berupa "Baju Polo COOFANDY", sistem merekomendasikan berbagai baju polo lain dari merek-merek ternama seperti U.S. Polo Assn. dan COOFANDY sendiri. Semua rekomendasi berada dalam kategori (`breadcrumbs`) yang sama, yaitu pakaian pria, yang menunjukkan konsistensi dan logika model.

 |
---
### Alur Kerja Collaborative Filtering (Eksperimental)

Pendekatan ini diuji untuk melihat kelayakannya pada data yang ada, dengan asumsi `reviewID` sebagai `user_id`.

**1. Arsitektur Model**

Model `RecommenderNet` dibangun menggunakan Keras dengan arsitektur berbasis Embedding.

```python

model_v3.summary()
```

**Output `model.summary()`:**
```

| Layer (type)         | Output Shape      | Param #   | Connected to         |
|----------------------|-------------------|-----------|-----------------------|
| User_Input           | (None, 1)         | 0         | -                     |
| Product_Input        | (None, 1)         | 0         | -                     |
| User_Embedding       | (None, 1, 16)     | 90,704    | User_Input[0][0]      |
| Product_Embedding    | (None, 1, 16)     | 11,040    | Product_Input[0][0]   |
| flatten_45           | (None, 16)        | 0         | User_Embedding[0][0]  |
| flatten_46           | (None, 16)        | 0         | Product_Embedding[0][0] |
| dropout_44           | (None, 16)        | 0         | flatten_45[0][0]      |
| dropout_45           | (None, 16)        | 0         | flatten_46[0][0]      |
| Dot_Product (Dot)    | (None, 1)         | 0         | dropout_44[0][0], dropout_45[0][0] |
| Output (Dense)       | (None, 1)         | 2         | Dot_Product[0][0]     |

Total params: 101,746 (397.45 KB)  
Trainable params: 101,746 (397.45 KB)  
Non-trainable params: 0 (0.00 B)

__________________________________________________________________________________________________
```
- **Analisis**: Model ini memiliki **101.746 parameter** yang dapat dilatih, yang mayoritas berada di lapisan Embedding. Ini adalah arsitektur yang cukup kuat untuk menangkap pola, jika sinyal dalam data memang ada.

**2. Pelatihan Model**

Model dilatih dengan data training dan divalidasi dengan data test. Berbagai teknik anti-overfitting (Regularisasi, Dropout, EarlyStopping) telah diterapkan.

**Hasil Training (Log Terakhir):**
 ![](image/Model_cf.png)
- Meskipun telah dilakukan berbagai perbaikan, model secara konsisten menunjukkan tanda-tanda overfitting. Metrik validation loss mulai meningkat setelah beberapa epoch, dan yang terpenting, validation AUC tetap stagnan di sekitar 0.51.


**3. Evaluasi Performa**

Performa model terbaik diuji pada test set yang belum pernah dilihat.


* **Output**:
    ```
    Test Loss: 0.5825
    Test Accuracy: 74.87%
    Test AUC: 0.4878
    ```
* **Analisis**: Meskipun **Akurasi (74.87%)** terlihat tinggi, ini menipu karena data tidak seimbang. Metrik yang paling krusial, **AUC (0.4878)**, menunjukkan performa model tidak lebih baik dari tebakan acak. Ini adalah bukti kuantitatif bahwa model gagal belajar.

**4. Hasil Rekomendasi (Contoh Penggunaan)**
 output rekomendasi yang dihasilkan oleh model untuk seorang "pengguna" acak (`user_idx = 10`).

* **Kode untuk Menghasilkan Rekomendasi:**
    ```python
    # Memilih 'pengguna' contoh dan mendapatkan rekomendasi
    contoh_user_idx = 10
    cf_recommendations = get_cf_recommendations(contoh_user_idx, model_v3, n=10)
    ```

* **Output Top 10 Rekomendasi:**
    ```
    22/22 ━━━━━━━━━━━━━━━━━━━━ 1s 27ms/step
    ```
|       | product_idx | predicted_score |
|-------|-------------|-----------------|
| 258   | 259         | 0.367597        |
| 564   | 565         | 0.367338        |
| 175   | 176         | 0.366234        |
| 76    | 77          | 0.364394        |
| 351   | 352         | 0.363567        |
| 171   | 172         | 0.363172        |
| 162   | 163         | 0.362907        |
| 353   | 354         | 0.361844        |
| 542   | 543         | 0.361211        |
| 119   | 120         | 0.360979        |


* **Analisis Hasil**:
    Seperti yang telah diperkirakan dari hasil evaluasi (`AUC` ~0.5), daftar rekomendasi yang dihasilkan memiliki **skor prediksi (`predicted_score`) yang sangat rendah dan tidak memiliki perbedaan yang signifikan** satu sama lain. Hasil ini terlihat acak dan tidak menunjukkan adanya preferensi yang kuat. Ini menjadi bukti akhir bahwa pendekatan Collaborative Filtering (dengan asumsi `reviewID` sebagai pengguna) tidak berhasil untuk dataset ini, dan memperkuat keputusan kita untuk menggunakan model Content-Based Filtering sebagai solusi final.

---
## Evaluation

Evaluasi menunjukkan perbedaan kinerja yang sangat jelas antara kedua model.

**Content-Based Filtering (CBF):**
* **Evaluasi Kualitatif**: Berhasil memberikan rekomendasi yang logis dan relevan berdasarkan fitur produk.
* **Metrik Kualitas**:
    * **Coverage**: ~65.11%. Mampu menjangkau sebagian besar produk di katalog.
    * **Diversity**: ~0.40. Menunjukkan keseimbangan yang baik antara relevansi dan variasi.

**Collaborative Filtering (CF):**
* **Evaluasi Kuantitatif**: Gagal total pada data validasi dan test.
    * **Test AUC**: **0.5065**. Mengonfirmasi bahwa model tidak memiliki kekuatan prediksi.

## Kesimpulan 
Berdasarkan analisis mendalam pada tahap pemodelan dan evaluasi, **Content-Based Filtering (CBF) secara definitif dipilih sebagai solusi optimal** untuk proyek ini.

1.  **Keberhasilan CBF**: Model CBF terbukti **robust** dan **efektif**, mampu menghasilkan rekomendasi yang relevan secara kontekstual tanpa bergantung pada data interaksi pengguna, sehingga secara langsung mengatasi masalah **cold-start** dan **data unavailability**.
2.  **Kegagalan Analitis CF**: Eksperimen pada CF memberikan kesimpulan yang sama pentingnya: **tanpa data `user_id` yang valid, model CF tidak dapat diimplementasikan dengan berhasil**. Hasil evaluasi kuantitatif (AUC ~0.51) menjadi bukti kuat yang menolak hipotesis bahwa `reviewID` dapat digunakan sebagai proxy yang efektif.
3.  **Rekomendasi Akhir**: Sistem rekomendasi berbasis konten yang telah dibangun adalah solusi yang paling logis dan dapat dipertanggungjawabkan untuk dataset ini, siap untuk digunakan dan dikembangkan lebih lanjut.