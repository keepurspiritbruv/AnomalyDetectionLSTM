# Handover Report: Yogyakarta Weather Anomaly Detection

Tanggal report: 2026-08-27 (revisi: 2026-09-08)

Report ini merangkum pekerjaan anomaly detection cuaca untuk wilayah DI Yogyakarta menggunakan LSTM Autoencoder. Fokus bencana yang dipakai adalah `curah_hujan_tinggi` dan `angin_kencang`. Flood/banjir tidak dipakai dalam eksperimen ini. Untuk link source code dan dataset dapat dilihat di [github.com/keepurspiritbruv/AnomalyDetectionLSTM](https://github.com/keepurspiritbruv/AnomalyDetectionLSTM)

## 1. Tujuan

Tujuan model adalah mendeteksi pola cuaca yang tidak biasa dari data historis harian, lalu menyiapkan artifact agar bisa dipakai oleh service deployment di Miniweather Station Dashboard.

Pendekatan yang dipakai:

- LSTM Autoencoder belajar merekonstruksi pola cuaca normal dari sequence data harian.
- Jika reconstruction error/anomaly score tinggi, berarti pola cuaca tersebut makin berbeda dari pola historis yang dipelajari model.
- Alert dibuat bertingkat: `NORMAL`, `WASPADA`, `SIAGA`, dan `AWAS`.
- Untuk deployment, model dipisah per bencana: satu model hujan dan satu model angin.

## 2. Sumber Data

### 2.1 Dataset training utama

Dataset utama:

- `Dataset/datasetIDNkaggle/climate_data.csv`
- `Dataset/datasetIDNkaggle/station_detail.csv`
- `Dataset/datasetIDNkaggle/province_detail.csv`

Alasan dipakai:

- `climate_data.csv` adalah dataset paling besar dibanding dataset lain yang tersedia.
- Jumlah baris `climate_data.csv`: 589,266 baris termasuk header.
- Dataset memiliki data cuaca harian dari banyak stasiun Indonesia.
- Metadata stasiun dan provinsi memungkinkan filtering ke DI Yogyakarta.

Kolom utama dari `climate_data.csv`:

- `date`
- `Tn`, `Tx`, `Tavg`
- `RH_avg`
- `RR`
- `ss`
- `ff_x`
- `ddd_x`
- `ff_avg`
- `ddd_car` (tidak dipakai model)
- `station_id`

Stasiun DI Yogyakarta yang terdeteksi dan dipakai:

| station_id | Nama stasiun (`station_detail.csv`) | Wilayah | Baris di `climate_data.csv` | Rentang tanggal |
| ---: | :--- | :--- | ---: | :--- |
| 96851 | Stasiun Klimatologi DI Yogyakarta | Kab. Sleman | 1,195 | 2017-09-01 – 2020-12-31 |
| 96855 | Stasiun Geofisika Sleman | Kab. Sleman | 3,750 | 2010-01-01 – 2020-12-31 |
| 96859 | Stasiun Meteorologi Yogyakarta | Kab. Kulon Progo | 0 | tidak ada baris |

Catatan penting:

- Notebook `01` mendefinisikan `YOGYAKARTA_STATION_IDS = ["96851", "96855", "96859"]`, tetapi yang benar-benar dipakai untuk training adalah `BASELINE_TRAINING_STATION_IDS = ["96851", "96855"]`.
- `96859` ada di metadata `station_detail.csv` namun **tidak memiliki baris** di `climate_data.csv`, sehingga tidak ikut training.
- Karena baseline memakai dua stasiun, notebook `01` menambahkan fitur penanda `station_96855` (one-hot) pada tabel fitur.

### 2.2 Dataset pembanding yang sempat dipertimbangkan

Dataset lain:

- `Dataset/jakartaclimate/data_finish.csv`
- `Dataset/laporan_iklim_harian-jogja1.xlsx`
- `Dataset/Data_Cuaca_Jogja_Final_2021-Mei2026.xlsx`

Pertimbangan:

- Dataset Jakarta tidak sesuai target deployment karena website dan IoT digunakan di Yogyakarta.
- Dataset Jogja XLSX relevan secara wilayah, tetapi ukurannya lebih kecil dibanding `climate_data.csv`.
- Rekomendasi akhir: gunakan data DI Yogyakarta dari dataset besar sebagai baseline training, lalu sesuaikan deployment dengan sensor IoT Yogyakarta.

### 2.3 Data IoT untuk deployment

Target IoT:

- Device name: `DEPLOY TNTF UGM`
- Device ID: `91e2e000-cb17-494c-8a45-c6182b2a89ac`
- Location: `[-7.766233,110.3728]`

Tabel Scylla/Hyperbase:

- Keyspace: `hyperbase`
- Table: `records_91e2e000cb17494c8a45c6182b2a89ac`
- Primary key: `("_collection_id", "_id")`
- Collection ID: `91e2e000-cb17-494c-8a45-c6182b2a89ac`

Kolom sensor yang relevan:

- `curah_hujan`
- `kecepatan_angin`
- `arah_angin`
- `temperature`
- `kelembapan`
- `tekanan_udara`

Untuk deployment versi awal, service membaca `curah_hujan`, `kecepatan_angin`, dan `arah_angin` karena model final yang dipakai adalah hujan-only dan angin-only.

## 3. Notebook Workflow

Notebook yang dibuat:

| Notebook | Peran (input → proses → output) |
| :--- | :--- |
| `notebooks/01_yogyakarta_data_audit_preprocessing.ipynb` | Input `climate_data.csv` + metadata stasiun/provinsi → filter DI Yogyakarta, cleaning/imputasi, feature engineering → output tabel fitur harian 22 kolom (`data/processed/yogyakarta_weather_features.csv`). |
| `notebooks/02_yogyakarta_lstm_autoencoder_training.ipynb` | Input tabel fitur → latih baseline all-features, sequence 30 hari → output artifact baseline (`model_lstm_autoencoder.keras`, `scaler.pkl`, `threshold.json`, `feature_config.json`, `training_report.json`). |
| `notebooks/03_yogyakarta_anomaly_evaluation_alerts.ipynb` | Input artifact baseline → scoring + mapping status/alert → output `reports/anomaly_scores.csv`, `alerts.csv`, `top_anomalies.csv`, `station_anomaly_counts.csv`, `threshold_sensitivity.csv`, `reconstruction_error_distribution.png`. |
| `notebooks/04_yogyakarta_report_dashboard.ipynb` | Hanya membaca `reports/*` (tanpa retrain) → tampilan tabel & grafik baseline agar mudah dibaca dosen. |
| `notebooks/05_yogyakarta_sensitivity_analysis_experiments.ipynb` | Input tabel fitur → latih 6 konfigurasi (7d/30d × rain/wind/all) → output `reports/sensitivity_experiment_summary.csv`, `sensitivity_alert_counts.csv`, `sensitivity_top_anomalies.csv`, `sensitivity_score_distribution.png`, `sensitivity_status_comparison.png`. Status dihitung pada gabungan validation+test. |
| `notebooks/06_yogyakarta_export_deployment_models.ipynb` | Input tabel fitur → retrain & export model deployment `rain_7d` dan `wind_30d` → output `artifacts/deployment/...` dan `reports/deployment_model_export_summary.csv`. |

Urutan run disimpan juga di:

- `notebooks/README.md`

Catatan: semua notebook di repo ini tersimpan dengan **output dibersihkan**, sehingga angka hasil dan gambar analisis harus mengacu ke file di `reports/` dan `artifacts/` (lihat bagian 8.2).

## 4. Cara Kerja LSTM Autoencoder

LSTM Autoencoder menerima sequence data cuaca harian. Model mencoba merekonstruksi sequence tersebut. Setelah itu dihitung error antara input asli dan hasil rekonstruksi.

Interpretasi anomaly score:

- Score rendah: pola masih mirip dengan pola historis yang dipelajari model.
- Score tinggi: pola makin sulit direkonstruksi, sehingga dianggap lebih tidak biasa.
- Score tinggi tidak selalu berarti hujan/angin sedang paling tinggi secara visual. Yang dinilai adalah pola sequence, bukan satu titik data saja.

Threshold alert dari model:

- `P95`: batas awal anomali, dipakai sebagai `WASPADA`.
- `P99`: batas anomali lebih kuat, dipakai sebagai kandidat `SIAGA`.
- `P99.5`: batas anomali ekstrem, dipakai sebagai kandidat `AWAS`.

Untuk deployment, `SIAGA` dan `AWAS` tidak hanya memakai anomaly score. Keduanya juga diperkuat dengan nilai cuaca asli dari sensor agar alert tidak terlalu spam.

### 4.1 Detail arsitektur dan konfigurasi training

Semua training memakai `seed = 42` dan split kronologis (bukan acak). Ringkasan konfigurasi:

| Aspek | Baseline (nb02) | Sensitivity (nb05) | Export deployment (nb06) |
| :--- | :--- | :--- | :--- |
| Sequence length | 30 hari | 7 atau 30 hari | 7 (`rain_7d`) / 30 (`wind_30d`) |
| Fitur | 22 (`all_features`) | sesuai grup eksperimen | `rain_only` (5) / `wind_only` (7) |
| Encoder | LSTM 64 → LSTM 32 | LSTM 32 → LSTM 16 | LSTM 32 → LSTM 16 |
| Decoder | RepeatVector → LSTM 32 → LSTM 64 → TimeDistributed Dense | RepeatVector → LSTM 16 → LSTM 32 → Dense | sama seperti nb05 |
| Dropout | 0.2 | 0.15 | 0.15 |
| Max epoch / patience | 200 / 15 | 50 / 8 | 80 / 10 |
| Split (train/val/test) | 70% / 15% / 15% | 70% / 15% / 15% | 70% / 15% / 15% |
| Loss / optimiser | MSE / Adam (lr 0.001) | MSE / Adam (lr 0.001) | MSE / Adam (lr 0.001) |
| Threshold | P95 / P99 / P99.5 dari skor validation | sama | sama |

Definisi anomaly score: **weighted reconstruction error** = rata-rata error kuadrat `(input − rekonstruksi)` pada sumbu waktu dan fitur, dengan bobot per fitur dinormalisasi (`weights / mean(weights)`). Fitur yang sensitif terhadap bencana (`RR`, `rain_3d`, `rain_7d`, `ff_x`, `ff_avg`, `wind_change_1d`) diberi bobot lebih besar.

Pemetaan status dari skor (nb03) memakai perbandingan ketat `>`:

- `score > P99.5` → `AWAS`
- `score > P99` → `SIAGA`
- `score > P95` → `WASPADA`
- selain itu → `NORMAL`

## 5. Baseline Anomaly Detection

Bagian ini adalah **model baseline all-features (sequence 30 hari)** dari notebook `02` dan dievaluasi oleh notebook `03`. Artifact baseline-nya tidak disimpan di repo ini, tetapi seluruh keluarannya tersedia di `reports/` (lihat tabel sumber pada bagian 8.2). Threshold baseline dihitung dari persentil skor **validation** model baseline.

Output utama baseline:

- `reports/anomaly_scores.csv`
- `reports/alerts.csv`
- `reports/top_anomalies.csv`
- `reports/station_anomaly_counts.csv`
- `reports/threshold_sensitivity.csv`
- `reports/reconstruction_error_distribution.png`

Threshold baseline yang pernah dipakai pada report awal:

| Status  | Count |
| :------ | ----: |
| NORMAL  |  1699 |
| WASPADA |    42 |
| SIAGA   |     5 |
| AWAS    |    15 |

Catatan cara perhitungan (notebook `03`): status dihitung dari anomaly score baseline terhadap threshold artifact (`> P95`, `> P99`, `> P99.5`). Tipe alert (mis. `ANGIN_KENCANG`, `CURAH_HUJAN_EKSTREM`) ditentukan dari nilai fisik pada data training dengan kuantil 0.95 untuk `RR`, `rain_3d`, `ff_x`, dan `ff_avg`. Daftar lengkap 50 skor tertinggi ada di `reports/top_anomalies.csv`.

Contoh top anomaly dari baseline:

| Date | Station | Status | Alert type | Anomaly score | Catatan |
| :--- | ---: | :--- | :--- | ---: | :--- |
| 2020-12-22 | 96851 | AWAS | ANGIN_KENCANG | 15.5866 | Score di atas AWAS dan angin melewati threshold lokal. |
| 2020-12-23 | 96851 | AWAS | ANGIN_KENCANG | 15.5756 | Pola sequence masih berada dalam cluster anomali yang sama. |
| 2020-12-31 | 96851 | AWAS | CURAH_HUJAN_EKSTREM_DAN_ANGIN_KENCANG | 15.4047 | Hujan 44.1 mm, rain 7d 90.1 mm, dan angin melewati threshold lokal. |
| 2019-03-28 | 96855 | AWAS | CURAH_HUJAN_EKSTREM | 9.4988 | Rain 3d dan 7d tinggi, score melewati batas AWAS. |

Analisis baseline:

- Baseline membuktikan LSTM Autoencoder bisa memisahkan pola normal dan pola cuaca yang tidak biasa.
- Alert merah/vertical red line pada grafik berarti ada titik waktu/window yang melewati threshold alert.
- Red line bukan sekadar karena nilai hujan/angin tinggi secara visual, tetapi karena anomaly score dari pola sequence melewati threshold.
- Beberapa periode hujan/angin tinggi bisa tetap tidak ter-trigger jika polanya masih mirip dengan pola historis yang sudah biasa terjadi.

## 6. Sensitivity Analysis

Notebook:

- `notebooks/05_yogyakarta_sensitivity_analysis_experiments.ipynb`

Output:

- `reports/sensitivity_experiment_summary.csv`
- `reports/sensitivity_alert_counts.csv`
- `reports/sensitivity_top_anomalies.csv`
- `reports/sensitivity_score_distribution.png`
- `reports/sensitivity_status_comparison.png`

Eksperimen yang dicoba:

| Experiment | Window  | Feature group | Jumlah fitur |
| :--------- | :------ | :------------ | -----------: |
| `rain_7d`  | 7 hari  | rain_only     |            5 |
| `wind_7d`  | 7 hari  | wind_only     |            7 |
| `all_7d`   | 7 hari  | all_features  |           22 |
| `rain_30d` | 30 hari | rain_only     |            5 |
| `wind_30d` | 30 hari | wind_only     |            7 |
| `all_30d`  | 30 hari | all_features  |           22 |

Konfigurasi notebook `05`: `SEED=42`, `MAX_EPOCHS=50`, `PATIENCE=8`, split kronologis **70/15/15**, arsitektur kompak (LSTM 32→16) dengan dropout 0.15. Status dihitung pada **gabungan validation+test** (1,963 jendela untuk window 7 hari; 1,763 jendela untuk window 30 hari), sedangkan threshold berasal dari skor validation. Karena itu jumlah status tidak harus sama dengan persentase nominal P95/P99/P99.5.

### 6.1 Ringkasan hasil sensitivity

| Experiment | Best val loss | Stop epoch |     P95 |     P99 |   P99.5 | Non-normal |
| :--------- | ------------: | ---------: | ------: | ------: | ------: | ---------: |
| `rain_7d`  |        1.2184 |         50 |  5.1374 | 14.2245 | 19.7572 |        118 |
| `wind_7d`  |        0.3362 |         50 |  1.1593 |  1.6010 |  9.1012 |        187 |
| `all_7d`   |        0.6527 |         50 |  2.9853 |  8.1577 | 10.9165 |        128 |
| `rain_30d` |        4.3423 |         50 | 17.5277 | 41.3714 | 43.2474 |         82 |
| `wind_30d` |        0.4430 |         26 |  1.2990 |  3.3070 |  3.7463 |        225 |
| `all_30d`  |        1.5211 |         16 |  7.9365 | 15.6468 | 16.1672 |         71 |

### 6.2 Status count per eksperimen

| Experiment | NORMAL | WASPADA | SIAGA | AWAS |
| :--------- | -----: | ------: | ----: | ---: |
| `rain_7d`  |   1845 |      86 |    14 |   18 |
| `wind_7d`  |   1776 |      79 |   102 |    6 |
| `all_7d`   |   1835 |     101 |     7 |   20 |
| `rain_30d` |   1681 |      62 |     5 |   15 |
| `wind_30d` |   1538 |     180 |    31 |   14 |
| `all_30d`  |   1692 |      51 |     5 |   15 |

### 6.3 Interpretasi grafik sensitivity

File grafik:

- `reports/sensitivity_score_distribution.png`
- `reports/sensitivity_status_comparison.png`

Interpretasi singkat:

- Grafik distribusi anomaly score menunjukkan seberapa ekstrem score dari tiap konfigurasi model.
- `rain_7d` punya outlier score paling tinggi, berarti model sangat sensitif terhadap perubahan pola hujan jangka pendek.
- `wind_30d` menghasilkan jumlah alert paling banyak untuk konfigurasi angin. Ini menunjukkan model menangkap perubahan/persistensi pola angin dalam window yang lebih panjang.
- `all_30d` paling stabil dan paling dekat dengan baseline karena non-normal count-nya paling sedikit dan overlap dengan baseline paling tinggi.
- Karena threshold berasal dari validation tetapi status dihitung pada eval yang lebih besar, wajar bila `wind_7d` menampilkan `SIAGA` (102) lebih banyak daripada `WASPADA` (79): selang (P99, P99.5] pada distribusi eval memang lebar.

Kesimpulan sensitivity:

- Kalau tujuannya stabilitas akademik/baseline umum, `all_30d` adalah konfigurasi yang paling konservatif.
- Kalau tujuannya deployment untuk dua bencana spesifik dan false positive lebih bisa diterima daripada false negative, model per bencana lebih masuk akal.
- Karena dosen mengarah ke “1 model 1 bencana”, konfigurasi yang dipilih untuk deployment adalah `rain_7d` dan `wind_30d`.

## 7. Model Final untuk Deployment

Notebook export:

- `notebooks/06_yogyakarta_export_deployment_models.ipynb`

Output summary:

- `reports/deployment_model_export_summary.csv`

Artifact final:

- `artifacts/deployment/rain_7d/model.keras`
- `artifacts/deployment/rain_7d/scaler.pkl`
- `artifacts/deployment/rain_7d/threshold.json`
- `artifacts/deployment/rain_7d/feature_config.json`
- `artifacts/deployment/rain_7d/training_report.json`
- `artifacts/deployment/wind_30d/model.keras`
- `artifacts/deployment/wind_30d/scaler.pkl`
- `artifacts/deployment/wind_30d/threshold.json`
- `artifacts/deployment/wind_30d/feature_config.json`
- `artifacts/deployment/wind_30d/training_report.json`

Konfigurasi notebook `06`: `SEED=42`, `MAX_EPOCHS=80`, `PATIENCE=10`, split kronologis 70/15/15, arsitektur kompak (LSTM 32→16). Model deployment di-*retrain* terpisah dari eksperimen sensitivity, sehingga angka pada bagian 6.1 (snapshot max 50 epoch) wajar berbeda dengan tabel 7.1/7.2 (run final max 80 epoch). Angka pada 7.1/7.2 adalah yang benar-benar dipakai artifact deployment.

### 7.1 Model hujan

| Field | Value |
| :--- | :--- |
| Experiment ID | `rain_7d` |
| Hazard | `curah_hujan_tinggi` |
| Window | 7 hari |
| Feature group | rain_only |
| Fitur | `RR`, `rain_3d`, `rain_7d`, `rain_change_1d`, `missing_RR` |
| Train sequences | 2394 |
| Validation sequences | 1014 |
| Test sequences | 937 |
| Best val loss | 0.8536 |
| Stop epoch | 80 |
| P95 | 3.7326 |
| P99 | 9.1691 |
| P99.5 | 11.5498 |

Catatan:

- `rain_7d` selesai sampai max epoch 80. Ini berarti EarlyStopping tidak menghentikan training sebelum epoch 80.
- Bukan berarti epoch setelah 80 pasti buruk. Artinya sampai batas training yang diberikan, validation loss belum memenuhi kondisi stop lebih awal.

### 7.2 Model angin

| Field | Value |
| :--- | :--- |
| Experiment ID | `wind_30d` |
| Hazard | `angin_kencang` |
| Window | 30 hari |
| Feature group | wind_only |
| Fitur | `ff_x`, `ff_avg`, `wind_change_1d`, `ddd_x_sin`, `ddd_x_cos`, `missing_ff_x`, `missing_ff_avg` |
| Train sequences | 2090 |
| Validation sequences | 968 |
| Test sequences | 737 |
| Best val loss | 0.4629 |
| Stop epoch | 19 |
| P95 | 1.4882 |
| P99 | 3.5532 |
| P99.5 | 3.9175 |

Catatan:

- `wind_30d` berhenti pada epoch 19 karena EarlyStopping.
- Ini menunjukkan validation loss tidak membaik lagi sesuai patience yang dipakai, sehingga training dihentikan untuk mengurangi risiko overfitting.

Catatan deployment (dari notebook `06`): artifact dilatih dari tabel fitur harian historis. Sebelum dipakai ke data IoT produksi, pastikan sensor IoT dapat menghasilkan fitur yang sama. Jika perangkat tidak mengukur arah angin, model angin harus dilatih ulang tanpa `ddd_x_sin` dan `ddd_x_cos`.

## 8. Justifikasi Keputusan Model

Keputusan akhir:

- Pakai `rain_7d` untuk curah hujan tinggi.
- Pakai `wind_30d` untuk angin kencang.
- Jadi pendekatannya adalah 1 model untuk 1 bencana.

Alasan:

- Hujan ekstrem sering penting dideteksi dari perubahan jangka pendek. Karena itu `rain_7d` cocok karena lebih sensitif pada pola hujan mingguan.
- Angin lebih cocok memakai `wind_30d` karena model menangkap pola angin dalam window yang lebih panjang dan hasil sensitivity menunjukkan konfigurasi ini paling aktif untuk hazard angin.
- Model all-features tetap berguna sebagai pembanding akademik, tetapi untuk deployment warning lebih mudah dijelaskan dan dirawat jika modelnya dipisah per bencana.
- Untuk sistem peringatan bencana, false positive masih lebih bisa diterima daripada false negative. Namun agar tidak terlalu spam, level `SIAGA` dan `AWAS` tetap diperkuat dengan threshold nilai cuaca asli.

### 8.1 Status Validasi Deployment (per 2026-09-08)

- Service `miniweather-ml-warning-service` sudah dijalankan di VPS dalam mode `DRY_RUN=true` (worker tiap 30 menit; membaca Scylla langsung; membangun fitur harian; menjalankan dua model deployment).
- `rain_7d`: berjalan dan menghasilkan `SCORED` dengan status `NORMAL` (anomaly score 0.018; curah hujan harian 0.00 mm saat validasi).
- `wind_30d`: `WAITING_FOR_HISTORY` karena window 30 hari kontigu belum terpenuhi (hari tanpa data: 2026-07-31, 2026-08-11, 2026-08-16, 2026-08-17). Diperkirakan mulai `SCORED` sekitar 2026-09-17 bila tidak ada hari kosong baru.
- Belum ada warning yang dikirim ke backend (dry-run). Aktivasi `DRY_RUN=false` menunggu validasi dan persetujuan dosen/admin.

### 8.2 Sumber Kode dan Hasil

| Klaim / bagian | Sumber kode | Bukti hasil |
| :--- | :--- | :--- |
| Filter stasiun & feature engineering | `notebooks/01_yogyakarta_data_audit_preprocessing.ipynb` | `data/processed/yogyakarta_weather_features.csv` |
| Arsitektur & training baseline | `notebooks/02_yogyakarta_lstm_autoencoder_training.ipynb` | artifact baseline + `reports/reconstruction_error_distribution.png` |
| Status & alert baseline | `notebooks/03_yogyakarta_anomaly_evaluation_alerts.ipynb` | `reports/anomaly_scores.csv`, `alerts.csv`, `top_anomalies.csv`, `station_anomaly_counts.csv`, `threshold_sensitivity.csv` |
| Tampilan report baseline | `notebooks/04_yogyakarta_report_dashboard.ipynb` | seluruh berkas di `reports/` |
| Sensitivity 6 konfigurasi | `notebooks/05_yogyakarta_sensitivity_analysis_experiments.ipynb` | `reports/sensitivity_experiment_summary.csv`, `sensitivity_alert_counts.csv`, `sensitivity_top_anomalies.csv`, `sensitivity_*.png` |
| Export model deployment | `notebooks/06_yogyakarta_export_deployment_models.ipynb` | `artifacts/deployment/rain_7d/*`, `artifacts/deployment/wind_30d/*`, `reports/deployment_model_export_summary.csv` |

## 9. Rule Alert Deployment

Rule final di service:

| Level | Rule |
| :--- | :--- |
| NORMAL | Anomaly score di bawah P95. |
| WASPADA | Anomaly score >= P95. |
| SIAGA hujan | Anomaly score >= P99 dan curah hujan harian >= 50 mm. |
| AWAS hujan | Anomaly score >= P99.5 dan curah hujan harian >= 100 mm. |
| SIAGA angin | Anomaly score >= P99 dan kecepatan angin maksimum >= 10.8 m/s. |
| AWAS angin | Anomaly score >= P99.5 dan kecepatan angin maksimum >= 17.2 m/s. |

Nilai fisik berarti nilai cuaca asli yang dibaca sensor, bukan anomaly score. Contohnya:

- `curah_hujan` dari sensor IoT.
- `kecepatan_angin` dari sensor IoT.
- `arah_angin` dari sensor IoT.

Catatan penting:

- Threshold fisik 50 mm, 100 mm, 10.8 m/s, dan 17.2 m/s adalah default awal (dasar angka ada di bagian 9.1).
- Nilai ini sebaiknya dikonfirmasi lagi dengan dosen/admin/BMKG lokal sebelum `DRY_RUN=false`.

### 9.1 Dasar Angka Threshold Fisik

Angka threshold fisik tidak dipilih sembarang, tetapi mengacu pada standar meteorologi yang umum dipakai:

| Nilai | Dasar / rujukan | Keterangan |
| :--- | :--- | :--- |
| 10.8 m/s | Batas bawah **Beaufort 6** (*strong breeze*) pada **skala Beaufort (WMO)** | Ambang awal angin kencang (SIAGA) |
| 17.2 m/s | Batas bawah **Beaufort 8** (*gale*) pada **skala Beaufort (WMO)** | Ambang angin kencang berbahaya (AWAS) |
| 50 mm/hari | Batas kategori **hujan lebat** pada kategori curah hujan harian **BMKG** | Ambang SIAGA hujan |
| 100 mm/hari | Batas kategori **hujan sangat lebat** pada kategori curah hujan harian **BMKG** | Ambang AWAS hujan |

Catatan validitas:

- Secara **standar**, angka-angka ini dapat dipertanggungjawabkan karena mengikuti skala Beaufort (WMO) dan kategori curah hujan BMKG, bukan nilai arbitrer.
- Secara **operasional**, angka ini masih berupa **default** dan belum dikalibrasi terhadap kriteria BMKG lokal maupun karakteristik/kalibrasi sensor IoT.
- Threshold **anomaly score** (P95/P99/P99.5) berbeda dasar: dihitung dari distribusi skor **validation set** artifact model, sehingga valid secara metodologi.
- Validasi lanjutan yang disarankan: bandingkan persentil data IoT harian (curah hujan dan kecepatan angin dari Scylla) dengan angka default ini, lalu konfirmasi ambang operasional ke BMKG/admin sebelum mengaktifkan `DRY_RUN=false`.

## 10. Source Code Deployment Terkait

Repository service:

- `miniweather-ml-warning-service/`

File penting:

| File | Fungsi |
| :--- | :--- |
| `miniweather-ml-warning-service/app/scylla_client.py` | Membaca data IoT dari Scylla/Hyperbase. Query memakai`_collection_id` dan rentang `_updated_at`. |
| `miniweather-ml-warning-service/app/features.py` | Mengubah data IoT mentah menjadi fitur harian seperti`RR`, `rain_3d`, `rain_7d`, `ff_x`, `ff_avg`, dan fitur arah angin sin/cos. |
| `miniweather-ml-warning-service/app/model_runner.py` | Load`model.keras`, `scaler.pkl`, `threshold.json`, dan menghitung anomaly score terbaru. |
| `miniweather-ml-warning-service/app/alert_rules.py` | Menentukan`NORMAL`, `WASPADA`, `SIAGA`, atau `AWAS` dari score dan nilai fisik sensor. |
| `miniweather-ml-warning-service/app/backend_client.py` | Login ke backend Miniweather dan membuat warning via`POST /v1/warnings`. |
| `miniweather-ml-warning-service/app/service.py` | Orkestrasi end-to-end: ambil data, buat fitur, scoring model, rule alert, lalu dry-run/post warning. |
| `miniweather-ml-warning-service/app/config.py` | Konfigurasi`.env`, termasuk threshold fisik dan koneksi Scylla/backend. |

Bagian source yang paling penting:

- Feature harian dibuat di `build_daily_features()` pada `app/features.py`.
- Model scoring dilakukan di `LSTMAutoencoderRunner.score_latest()` pada `app/model_runner.py`.
- Rule alert dilakukan di `decide_alert()` pada `app/alert_rules.py`.
- Loop service dilakukan di `run_once()` pada `app/service.py`.

## 11. Alur Deployment yang Disiapkan

Service deployment yang dibuat:

- Nama repo lokal: `miniweather-ml-warning-service`
- Remote GitHub: `https://github.com/Miniweather-Station-Dashboard/miniweather-ml-warning-service`
- Commit lokal terakhir: `feat: add miniweather ml warning service`

Runtime flow:

```text
ScyllaDB records table
-> daily weather features
-> rain_7d + wind_30d LSTM Autoencoder
-> alert rules
-> dry-run logs atau POST /v1/warnings
```

Default service:

- Jalan tiap 30 menit.
- Membaca 35 hari terakhir dari ScyllaDB.
- `rain_7d` butuh minimal 7 hari data harian.
- `wind_30d` butuh minimal 30 hari data harian.
- Jika data terbaru terlalu lama, status menjadi `WAITING_FOR_RECENT_HISTORY`.
- Warning hanya dikirim ke backend jika `DRY_RUN=false`.

Command deployment yang sudah disiapkan di README service:

```bash
docker network create miniweather-net
docker network connect miniweather-net miniweather-backend
cp .env.example .env
nano .env
docker build -t miniweather-ml-warning-service .
docker run --rm --network miniweather-net --env-file .env miniweather-ml-warning-service python -m app.main once
docker run -d --name miniweather-ml-warning-service --restart always --network miniweather-net --env-file .env miniweather-ml-warning-service
docker logs -f miniweather-ml-warning-service
```

## 12. Integrasi Backend Miniweather

Dokumentasi/backend yang dijadikan acuan:

- `https://github.com/Miniweather-Station-Dashboard/miniweather-backend-service-node`
- `https://github.com/Miniweather-Station-Dashboard/miniweather-docs`
- `https://miniweather-station-dashboard.github.io/miniweather-docs/manage-alerts.html`
- Swagger/Postman Miniweather yang diberikan saat diskusi.

Endpoint yang relevan:

- Login admin: `POST /v1/auth/login`
- Create warning: `POST /v1/warnings`
- Weather data API: `GET /v1/weather-data`

Catatan teknis:

- `GET /v1/weather-data` punya limit 7 hari untuk query API.
- Mode `raw` sempat error karena query backend memakai `updated_at`, sedangkan kolom Scylla adalah `"_updated_at"`.
- Karena itu deployment versi awal membaca ScyllaDB langsung, bukan lewat endpoint `GET /v1/weather-data`.
- Warning dikirim ke backend dengan `type="weather"` dan `is_active=true`.

## 13. Hal yang Perlu Diverifikasi Admin

Sebelum live:

1. Pastikan field `curah_hujan` di IoT berarti incremental rainfall per record atau cumulative rainfall.
2. Jika `curah_hujan` adalah cumulative, agregasi harian di service tidak boleh `sum`; harus diganti menjadi daily max atau last-minus-first sesuai cara sensor bekerja.
3. Pastikan satuan `kecepatan_angin` adalah m/s.
4. Pastikan `arah_angin` memang derajat 0-360.
5. Pastikan akun admin yang dipakai service boleh membuat warning.
6. Pastikan warning hasil ML boleh tampil di publik saat `DRY_RUN=false`.
7. Pastikan apakah perlu anti-spam/deduplication agar service tidak membuat warning baru setiap 30 menit untuk kasus yang sama.

## 14. Risiko dan Batasan

Risiko utama:

- Data training adalah historis harian BMKG/Kaggle, sedangkan data deployment berasal dari IoT dengan interval menit/raw. Ada kemungkinan beda karakteristik data.
- Aggregation rainfall masih asumsi `sum` per hari. Ini harus dikonfirmasi karena sensor IoT bisa mengirim cumulative rainfall.
- Query Scylla memakai `ALLOW FILTERING` karena primary key table bukan berbasis waktu. Untuk skala besar, sebaiknya dibuat tabel/materialized view khusus time-series.
- Belum ada deduplication alert. Jika `DRY_RUN=false` dan kondisi alert terus terjadi, service bisa membuat warning berulang.
- Threshold fisik masih default awal dan perlu validasi domain.

Batasan model:

- LSTM Autoencoder mendeteksi anomali pola, bukan memprediksi bencana secara langsung.
- Model tidak memakai label kejadian bencana aktual.
- Output model harus dibaca sebagai warning signal, bukan klaim pasti terjadi bencana.

## 15. Status Pekerjaan Saat Ini

Sudah selesai:

- Notebook training baseline LSTM Autoencoder.
- Notebook report dashboard.
- Notebook sensitivity analysis.
- Notebook export deployment model.
- Artifact model `rain_7d` dan `wind_30d`.
- Service deployment Python + Docker.
- Konfigurasi dry-run.
- Integrasi rencana ke ScyllaDB dan Miniweather backend.

Belum final/live:

- Push GitHub perlu dilakukan dari environment yang punya akses GitHub.
- Dry-run di VPS perlu dijalankan.
- Validasi satuan dan makna field IoT perlu dikonfirmasi admin.
- `DRY_RUN=false` hanya boleh dilakukan setelah hasil dry-run disetujui dosen/admin.

## 16. Rekomendasi Handover

Jika pekerjaan ini diserahkan ke orang lain, urutan yang paling aman:

1. Baca `notebooks/README.md`.
2. Buka `notebooks/04_yogyakarta_report_dashboard.ipynb` untuk melihat hasil baseline.
3. Buka `notebooks/05_yogyakarta_sensitivity_analysis_experiments.ipynb` untuk memahami alasan pemilihan model.
4. Buka `reports/deployment_model_export_summary.csv` untuk melihat artifact final.
5. Buka `miniweather-ml-warning-service/README.md` untuk deployment.
6. Jalankan service dalam `DRY_RUN=true`.
7. Cocokkan log score/status dengan data IoT aktual.
8. Setelah disetujui dosen/admin, baru ubah `DRY_RUN=false`.

Kesimpulan akhir:

> Pekerjaan model LSTM Autoencoder sudah sampai tahap artifact deployment. Rekomendasi final adalah 1 model per bencana: `rain_7d` untuk curah hujan tinggi dan `wind_30d` untuk angin kencang. Alert dibuat bertingkat, dengan `WASPADA` lebih sensitif berdasarkan anomaly score, sedangkan `SIAGA` dan `AWAS` diperkuat dengan nilai cuaca asli sensor agar tidak terlalu spam.
