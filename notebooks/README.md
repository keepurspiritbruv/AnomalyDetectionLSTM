# Notebook Workflow — Yogyakarta LSTM Autoencoder

## Pembaruan notebook 08–13

Notebook berikut berdiri sendiri; jalankan seluruh cell dari kernel baru setelah
memeriksa konfigurasi input dan dependensi di bagian awal notebook.

| Notebook | Tujuan | Batas interpretasi |
| --- | --- | --- |
| [08 Masked training dan diagnosis](08_masked_training_and_diagnostics.ipynb) | Audit missing, training masked dari BMKG, dan kandidat artefak V3 | Bentuk fitur berbeda dari deployment V2; bukan pengganti langsung |
| [09 Split bersama antarstasiun](09_shared_station_masked_training.ipynb) | Training pada rentang tanggal bersama dengan split kronologis | Persentil error belum membuktikan ketepatan deteksi bahaya |
| [10 Training JSON per menit](10_iot_json_masked_training.ipynb) | Eksperimen window 60 menit untuk lima sensor | Memerlukan kontrak sensor dan evaluasi kejadian independen |
| [11 Fit diagnostik JSON harian](11_iot_json_daily_masked_training.ipynb) | Fit rain 7 hari dan wind 30 hari pada histori terbatas | Skor training/resubstitution; tidak memiliki test independen |
| [12 Evaluasi BMKG ke Valen](12_bmkg_model_valen_evaluation.ipynb) | Inference model service pada JSON Valen tanpa retraining | Memerlukan artefak service dengan hash yang sesuai; tidak ada label kejadian |
| [13 Replay alert cepat](13_valen_fast_alert_replay.ipynb) | Kandidat aturan hujan/angin, kalibrasi awal, replay periode uji, dan cooldown | Ambang eksploratif; tidak membuktikan latensi pengiriman atau akurasi di lapangan |

### Input privat dan hasil run

- JSON perangkat, kredensial, model baru, laporan run, dan ZIP hasil tidak disertakan
  dalam pembaruan ini. Sediakan input secara lokal; nama file input dijelaskan di
  konfigurasi masing-masing notebook.
- Notebook 12 dan 13 memakai root Jupyter
  `~/Skripsi_Thesis_Disertasi/Dhimas WeatherStationML`. Notebook 13 juga dapat
  menemukan root workspace bila lokasi Jupyter tersebut tidak tersedia.
- Notebook 12 menggunakan JSON gabungan Agustus–September dan artefak deployment
  service yang cocok. Notebook 13 menggunakan `data/data-valen-terbaru.json`.
  Keduanya mengekspor folder run dan ZIP ke `artifacts/` di root yang dikonfigurasi.
- Notebook 12 memerlukan kernel yang kompatibel dengan artefak lama: Python 3.10,
  TensorFlow 2.13.x, NumPy 1.23.x, pandas 1.5.x, scikit-learn 1.1.2, joblib,
  matplotlib, dan IPython 8.12.x. Notebook 13 memerlukan numpy, pandas, matplotlib,
  dan IPython; tidak memerlukan TensorFlow. Dependensi notebook 08–11 tercantum
  pada masing-masing notebook; instalasi tidak berjalan otomatis.
- Firmware `WS_4Nov.ino` mengirim increment hujan mm per menit dan angin rata-rata
  satu menit dalam m/s. Firmware tidak disalin ke repository ini.
- Pada input notebook 13, `_updated_at` hanya dipakai sebagai proxy waktu database.
  Timestamp pengukuran dan `message_id` belum tersedia dalam ekspor yang diuji.
  Replay tidak membuka Scylla/MQTT, mengirim warning, atau mengubah service VPS.
- Kandidat hujan memakai subtotal beberapa menit; kandidat angin memakai ambang
  dan durasi pembacaan berturut-turut. Nilai nol valid dipertahankan; konflik
  beberapa rekaman dalam satu interval polling dikarantina. Ambang dibentuk dari
  kalibrasi sebelum periode uji. Tanpa label kejadian, accuracy, precision, recall,
  dan false-positive rate tidak dihitung. Target respons lima menit masih perlu
  diukur dari pengukuran sampai alert diterima pada pengujian operasional.

## Workflow historis 01–06

Folder ini berisi seluruh alur riset deteksi anomali cuaca DI Yogyakarta (LSTM Autoencoder), dari audit data sampai export model deployment.

## Urutan menjalankan

1. `01_yogyakarta_data_audit_preprocessing.ipynb`
2. `02_yogyakarta_lstm_autoencoder_training.ipynb`
3. `03_yogyakarta_anomaly_evaluation_alerts.ipynb`
4. `04_yogyakarta_report_dashboard.ipynb`
5. `05_yogyakarta_sensitivity_analysis_experiments.ipynb`
6. `06_yogyakarta_export_deployment_models.ipynb`

Jalankan berurutan (output notebook sebelumnya dibutuhkan oleh notebook berikutnya).

## Prasyarat

- Python 3.10 + paket di `../requirements-notebook.txt` (`pip install -r ../requirements-notebook.txt`).
- Dataset diletakkan di:
  - `../Dataset/datasetIDNkaggle/climate_data.csv`
  - `../Dataset/datasetIDNkaggle/station_detail.csv`
  - `../Dataset/datasetIDNkaggle/province_detail.csv`
- Jalankan Jupyter dengan working directory `notebooks/` (notebook memakai `Path("..").resolve()` sebagai project root).

## Ringkasan tiap notebook

| Notebook | Input | Proses | Output |
| -------- | ----- | ------ | ------ |
| 01 Data audit & preprocessing | `climate_data.csv` + metadata stasiun/provinsi | filter DI Yogyakarta, cleaning/outlier, imputasi, feature engineering | `data/processed/yogyakarta_weather_features.csv` |
| 02 Training baseline | tabel fitur harian | latih baseline all-features (sequence 30 hari) | artifact baseline (`model_lstm_autoencoder.keras`, `scaler.pkl`, `threshold.json`, `feature_config.json`, `training_report.json`) |
| 03 Evaluasi & alert | artifact baseline | scoring + mapping status/alert + threshold fisik | `reports/anomaly_scores.csv`, `alerts.csv`, `top_anomalies.csv`, `station_anomaly_counts.csv`, `threshold_sensitivity.csv`, `reconstruction_error_distribution.png` |
| 04 Report dashboard | `reports/*` | tampilan tabel & grafik (tanpa retrain) | — |
| 05 Sensitivity analysis | tabel fitur harian | 6 konfigurasi: window 7/30 hari × rain/wind/all | `reports/sensitivity_experiment_summary.csv`, `sensitivity_alert_counts.csv`, `sensitivity_top_anomalies.csv`, `sensitivity_score_distribution.png`, `sensitivity_status_comparison.png` |
| 06 Export deployment | tabel fitur harian | retrain & export model per bencana | `artifacts/deployment/rain_7d/*`, `artifacts/deployment/wind_30d/*`, `reports/deployment_model_export_summary.csv` |

## Konfigurasi penting

- `seed = 42` di semua training.
- Split **kronologis**: baseline 70/15/15 (02 & 03), sensitivity 70/15/15 (05), export 70/15/15 (06).
- Threshold alert = persentil skor **validation**: P95, P99, P99.5.
- Status (nb03): `score > P99.5` → AWAS, `> P99` → SIAGA, `> P95` → WASPADA, selainnya NORMAL.
- Fitur yang dipakai model rain: `RR`, `rain_3d`, `rain_7d`, `rain_change_1d`, `missing_RR`.
- Fitur yang dipakai model wind: `ff_x`, `ff_avg`, `wind_change_1d`, `ddd_x_sin`, `ddd_x_cos`, `missing_ff_x`, `missing_ff_avg`.

## Catatan hasil

- Semua notebook disimpan dengan **output dibersihkan**; angka hasil dan gambar ada di `../reports/` dan artifact di `../artifacts/`.
- Ringkasan hasil & analisis: `../README.md` (bagian 6) dan `../anomaly_detection_sensitivity_handover_report.md`.
- Catatan deployment (nb06): jika perangkat IoT tidak mengukur arah angin, latih ulang model angin tanpa `ddd_x_sin` dan `ddd_x_cos`.
