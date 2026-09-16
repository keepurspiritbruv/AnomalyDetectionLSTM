# AnomalyDetectionLSTM — Yogyakarta Weather Anomaly Detection

Repositori ini berisi **kode riset, notebook, artifacts, dan hasil analisis** untuk deteksi anomali cuaca di DI Yogyakarta menggunakan **LSTM Autoencoder**. Fokus bencana: `curah_hujan_tinggi` (hujan ekstrem) dan `angin_kencang` (angin kencang). Banjir tidak dipakai.

Output dari repo ini dipakai oleh service deployment [`miniweather-ml-warning-service`](https://github.com/Miniweather-Station-Dashboard/miniweather-ml-warning-service) (repo ini terpasang di sana sebagai **git submodule**).

---

## 1. Tujuan

- Mendeteksi pola cuaca harian yang **tidak biasa** (bukan memprediksi bencana secara langsung).
- Menghasilkan **artifact model deployment** per bencana (1 model untuk 1 bencana) yang bisa dijalankan oleh service ML di VPS.
- Menyediakan bukti hasil & analisis dalam bentuk file `reports/`.

Cara kerja singkat: LSTM Autoencoder belajar merekonstruksi **sequence** cuaca normal. Jika error rekonstruksi (`anomaly score`) tinggi, pola dianggap menyimpang dari pola historis.

---

## 2. Sumber Data

Dataset training (historis harian BMKG, file **tidak disertakan** di repo karena besar):

| File | Keterangan |
| ---- | ---------- |
| `Dataset/datasetIDNkaggle/climate_data.csv` | 589,266 baris (termasuk header), cuaca harian banyak stasiun Indonesia |
| `Dataset/datasetIDNkaggle/station_detail.csv` | metadata stasiun |
| `Dataset/datasetIDNkaggle/province_detail.csv` | metadata provinsi |

Letakkan ketiga file pada path di atas sebelum menjalankan notebook.

Stasiun DI Yogyakarta (setelah filtering metadata):

| station_id | Nama stasiun | Wilayah | Baris di `climate_data.csv` | Rentang tanggal |
| ---------: | ------------ | ------- | --------------------------: | --------------- |
| 96851 | Stasiun Klimatologi DI Yogyakarta | Kab. Sleman | 1,195 | 2017-09-01 – 2020-12-31 |
| 96855 | Stasiun Geofisika Sleman | Kab. Sleman | 3,750 | 2010-01-01 – 2020-12-31 |
| 96859 | Stasiun Meteorologi Yogyakarta | Kab. Kulon Progo | 0 | tidak ada baris |

Catatan:

- Yang benar-benar dipakai untuk training: **`96851` dan `96855`** (`BASELINE_TRAINING_STATION_IDS`).
- `96859` ada di metadata tetapi tidak memiliki baris data.

Data IoT produksi (untuk service deployment) dibaca langsung dari ScyllaDB (keyspace `hyperbase`, tabel `records_91e2e000cb17494c8a45c6182b2a89ac`) dengan kolom `curah_hujan`, `kecepatan_angin`, `arah_angin`, dan diagregasi ke harian.

---

## 3. Struktur Repositori

```text
notebooks/
  01_yogyakarta_data_audit_preprocessing.ipynb
  02_yogyakarta_lstm_autoencoder_training.ipynb
  03_yogyakarta_anomaly_evaluation_alerts.ipynb
  04_yogyakarta_report_dashboard.ipynb
  05_yogyakarta_sensitivity_analysis_experiments.ipynb
  06_yogyakarta_export_deployment_models.ipynb
  README.md
reports/
  anomaly_scores.csv, alerts.csv, top_anomalies.csv
  station_anomaly_counts.csv, threshold_sensitivity.csv
  reconstruction_error_distribution.png
  sensitivity_experiment_summary.csv, sensitivity_alert_counts.csv
  sensitivity_top_anomalies.csv, sensitivity_score_distribution.png
  sensitivity_status_comparison.png
  deployment_model_export_summary.csv
artifacts/
  deployment/rain_7d/{model.keras, scaler.pkl, threshold.json, feature_config.json, training_report.json}
  deployment/wind_30d/{model.keras, scaler.pkl, threshold.json, feature_config.json, training_report.json}
data/processed/            # dibuat oleh notebook 01 (yogyakarta_weather_features.csv)
requirements-notebook.txt
anomaly_detection_sensitivity_handover_report.md / .docx   # laporan handover (root)
```

---

## 4. Workflow Notebook

| Notebook | Input → Proses → Output |
| -------- | ----------------------- |
| `01_..._preprocessing.ipynb` | `climate_data.csv` + metadata → filter DI Yogyakarta, cleaning/imputasi, feature engineering → `data/processed/yogyakarta_weather_features.csv` (22 kolom fitur harian) |
| `02_..._training.ipynb` | tabel fitur → latih baseline all-features (30 hari) → artifact baseline (`model_lstm_autoencoder.keras`, `scaler.pkl`, `threshold.json`, `feature_config.json`, `training_report.json`) |
| `03_..._evaluation_alerts.ipynb` | artifact baseline → scoring + mapping status/alert → `reports/anomaly_scores.csv`, `alerts.csv`, `top_anomalies.csv`, `station_anomaly_counts.csv`, `threshold_sensitivity.csv`, `reconstruction_error_distribution.png` |
| `04_..._report_dashboard.ipynb` | hanya membaca `reports/*` (tanpa retrain) → tampilan tabel & grafik |
| `05_..._sensitivity_analysis_experiments.ipynb` | tabel fitur → 6 konfigurasi (7d/30d × rain/wind/all) → `reports/sensitivity_*.csv/png` |
| `06_..._export_deployment_models.ipynb` | tabel fitur → retrain & export `rain_7d` + `wind_30d` → `artifacts/deployment/...`, `reports/deployment_model_export_summary.csv` |

Jalankan berurutan (01 → 06). Detail ada di [`notebooks/README.md`](notebooks/README.md).

> Semua notebook disimpan dengan **output dibersihkan**. Angka hasil & gambar analisis ada di `reports/`, bukan di dalam notebook.

---

## 5. Metodologi

Semua training memakai `seed = 42` dan split **kronologis** (bukan acak).

| Aspek | Baseline (nb02) | Sensitivity (nb05) | Export deployment (nb06) |
| ----- | --------------- | ------------------ | ------------------------ |
| Sequence length | 30 hari | 7 / 30 hari | 7 (`rain_7d`) / 30 (`wind_30d`) |
| Fitur | 22 (all_features) | sesuai grup | `rain_only` (5) / `wind_only` (7) |
| Encoder | LSTM 64 → LSTM 32 | LSTM 32 → LSTM 16 | LSTM 32 → LSTM 16 |
| Decoder | RepeatVector → LSTM 32 → LSTM 64 → TimeDistributed Dense | RepeatVector → LSTM 16 → LSTM 32 → Dense | sama seperti nb05 |
| Dropout | 0.2 | 0.15 | 0.15 |
| Max epoch / patience | 200 / 15 | 50 / 8 | 80 / 10 |
| Split train/val/test | 70% / 15% / 15% | 70% / 15% / 15% | 70% / 15% / 15% |
| Loss / optimiser | MSE / Adam (lr 0.001) | MSE / Adam (lr 0.001) | MSE / Adam (lr 0.001) |

- **Anomaly score** = weighted reconstruction error (rata-rata error kuadrat pada waktu & fitur, bobot fitur dinormalisasi).
- **Threshold** = persentil skor validasi: P95, P99, P99.5.
- **Status** (notebook 03, perbandingan ketat `>`): `score > P99.5` → `AWAS`, `> P99` → `SIAGA`, `> P95` → `WASPADA`, selain itu `NORMAL`.

---

## 6. Hasil dan Analisis

### 6.1 Baseline (all-features, 30 hari)

Distribusi status baseline (`reports/threshold_sensitivity.csv`):

| Status | Count |
| ------ | ----: |
| NORMAL | 1699 |
| WASPADA | 42 |
| SIAGA | 5 |
| AWAS | 15 |

Contoh anomali terkuat (`reports/top_anomalies.csv`): 2020-12-22 & 2020-12-23 stasiun 96851 (`ANGIN_KENCANG`, score ~15.58), 2020-12-31 stasiun 96851 (`CURAH_HUJAN_EKSTREM_DAN_ANGIN_KENCANG`, score 15.4047), 2019-03-28 stasiun 96855 (`CURAH_HUJAN_EKSTREM`, score 9.4988).

Grafik: `reports/reconstruction_error_distribution.png`.

### 6.2 Sensitivity analysis (`reports/sensitivity_experiment_summary.csv`)

| Experiment | Best val loss | Stop epoch | P95 | P99 | P99.5 | Non-normal |
| ---------- | ------------: | ---------: | --: | --: | ----: | ---------: |
| `rain_7d` | 1.2184 | 50 | 5.1374 | 14.2245 | 19.7572 | 118 |
| `wind_7d` | 0.3362 | 50 | 1.1593 | 1.6010 | 9.1012 | 187 |
| `all_7d` | 0.6527 | 50 | 2.9853 | 8.1577 | 10.9165 | 128 |
| `rain_30d` | 4.3423 | 50 | 17.5277 | 41.3714 | 43.2474 | 82 |
| `wind_30d` | 0.4430 | 26 | 1.2990 | 3.3070 | 3.7463 | 225 |
| `all_30d` | 1.5211 | 16 | 7.9365 | 15.6468 | 16.1672 | 71 |

Interpretasi: `all_30d` paling konservatif/stabil; `rain_7d` paling sensitif pada perubahan hujan jangka pendek; `wind_30d` paling aktif untuk hazard angin. Untuk deployment 1 model 1 bencana dipilih **`rain_7d`** dan **`wind_30d`**.

### 6.3 Model deployment (`reports/deployment_model_export_summary.csv`)

| Model | Hazard | Window | Fitur | Train/Val/Test | Best val loss | Stop epoch | P95 | P99 | P99.5 |
| ----- | ------ | -----: | ----- | -------------- | ------------: | ---------: | --: | --: | ----: |
| `rain_7d` | curah_hujan_tinggi | 7 | rain_only (5) | 2394 / 1014 / 937 | 0.8536 | 80 | 3.7326 | 9.1691 | 11.5498 |
| `wind_30d` | angin_kencang | 30 | wind_only (7) | 2090 / 968 / 737 | 0.4629 | 19 | 1.4882 | 3.5532 | 3.9175 |

Artifacts ada di `artifacts/deployment/`. Catatan: model deployment di-retrain terpisah dari eksperimen sensitivity, sehingga angkanya berbeda dari tabel 6.2.

Laporan lengkap (handover): `anomaly_detection_sensitivity_handover_report.md` / `.docx` (di root repo).

---

## 7. Hubungan dengan Service Deployment

Repo ini terpasang sebagai **git submodule** di [`Miniweather-Station-Dashboard/miniweather-ml-warning-service`](https://github.com/Miniweather-Station-Dashboard/miniweather-ml-warning-service) (folder `AnomalyDetectionLSTM/`).

Service tersebut:
1. membaca data IoT dari ScyllaDB,
2. membangun fitur harian yang sama seperti notebook 01,
3. menjalankan model `rain_7d` dan `wind_30d` (inference, bukan training),
4. menentukan status `NORMAL/WASPADA/SIAGA/AWAS`,
5. mengirim warning ke backend Miniweather.

Jika perangkat IoT tidak mengukur arah angin, model angin harus dilatih ulang tanpa fitur `ddd_x_sin` dan `ddd_x_cos` (lihat catatan di notebook 06).

---

## 8. Cara Menjalankan

```bash
pip install -r requirements-notebook.txt

# letakkan dataset di Dataset/datasetIDNkaggle/ lalu jalankan notebook berurutan:
jupyter notebook notebooks/01_yogyakarta_data_audit_preprocessing.ipynb
# lanjut 02 -> 06
```

Prasyarat: Python 3.10, `requirements-notebook.txt` terpasang, dan jalankan Jupyter dengan working directory `notebooks/` (notebook memakai `Path("..").resolve()`).

---

## 9. Batasan

- LSTM Autoencoder mendeteksi **anomali pola**, bukan memprediksi bencana; tidak memakai label kejadian aktual.
- Data training historis BMKG harian; data produksi berasal dari IoT (karakteristik bisa berbeda) — perlu validasi domain.
- Aggregasi hujan dari IoT perlu dikonfirmasi apakah incremental atau cumulative.
- Output model adalah **warning signal**, bukan klaim pasti terjadi bencana.
