# Notebook Workflow — Yogyakarta LSTM Autoencoder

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
- Ringkasan hasil & analisis: `../README.md` (bagian 6) dan `../reports/anomaly_detection_sensitivity_handover_report.md`.
- Catatan deployment (nb06): jika perangkat IoT tidak mengukur arah angin, latih ulang model angin tanpa `ddd_x_sin` dan `ddd_x_cos`.
