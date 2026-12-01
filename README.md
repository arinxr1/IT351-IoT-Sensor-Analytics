# IoT Sensor Analytics & Temperature Forecasting

An IT351 team project at Qassim University combining data preparation, exploratory analysis, next-hour temperature prediction, and an interactive **Streamlit** dashboard.

The dashboard explores historical readings from **three IoT devices**, filters them by device and date, and compares observed temperatures with a **Random Forest Regressor**. Analysis and model development were performed in **Google Colab**.

![Actual and predicted next-hour temperatures](assets/actual_vs_predicted.png)

## Run the dashboard

Use Python 3.11 or 3.12. From this project's folder:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The compact data are included, so the dashboard opens without uploading the original dataset. It has three tabs: **Sensor readings**, **Prediction evaluation**, and **Next-hour forecast**. The forecast button runs the saved model on the last complete historical input hour. It does not connect to live sensors or retrain the model.

## What the project does

- Inspect sensor data, remove exact duplicates, and convert timestamps to UTC.
- Explore temperature and humidity through hourly averages and device summaries.
- Predict the next hour's average temperature using device ID, current temperature and humidity, two temperature lags, and hour of day.
- Train on the earlier period and evaluate on later timestamps without random shuffling.
- Compare Random Forest predictions with a persistence baseline (next temperature equals current temperature).
- Filter sensor trends by device and date, compare the 111 held-out predictions by device, and export readings or predictions.
- Generate a historical next-hour forecast using the saved model. Sidebar date filters apply to Sensor readings; evaluation uses the full held-out period.

## Data and corrected results

| Item | Value |
|---|---:|
| Original readings | 405,184 |
| Exact duplicates removed | 13 |
| Cleaned readings | 405,171 |
| Devices | 3 |
| Hourly observations for exploration | 579 |
| Modeling candidates | 570 |
| Training records | 456 |
| Original test candidates | 114 |
| Incomplete final-hour targets excluded | 3 |
| Final evaluation records | 111 |
| Random Forest MAE | 0.238471 °C |
| Random Forest RMSE | 0.353717 °C |
| Persistence baseline MAE | 0.276688 °C |
| Persistence baseline RMSE | 0.410726 °C |

The held-out target hours run from **18 July 2020 11:00 UTC to 19 July 2020 23:00 UTC**. The last source hour begins on 20 July at 00:00 UTC but contains only about 3.6 minutes of readings. Its three targets are excluded. The 579-row exploratory series retains that partial bin and labels it in the dashboard. The trained model is unchanged.

These are regression error measures, not an accuracy percentage. The dataset spans roughly eight days and three devices; these results alone do not establish performance on other devices or future deployments. Seven zero-temperature readings remain in the original analysis and need domain review before operational use.

## Files

| Path | Purpose |
|---|---|
| `app.py` | Streamlit dashboard |
| `dashboard_data.py` | Reading, filtering, and metric calculations |
| `prepare_hourly.py` | Rebuild hourly data from a cleaned CSV |
| `notebooks/01_Data_Preprocessing.ipynb` | Google Colab data preparation |
| `notebooks/02_EDA_Visualization.ipynb` | Google Colab exploratory analysis |
| `notebooks/03_Model_Preparation_Training.ipynb` | Google Colab model training and corrected split |
| `notebooks/04_Model_Evaluation.ipynb` | Corrected model evaluation; local or Google Colab |
| `models/` | Trained Random Forest pipeline |
| `data/` | Compact hourly data, test data, predictions, and metrics |
| `assets/actual_vs_predicted.png` | Figure for the project and LinkedIn |
| `docs/` | Publishing instructions, methodology notes, and LinkedIn draft |

## Reproduce the work

1. Obtain `iot_telemetry_data.csv` from the source below. Open notebook 01 in Google Colab and upload it; download the generated `iot_cleaned.csv`.
2. Open notebook 02 in Colab and upload `iot_cleaned.csv` to reproduce the exploratory analysis.
3. Open notebook 03 in a fresh Colab runtime and upload `iot_cleaned.csv`. It creates the corrected Section 3 model outputs ZIP.
4. Open notebook 04 in a fresh Colab runtime and upload that model outputs ZIP. Alternatively, run notebook 04 locally from this repository. The notebook regenerates predictions, metrics, and the evaluation figure.
5. If updating the dashboard with a new run, copy the resulting `predictions.csv` and `metrics.csv` into `data/`. Keep the associated model, test records, and model metadata together.

For the bundled model use **scikit-learn 1.6.1**, the version used to save it. Only load model files from sources you trust.

## Dataset source

The original file is consistent with Gary A. Stafford's [Environmental Sensor Telemetry Data on Kaggle](https://www.kaggle.com/datasets/garystafford/environmental-sensor-data-132k): matching filename, schema, device identifiers, and row count. The full raw and cleaned CSVs are omitted to keep this repository small; download the original from its publisher. See the source page for its data license.

## Team

This is a collaborative IT351 project by **Arin Alfallaj, Alanoud Alsalman, Jumanah Alharbi, and Lubna Alrawaf** at Qassim University. The package combines the team's data preparation, visualization, training, evaluation, and dashboard work. Arin's contribution includes data preparation and model training.

## Validation

The bundled model was run on all 111 corrected test records. Its predictions match the corresponding previously exported predictions. The final supplied dashboard has been adapted to this repository’s data and model folders. Execution checks are recorded in the validation notes. See `docs/VALIDATION.md` for the final execution checks.
