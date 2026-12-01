# Validation — 29 November 2026

- Loaded the supplied model with scikit-learn 1.6.1 and predicted all 111 corrected test records.
- Predictions match the same observations in the earlier 114-record export to an absolute tolerance of 1e-12.
- Verified 37 evaluated predictions per device and recomputed all metrics and persistence baselines.
- Matched every actual test target to the corresponding hourly sensor value.
- Checked Python and notebook code syntax after removing notebook magic commands from the syntax check only.
- Executed the Streamlit app with its AppTest runner: all devices, one device, 12 July with no evaluation data, and the incomplete final hour on 20 July. No application exceptions occurred.
- Default dashboard metrics: MAE 0.238 °C, RMSE 0.354 °C. Empty evaluation ranges display N/A.
- Inspected the exported results figure for legibility.

Tested environment: Python 3.12, pandas 2.3.3, NumPy 2.5.5, scikit-learn 1.6.1, Streamlit 1.67.0, Plotly 6.9.0, joblib 1.6.0.

The original data-preparation and training notebooks were not rerun from the full raw dataset during packaging. Their logic was retained, the current executed training outputs were used, and the training notebook was pinned to scikit-learn 1.6.1. These checks were performed before the GitHub upload; no cloud app deployment was performed.

## Dashboard update — 1 December 2026

- Integrated the final supplied dashboard with all three tabs; changed only repository file paths and clarified filter/partial-hour captions.
- AppTest passed: all devices, each device, each comparison selection, 12 July and the partial final day. Evaluation stays on the full 111-record test period.
- Clicked the next-hour forecast button for each of the three devices; every forecast succeeded without application errors.
- Rechecked saved model predictions against all 111 bundled values (absolute tolerance 1e-12).
- Model, latest input file and hourly readings exactly match the newly supplied final ZIP.

Tested with Python 3.12.14, streamlit 1.67.0, pandas 2.2.3, numpy 2.3.5, scikit-learn 1.6.1, plotly 6.9.0, joblib 1.5.3.
