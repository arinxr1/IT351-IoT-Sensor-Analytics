IT351 - Section 3 - CORRECTED EVALUATION DATA (2026-11-29)

Verification using iot_cleaned.csv:
- Dataset ends at 2020-07-20T00:03:37.264312506+00:00.
- Final hour starts 2020-07-20T00:00:00+00:00 and contains only approximately 3.62 minutes of observations.
- Its three targets are partial-hour averages (one per device), not full next-hour averages.

Correction:
- Training set: 456 records, UNCHANGED. The trained Random Forest .joblib file is UNCHANGED.
- Original test set: 114 records.
- Removed three test records whose target_timestamp equals 2020-07-20T00:00:00+00:00.
- Valid evaluation set: 111 records (file IT351_test_data.csv in this ZIP).
- The latest-hour model inputs now use the most recent COMPLETE observed hour (2020-07-19 23:00 UTC) rather than incomplete 2020-07-20 00:00 UTC.

For Section 4:
- Use IT351_test_data.csv from THIS corrected archive (111 rows), not the old archive.
- Use the same model file IT351_temp_forecast_model.joblib.
- Make predictions using model.predict(test[features]); evaluate against target_next_hour_temp using MAE and RMSE.
- For the report, explain 570 modeling candidates, 456 training records, 114 original test candidates, 3 excluded, 111 final evaluation records.
- Do not claim an accuracy or model metric until it is actually calculated.

This correction addresses incomplete final-hour targets only. It does not address possible sensor outliers.
