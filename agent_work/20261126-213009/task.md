# Bike Temporal Regression

Task type: regression. Primary metric: RMSE. Predict hourly bike rental count cnt. Rows are chronological and test follows training in time.
Read data from PostgreSQL tables `train`, `test`, and `sample_submission`.
Target column: `cnt`. Identifier column: `id`, not a feature.
Produce one prediction per test id, matching the sample submission columns.


Данные выгружены агентом из PostgreSQL: train.csv, test.csv, sample_submission.csv, data_dictionary.csv.
