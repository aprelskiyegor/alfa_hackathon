# Credit Default Ap

Task type: binary classification. Primary metric: Average Precision (AP). Predict whether the client defaults on payment next month. Positive class is 1.
Read data from PostgreSQL tables `train`, `test`, and `sample_submission`.
Target column: `default_next_month`. Identifier column: `id`, not a feature.
Produce one prediction per test id, matching the sample submission columns.


Данные выгружены агентом из PostgreSQL: train.csv, test.csv, sample_submission.csv, data_dictionary.csv.
