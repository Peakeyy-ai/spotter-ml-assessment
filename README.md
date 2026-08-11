\# Spotter Freight Rate Prediction — Machine Learning Assessment



\## Overview



This project predicts freight load rates using historical shipment data.



I developed a time-aware machine learning pipeline that includes:



\- Data quality checks and preprocessing

\- Training-only missing-value imputation

\- Date and cyclical time features

\- Geographic feature engineering

\- Distance and interaction features

\- CatBoost regression

\- XGBoost regression

\- Neural-network experimentation

\- Temporal validation

\- CatBoost/XGBoost ensemble modeling

\- Final validation predictions for 12,000 loads

\- December 2025 scenario predictions



\## Final Model



The final submission uses an ensemble of:



\- CatBoost: \*\*74%\*\*

\- XGBoost: \*\*26%\*\*



Both models were trained using a log-transformed target and predictions were transformed back to the original dollar scale.



\## Validation Strategy



Because freight rates can change over time, I used a chronological split rather than a random split.



| Dataset | Period | Purpose |

|---|---|---|

| Training | Before September 2025 | Model development |

| Development | September 2025 | Ensemble-weight selection |

| Final test | October 2025 | Held-out evaluation |



October was not used to select the ensemble weights.



\## Results



\### October held-out test



| Model | MAE | RMSE | R² | MAPE |

|---|---:|---:|---:|---:|

| CatBoost | $126.46 | $653.18 | 0.8174 | 5.86% |

| XGBoost | $127.35 | $653.17 | 0.8174 | 5.90% |

| \*\*Final Ensemble\*\* | \*\*$125.70\*\* | \*\*$652.93\*\* | \*\*0.8175\*\* | \*\*5.82%\*\* |



The final ensemble slightly outperformed both individual models on the held-out October data.



\## Feature Engineering



I created:



\- Month, day, day-of-week and day-of-year features

\- Cyclical month and weekday features

\- Squared and log-transformed distance

\- Latitude and longitude differences

\- Geographic distance

\- Distance × quote signal

\- Distance × market index

\- Weight × distance

\- Weight per distance

\- Quote signal × market index



\## Data Quality



I identified missing and invalid weight values and missing market-index values.



For weight:



\- Non-positive values were treated as invalid.

\- Missing values were imputed using the training-set median.



For market index:



\- Missing values were imputed using the training-set median.



This prevented information from future periods from entering the training process.



\## Neural Network Experiment



I also experimented with a neural-network regression approach.



After comparison with the tree-based models, I did not use the neural network in the final ensemble because the tuned CatBoost and XGBoost models provided stronger and more suitable performance for this structured tabular problem.



\## Final Validation Predictions



The final ensemble was applied to all 12,000 unseen validation loads.



Output: validation\_predictions.csv

