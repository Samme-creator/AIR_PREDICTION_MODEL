# Pakistan Air Quality: AQI Category Classification

Predicts the AQI category for 10 Pakistani cities from pollutant, weather and time data, without using PM2.5.

**Live demo:** [https://YOUR-USERNAME.github.io/YOUR-REPOSITORY/](https://samme-creator.github.io/AIR_PREDICTION_MODEL/)

## Data
21,840 hourly records starting 6 November 2025, from the Hugging Face dataset
`jason1966/ahsanneural_pakistan-air-quality-and-weather-10-cities`.

## Method
- Removed PM2.5, because the AQI category is calculated from it (target leakage).
- Added cyclic hour features, 3-hour rolling means and hourly changes per city.
- Compared Logistic Regression, Decision Tree, Random Forest and HistGradientBoosting.
- Tuned the best model, HistGradientBoosting.

## Results
| Test | Accuracy |
|---|---|
| Random 80/20 split | 98.24% |
| Time-based split | 94.63% |
| Time-based, without month and season | 94.84% |

## Files
| File | Purpose |
|---|---|
| `index.html` | Project report and prediction form |
| `model.json` | Exported model used by the form |
| `export_model.py` | Notebook cell that creates `model.json` |
| `AIR_POLLUTION_HOTSPOT_DISCOVERY_FINAL_v2.ipynb` | Full analysis and training |

## Run locally
Run `python -m http.server` in this folder, then open http://localhost:8000.

## Limitations
- Trained on about three months of data, so other seasons are untested.
- PM10 is closely related to PM2.5 and likely explains much of the accuracy.
- AQI limits follow the dataset (pre-2024 US EPA) and are applied to hourly readings.
- It classifies the current hour and does not forecast future air quality.
- 
