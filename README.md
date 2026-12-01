# Rain Prediction in Australia with Decision Trees

Predicting whether it will **rain tomorrow** at an Australian weather station from today's weather observations, using a decision tree and a random forest with scikit-learn.

## Problem

The Rain in Australia dataset contains about 10 years of daily weather observations from many Australian weather stations. The goal is to build a fully automated system that uses today's weather data for a location to predict whether it will rain there tomorrow (`RainTomorrow`: Yes / No).

## Data

[Rain in Australia](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package) on Kaggle, file `weatherAUS.csv`: **145,460 daily observations** with 23 columns (temperature, rainfall, evaporation, sunshine, wind, humidity, pressure, cloud cover, location, ...). The notebook downloads it automatically with `kagglehub`.

## Approach

1. **Time-based split**: training data up to 2014, validation on 2015, test on 2016–2017, so the model is always evaluated on the future
2. **Preprocessing**: mean imputation of missing numeric values, `MinMaxScaler`, one-hot encoding of categorical columns (all fitted on the training set only)
3. **Decision tree**: baseline tree, visualization (`plot_tree`, `export_text`) and feature importance
4. **Overfitting and hyperparameter tuning**: `max_depth` (error curve for depths 1–20) and `max_leaf_nodes`
5. **Random forest**: 100 trees, feature importance, final evaluation on the test set

## Results (validation accuracy)

| Model | Train | Validation |
|---|---|---|
| Always predict "No" (baseline) | – | 0.788 |
| Decision tree (no limits) | 1.000 | 0.792 |
| Decision tree, `max_depth=3` | 0.829 | 0.833 |
| Decision tree, `max_depth=7` | – | 0.845 |
| Decision tree, `max_leaf_nodes=128` | 0.848 | 0.844 |
| **Random forest (100 trees)** | 1.000 | **0.857** |

- An unrestricted decision tree memorizes the training data (depth 48) and is barely better than always predicting "No".
- Limiting the depth or the number of leaves reduces overfitting and improves validation accuracy.
- The random forest gives the best validation accuracy.
- `Humidity3pm` is by far the most important feature, followed by sunshine, pressure and rainfall.

> These scores were produced before preprocessing was changed to be fitted on the training set only; re-running the notebook may change them slightly and also adds the test-set score.

## How to run

Open `DecisionTree.ipynb` in Google Colab, or locally:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn kagglehub jupyter
jupyter notebook DecisionTree.ipynb
```

Downloading the data locally may require [Kaggle API credentials](https://www.kaggle.com/docs/api).

## Tech stack

Python · pandas · NumPy · Matplotlib · Seaborn · scikit-learn · kagglehub
