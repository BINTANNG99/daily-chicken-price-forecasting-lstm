# Daily Chicken Price Forecasting with LSTM

This repository contains a univariate daily-price forecasting experiment implemented in Jupyter Notebook. The input file is named `harga ayam update.xlsx`, so the project is documented as chicken-price forecasting. The notebook itself does not identify the market, geographic area, product grade, price basis, or public source of the data.

The loaded table contains 1,551 rows with four fields: year, month, day, and price. The notebook reconstructs a daily index from 1 January 2022 through 31 March 2026 and forecasts 1 April through 30 June 2026.

## Data preparation

The raw notebook records an initial value of `0` for some price observations. The preprocessing pipeline:

1. strips whitespace from month labels;
2. maps Indonesian month names to month numbers;
3. combines year, month, and day into a date;
4. averages observations when multiple rows map to the same date;
5. reindexes to a complete daily calendar;
6. replaces every price equal to zero with missing;
7. fills missing values with linear interpolation;
8. backward-fills any missing values that remain at the start.

After this process, the notebook contains 1,551 daily observations and reports no remaining missing values. The processed series has a mean of Rp29,568.75, median Rp29,200, minimum Rp21,760, and maximum Rp43,600.

Replacing zero with missing is an assumption made by the notebook. The files available here do not document whether zero is an invalid sentinel, a recording error, or a legitimate value. The project therefore cannot establish that every replacement is substantively correct.

The data source is also undocumented. The repository should not claim a specific city, market, institution, chicken type, or unit such as Rp/kg unless that information is verified from the original data source.

## Time-series setup

The notebook runs an Augmented Dickey-Fuller test on the processed series and records:

- ADF statistic: -3.5395
- p-value: 0.0070

Under the default `statsmodels` ADF specification used in the code, the null hypothesis is a unit root. The recorded p-value leads the notebook to reject that null at the 5% level. The ADF result does not by itself determine that an LSTM is appropriate or that differencing is unnecessary for every forecasting objective. See the [`adfuller` documentation](https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.adfuller.html).

ACF and PACF plots are generated up to 90 daily lags. The notebook then evaluates lookback windows of 30, 60, and 90 days. The code does not contain a formal rule that derives those three windows from the ACF/PACF values, so the plots should be treated as exploratory context rather than a demonstrated window-selection procedure.

Price values are scaled with `MinMaxScaler(feature_range=(0, 1))`. The scaler is fitted only on the first 80% of the price series and then applied to the full series, which is consistent with avoiding test information when estimating the scaler's minimum and maximum. Scikit-learn documents the transformation here: [`MinMaxScaler`](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MinMaxScaler.html).

For each window size \(w\), the model input contains the previous \(w\) daily prices and the target is the following day's price.

## Model and configuration search

Each candidate model contains two stacked LSTM layers with dropout after each LSTM and one dense output neuron. LSTM was introduced by Hochreiter and Schmidhuber (1997); the implementation used here is TensorFlow/Keras `LSTM`. [Original paper](https://doi.org/10.1162/neco.1997.9.8.1735) · [TensorFlow documentation](https://www.tensorflow.org/api_docs/python/tf/keras/layers/LSTM)

The notebook defines a larger Cartesian parameter space but does **not** evaluate all of it. It manually evaluates 12 configurations drawn from:

- lookback window: 30, 60, or 90 days;
- LSTM units: 32, 64, or 128;
- dropout: 0.1, 0.2, or 0.3;
- batch size: 16, 32, or 64;
- learning rate: 0.001, 0.0005, or 0.0001.

Each configuration is trained for at most 50 epochs with early stopping. The configuration with the smallest recorded MAPE is:

| Parameter | Value |
|---|---:|
| Window | 90 days |
| LSTM units | 128 |
| Dropout | 0.1 |
| Batch size | 64 |
| Learning rate | 0.001 |
| Recorded MAPE during configuration comparison | 1.6063% |

Calling this configuration "best" means only **best among the 12 configurations that were actually tested under this notebook's evaluation procedure**. It is not evidence of a global optimum.

## Evaluation recorded by the notebook

The final model is rebuilt with the selected configuration and trained for up to 150 epochs. Early stopping restores the weights from epoch 4 after training stops at epoch 19.

The notebook evaluates 293 observations dated 12 June 2025 through 31 March 2026 and records:

| Metric | Value |
|---|---:|
| MAE | Rp507.68 |
| RMSE | Rp946.44 |
| MAPE | 1.6180% |
| R² | 0.8842 |

The metrics are calculated as:

```math
\mathrm{MAE}=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
```

```math
\mathrm{RMSE}=
\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
```

```math
\mathrm{MAPE}=
\frac{100}{n}
\sum_{i=1}^{n}
\left|
\frac{y_i-\hat{y}_i}{y_i}
\right|
```

The notebook labels MAPE below 5% as "Sangat Akurat". That threshold is not justified by a source or comparison in the project and is therefore not used as an evaluation claim in this README.

More importantly, the 293-observation holdout is reused during model development. It is passed to Keras as `validation_data` for all 12 configuration experiments, used to choose the configuration with the lowest MAPE, reused for early stopping of the final model, and then reported again as the model's test result. The reported metrics are therefore performance on a **development holdout**, not an untouched final test set. Test data should not be used to make model-selection decisions because this can produce optimistic performance estimates. See scikit-learn's [data leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html).

There is a second preprocessing concern: zero replacement, daily reindexing, interpolation, and backward filling are performed before the temporal split. If any training-period missing value is filled using a later observation that falls beyond the eventual split boundary, future information enters the training series. The notebook does not report where the interpolated observations occur, so the size of this effect cannot be determined from the available output.

## April-June 2026 forecast

The final section recursively forecasts 91 days from 1 April through 30 June 2026. Each predicted value is inserted back into the lookback window and becomes input for later forecasts.

The notebook records these monthly mean forecasts:

| Month | Mean forecast |
|---|---:|
| April 2026 | Rp36,158 |
| May 2026 | Rp36,085 |
| June 2026 | Rp36,041 |

These 91-day recursive forecasts are a different prediction problem from the one-step-ahead holdout evaluation. Errors can propagate as predicted values replace observed values in subsequent inputs. The recorded MAE, RMSE, MAPE, and R² therefore do not validate forecast accuracy across the full 91-day recursive horizon.

The notebook also plots bounds labelled `95% Confidence Interval`, calculated as:

```math
m_t = 1.96 \times \mathrm{RMSE}\times\sqrt{\frac{t}{n_{\text{test}}}}
```

and then adds and subtracts \(m_t\) from the recursive forecast. The notebook provides no probabilistic derivation, residual-distribution analysis, calibration experiment, or empirical coverage test for this formula. These bounds should therefore be treated as **heuristic error bands**, not as a validated 95% confidence or prediction interval.

A fuller audit is available in [`METHODOLOGY.md`](METHODOLOGY.md).

## Running the notebook

Install the dependencies:

```bash
pip install -r requirements.txt
```

Place the authorized input workbook where the notebook can read:

```text
harga ayam update.xlsx
```

Then run the notebook cells in order. The final download cell uses `google.colab.files`, so that cell is specific to Google Colab.

## References

- Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory*. Neural Computation, 9(8), 1735-1780. https://doi.org/10.1162/neco.1997.9.8.1735
- TensorFlow. `tf.keras.layers.LSTM`. https://www.tensorflow.org/api_docs/python/tf/keras/layers/LSTM
- Scikit-learn. `MinMaxScaler`. https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MinMaxScaler.html
- Scikit-learn. *Common pitfalls and recommended practices*. https://scikit-learn.org/stable/common_pitfalls.html
- Statsmodels. `adfuller`. https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.adfuller.html
