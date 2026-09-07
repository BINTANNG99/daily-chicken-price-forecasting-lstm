# Methodology audit

This file documents methodological problems in the existing notebook without changing its code or rewriting the history of the project.

## The data provenance is not documented

The notebook loads a local file named `harga ayam update.xlsx`. Nothing in the notebook identifies:

- the original publisher or collector;
- the market or geographic coverage;
- the type or grade of chicken;
- whether the quoted price is per kilogram, per animal, or another unit;
- the collection procedure;
- the license or permission for redistribution.

The code labels the numeric values in rupiah, but the economic meaning of one quoted price unit cannot be established from the notebook alone.

The repository should therefore avoid claims about a specific market or official price series until the original source is verified.

## Zero-price replacement is an unverified assumption

Every price equal to zero is converted to missing:

```python
df_clean['Harga'] = df_clean['Harga'].replace(0, np.nan)
```

The first two raw records shown by the notebook contain zero. The code assumes those values mean missing or invalid data. No source documentation is cited to establish that meaning.

If zero is only a sentinel for unavailable data, replacement is reasonable. If it has another meaning, the transformation changes the observed series incorrectly. The current files cannot distinguish those possibilities.

## Interpolation is performed before the temporal split

The notebook constructs the full 2022-01-01 to 2026-03-31 series, replaces zeros, interpolates missing values, and backward-fills the beginning before the train/test split is defined.

Linear interpolation can use observations on both sides of a gap. If a gap crosses the eventual split boundary, a training value can be influenced by a future observation. Even when a gap lies entirely in the holdout period, the resulting target value is partly constructed from later observations rather than independently observed.

The notebook does not report the dates or count of interpolated observations, so the extent of this problem cannot be quantified from saved output.

A corrected experiment should define the temporal evaluation boundary first and use an imputation strategy that respects information available at each prediction time.

## The scaler itself is handled more carefully

`MinMaxScaler` is fitted on the first 80% of the price series:

```python
scaler.fit(harga_values[:split_idx])
```

and only then applied to the complete series.

That part avoids using the future minimum or maximum to estimate the scaling parameters. Scikit-learn documents the scaler here:

https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MinMaxScaler.html

This does not remove the earlier interpolation issue.

## The configuration search is not exhaustive

The notebook constructs all combinations of:

- 3 window sizes;
- 3 unit counts;
- 3 dropout rates;
- 3 batch sizes;
- 3 learning rates.

That Cartesian product contains:

```math
3^5 = 243
```

possible configurations.

The code then ignores that generated list and manually defines 12 `selected_configs`. Only those 12 are trained.

The configuration with window 90, 128 units, dropout 0.1, batch size 64, and learning rate 0.001 records the lowest MAPE among those 12. It should be called the selected or lowest-MAPE tested configuration, not an optimized global configuration.

## The holdout is used for tuning, early stopping, and evaluation

This is the largest evaluation problem.

For every configuration:

```python
model_exp.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    ...
)
```

The same holdout values are then used to calculate MAPE and select the lowest-MAPE configuration.

The final model is rebuilt and again trained with:

```python
validation_data=(X_test_final, y_test_final)
```

Early stopping and learning-rate reduction therefore use the same holdout. The notebook then reports MAE, RMSE, MAPE, and R² on it as the final test result.

The holdout is not independent because it influenced:

1. hyperparameter/configuration selection;
2. stopping time for the candidate models;
3. stopping time and learning rate of the final model;
4. the reported final performance.

Scikit-learn's data-leakage guidance states that test data should not be used to make model choices:

https://scikit-learn.org/stable/common_pitfalls.html

A defensible redesign would use chronological partitions such as:

- training period;
- validation/development period for architecture, hyperparameters, and early stopping;
- untouched final test period.

Rolling-origin or walk-forward evaluation would give additional evidence about temporal stability.

## The notebook's "not overfit" rule has no documented basis

The notebook calculates:

```python
gap = abs(train_loss[-1] - val_loss[-1])
```

and declares:

- gap < 0.002: not overfit;
- gap < 0.005: slightly overfit;
- otherwise: overfit.

No empirical calibration or literature source is given for those thresholds.

Loss-gap magnitude also depends on target scaling, loss definition, dataset, and training procedure. A difference of 0.002 has no universal interpretation.

The final epoch is also not the restored best epoch: early stopping reports restoring the model to epoch 4, while the code compares the final recorded training and validation losses at epoch 19. That makes the printed overfitting diagnosis even less directly connected to the weights actually retained.

## The MAPE quality labels are unsupported

The notebook labels:

- MAPE < 5% as "Sangat Akurat";
- 5-10% as "Akurat";
- 10-20% as "Cukup Baik";
- >20% as "Perlu Perbaikan".

The project does not cite a source or define an application-specific loss threshold that makes those categories valid for this chicken-price series.

The measured MAPE can be reported. The qualitative label should not be treated as evidence.

MAPE also becomes undefined when an actual target equals zero. In this processed series all zero values are replaced before modeling, so the specific final MAPE calculation does not divide by zero. That does not justify the qualitative thresholds.

## The 91-day recursive forecast is not validated by the one-step holdout metrics

Training sequences use prior observed prices to predict the next value. During the April-June forecast, the notebook predicts recursively:

1. predict day 1 from the last observed window;
2. insert that prediction into the window;
3. predict day 2 using a window that now contains a model prediction;
4. repeat for 91 days.

The error process changes as the horizon grows because forecast errors can feed into later inputs.

The reported holdout MAE of Rp507.68 and MAPE of 1.6180% do not quantify performance at horizons of 30, 60, or 91 recursive days. No historical backtest of equivalent multi-step horizons is included.

A useful next experiment would simulate historical 91-day recursive forecasts from several past origins and measure error as a function of forecast horizon.

## The interval labelled 95% CI is not a validated 95% interval

The notebook defines the margin at horizon \(t\) as:

```math
m_t = 1.96 \times RMSE \times \sqrt{\frac{t}{n_{\text{test}}}}
```

and plots:

```math
\hat{y}_t \pm m_t.
```

The files provide no derivation showing that this expression is a sampling confidence interval or a predictive interval for the LSTM.

There is no check that:

- forecast residuals satisfy the assumptions required by the formula;
- recursive forecast errors follow the same distribution as one-step errors;
- the bounds contain approximately 95% of future observations;
- temporal dependence in residuals is handled.

The phrase `95% Confidence Interval` therefore overstates what the code has established. The current output should be described as heuristic error bands unless an interval method is derived and calibrated.

## Stationarity results are narrower than the notebook's wording suggests

`adfuller` records p = 0.0070 for the processed original series. Under the default ADF specification, that is evidence against the unit-root null for that transformed series.

It does not prove every form of stationarity, and it does not establish the suitability of the LSTM architecture.

Statsmodels documentation:

https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.adfuller.html

## The ACF/PACF plots do not select the windows in code

The notebook plots ACF and PACF through lag 90 and says the lag where ACF enters its confidence region can guide the tested window size.

The actual tested windows are simply hard-coded as 30, 60, and 90. No cell extracts a specific ACF/PACF lag and maps it to those values.

The plots are valid exploratory diagnostics, but the current notebook does not establish that they mathematically selected the lookback windows.

## What the existing notebook supports

The notebook supports these statements:

- the local file contains 1,551 rows and four raw columns;
- the processed daily series covers 2022-01-01 through 2026-03-31;
- the model uses only lagged values of the single price variable;
- 12 LSTM configurations are evaluated;
- window 90 / units 128 / dropout 0.1 / batch 64 / learning rate 0.001 records the lowest MAPE among those 12;
- the retrained final model records MAE Rp507.68, RMSE Rp946.44, MAPE 1.6180%, and R² 0.8842 on the reused development holdout;
- the notebook recursively generates 91 daily forecasts for April-June 2026.

The notebook does **not** support these stronger statements:

- the data represent a specific city or official market;
- the chosen architecture is globally optimal;
- MAPE 1.6180% is an unbiased final test estimate;
- the model is proven not to overfit;
- the April-June 2026 recursive forecast has 1.6180% expected MAPE;
- the plotted bounds have validated 95% coverage;
- the forecast is ready for operational or financial decision-making.
