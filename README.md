# Forecasting U.S. Financial Market Indicators: Box-Jenkins Models vs. LSTM Networks

A time series project that models and forecasts three daily U.S. market indicators from FRED: the 10-Year Treasury yield (DGS10), the NASDAQ Composite (NASDAQCOM), and the VIX volatility index (VIXCLS). It compares classical Box-Jenkins models (ARIMA–GARCH and VAR) with univariate and multivariate LSTM networks on 3-step-ahead forecasts.

Final team project for ISE 541 (Time Series and Spatial Data Analysis) at the University of Southern California, Fall 2026.

## Workflow

| Part | Model | Series |
| --- | --- | --- |
| I | ARIMA(0,1,2)–GARCH(1,1) with Student-t errors | DGS10 |
| II | VAR(3) on stationary transforms, with GARCH(1,1)-t on each residual series | DGS10, NASDAQCOM, VIXCLS |
| III | Univariate LSTM (2 stacked layers, 3-day input window) | DGS10 |
| IV | Multivariate LSTM (same architecture, 3 outputs) | DGS10, NASDAQCOM, VIXCLS |
| V | Compare RMSE, MAE, and MAPE across all models | All |

![Series with training and testing split](docs/images/series-train-test.png)

## Data

Daily observations from 9/1/2021 to 9/1/2026 (1,305 business days) from [FRED](https://fred.stlouisfed.org/): [DGS10](https://fred.stlouisfed.org/series/DGS10), [NASDAQCOM](https://fred.stlouisfed.org/series/NASDAQCOM), and [VIXCLS](https://fred.stlouisfed.org/series/VIXCLS). The data files are not included in this repository.

- Missing values are market holidays. Univariate models drop them (1,249 observations); multivariate models merge the series by date and forward-fill remaining gaps (1,289 observations).
- Each data set is split chronologically 80/20. Both training sets end on 9/2/2025, so every model forecasts 9/3–9/5/2025.
- DGS10 is first-differenced; NASDAQCOM and VIXCLS are converted to percentage log returns. ADF and KPSS tests confirm the transformed series are stationary.

## Model highlights

- **ARIMA–GARCH (DGS10):** AIC selected ARIMA(0,1,2); the MA(2) term is significant (p = 0.001). An ARCH-LM test found volatility clustering, so a GARCH(1,1) with Student-t errors was added. Its standardized residuals show no remaining autocorrelation.
- **VAR (three series):** information criteria chose order 0, so the order was set by coefficient significance. VAR(3) is the smallest order that keeps all significant lags. The strongest relationship is contemporaneous: NASDAQ and VIX residuals have a correlation of −0.73. GARCH(1,1)-t models were fitted to the residuals of all three series; VIX volatility is the most heavy-tailed (ν ≈ 4.7).
- **LSTMs:** inputs are 3-day windows of the transformed series, scaled on the training data only to avoid leakage. Forecasts are produced recursively and converted back to levels.

| ARIMA(0,1,2) forecast for DGS10 | VAR(3) forecasts for the three series |
| --- | --- |
| ![ARIMA forecast](docs/images/arima-3step-forecast.png) | ![VAR forecast](docs/images/var-3step-forecast.png) |

## Results

Forecast accuracy from running `src/ise541_forecasting.py`. The 3-step forecast covers 9/3–9/5/2025; the testing-set columns use 1-step-ahead predictions over 250–258 days and are the more reliable comparison.

| Series | Model | 3-step RMSE | 3-step MAPE (%) | Test RMSE | Test MAPE (%) |
| --- | --- | --- | --- | --- | --- |
| DGS10 | ARIMA(0,1,2) | 0.1233 | 2.74 | **0.0408** | 0.76 |
| DGS10 | VAR(3) | 0.1335 | 2.99 | 0.0413 | **0.76** |
| DGS10 | LSTM (univariate) | 0.1409 | 3.13 | **0.0408** | 0.77 |
| DGS10 | LSTM (multivariate) | **0.0847** | **1.55** | 0.0590 | 1.08 |
| NASDAQCOM | VAR(3) | 357.00 | 1.58 | **278.19** | **0.88** |
| NASDAQCOM | LSTM (multivariate) | **77.90** | **0.31** | 386.95 | 1.20 |
| VIXCLS | VAR(3) | 1.543 | 9.41 | **1.512** | **5.45** |
| VIXCLS | LSTM (multivariate) | **0.637** | **3.91** | 1.818 | 6.59 |

![DGS10 forecasts from the four models](docs/images/dgs10-forecast-comparison.png)

**Takeaways**

- The multivariate LSTM had the best 3-step forecasts for every series, but that comparison rests on only three forecasts from a single origin.
- Over the full testing set, ARIMA, VAR, and the univariate LSTM are nearly tied for DGS10, and VAR beats the multivariate LSTM for NASDAQCOM and VIXCLS.
- No model anticipated the drop in the 10-year yield from 4.22% to 4.10% over the forecast window.
- Overall, the statistical models matched or exceeded the LSTMs on the more reliable testing-set comparison, so the LSTMs added complexity without a consistent gain in accuracy.

## Repository structure

```
├── src/
│   ├── ise541_forecasting.py   # full analysis, organized as # %% cells (Parts I–V)
│   └── run_report.py           # runs the analysis cell by cell and saves all output and figures
├── docs/
│   ├── ISE541_Team_Project_Report.pdf
│   └── images/
└── requirements.txt
```

## Running the code

```bash
pip install -r requirements.txt
# Download DGS10.csv, NASDAQCOM.csv and VIXCLS.csv from FRED into src/
cd src
python run_report.py   # saves printed output and figures to src/report_outputs/
```

`ise541_forecasting.py` can also be opened as an interactive notebook in VS Code or Jupyter, since it is split into `# %%` cells.

## Notes

- The report in `docs/` was written from an earlier run. The code here extends Part II to fit GARCH models to all three VAR residual series (the report covers VIXCLS only). ARIMA and VAR results are identical between runs; LSTM results vary slightly because neural network training is not fully deterministic across environments, but the conclusions are unchanged.
- Limitations: the 3-step comparison uses a single forecast origin, and LSTM hyperparameters were not tuned. Rolling-origin evaluation and averaging LSTM results over several random seeds would make the comparison more robust.

## Team

Lilian Lee and Zih-Ya Wang — ISE 541, University of Southern California.
