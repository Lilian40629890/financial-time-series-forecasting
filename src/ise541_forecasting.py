# 541

# %%
%pip install PythonTsa
%pip install matplotlib
%pip install scikit-learn
%pip install statsmodels
%pip install arch
%pip install keras
%pip install tensorflow

# %%
import pandas as pd 
import numpy as np
from PythonTsa.CheckStationarynInvertible import isstationary, isinvertible
from PythonTsa.True_acf import Tacf_pacf_fig
from PythonTsa.plot_acf_pacf import acf_pacf_fig
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.api import VAR
from PythonTsa.ModResidDiag import plot_ResidDiag
from PythonTsa.datadir import getdtapath
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from arch import arch_model
from statsmodels.graphics.api import qqplot
from PythonTsa.LjungBoxtest import plot_LB_pvalue
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    mean_absolute_percentage_error
)
from PythonTsa. plot_multi_ACF import multi_ACFfig
from PythonTsa.plot_multi_Q_pvalue import MultiQpvalue_plot
from numpy import array
from keras.models import Sequential
from keras.layers import LSTM, Dense

# %%
df_nas = pd.read_csv('NASDAQCOM.csv')
df_vix = pd.read_csv('VIXCLS.csv')
df_dgs = pd.read_csv('DGS10.csv')

print(df_nas.head())
print(df_vix.head())
print(df_dgs.head())




















# %%
#Part I
#Use Box-Jenkins statistical methods to build a time series model (e.g. ARIMA) for 10-Year U.S. Treasury Constant Maturity Rate (DGS10) alone.
# drop na values
dgs_1 = df_dgs.dropna()
print(dgs_1.head())
# print(df_dgs.head())
# print(len(dgs_1))

# %%
# split training and testing data
dgs_1_training, dgs_1_testing = train_test_split(dgs_1, test_size=0.2, shuffle=False)
# print(len(dgs_1_testing))

# dgs_1_training = dgs_1.split
# dgs_1_testing = dgs_1.split
dgs_1_training = pd.Series(dgs_1_training["DGS10"])
dgs_1_testing = pd.Series(dgs_1_testing["DGS10"])

dgs_1_training = dgs_1_training.reset_index(drop=True)

# %%
# run stationarity test
def is_stationary(series, name='', alpha=0.05):
    series = series.dropna()

    # ADF 檢定：H0 = 有單根（不平穩），p < 0.05 → 平穩
    adf_stat, adf_p, *_ = adfuller(series, autolag='AIC')

    # KPSS 檢定：H0 = 平穩，p < 0.05 → 不平穩
    kpss_stat, kpss_p, *_ = kpss(series, regression='c', nlags='auto')

    adf_ok  = adf_p < alpha
    kpss_ok = kpss_p >= alpha

    print(f'===== {name} =====')
    print(f'ADF  統計量 = {adf_stat:.4f}, p = {adf_p:.4f} → {"平穩" if adf_ok else "不平穩"}')
    print(f'KPSS 統計量 = {kpss_stat:.4f}, p = {kpss_p:.4f} → {"平穩" if kpss_ok else "不平穩"}')

    if adf_ok and kpss_ok:
        print('結論：平穩\n')
    elif not adf_ok and not kpss_ok:
        print('結論：不平穩 → 需要差分\n')
    else:
        print('結論：兩個檢定結果不一致，建議差分後再檢定\n')

    return adf_ok and kpss_ok

# 原始序列
print(is_stationary(dgs_1_training))

#%%
dgs_1_training.plot();plt.show()

#%%
# differencing series and run test again 
dgs_diff = dgs_1_training.diff().dropna()
print(is_stationary(dgs_diff, 'DGS10 一階差分'))

#%%
# acf and pacf plot
dgs_diff.plot();plt.show()

acf_pacf_fig(dgs_diff, both = True, lag = 36)
plt.show()

#%%
#model selection 
from statsmodels.tsa.stattools import arma_order_select_ic

# dgs_diff = dgs_1['DGS10'].diff().dropna()

res = arma_order_select_ic(dgs_diff, max_ar=5, max_ma=5,
                           ic=['aic', 'bic', 'hqic'], trend='n')

print('AIC 表格（列 = p，欄 = q）：');  print(res.aic.round(2))
print('BIC 表格：');                   print(res.bic.round(2))
print('HQIC 表格：');                  print(res.hqic.round(2))

print('AIC 最佳 (p, q)  =', res.aic_min_order)
print('BIC 最佳 (p, q)  =', res.bic_min_order)
print('HQIC 最佳 (p, q) =', res.hqic_min_order)


#%%
# fit with the best p and q  
# arima(0,1,0)
arima010 = ARIMA(dgs_1_training, order=(0, 1, 0), trend="n"). fit()
print (arima010. summary ())

#%%
#residual analysis
resid_1_010 = arima010.resid
print(stats.normaltest(resid_1_010))
plot_ResidDiag (resid_1_010, noestimatedcoef = 1, nolags = 20, lag = 25)


#%%
# arima(0,1,2)
arima012 = ARIMA(dgs_1_training, order=(0, 1, 2), trend="n"). fit()
print (arima012. summary ())

#%%
#residual analysis
resid_1_012 = arima012.resid
print(stats.normaltest(resid_1_012))
plot_ResidDiag (resid_1_012, noestimatedcoef = 3, nolags = 20, lag = 25)

# reassure there is arch effect
print(acorr_ljungbox(resid_1_012**2, lags=[5, 10, 15, 20]))

lm_stat, lm_p, f_stat, f_p = het_arch(resid_1_012, nlags=10)
print("ARCH LM p-value:", lm_p)

#%%
#Garch model selection 
for (p, q) in [(1, 1), (2, 1), (1, 2), (2, 2)]:
    m = arch_model(resid_1_012, p=p, q=q, mean='Zero').fit(disp='off')
    print(f'GARCH({p},{q}):  LogLik = {m.loglikelihood:.2f}   AIC = {m.aic:.2f}   BIC = {m.bic:.2f}')


# %%
# build a garch model for the residuals
garch_1_012 = arch_model(resid_1_012, mean='Zero', vol='GARCH', dist = "t", p=1, q=1, rescale=False)
resid_garch_1_012 = garch_1_012.fit(disp='off')
print(resid_garch_1_012.summary())



#%%
garchresid_1_012 = resid_garch_1_012.std_resid
plot_LB_pvalue(garchresid_1_012, noestimatedcoef=3, nolags=36)
plt.show()
plot_LB_pvalue(garchresid_1_012**2, noestimatedcoef=3, nolags=36)
plt.show()
qqplot(garchresid_1_012, line='q', fit=True)
plt.show()

plot_ResidDiag (garchresid_1_012, noestimatedcoef = 3, nolags = 20, lag = 25)


#%%
# from statsmodels.tsa.arima.model import ARIMA

# # 訓練資料重設成 0, 1, 2, ... 的連續 index
# train_y = dgs_1_training.reset_index(drop=True)
# arima012_y = ARIMA(train_y, order=(0, 1, 2)).fit()

# # forecast
# diff_fc = arima012.forecast(steps=3)
# forecast_1 = dgs_1_training.iloc[-1] + diff_fc.cumsum()   # 最後一天的利率 + 累加變化量
# actual_1 = dgs_1_testing.iloc[:3]

forecast_1 = arima012.forecast(steps=3)
actual_1 = dgs_1_testing.iloc[:3]

print(pd.DataFrame({'actual': actual_1.values,
                    'pred':   forecast_1.values}))

rmse_1 = np.sqrt(mean_squared_error(actual_1, forecast_1))
mae_1 = mean_absolute_error(actual_1, forecast_1)
mape_1 = mean_absolute_percentage_error(actual_1, forecast_1) * 100

print(rmse_1, mae_1, mape_1)

#%%
# plot forecast vs actual (ARIMA(0,1,2))
fc_obj_1 = arima012.get_forecast(steps=3)
ci_1 = fc_obj_1.conf_int(alpha=0.05)          # 95% 預測區間

# 用日期當 x 軸（dgs_1 還保留 observation_date 欄位）
dates_1 = pd.to_datetime(dgs_1['observation_date']).reset_index(drop=True)
n_train_1 = len(dgs_1_training)
test_dates_1 = dates_1.iloc[n_train_1:n_train_1 + 3].values

n_hist = 30   # 畫訓練資料最後幾天
hist_1 = pd.Series(dgs_1_training.iloc[-n_hist:].values,
                   index=dates_1.iloc[n_train_1 - n_hist:n_train_1].values)
fc_1 = pd.Series(forecast_1.values, index=test_dates_1)
ac_1 = pd.Series(actual_1.values, index=test_dates_1)

# 第一個預測點和訓練資料最後一點連起來
fc_line_1 = pd.concat([hist_1.iloc[-1:], fc_1])
ac_line_1 = pd.concat([hist_1.iloc[-1:], ac_1])

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(hist_1.index, hist_1, color='gray', label='train')
ax.plot(ac_line_1.index, ac_line_1, marker='o', color='black', label='actual')
ax.plot(fc_line_1.index, fc_line_1, marker='o', linestyle='--', color='tab:red', label='ARIMA(0,1,2) forecast')
ax.fill_between(test_dates_1, ci_1.iloc[:, 0].values, ci_1.iloc[:, 1].values,
                color='tab:red', alpha=0.15, label='95% PI')
ax.set_title('DGS10: 3-step-ahead forecast (Part I)')
ax.legend(loc='upper left')
plt.tight_layout()
plt.show()

#%%
# testing data test (Part I, ARIMA)
def test_metrics(a, f, name):
    print(f'{name}: RMSE={np.sqrt(mean_squared_error(a, f)):.4f}  '
          f'MAE={mean_absolute_error(a, f):.4f}  '
          f'MAPE={mean_absolute_percentage_error(a, f)*100:.4f}%')

test_full_1 = np.r_[dgs_1_training.values, dgs_1_testing.values]
test_n_1 = len(dgs_1_training)
test_res_1 = arima012.apply(test_full_1)                 # 參數不變
test_pred_1 = test_res_1.predict(start=test_n_1, end=len(test_full_1) - 1)   # 1-step-ahead
test_act_1 = dgs_1_testing.values
test_metrics(test_act_1, test_pred_1, 'Part I ARIMA DGS10')

plt.figure(figsize=(12, 4))
plt.plot(test_act_1, color='black', label='actual')
plt.plot(test_pred_1, color='tab:red', linestyle='--', label='prediction')
plt.title('Part I: testing data'); plt.legend(); plt.show()

















# %%
#Part II 
#Use Box-Jenkins statistical methods to build a time series model (e.g. VAR) for three time series together.

# %% 
# intergrate the three series together (drop na values and split the data 8:2)
# ---- 處理空值 ----
# 空值都是休市日（股市/債市假日不同），所以三個檔案空值的日期不一樣
for df in [df_nas, df_vix, df_dgs]:
    df['observation_date'] = pd.to_datetime(df['observation_date'])
    df.set_index('observation_date', inplace=True)

print('空值數量:', df_nas['NASDAQCOM'].isna().sum(), df_vix['VIXCLS'].isna().sum(), df_dgs['DGS10'].isna().sum())

# 單變數用（Part I、III）：各自刪掉自己的空值
dgs_clean = df_dgs['DGS10'].dropna()

# 多變數用（Part II、IV）：三個合併
#   1. 先刪掉三個都是空值的日期（全部休市，例如聖誕節）
#   2. 剩下只有部分空值的，用前一個交易日的值填 (ffill)，不用 interpolate 避免偷看未來
df_all = (pd.concat([df_nas, df_vix, df_dgs], axis=1)
            .dropna(how='all')
            .ffill()
            .dropna())

print('DGS10 刪空值後:', len(dgs_clean), '筆')
print('三個合併後:', len(df_all), '筆，剩餘空值:', df_all.isna().sum().sum())
# print(df_all.head(50))

# %%
# split training and testing data
all_2_training, all_2_testing = train_test_split(df_all, test_size=0.2, shuffle=False)
# print(len(training))

# dgs_1_training = dgs_1.split
# dgs_1_testing = dgs_1.split
# all_2_training = pd.Series(all_2_training["DGS10", "NASDAQCOM", "VIXCLS"])
# all_2_testing = pd.Series(all_2_testing["DGS10", "NASDAQCOM", "VIXCLS"])
all_2_training = all_2_training[["DGS10", "NASDAQCOM", "VIXCLS"]]
all_2_testing = all_2_testing[["DGS10", "NASDAQCOM", "VIXCLS"]]

print(all_2_training.head())
print(all_2_testing.head())

# %%
# plot
# all_2_training.plot();plt.show()
fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
for ax, col in zip(axes, ["DGS10", "NASDAQCOM", "VIXCLS"]):
    ax.plot(all_2_training.index, all_2_training[col], label='train')
    ax.plot(all_2_testing.index, all_2_testing[col], label='test')
    ax.set_title(col)
    ax.legend()
plt.tight_layout()
plt.show()

# %%
# stationary test
# obvious non-stationary, so we will difference the series
all_2_tr = pd.DataFrame({
    'DGS10':     all_2_training['DGS10'].diff(),
    'NASDAQCOM': np.log(all_2_training['NASDAQCOM']).diff() * 100,
    'VIXCLS':    np.log(all_2_training['VIXCLS']).diff() * 100,
}).dropna()

for col in all_2_tr.columns:
    is_stationary(all_2_tr[col], col)

    
# %%
# building models
multi_ACFfig(all_2_tr, nlags=10);plt.show()
all_2_trMod = VAR(all_2_tr)
print (all_2_trMod.select_order (maxlags=4))
all_2_trRes = all_2_trMod.fit (maxlags=3, ic=None, trend='c' )
# ic=None since the order has been selected.
print (all_2_trRes.summary())


# %%
# residual analysis
print('stable:', all_2_trRes.is_stable())
resid_2 = all_2_trRes.resid
k = resid_2.shape[1]
multi_ACFfig(resid_2, nlags=10); plt.show()
p_var = all_2_trRes.k_ar   # VAR order (3)
MultiQpvalue_plot(resid_2, p=p_var, q=0, noestimatedcoef=k*k*p_var, nolags=36); plt.show()

# %%
# GARCH model selection
for col in resid_2.columns:
    print(f'===== {col} =====')
    for (p, q) in [(1, 1), (2, 1), (1, 2), (2, 2)]:
        m = arch_model(resid_2[col], p=p, q=q, mean='Zero').fit(disp='off')
        print(f'GARCH({p},{q}):  LogLik = {m.loglikelihood:.2f}   AIC = {m.aic:.2f}   BIC = {m.bic:.2f}')

# GARCH(1,1) seems to be the best for all three series, so we will use that for the residuals of each series.

# %%
# build a GARCH(1,1)-t model for the residuals of EACH series
garch_2_fits = {}
for col in resid_2.columns:
    garch_2_11 = arch_model(resid_2[col], mean='Zero', vol='GARCH', dist="t", p=1, q=1, rescale=False)
    resid_garch_2_11 = garch_2_11.fit(disp='off')
    garch_2_fits[col] = resid_garch_2_11
    print(f'===== GARCH(1,1)-t for VAR residual: {col} =====')
    print(resid_garch_2_11.summary())

# %%
# residual analysis of the GARCH standardized residuals (each series)
for col, fit in garch_2_fits.items():
    print(f'===== GARCH std residual diagnostics: {col} =====')
    garchresid_2_11 = fit.std_resid
    plot_LB_pvalue(garchresid_2_11, noestimatedcoef=3, nolags=36)
    plt.title(f'{col}: Ljung-Box p-values of standardized residuals'); plt.show()
    plot_LB_pvalue(garchresid_2_11**2, noestimatedcoef=3, nolags=36)
    plt.title(f'{col}: Ljung-Box p-values of squared standardized residuals'); plt.show()
    qqplot(garchresid_2_11, line='q', fit=True)
    plt.title(f'{col}: QQ plot of standardized residuals'); plt.show()
    plot_ResidDiag(garchresid_2_11, noestimatedcoef=3, nolags=20, lag=25)
    plt.show()

# %%
# forecasting (for question 5)
h = 3
p_var = all_2_trRes.k_ar                       # VAR 的階數 (3)
last_obs = all_2_tr.values[-p_var:]            # 最後 p 筆轉換後資料當起點

fc_tr = all_2_trRes.forecast(y=last_obs, steps=h)
fc_tr = pd.DataFrame(fc_tr, columns=all_2_tr.columns,
                     index=all_2_testing.index[:h])

# ---- 還原回原本的水準 ----
last_level = all_2_training.iloc[-1]           # 訓練資料最後一天的水準
forecast_2 = pd.DataFrame(index=fc_tr.index)
forecast_2['DGS10']     = last_level['DGS10'] + fc_tr['DGS10'].cumsum()
forecast_2['NASDAQCOM'] = last_level['NASDAQCOM'] * np.exp(fc_tr['NASDAQCOM'].cumsum() / 100)
forecast_2['VIXCLS']    = last_level['VIXCLS']    * np.exp(fc_tr['VIXCLS'].cumsum() / 100)

actual_2 = all_2_testing.iloc[:h]

# ---- 各變數分別算指標 ----
metrics_2 = {}
for col in actual_2.columns:
    a, f = actual_2[col], forecast_2[col]
    metrics_2[col] = {
        'RMSE': np.sqrt(mean_squared_error(a, f)),
        'MAE':  mean_absolute_error(a, f),
        'MAPE(%)': mean_absolute_percentage_error(a, f) * 100,
    }
    print(f'===== {col} =====')
    print(pd.DataFrame({'actual': a, 'pred': f}))

metrics_2 = pd.DataFrame(metrics_2).T
print(metrics_2.round(4))


# %%
# plot forecast vs actual
mid, lower, upper = all_2_trRes.forecast_interval(y=last_obs, steps=h, alpha=0.05)

# 把區間還原回原本的水準（和點預測同一種還原方式）
def to_level(tr_vals, col):
    tr = pd.Series(tr_vals, index=fc_tr.index)
    if col == 'DGS10':
        return last_level[col] + tr.cumsum()
    return last_level[col] * np.exp(tr.cumsum() / 100)

n_hist = 30   # 畫訓練資料最後幾天
fig, axes = plt.subplots(3, 1, figsize=(12, 9))
for i, (ax, col) in enumerate(zip(axes, all_2_tr.columns)):
    hist = all_2_training[col].iloc[-n_hist:]
    lo = to_level(lower[:, i], col)
    hi = to_level(upper[:, i], col)

    # 第一個預測點和訓練資料最後一點連起來，線比較連續
    fc_line = pd.concat([hist.iloc[-1:], forecast_2[col]])
    ac_line = pd.concat([hist.iloc[-1:], actual_2[col]])

    ax.plot(hist.index, hist, color='gray', label='train')
    ax.plot(ac_line.index, ac_line, marker='o', color='black', label='actual')
    ax.plot(fc_line.index, fc_line, marker='o', linestyle='--', color='tab:red', label='VAR forecast')
    ax.fill_between(fc_tr.index, lo, hi, color='tab:red', alpha=0.15, label='95% PI')
    ax.set_title(f'{col}: 3-step-ahead forecast')
    ax.legend(loc='upper left')

plt.tight_layout()
plt.show()

# %%
# testing data test (Part II, VAR)
test_full_2 = pd.concat([all_2_training, all_2_testing])
test_tr_2 = pd.DataFrame({
    'DGS10':     test_full_2['DGS10'].diff(),
    'NASDAQCOM': np.log(test_full_2['NASDAQCOM']).diff() * 100,
    'VIXCLS':    np.log(test_full_2['VIXCLS']).diff() * 100,
}).dropna().values
test_p_2 = all_2_trRes.k_ar
test_n_2 = len(all_2_training)

test_pred_2 = []
for o in range(test_n_2 - 1, len(test_full_2) - 1):          # 用第 o 天以前的資料預測第 o+1 天
    fc = all_2_trRes.forecast(y=test_tr_2[o - test_p_2:o], steps=1)[0]
    prev = test_full_2.iloc[o]
    test_pred_2.append([prev['DGS10'] + fc[0],
                        prev['NASDAQCOM'] * np.exp(fc[1] / 100),
                        prev['VIXCLS'] * np.exp(fc[2] / 100)])
test_pred_2 = pd.DataFrame(test_pred_2, columns=all_2_testing.columns, index=all_2_testing.index)

fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
for ax, col in zip(axes, all_2_testing.columns):
    test_metrics(all_2_testing[col], test_pred_2[col], f'Part II VAR {col}')
    ax.plot(all_2_testing[col], color='black', label='actual')
    ax.plot(test_pred_2[col], color='tab:red', linestyle='--', label='prediction')
    ax.set_title(f'Part II: {col} testing data'); ax.legend()
plt.tight_layout(); plt.show()
















# %%
#Part III
#Use Box-Jenkins statistical methods to build a time series model (e.g. ARIMA) for 10-Year U.S. Treasury Constant Maturity Rate (DGS10) alone.
# drop na values
dgs_1 = df_dgs.dropna()
print(dgs_1.head())
# print(df_dgs.head())
# print(len(dgs_1))

# %%
# split training and testing data
dgs_1_training, dgs_1_testing = train_test_split(dgs_1, test_size=0.2, shuffle=False)
# print(len(dgs_1_testing))

# dgs_1_training = dgs_1.split
# dgs_1_testing = dgs_1.split
dgs_1_training = pd.Series(dgs_1_training["DGS10"])
dgs_1_testing = pd.Series(dgs_1_testing["DGS10"])

dgs_1_training = dgs_1_training.reset_index(drop=True)

# %%
# run stationarity test
print(is_stationary(dgs_1_training))

# %%
# differencing series and run test again 
dgs_diff = dgs_1_training.diff().dropna()
print(is_stationary(dgs_diff, 'DGS10 一階差分'))

#%%
# acf and pacf plot
dgs_diff.plot();plt.show()

acf_pacf_fig(dgs_diff, both = True, lag = 36)
plt.show()


#%%
# define model
import keras
keras.utils.set_random_seed(42)   # reproducible results (same as Part IV)
model_3 = Sequential()
n_features = 1
n_steps = 3
model_3.add (LSTM(50, activation='relu', return_sequences=True, input_shape=(n_steps, n_features)))
model_3.add (LSTM(50, activation= 'relu'))
model_3.add (Dense (1))
model_3.compile(optimizer='adam', loss='mse')
# fit model
y = dgs_diff.values[n_steps:]
X = []
for i in range(len(dgs_diff) - n_steps):
    X.append(dgs_diff.values[i:i+n_steps])
X = np.array(X)
X = X.reshape((X.shape[0], X.shape[1], n_features))

model_3.fit(X, y, epochs=200, verbose=0)

#%%
# 3-step-ahead recursive forecast
h = 3
window = list(dgs_diff.values[-n_steps:])     # 訓練資料最後 3 個「差分」
fc_diff_3 = []
for _ in range(h):
    x_input = np.array(window[-n_steps:]).reshape((1, n_steps, n_features))
    yhat = model_3.predict(x_input, verbose=0)[0, 0]
    fc_diff_3.append(yhat)
    window.append(yhat)                        # 把預測值接回去當下一步的輸入

# 還原成利率水準
forecast_3 = dgs_1_training.iloc[-1] + np.cumsum(fc_diff_3)
actual_3 = dgs_1_testing.iloc[:h]

print(pd.DataFrame({'actual': actual_3.values, 'pred': forecast_3}))

rmse_3 = np.sqrt(mean_squared_error(actual_3, forecast_3))
mae_3  = mean_absolute_error(actual_3, forecast_3)
mape_3 = mean_absolute_percentage_error(actual_3, forecast_3) * 100
print(rmse_3, mae_3, mape_3)

#%%
# Part III plot
n_hist = 30
hist_3 = dgs_1_training.iloc[-n_hist:].values
n = len(hist_3)

x_hist = np.arange(n)
x_fc = np.arange(n - 1, n + 3)          # 從訓練最後一點接到 3 個預測點

plt.figure(figsize=(12, 4))
plt.plot(x_hist, hist_3, color='gray', label='train')
plt.plot(x_fc, np.r_[hist_3[-1], actual_3.values], marker='o', color='black', label='actual')
plt.plot(x_fc, np.r_[hist_3[-1], forecast_3], marker='o', linestyle='--', color='tab:blue', label='LSTM forecast')
plt.title('DGS10: 3-step-ahead forecast (Part III, LSTM)')
plt.xlabel('time step')
plt.legend()
plt.tight_layout()
plt.show()

#%%
# testing data test (Part III, LSTM)
test_full_3 = np.r_[dgs_1_training.values, dgs_1_testing.values]
test_diff_3 = np.diff(test_full_3)                 # test_diff_3[k] = 第 k+1 天 - 第 k 天
test_n_3 = len(dgs_1_training)
test_idx_3 = np.arange(test_n_3 - 1, len(test_full_3) - 1)     # 起點

test_X_3 = np.array([test_diff_3[o - 3:o] for o in test_idx_3]).reshape(-1, 3, 1)
test_pred_3 = test_full_3[test_idx_3] + model_3.predict(test_X_3, verbose=0)[:, 0]
test_act_3 = dgs_1_testing.values
test_metrics(test_act_3, test_pred_3, 'Part III LSTM DGS10')

plt.figure(figsize=(12, 4))
plt.plot(test_act_3, color='black', label='actual')
plt.plot(test_pred_3, color='tab:blue', linestyle='--', label='prediction')
plt.title('Part III: testing data'); plt.legend(); plt.show()


















# %%
#Part IV
#Build an ML model (e.g., LSTM) for three series together.
#
all_4_training = all_2_training.copy()
all_4_testing = all_2_testing.copy()

all_4_tr = pd.DataFrame({
    'DGS10':     all_4_training['DGS10'].diff(),
    'NASDAQCOM': np.log(all_4_training['NASDAQCOM']).diff() * 100,
    'VIXCLS':    np.log(all_4_training['VIXCLS']).diff() * 100,
}).dropna()

for col in all_4_tr.columns:
    is_stationary(all_4_tr[col], col)

#%%
from sklearn.preprocessing import StandardScaler
import keras
keras.utils.set_random_seed(42)

n_steps = 3
n_features = all_4_tr.shape[1]            # 3

scaler = StandardScaler().fit(all_4_tr.values)   # 只用訓練資料 fit
data = scaler.transform(all_4_tr.values)         # (n, 3)

# 切 window：用前 n_steps 天的 3 個變數，預測下一天的 3 個變數
X_4, y_4 = [], []
for i in range(len(data) - n_steps):
    X_4.append(data[i:i+n_steps, :])       # (n_steps, 3)
    y_4.append(data[i+n_steps, :])         # (3,)
X_4, y_4 = np.array(X_4), np.array(y_4)          # X: (樣本數, 3, 3)  y: (樣本數, 3)

model_4 = Sequential()
model_4.add(LSTM(50, activation='relu', return_sequences=True, input_shape=(n_steps, n_features)))
model_4.add(LSTM(50, activation='relu'))
model_4.add(Dense(n_features))           # 一次輸出 3 個變數
model_4.compile(optimizer='adam', loss='mse')
model_4.fit(X_4, y_4, epochs=200, verbose=0)

#%%
# 3-step recursive forecast
h = 3
window = list(data[-n_steps:])           # 訓練資料最後 3 天（標準化後）
fc_scaled = []
for _ in range(h):
    x_input = np.array(window[-n_steps:]).reshape((1, n_steps, n_features))
    yhat = model_4.predict(x_input, verbose=0)[0]     # (3,)
    fc_scaled.append(yhat)
    window.append(yhat)

fc_tr_4 = pd.DataFrame(scaler.inverse_transform(np.array(fc_scaled)),
                       columns=all_4_tr.columns, index=all_4_testing.index[:h])

# 還原成水準（和 Part II VAR 一樣）
last_level = all_4_training.iloc[-1]
forecast_4 = pd.DataFrame(index=fc_tr_4.index)
forecast_4['DGS10']     = last_level['DGS10'] + fc_tr_4['DGS10'].cumsum()
forecast_4['NASDAQCOM'] = last_level['NASDAQCOM'] * np.exp(fc_tr_4['NASDAQCOM'].cumsum() / 100)
forecast_4['VIXCLS']    = last_level['VIXCLS']    * np.exp(fc_tr_4['VIXCLS'].cumsum() / 100)

actual_4 = all_4_testing.iloc[:h]
for col in actual_4.columns:
    a, f = actual_4[col], forecast_4[col]
    print(f'{col}: RMSE={np.sqrt(mean_squared_error(a, f)):.4f}  '
          f'MAE={mean_absolute_error(a, f):.4f}  '
          f'MAPE={mean_absolute_percentage_error(a, f)*100:.4f}%')


#%%
# plot multivariate LSTM forecast vs actual
n_hist = 30   # 畫訓練資料最後幾天
fig, axes = plt.subplots(3, 1, figsize=(12, 9))
for ax, col in zip(axes, all_4_tr.columns):
    hist = all_4_training[col].iloc[-n_hist:]

    # 第一個預測點和訓練資料最後一點連起來
    ac_line = pd.concat([hist.iloc[-1:], actual_4[col]])
    fc_line = pd.concat([hist.iloc[-1:], forecast_4[col]])

    ax.plot(hist.index, hist, color='gray', label='train')
    ax.plot(ac_line.index, ac_line, marker='o', color='black', label='actual')
    ax.plot(fc_line.index, fc_line, marker='o', linestyle='--', color='tab:blue', label='LSTM forecast')

    # 疊上 VAR 預測做比較（如果 Part II 有跑）
    # if 'forecast_2' in globals():
    #     var_line = pd.concat([hist.iloc[-1:], forecast_2[col]])
    #     ax.plot(var_line.index, var_line, marker='o', linestyle='--', color='tab:red', label='VAR forecast')

    ax.set_title(f'{col}: 3-step-ahead forecast (Part IV)')
    ax.legend(loc='upper left')

plt.tight_layout()
plt.show()


#%%
# testing data test (Part IV, multivariate LSTM)
test_full_4 = pd.concat([all_4_training, all_4_testing])
test_tr_4 = pd.DataFrame({
    'DGS10':     test_full_4['DGS10'].diff(),
    'NASDAQCOM': np.log(test_full_4['NASDAQCOM']).diff() * 100,
    'VIXCLS':    np.log(test_full_4['VIXCLS']).diff() * 100,
}).dropna().values
test_sc_4 = scaler.transform(test_tr_4)            # scaler 用原本訓練資料 fit 的那個
test_n_4 = len(all_4_training)
test_idx_4 = np.arange(test_n_4 - 1, len(test_full_4) - 1)

test_X_4 = np.array([test_sc_4[o - 3:o] for o in test_idx_4])          # (天數, 3, 3)
test_fc_4 = scaler.inverse_transform(model_4.predict(test_X_4, verbose=0))
prev_4 = test_full_4[['DGS10', 'NASDAQCOM', 'VIXCLS']].values[test_idx_4]
test_pred_4 = pd.DataFrame({
    'DGS10':     prev_4[:, 0] + test_fc_4[:, 0],
    'NASDAQCOM': prev_4[:, 1] * np.exp(test_fc_4[:, 1] / 100),
    'VIXCLS':    prev_4[:, 2] * np.exp(test_fc_4[:, 2] / 100),
}, index=all_4_testing.index)

fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
for ax, col in zip(axes, test_pred_4.columns):
    test_metrics(all_4_testing[col], test_pred_4[col], f'Part IV LSTM {col}')
    ax.plot(all_4_testing[col], color='black', label='actual')
    ax.plot(test_pred_4[col], color='tab:blue', linestyle='--', label='prediction')
    ax.set_title(f'Part IV: {col} testing data'); ax.legend()
plt.tight_layout(); plt.show()

# %%
#Part V
# Perform 3-step-ahead forecast using each model and compare prediction performance with measurements such as RMSE, MAPE, MAE, etc.

# %%
# collect 3-step-ahead forecast accuracy of all models
def _m(a, f):
    a, f = np.asarray(a, float), np.asarray(f, float)
    return {'RMSE': np.sqrt(mean_squared_error(a, f)),
            'MAE': mean_absolute_error(a, f),
            'MAPE(%)': mean_absolute_percentage_error(a, f) * 100}

rows_3step = {
    ('DGS10', 'Part I  ARIMA(0,1,2)'):        _m(actual_1, forecast_1),
    ('DGS10', 'Part II VAR(3)'):              _m(actual_2['DGS10'], forecast_2['DGS10']),
    ('DGS10', 'Part III LSTM (univariate)'):  _m(actual_3, forecast_3),
    ('DGS10', 'Part IV LSTM (multivariate)'): _m(actual_4['DGS10'], forecast_4['DGS10']),
    ('NASDAQCOM', 'Part II VAR(3)'):              _m(actual_2['NASDAQCOM'], forecast_2['NASDAQCOM']),
    ('NASDAQCOM', 'Part IV LSTM (multivariate)'): _m(actual_4['NASDAQCOM'], forecast_4['NASDAQCOM']),
    ('VIXCLS', 'Part II VAR(3)'):              _m(actual_2['VIXCLS'], forecast_2['VIXCLS']),
    ('VIXCLS', 'Part IV LSTM (multivariate)'): _m(actual_4['VIXCLS'], forecast_4['VIXCLS']),
}
compare_3step = pd.DataFrame(rows_3step).T
print('===== 3-step-ahead forecast accuracy =====')
print(compare_3step.round(4))

# %%
# collect 1-step-ahead accuracy on the whole testing set
rows_test = {
    ('DGS10', 'Part I  ARIMA(0,1,2)'):        _m(test_act_1, test_pred_1),
    ('DGS10', 'Part II VAR(3)'):              _m(all_2_testing['DGS10'], test_pred_2['DGS10']),
    ('DGS10', 'Part III LSTM (univariate)'):  _m(test_act_3, test_pred_3),
    ('DGS10', 'Part IV LSTM (multivariate)'): _m(all_4_testing['DGS10'], test_pred_4['DGS10']),
    ('NASDAQCOM', 'Part II VAR(3)'):              _m(all_2_testing['NASDAQCOM'], test_pred_2['NASDAQCOM']),
    ('NASDAQCOM', 'Part IV LSTM (multivariate)'): _m(all_4_testing['NASDAQCOM'], test_pred_4['NASDAQCOM']),
    ('VIXCLS', 'Part II VAR(3)'):              _m(all_2_testing['VIXCLS'], test_pred_2['VIXCLS']),
    ('VIXCLS', 'Part IV LSTM (multivariate)'): _m(all_4_testing['VIXCLS'], test_pred_4['VIXCLS']),
}
compare_test = pd.DataFrame(rows_test).T
print('===== 1-step-ahead accuracy on testing set =====')
print(compare_test.round(4))

# %%
# 3-step forecast of DGS10 from all four models in one figure
fig, ax = plt.subplots(figsize=(10, 4))
x = np.arange(1, 4)
ax.plot(x, np.asarray(actual_1), 'ko-', label='actual')
ax.plot(x, np.asarray(forecast_1), 'o--', label='ARIMA(0,1,2)')
ax.plot(x, np.asarray(forecast_2['DGS10']), 's--', label='VAR(3)')
ax.plot(x, np.asarray(forecast_3), '^--', label='LSTM univariate')
ax.plot(x, np.asarray(forecast_4['DGS10']), 'd--', label='LSTM multivariate')
ax.set_xticks(x); ax.set_xlabel('forecast step'); ax.set_ylabel('DGS10 (%)')
ax.set_title('DGS10: 3-step-ahead forecasts of the four models'); ax.legend()
plt.tight_layout(); plt.show()

