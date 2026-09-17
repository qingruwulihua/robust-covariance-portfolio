# Notebooks

Notebook用于教学说明、探索分析和结果展示。

计划顺序：

1. `01_data_validation.ipynb`：读取并验证数据；
2. `02_single_window_covariance.ipynb`：比较单个窗口的协方差估计；
3. `03_single_period_optimization.ipynb`：验证一次最小方差优化；
4. `04_rolling_backtest.ipynb`：运行滚动样本外实验；
5. `05_mvp_results.ipynb`：汇总MVP结果。

可复用的正式逻辑应放在`src/robust_covariance/`，而不是只存在于Notebook中。