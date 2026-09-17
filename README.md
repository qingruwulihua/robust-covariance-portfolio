# Robust Covariance Estimation for Portfolio Construction

市场状态自适应的高维协方差估计与稳健资产配置。

## Project Status

当前处于最小可行实验（MVP）阶段。

本阶段比较以下协方差估计方法：

- Sample Covariance
- Ledoit–Wolf Shrinkage
- Oracle Approximating Shrinkage（OAS）

这些估计方法将用于构建带有非负权重和单资产持仓上限的最小方差组合，
并与等权组合进行样本外比较。

## Research Question

在资产数量较多、历史样本有限且市场非平稳的情况下，
收缩协方差估计能否改善：

- 样本外风险预测；
- 组合实现风险；
- 权重稳定性；
- 换手率；
- 考虑交易成本后的投资表现？

## Methodology

MVP采用滚动样本外实验：

1. 使用过去252个交易日估计协方差矩阵；
2. 在每月最后一个交易日收盘后计算组合权重；
3. 从下一个交易日开始持有；
4. 持有至下一次月度调仓；
5. 评价预测风险、实现风险、权重稳定性和换手率。

## Data

MVP计划使用Fama–French 49个价值加权行业组合的日收益率。

原始数据不会直接提交到Git仓库。数据来源、下载日期和处理流程将在后续补充。

## Reproducibility

实验配置、依赖版本、随机种子和结果生成流程将在项目开发过程中逐步完善。

详细的预先研究设计见
[`research_protocol.md`](research_protocol.md)。

## Disclaimer

本项目仅用于教学、研究和求职展示，不构成任何投资建议。

项目将明确标注数据、文献及开源框架来源，不把第三方代码声明为个人原创。