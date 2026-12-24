# Data

Raw and processed data are **not committed** to this repository. They are
downloaded from the official source by the code and kept locally.

## Source

- Dataset: Fama-French 49 Industry Portfolios, daily returns
- Section used: **Average Value Weighted Returns -- Daily** (first section of
  the file; the equal-weighted section is never read)
- Official URL:
  https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_Daily_CSV.zip
- Local path after download: `data/raw/49_Industry_Portfolios_Daily_CSV.zip`
  (git-ignored)
- Source returns are in percent and are converted to decimals by
  `robust_covariance.data`. Missing values coded `-99.99` / `-999` become NaN.
- The run metadata (`outputs/run_metadata.json`) records the download date
  (when downloaded by the run), file SHA-256, sample period, and observation
  counts, so any reported result can be traced to an exact data vintage.

## Policy

1. Raw downloads are never modified by hand; all cleaning is done in code.
2. No future information is used to fill historical missing values. If the
   sample contains missing values, the backtest refuses to run.
3. Please cite the Ken French Data Library when using these data.
