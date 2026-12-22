args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: Rscript rp_cross_validation.R <mc_csv_path> <output_dir>")
}

mc_csv <- args[1]
out_dir <- args[2]
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

path_df <- read.csv(mc_csv)
t_res <- t.test(path_df$hyean_outperf_pctp, mu = 0)
fit <- lm(
  hyean_outperf_pctp ~ rate_spike_shock + credit_herding_shock +
    rollover_freeze_shock + otc_slippage_shock,
  data = path_df
)

out_file <- file.path(out_dir, "rp_r_summary.txt")
sink(out_file)
cat("=== R Cross-Validation: 100T KRW RP Leverage & Bond Market Tail Risk ===\n")
cat(sprintf(
  "Paths: %d | Mean Hyean Outperformance: %+.4f%%p | t-stat: %.4f | p-value: %.3e\n\n",
  nrow(path_df), mean(path_df$hyean_outperf_pctp), t_res$statistic, t_res$p.value
))
print(summary(fit))
sink()
cat("[OK] R cross-validation saved to:", out_file, "\n")
