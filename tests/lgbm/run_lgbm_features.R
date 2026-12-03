suppressMessages({library(lubridate); library(data.table)})
calendar <- head(fread("calendar.csv", stringsAsFactors = F),1941)
M5all <- fread("test_lgbm_series.csv", stringsAsFactors = F)
body <- parse(file="lgbm_body.R")
for (r in 1:nrow(M5all)) {
  sub_set <- as.data.frame(M5all[r,]); tsid <- 1; dataset_for_GBM_model <- NULL; include_id = exclude_id <- c()
  for (e in body) eval(e)
  write.csv(dataset_for_GBM_model, paste0("r_feat_", r, ".csv"), row.names=F)
  cat(r, nrow(dataset_for_GBM_model), "\n")
}
