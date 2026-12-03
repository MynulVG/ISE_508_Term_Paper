suppressMessages(library(zoo))
source("authors_functions.R")
d <- read.csv("test_series.csv", row.names=1)
ids <- c("FOODS_3_160_WI", rownames(d)[c(1,11,21,31)])
out <- NULL
for (id in ids) { x <- ts(as.numeric(d[id,]), frequency=7)
  for (m in c("SES","Naive","Croston","TSB")) for (t_t in c(3,7,14,21)) for (serl in c(0.9,0.95,0.99)) for (l in c(3,9))
    out <- rbind(out, data.frame(id=id, method=m, t(RS(id,0,x,t_t,l,serl,S=NULL,m))))
}
colnames(out) <- c("id","method","FT","L","target_service_level","fill_rate","service_level","mean_inventory","max_inventory","lost_sales","out_of_stock_days","inventory_days","sum_orders","count_orders","sum_demand","sum_forecasts","ME","MAE","RMSE","RMSSE","RMSsE","FD2","PLd","PL")
write.csv(out, "r_rs.csv", row.names=F); cat("done", nrow(out), "\n")
