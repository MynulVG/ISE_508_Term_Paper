suppressMessages(library(zoo))
source("authors_functions.R")
d <- read.csv("test_series.csv", row.names=1)
origins <- c(1300, 1548, 1700, 1937)
out <- NULL
for (i in 1:nrow(d)) {
  x <- as.numeric(d[i,])
  for (o in origins) {
    kd <- head(x, o)
    f <- list(Naive=Naive(kd,12), SNaive=Naive(kd,12,"seasonal"), MA=MA(kd,12), SES=SexpS(kd,12),
              CRO=try(Croston(kd,12,"classic"),silent=T), SBA=try(Croston(kd,12,"sba"),silent=T),
              TSB=try(TSB(tail(kd,56),12),silent=T), ADIDA=try(ADIDA(kd,12),silent=T), iMAPA=try(iMAPA(kd,12),silent=T))
    for (m in names(f)) { v <- f[[m]]; if (class(v)=="try-error") v <- rep(NA,12)
      out <- rbind(out, data.frame(id=rownames(d)[i], origin=o, method=m, t(as.numeric(v)))) }
  }
}
write.csv(out, "r_forecasts.csv", row.names=F)
cat("done", nrow(out), "\n")
