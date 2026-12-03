d <- read.csv("test_series.csv", row.names=1)
out <- NULL
for (i in 1:nrow(d)) { x <- as.numeric(d[i,]); for (o in c(1300,1548,1700,1937)) for (p in c(0.9,0.95,0.99))
  out <- rbind(out, data.frame(id=rownames(d)[i], origin=o, prob=p, q8=as.numeric(quantile(head(x,o), probs=p, type=8)), q7=as.numeric(quantile(head(x,o), probs=p)))) }
write.csv(out,"r_quant.csv",row.names=F)
