    
    #Sales
    sales <- as.numeric(sub_set[tsid,3:ncol(sub_set)])
    
    #Calendar features
    dates <- as.Date(calendar$date)
    day_id <- as.factor(day(dates)) 
    month_id <- as.factor(month(dates))
    weekday_id <- as.factor(wday(dates)) 
    week_id <- as.factor(week(dates))
    
    #SNAP and special days
    if (sub_set$state_id[1] == "CA"){
      snap <- as.factor(calendar$snap_CA)
    }else if (sub_set$state_id[1] == "TX"){
      snap <- as.factor(calendar$snap_TX)
    }else{
      snap <- as.factor(calendar$snap_WI)
    }
    event_name <- calendar$event_name_1
    event_type <- calendar$event_type_1
    event_name[is.na(event_name)] <- "NoEvent"
    event_type[is.na(event_type)] <- "NoEvent"
    event_name <- as.factor(event_name)
    event_type <- as.factor(event_type)
    
    #This is the main data set for series tsid
    temp <- data.frame(sales, day_id, month_id, weekday_id, week_id, snap, event_name, event_type)
    temp$weekend <- 0 #Flag weekends
    temp[(temp$weekday_id==7)|(temp$weekday_id==1),]$weekend <- 1
    
    #Include product_id
    temp$prod_id <- sub_set$item_id[tsid]
    temp$state_id <- sub_set$state_id[tsid]
    
    #FLag day id
    temp$origin <- c(1:nrow(temp))
    
    #Drop days for which sales has not started yet
    start_p <- as.numeric(row.names(temp[temp$sales>0,]))[1]
    temp <- temp[start_p:nrow(temp),]
    
    temp$lag7 = temp$lag14 = temp$lag28 <- NA 
    temp$M_7 = temp$M_14 = temp$M_30 = temp$M_60 = temp$M_180 <- NA 
    temp$S_7 = temp$S_14 = temp$S_30 = temp$S_60 = temp$S_180 <- NA 
    if (nrow(temp)>=730){
      
      for (i in 210:nrow(temp)){
        temp$lag7[i] <- temp$sales[i-30]
        temp$lag14[i] <- temp$sales[i-(30+7)]
        temp$lag28[i] <- temp$sales[i-(30+7+7)]
        
        temp$M_7[i] <- mean(temp$sales[(i-30):(i-30-7+1)])
        temp$S_7[i] <- sd(temp$sales[(i-30):(i-30-7+1)])
        
        temp$M_14[i] <- mean(temp$sales[(i-30):(i-30-14+1)])
        temp$S_14[i] <- sd(temp$sales[(i-30):(i-30-14+1)])
        
        temp$M_30[i] <- mean(temp$sales[(i-30):(i-30-30+1)])
        temp$S_30[i] <- sd(temp$sales[(i-30):(i-30-30+1)])
        
        temp$M_60[i] <- mean(temp$sales[(i-30):(i-30-60+1)])
        temp$S_60[i] <- sd(temp$sales[(i-30):(i-30-60+1)])
        
        temp$M_180[i] <- mean(temp$sales[(i-30):(i-30-180+1)])
        temp$S_180[i] <- sd(temp$sales[(i-30):(i-30-180+1)])
      }
      temp <- na.omit(temp)
      
      dataset_for_GBM_model <- rbind(dataset_for_GBM_model, temp)
      include_id <- c(include_id, paste0(sub_set$item_id[tsid], "_", sub_set$state_id[tsid])) 
      
    }else{
      
      exclude_id <- c(exclude_id, paste0(sub_set$item_id[tsid], "_", sub_set$state_id[tsid]))
      
    }
    
