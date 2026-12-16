#Load prepared training dataset
train_model <- readRDS("Data/train_model.rds")

#Goal distribution
table(train_model$is_goal)
prop.table(table(train_model$is_goal))

#Plot goal distribution
barplot(table(train_model$is_goal), names.arg = c("Non-goal", "Goal"), col = c("blue", "green"), main = "Distribution of Shot Outcomes", xlab = "Shot Outcome", ylab = "Number of Shots")

#Compare shot distance by outcome
boxplot(distance_to_goal ~ is_goal, data = train_model, names = c("Non-goal", "Goal"), col = c("blue", "green"), main = "shot distance by outcome", xlab = "Shot Outcome", ylab = "Distance to Goal")

#Average shot distance by outcome
aggregate(distance_to_goal ~ is_goal, data = train_model, FUN = mean)

#Median shot distance by outcome
aggregate(distance_to_goal ~ is_goal, data = train_model, FUN = median)

#Compare shot angle by outcome
boxplot(angle_to_goal ~ is_goal, data = train_model, names = c("Non-goal", "Goal"), col = c("blue", "green"), main = "Shot angle by Outcome", xlab = "Shot outcome", ylab = "Angle to goal")

#Average shot angle by outcome
aggregate(angle_to_goal ~ is_goal, data = train_model, FUN = mean)

#Median shot angle by outcome
aggregate(angle_to_goal ~ is_goal, data = train_model, FUN = median)

#Calculate conversion rate by shot type
shot_type_rates <- aggregate(is_goal ~ shot_type_name, data = train_model, FUN = mean)

#Display conversion rates
shot_type_rates

#Plot converstion rates by shot types
barplot(shot_type_rates$is_goal * 100, names.arg = shot_type_rates$shot_type_name, col = "blue", main = "Conversion rate by shot type", xlab = "Shot type", ylab = "Conversion rate (%)")

#Calculate conversion rate by bodypart
body_part_rates <- aggregate(is_goal ~ shot_body_part_name, data = train_model, FUN = mean)

#Display conversion rates
body_part_rates

#Plot conversion rates by body part
barplot(body_part_rates$is_goal * 100, names.arg = body_part_rates$shot_body_part_name, col = "blue", main= "Conversion rate by body part", xlab = "Body Part", ylab = "Conversion Rate (%)")

#Compare shot centrality by outcome
boxplot(centrality ~ is_goal, data = train_model, names = c("Non-Goal", "Goal"), col = c("blue", "green", main = "Shot centrality by outcome", xlab = "Shot outcome", ylab = "Distance from centre"))

#Average shot centrality by outcome
aggregate(centrality ~ is_goal, data = train_model, FUN = mean)

#Median shot centrality by outcome
aggregate(centrality ~ is_goal, data = train_model, FUN = median)
