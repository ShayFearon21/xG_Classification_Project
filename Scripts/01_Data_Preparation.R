#Load package
library(arrow)

#Import datasets
train <- read_parquet("Data/train.parquet")
validation <- read_parquet("Data/validation.parquet")
test <- read_parquet("Data/test.parquet")

#Check dimensions
dim(train)
dim(validation)
dim(test)

#variable names
names(train)

#Inspect missing values
colSums(is.na(train))
colSums(is.na(validation))
colSums(is.na(test))

#Target variable
table(train$is_goal)
prop.table(table(train$is_goal))

#Examine competitions
table(train$competition_name)

#Check match overlap
length(intersect(train$match_id, validation$match_id))
length(intersect(train$match_id, test$match_id))
length(intersect(validation$match_id, test$match_id))

#Combine datasets
all_shots <- rbind(train, validation, test)

#Select Premier league shots
pl_shots <- subset(all_shots, competition_name == "Premier League")

#Check dimensions
dim(pl_shots)

#Examine seasons
table(pl_shots$season_name)

#Examine goal distribution
table(pl_shots$is_goal)
prop.table(table(pl_shots$is_goal))

#Count unique matches
length(unique(pl_shots$match_id))

#Create chronological match list
matches <- unique(pl_shots[, c("match_id", "match_date")])
matches <- matches[order(matches$match_date, matches$match_id), ]

#Calculate split sizes
n_matches <- nrow(matches)
n_train <- floor(0.7 * n_matches)
n_val <- floor(0.15 * n_matches)

#Allocating matches to datasets
train_ids <- matches$match_id[1:n_train]
val_ids <- matches$match_id[(n_train + 1):(n_train + n_val)]
test_ids <- matches$match_id[(n_train + n_val + 1):n_matches]

#Create new datasets
train_pl <- subset(pl_shots, match_id %in% train_ids)
validation_pl <- subset(pl_shots, match_id %in% val_ids)
test_pl <- subset(pl_shots, match_id %in% test_ids)

#Check dimensions
dim(train_pl)
dim(validation_pl)
dim(test_pl)

#Verify no overlap
length(intersect(train_ids, val_ids))
length(intersect(train_ids, test_ids))
length(intersect(val_ids, test_ids))
       
#Check goal distributions
table(train_pl$is_goal)
table(validation_pl$is_goal)
table(test_pl$is_goal)

#Check goal proportions
prop.table(table(train_pl$is_goal))
prop.table(table(validation_pl$is_goal))
prop.table(table(test_pl$is_goal))

#Check date ranges
range(train_pl$match_date)
range(validation_pl$match_date)
range(test_pl$match_date)

#Examine categorical predictors
table(train_pl$under_pressure)
table(train_pl$shot_body_part_name)
table(train_pl$shot_technique_name)
table(train_pl$shot_type_name)
table(train_pl$play_pattern_name)

#Check missing values
colSums(is.na(pl_shots))

#Examine numerical predictors
summary(train_pl[, c("x", "y", "distance_to_goal", "angle_to_goal")])

#Examine correlations
cor(train_pl[, c("x", "y", "distance_to_goal", "angle_to_goal")])

#Create additional predictor variables
create_features <- function(data) { data$centrality <- abs(data$y - 40); data$distance_angle <- data$distance_to_goal * data$angle_to_goal; return(data) }

#Apply feature engineering
train_pl <- create_features(train_pl)
validation_pl <- create_features(validation_pl)
test_pl <- create_features(test_pl)

#Examine new predictors
summary(train_pl$centrality)
summary(train_pl$distance_angle)

#Check dimensions
dim(train_pl)
dim(validation_pl)
dim(test_pl)

#select final predictor and response variables
selected_vars <- c("y", "distance_to_goal", "angle_to_goal", "under_pressure", "shot_body_part_name", "shot_technique_name", "shot_type_name", "play_pattern_name", "centrality", "distance_angle", "is_goal")

#create modelling datasets
train_model <- train_pl[, selected_vars]
validation_model <- validation_pl[, selected_vars]
test_model <- test_pl[, selected_vars]

#Check dimensions
dim(train_model)
dim(validation_model)
dim(test_model)

#Identify categorical predictors
categorical_vars <- c("under_pressure", "shot_body_part_name", "shot_technique_name", "shot_type_name", "play_pattern_name")

#Check for unseen categories
for (v in categorical_vars) {print(v); print(setdiff(validation_model[[v]], train_model[[v]])); print(setdiff(test_model[[v]], train_model[[v]]))}

#Turn categorical predictors into factors
for (v in categorical_vars) { train_model[[v]] <- factor(train_model[[v]]); validation_model[[v]] <- factor(validation_model[[v]], levels = levels(train_model[[v]])); test_model[[v]] <- factor(test_model[[v]], levels = levels(train_model[[v]])) }

#Check variable types
str(train_model)

#Missing value checks
sum(is.na(train_model))
sum(is.na(validation_model))
sum(is.na(test_model))

#Check goal distribution withcategorical predictors
for (v in categorical_vars) { print(v); print(table(train_model[[v]], train_model$is_goal)) }

#Remove rare shot type
train_model <- subset(train_model, shot_type_name != "Corner")
validation_model <- subset(validation_model, shot_type_name != "Corner")
test_model <- subset(test_model, shot_type_name != "Corner")

#Remove unused factor levels
train_model <- droplevels(train_model)
validation_model$shot_type_name <- factor(validation_model$shot_type_name, levels = levels(train_model$shot_type_name))
test_model$shot_type_name <- factor(test_model$shot_type_name, levels = levels(train_model$shot_type_name))

#Check final dimensions
dim(train_model)
dim(validation_model)
dim(test_model)

#Check remaining shot types
table(train_model$shot_type_name, train_model$is_goal)

#Missing value checks
sum(is.na(train_model))
sum(is.na(validation_model))
sum(is.na(test_model))

#Save datasets
saveRDS(train_model, "Data/train_model.rds")
saveRDS(validation_model, "Data/validation_model.rds")
saveRDS(test_model, "Data/test_model.rds")
