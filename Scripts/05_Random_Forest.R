#Load packages
library(randomForest)
library(pROC)

#Load datasets
train_model <- readRDS("Data/train_model.rds")
validation_model <- readRDS("Data/validation_model.rds")
test_model <- readRDS("Data/test_model.rds")

#Set seed for reproducibility
set.seed(123)

#Convert response into factor
rf_train <- train_model
rf_train$is_goal <- factor(rf_train$is_goal, levels = c(0, 1))

#Fit random forest model
rf_model <- randomForest(is_goal ~ . - play_pattern_name, data = rf_train, ntree = 500, mtry = 3, importance = TRUE)

#Examine model results
print(rf_model)

#Plot out-of-bag error
plot(rf_model)

#Plot variable importance
varImpPlot(rf_model)

#Predict goal probabilities
rf_probs <- predict(rf_model, newdata = validation_model, type = "prob")[, "1"]

#Convert probabilities into classifications
rf_predictions <- ifelse(rf_probs >= 0.5, 1, 0)

#Confusion matrix
table(predicted = rf_predictions, Actual = validation_model$is_goal)

#Calculate accuracy
rf_accuracy <- mean(rf_predictions == validation_model$is_goal)

#Calculate ROC-AUC
rf_roc <- roc(validation_model$is_goal, rf_probs, levels = c(0, 1), direction = "<")
rf_auc <- as.numeric(auc(rf_roc))
#Calculate brier score
rf_brier <- mean((rf_probs - validation_model$is_goal)^2)

#Calculate log loss
p <- pmin(pmax(rf_probs, 1e-15), 1 - 1e-15)
y_actual <- validation_model$is_goal
rf_logloss <- -mean(y_actual * log(p) + (1 - y_actual) * log(1 - p))

#Display results
rf_accuracy
rf_auc
rf_brier
rf_logloss

#Save variable importance graph
png("Figures/Random_Forest_Importance.png", width = 1800, height = 1000, res = 150)
varImpPlot(rf_model)
dev.off()

#Save out-of-bag error graph
png("Figures/Random_Forest_error.png", width = 1600, height = 1000, res = 150)
plot(rf_model)
dev.off()

#Save fitted model
saveRDS(rf_model, "Results/rf_model.rds")

#Save validation results
rf_results <- data.frame(Model = "Random Forest", Accuracy = rf_accuracy, AUC = rf_auc, Brier = rf_brier, LogLoss = rf_logloss)

write.csv(rf_results, "Results/rf_results.csv", row.names = FALSE)
