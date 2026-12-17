#Load validation results
glm_results <- read.csv("Results/glm_results.csv")
tree_results <- read.csv("Results/tree_results.csv")
rf_results <- read.csv("Results/rf_results.csv")
nn_results <- read.csv("Results/nn_results.csv")

#Combine model results
validation_results <- rbind(glm_results, tree_results, rf_results, nn_results)

#Display comparison
print(validation_results)

#Save comparison table
write.csv(validation_results, "Results/validation_comparison.csv", row.names = FALSE)

#Load packages
library(pROC)
library(rpart)
library(randomForest)
library(neuralnet)

#Load unseen dataset
test_model <- readRDS("Data/test_model.rds")

#Load fitted models
glm_model <- readRDS("Results/glm_model.rds")
tree_pruned <- readRDS("Results/tree_model.rds")
rf_model <- readRDS("Results/rf_model.rds")
nn_model <- readRDS("Results/nn_model.rds")

#Load neural networking parameters
nn_scaling <- readRDS("Results/nn_scaling.rds")

#Check test data dimensions
dim(test_model)

#Logistic regression probabilities
glm_test_probs <- predict(glm_model, newdata = test_model, type = "response")

#Decision tree probabilities
tree_test_probs <- predict(tree_pruned, newdata = test_model, type = "prob")[, "1"]

#Random forest probabilities
rf_test_probs <- predict(rf_model, newdata = test_model, type = "prob")[, "1"]

#Prepare neural network test predictors
nn_test_x <- model.matrix(is_goal ~ . - play_pattern_name, data = test_model)[, -1]

#Align columns
nn_test_x <- nn_test_x[, nn_scaling$columns, drop = FALSE]

#Standardise using training statistics
nn_test_x <- scale(nn_test_x, center = nn_scaling$means, scale = nn_scaling$sds)

#Deep learning probabilities
nn_test_probs <- as.numeric(predict(nn_model, newdata = as.data.frame(nn_test_x)))

#Check prediction lengths
length(glm_test_probs)
length(tree_test_probs)
length(rf_test_probs)
length(nn_test_probs)

#Function to calculate performance metrics
calculate_metrics<- function(model_name, probs, actual) {
stopifnot(length(probs) == length(actual))
stopifnot(all(is.finite(probs)))
stopifnot(all(probs >= 0 & probs <= 1))
predictions <- ifelse(probs >= 0.5, 1, 0)
accuracy <- mean(predictions == actual)
auc_value <- as.numeric(auc(roc(actual, probs,
levels = c(0, 1), direction = "<", quiet = TRUE)))
brier <- mean((probs - actual)^2)
p <- pmin(pmax(probs, 1e-15), 1 - 1e-15)
logloss <- -mean(actual * log(p) + (1 - actual) * log(1 - p))
data.frame(Model = model_name,
           Accuracy = accuracy,
           AUC = auc_value,
           Brier = brier,
           LogLoss = logloss)}

#Calculate test results for all models
actual <- test_model$is_goal
test_results <- rbind(
calculate_metrics("Logistic regression", glm_test_probs, actual),
calculate_metrics("Decision tree", tree_test_probs, actual),
calculate_metrics("Random Forest", rf_test_probs, actual),
calculate_metrics("Deep Learning", nn_test_probs, actual))

#Display test results
print(test_results)

#Save test comparison table
write.csv(test_results, "Results/test_comparison.csv", row.names = FALSE)

#Calculate test ROC curves
glm_test_roc <- roc(actual, glm_test_probs, levels = c(0, 1), direction = "<")
tree_test_roc <- roc(actual, tree_test_probs, levels = c(0, 1), direction = "<")
rf_test_roc <- roc(actual, rf_test_probs, levels = c(0, 1), direction = "<")
nn_test_roc <- roc(actual, nn_test_probs, levels = c(0, 1), direction = "<")

#Plot combined ROC curves
plot(glm_test_roc, col = "red", lwd = 2, legacy.axes = TRUE, xlim = c(1, 0), ylim = c(0, 1), asp = NA, main = "Test ROC curve comparison")
lines(tree_test_roc, col = "blue", lwd = 2)
lines(rf_test_roc, col = "green", lwd = 2)
lines(nn_test_roc, col = "yellow", lwd = 2)
legend("bottomright", legend = c("Logistic Regression", "Decison Tree", "Random Forest", "Deep Learning"), 
col = c("red", "blue", "green", "yellow"), lwd = 2, cex = 0.8)

#Save combined ROC curves
dev.copy(png, "Figures/ROC_Comparison.png", width = 1600, height = 1000, res = 150,)
dev.off()

#Function to calculate calibration
calibration <- function(probs, actual) {
  bins <- cut(probs, breaks = seq(0, 1, 0.1), include.lowest = TRUE)
aggregate(data.frame(Predicted = probs, Observed = actual), by = list(Bin = bins), FUN = mean)}

#Calculate calibration for all models
glm_cal <- calibration(glm_test_probs, actual)
tree_cal <- calibration(tree_test_probs, actual)
rf_cal <- calibration(rf_test_probs, actual)
nn_cal <- calibration(nn_test_probs, actual)

#Plot calibration comparison
plot(glm_cal$Predicted, glm_cal$Observed, 
     type = "b", col = "red", pch = 16,
     xlim = c(0, 1), ylim = c(0, 1), 
     xlab = "Predicted Goal Probability",
     ylab = "Observed Goal Proportion", 
     main = "Test Calibration Comparison")
lines(tree_cal$Predicted, tree_cal$Observed, 
      type = "b", col = "blue", pch = 16)
lines(rf_cal$Predicted, rf_cal$Observed, 
      type = "b", col = "green", pch = 16)
lines(nn_cal$Predicted, nn_cal$Observed, 
      type = "b", col = "yellow", pch = 16)
abline(0, 1, lty = 2, col = "grey")
legend("topleft", legend = c("Logistic Regression", "Decison Tree", "Random Forest", "Deep Learning"),
       col = c("red", "blue", "green", "yellow"), lwd = 2, cex = 0.8)

#Save calibration comparison
dev.copy(png, "Figures/Calibration_Comparison.png", width = 1600, height = 1000, res = 150)
dev.off()
