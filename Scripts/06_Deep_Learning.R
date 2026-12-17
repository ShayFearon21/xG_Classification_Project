#Load packages
library(neuralnet)
library(pROC)

#Load datasets
train_model <- readRDS("Data/train_model.rds")
validation_model <- readRDS("Data/validation_model.rds")
test_model <- readRDS("Data/test_model.rds")

#Set seed for reproducibility
set.seed(123)

#Convert categorcial predictors into numerical values
nn_train_x <- model.matrix(is_goal ~ . - play_pattern_name, data = train_model)[, -1]
nn_val_x <- model.matrix(is_goal ~ . - play_pattern_name, data = validation_model)[, -1]

#Calculate training means and standard deviation
nn_means <- colMeans(nn_train_x)
nn_sds <- apply(nn_train_x, 2, sd)

#Prevent division by 0
nn_sds[nn_sds == 0] <- 1

#Standardise predictors with statistics
nn_train_x <- scale(nn_train_x, center = nn_means, scale = nn_sds)
nn_val_x <- scale(nn_val_x, center = nn_means, scale = nn_sds)

#Create network datasets
nn_train <- data.frame(is_goal = train_model$is_goal, nn_train_x)
nn_val <- data.frame(is_goal = validation_model$is_goal, nn_val_x)

#Check dimensions and missing values
dim(nn_train)
dim((nn_val_x))
sum(is.na(nn_train))
sum(is.na(nn_val))
identical(names(nn_train), names(nn_val))

#Fit deep neural network
nn_model <- neuralnet(is_goal ~ ., data = nn_train, hidden = c(8, 4), act.fct = "logistic", err.fct = "ce", linear.output = FALSE, algorithm = "rprop+", stepmax = 20000, threshold = 0.5, lifesign = "full")

#Check training results
nn_model$result.matrix

#Check that training is completed
length(nn_model$weights)

#Predict goal probabilities
nn_probs <- as.vector(predict(nn_model, newdata = nn_val[, -1]))

#Convert probabilities into classifications
nn_predictions <- ifelse(nn_probs >= 0.5, 1, 0)

#Confusion matrix
table(Predicted = nn_predictions, Actual = validation_model$is_goal)

#Calculate accuracy
nn_accuracy <- mean(nn_predictions == validation_model$is_goal)

#Calculate ROC-AUC
nn_roc <- roc(validation_model$is_goal, nn_probs, levels = c(0, 1), direction = "<")
nn_auc <- as.numeric(auc(nn_roc))

#Calculate Brier score
nn_brier <- mean((nn_probs - validation_model$is_goal)^2)

#Calculate log loss
p <- pmin(pmax(nn_probs, 1e-15), 1 - 1e-15)
y_actual <- validation_model$is_goal
nn_logloss <- -mean(y_actual * log(p) + (1 - y_actual) * log(1 - p))

#Display results
nn_accuracy
nn_auc
nn_brier
nn_logloss

#Save fitted model
saveRDS(nn_model, "Results/nn_model.rds")

#Save parameters
saveRDS(list(means = nn_means, sds = nn_sds, columns = colnames(nn_train_x)), "Results/nn_scaling.rds")

#Save validation results
nn_results <- data.frame(Model = "Deep Learning", Accuracy = nn_accuracy, AUC = nn_auc, Brier = nn_brier, LogLoss = nn_logloss)

write.csv(nn_results, "Results/nn_results.csv", row.names = FALSE)