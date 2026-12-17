#Load packages
library(rpart)
library(rpart.plot)
library(pROC)

#Load datasets
train_model <- readRDS("Data/train_model.rds")
validation_model <- readRDS("Data/validation_model.rds")
test_model <- readRDS("Data/test_model.rds")

#Set seed for reproducibility
set.seed(123)

#Convert training response into a factor
tree_train <- train_model
tree_train$is_goal <- factor(tree_train$is_goal, levels = c(0, 1))

#Fit classification decision tree
tree_model <- rpart(is_goal ~ . - play_pattern_name, data = tree_train, method = "class", control = rpart.control(cp = 0.001))

#Examine the complexity
printcp(tree_model)

#Plot ross-validation error
plotcp(tree_model)

#Select optimal parameter
best_cp <- tree_model$cptable[which.min(tree_model$cptable[, "xerror"]), "CP"]

#Prune decison tree
tree_pruned <- prune(tree_model, cp = best_cp)

#Display pruned decision tree
rpart.plot(tree_pruned, type = 2, extra = 104)
best_cp

#Predict goal probabilities
tree_probs <- predict(tree_pruned, newdata = validation_model, type = "prob")[, "1"]

#Convert probabilities into classifications
tree_predictions <- ifelse(tree_probs >= 0.5, 1, 0)

#Confusion matrix
table(Predicted = tree_predictions, Actual = validation_model$is_goal)

#Calculate accuracy
tree_accuracy <- mean(tree_predictions == validation_model$is_goal)

#Calculate ROC-AUC
tree_roc <- roc(validation_model$is_goal, tree_probs, levels = c(0, 1), direction = "<")
tree_auc <- as.numeric(auc(tree_roc))

#Calculate brier score
tree_brier <- mean((tree_probs - validation_model$is_goal)^2)

#Calculate log loss
p <- pmin(pmax(tree_probs, 1e-15), 1 - 1e-15)
y_actual <- validation_model$is_goal
tree_logloss <- -mean(y_actual * log(p) + (1 - y_actual) * log(1-p))

#Display results
tree_accuracy
tree_auc
tree_brier
tree_logloss

#Save decision tree graph
png("Figures/Decision_tree.png", width = 1600, height = 1000, res = 150)
rpart.plot(tree_pruned, type = 2, extra = 104)
dev.off()

#Save fitted model
saveRDS(tree_pruned, "Results/tree_model.rds")

#Save validation results
tree_results <- data.frame(Model = "Decision tree", Accuracy = tree_accuracy, AUC = tree_auc, Brier = tree_brier, LogLoss = tree_logloss)
write.csv(tree_results, "Results/tree_results.csv", row.names = FALSE)

