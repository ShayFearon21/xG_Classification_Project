#Load prepared datasets
train_model <- readRDS("Data/train_model.rds")
validation_model <- readRDS("Data/validation_model.rds")
test_model <- readRDS("Data/test_model.rds")

#Fit logistic regression model
glm_model <- glm(is_goal ~ ., data = train_model, family = binomial(link = "logit"))

#Examine model results
summary(glm_model)

#Check model convergence
glm_model$converged

#Check for unidentified coefficients
any(is.na(coef(glm_model)))

#Investigate relationship between shot type and play pattern
table(train_model$shot_type_name, train_model$play_pattern_name)

#Investigate goal outcomes for each pattern
table(train_model$play_pattern_name, train_model$is_goal)

#Refit model without play pattern due to speration
glm_model <- glm(is_goal ~ . - play_pattern_name, data = train_model, family = binomial(link = "logit"))

#Examine adjusted model
summary(glm_model)

#Check convergence and coefficients
glm_model$converged
any(is.na(coef(glm_model)))

#Load evaluation project
library(pROC)

#Predict goal probabilities 
glm_probs <- predict(glm_model, newdata = validation_model, type = "response")

#Turn probabilities into classifications
glm_predictions <- ifelse(glm_probs >= 0.5, 1, 0)

#Confusion matrix
table(Predicted = glm_predictions, Actual = validation_model$is_goal)

#Calculate accuracy
glm_accuracy <- mean(glm_predictions == validation_model$is_goal)

#Calculate ROC-AUC
glm_roc <- roc(validation_model$is_goal, glm_probs, levels = c(0, 1), direction = "<") 
glm_auc <- as.numeric(auc(glm_roc))

#Calculate Brier score
glm_brier <- mean((glm_probs - validation_model$is_goal)^2)

#Calculate log loss
p <- pmin(pmax(glm_probs, 1e-15), 1 - 1e-15) 
y_actual <- validation_model$is_goal 
glm_logloss <- -mean(y_actual * log(p) +(1 - y_actual) * log(1 - p))


#Display results
glm_accuracy
glm_auc
glm_brier
glm_logloss

#Save fitted model and validation results
dir.create("Results", showWarnings = FALSE)
saveRDS(glm_model, "Results/glm_model.rds")

glm_results <- data.frame(Model = "Logistic regresion", Accuracy = glm_accuracy, AUC = glm_auc, Brier = glm_brier, LogLoss = glm_logloss)

write.csv(glm_results, "Results/glm_results.csv", row.names = FALSE)