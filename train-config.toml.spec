[model]
kind = "logistic_regression"
C = 1.0
solver = "lbfgs"
max_iter = 100

[cross_validation]
folds = 5
seed = 42

[evaluation]
threshold = 0.5
