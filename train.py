"""Model training and hyperparameter tuning template."""
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

def train_classification_models(X_train, y_train):
    models = {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "random_forest": RandomForestClassifier(random_state=42)
    }
    for model in models.values():
        model.fit(X_train, y_train)
    return models

def train_regression_models(X_train, y_train):
    models = {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(random_state=42)
    }
    for model in models.values():
        model.fit(X_train, y_train)
    return models

def tune_random_forest_classifier(X_train, y_train):
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [None, 10, 20]
    }
    search = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid=param_grid,
        cv=5,
        scoring="f1_weighted"
    )
    search.fit(X_train, y_train)
    return search
