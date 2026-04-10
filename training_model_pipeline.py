from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import randint, uniform
import numpy as np

class IQA_MODEL():
    def __init__(self, seed=42, n_iter=25, cv=5, scoring="r2", n_jobs=-1):
        self.seed = seed
        self.n_iter = n_iter
        self.cv = cv
        self.scoring = scoring
        self.n_jobs = n_jobs
        
        # Define pipelines
        self.pipe_et = Pipeline([
            ('scaler', StandardScaler()),
            ('model', ExtraTreesRegressor(random_state=seed))
        ])

        self.pipe_gb = Pipeline([
            ('scaler', StandardScaler()),
            ('model', GradientBoostingRegressor(random_state=seed))
        ])

        # Hyperparameter spaces
        self.param_dist_et = {
            'model__n_estimators': randint(10, 200),
            'model__max_depth': randint(2, 10),
            'model__max_features': uniform(loc=0.5, scale=0.5),
            'model__min_samples_leaf': randint(5, 20)
        }

        self.param_dist_gb = {
            'model__n_estimators': randint(10, 200),
            'model__learning_rate': uniform(0.01, 0.3),
            'model__max_depth': randint(2, 10),
            'model__max_features': uniform(loc=0.5, scale=0.5),
            'model__subsample': uniform(0.5, 0.5)
        }

        self.best_models = {}


    def fit(self, X_train, y_train):
        """Fit models with randomized search on given training data."""
        #elastic tree
        search_et = RandomizedSearchCV(
            self.pipe_et, param_distributions=self.param_dist_et,
            n_iter=self.n_iter, cv=self.cv, scoring=self.scoring,
            random_state=self.seed, n_jobs=self.n_jobs
        )
        search_et.fit(X_train, y_train)

        #grad bossted tree
        search_gb = RandomizedSearchCV(
            self.pipe_gb, param_distributions=self.param_dist_gb,
            n_iter=self.n_iter, cv=self.cv, scoring=self.scoring,
            random_state=self.seed, n_jobs=self.n_jobs
        )
        search_gb.fit(X_train, y_train)

        self.best_models["ExtraTrees"] = search_et.best_estimator_
        self.best_models["GradientBoosting"] = search_gb.best_estimator_

    def predict(self, X_test, model_name):
        return self.best_models[model_name].predict(X_test)
    
    def evaluate(self, X_test, y_test, model_name="ExtraTrees"):
        """Evaluate R² and RMSE on test set."""
        y_pred = self.predict(X_test, model_name)
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        return {"r2": r2, "rmse": rmse}
    
    def plot_feature_importances(self, feature_names=None, top_n=None):
        """
        Plots the feature importances from a trained ExtraTreesRegressor.

        Args:
            model: A trained ExtraTreesRegressor model.
            feature_names: List of feature names. If None, use index.
            top_n: Plot only the top_n features. If None, plot all.
        """
        model = self.best_models["GradientBoosting"][1]
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]  # Sort descending

        if feature_names is None:
            feature_names = [f"Feature {i}" for i in range(len(importances))]

        if top_n is not None:
            indices = indices[:top_n]
            importances = importances[indices]
            feature_names = [feature_names[i] for i in indices]

        plt.figure(figsize=(10, 6))
        plt.title("Feature Importances")
        plt.barh(range(len(importances)), importances[::-1], align='center')
        plt.yticks(range(len(importances)), feature_names[::-1])
        plt.xlabel("Importance Score")
        plt.tight_layout()
        plt.show()
        return zip(importances, feature_names)
