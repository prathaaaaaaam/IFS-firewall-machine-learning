"""
src/models.py — v5.1: fast SGD-SVM + multiclass-safe solvers
"""
import os, time
import numpy as np, joblib
from sklearn.linear_model  import LogisticRegression, SGDClassifier
from sklearn.ensemble      import RandomForestClassifier as _RFC
from sklearn.calibration   import CalibratedClassifierCV
from sklearn.exceptions    import NotFittedError


class _BaseModel:
    name: str = "BaseModel"
    def __init__(self): self._model = None; self._train_time = 0.0

    def fit(self, X, y):
        t0 = time.perf_counter()
        self._model.fit(X, y)
        self._train_time = time.perf_counter() - t0
        print(f"[{self.name}] Trained in {self._train_time:.2f}s")
        return self

    def predict(self, X):        self._check(); return self._model.predict(X)
    def predict_proba(self, X):  self._check(); return self._model.predict_proba(X)

    def _check(self):
        if self._model is None: raise NotFittedError(f"{self.name} not fitted.")

    def save(self, directory="outputs/models"):
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, f"{self.name}.pkl")
        joblib.dump(self._model, path)
        print(f"[{self.name}] Saved -> {path}")
        return path

    def load(self, directory="outputs/models"):
        path = os.path.join(directory, f"{self.name}.pkl")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Model not found: {path}")
        self._model = joblib.load(path)
        print(f"[{self.name}] Loaded <- {path}")
        return self


class LogisticRegressionModel(_BaseModel):
    name = "LogisticRegression"
    def __init__(self, C=1.0, max_iter=1000, random_state=42):
        super().__init__()
        self._model = LogisticRegression(
            C=C,
            solver="saga",          # saga supports binary + multiclass
            max_iter=max_iter,
            random_state=random_state,
            class_weight="balanced",
            n_jobs=-1,
        )
    def get_coefficients(self, feature_names):
        coef = self._model.coef_
        # binary: shape (1, n) | multiclass: shape (k, n) -> take mean abs
        imp = np.abs(coef).mean(axis=0)
        return dict(sorted(zip(feature_names, imp), key=lambda x: x[1], reverse=True))


class SGDModel(_BaseModel):
    """Linear SVM via SGD — O(n) time, works on any dataset size."""
    name = "SVM"
    def __init__(self, random_state=42):
        super().__init__()
        base = SGDClassifier(
            loss="modified_huber",
            penalty="l2",
            max_iter=1000,
            tol=1e-3,
            random_state=random_state,
            class_weight="balanced",
            n_jobs=-1,
        )
        self._model = CalibratedClassifierCV(base, cv=3, method="isotonic")

    def fit(self, X, y):
        t0 = time.perf_counter()
        self._model.fit(X, y)
        self._train_time = time.perf_counter() - t0
        print(f"[{self.name}/SGD] Trained in {self._train_time:.2f}s")
        return self

# Alias
SVMModel = SGDModel


class RandomForestModel(_BaseModel):
    name = "RandomForest"
    def __init__(self, n_estimators=100, max_depth=None,
                 min_samples_leaf=2, random_state=42, n_jobs=-1):
        super().__init__()
        self._model = _RFC(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=n_jobs,
        )
    def feature_importances(self, feature_names):
        imp = self._model.feature_importances_
        return dict(sorted(zip(feature_names, imp), key=lambda x: x[1], reverse=True))


class ModelEnsemble:
    name = "Ensemble"
    def __init__(self, models=None, weights=None):
        self.models  = models  or [LogisticRegressionModel(), SGDModel(), RandomForestModel()]
        self.weights = weights or [1.0, 1.0, 2.0]

    def fit(self, X, y):
        for m in self.models: m.fit(X, y)
        return self

    def predict_proba(self, X):
        w = np.array(self.weights) / sum(self.weights)
        return sum(m.predict_proba(X) * wi for m, wi in zip(self.models, w))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def save(self, directory="outputs/models"):
        for m in self.models: m.save(directory)

    def load(self, directory="outputs/models"):
        for m in self.models: m.load(directory)
        return self


def build_model(name):
    name = name.lower().replace(" ","_").replace("-","_")
    m = {"lr":LogisticRegressionModel,"logistic":LogisticRegressionModel,
         "svm":SGDModel,"sgd":SGDModel,"rf":RandomForestModel,
         "random_forest":RandomForestModel,"ensemble":ModelEnsemble}
    if name not in m: raise ValueError(f"Unknown model '{name}'")
    return m[name]()
