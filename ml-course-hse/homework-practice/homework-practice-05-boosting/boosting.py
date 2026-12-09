from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import roc_auc_score

from tqdm.auto import tqdm

from sklearn.base import ClassifierMixin

from typing import Iterable
import matplotlib.pyplot as plt


class CatEncoder:
    def __init__(self, cat_features):
        self.cat_features = cat_features
        self.map = dict()
        self.global_mean = None

    def fit(self, X, y):
        df = X.copy()
        df["sex"] = y > 0
        self.global_mean = df["sex"].mean()
        for col in self.cat_features:
            target_means = df.groupby(col)["sex"].mean()
            self.map[col] = target_means.to_dict()
            self.map[col][np.nan] = self.global_mean

    def transform(self, X):
        for col in self.cat_features:
            X[col] = X[col].map(self.map[col]).fillna(self.global_mean)

    def fit_transform(self, X, y):
        self.fit(X, y)
        self.transform(X)


class BoostingClassifier(ClassifierMixin):
    def __init__(
        self,
        base_model_class = DecisionTreeRegressor,
        base_model_params: dict | None = None,
        n_estimators: int = 20,
        learning_rate: float = 0.05,
        random_state: int | None = None,
        verbose: bool = True,
        early_stopping_rounds: int | None = 0,
        eval_metric: str | None = None,
    ):
        super().__init__()

        self.base_model_class = base_model_class
        self.base_model_params = {} if base_model_params is None else base_model_params

        self.n_estimators = n_estimators
        self.learning_rate = learning_rate

        self.random_state = random_state  # не забудьте вставить его везде, где у вас возникает рандом
        self.base_model_params["random_state"] = random_state
        self.verbose = verbose

        self.early_stopping_rounds = early_stopping_rounds
        self.eval_metric = eval_metric

        self.sigmoid = lambda x: 1 / (1 + np.exp(-x))
        self.loss_fn = lambda y, z: -np.log(self.sigmoid(y * z)).mean()
        self.grad_fn = lambda y, z: -y * self.sigmoid(-y * z)

    def partial_fit(self, X: np.ndarray, y: np.ndarray) -> None:
        model = self.base_model_class(**self.base_model_params)
        model.fit(X, -self.grad_fn(y, self.train_predictions))
        preds = model.predict(X)
        gamma = self._find_optimal_gamma(y, self.train_predictions, preds)
        self.models.append(model)
        self.gammas.append(gamma * self.learning_rate)
        self.train_predictions += self.gammas[-1] * preds

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, eval_set: tuple[np.ndarray] | None = None, use_best_model: bool = False) -> None:
        self.models = []
        self.gammas = []
        self.history = {"train_roc_auc": [], "train_loss": []}
        self.train_predictions = np.zeros(X_train.shape[0])

        if eval_set is not None:
            X_eval, y_eval = eval_set
            self.history["eval_roc_auc"] = []
            self.history["eval_loss"] = []
            eval_predictions = np.zeros(X_eval.shape[0])

        self.classes_ = np.unique(y_train)  # не рекомендуется убирать, нужно для калибровки
        estimator_range = range(self.n_estimators)
        if self.verbose:
            estimator_range = tqdm(estimator_range)

        decreasing_quality_cnt = 0
        iter = 0
        for _ in estimator_range:
            self.partial_fit(X_train, y_train)
            self.history["train_roc_auc"].append(self.score(X_train, y_train))
            self.history["train_loss"].append(self.loss_fn(y_train, self.train_predictions))

            if eval_set is not None:
                eval_predictions += self.gammas[-1] * self.models[-1].predict(X_eval)
                self.history["eval_roc_auc"].append(roc_auc_score(y_eval == 1, self.sigmoid(eval_predictions)))
                self.history["eval_loss"].append(self.loss_fn(y_eval, eval_predictions))

            if (iter > 0 and self.eval_metric is not None and (
                    (self.history[self.eval_metric][-1] < self.history[self.eval_metric][-2] and self.eval_metric.endswith("roc_auc"))
                        or
                    (self.history[self.eval_metric][-1] > self.history[self.eval_metric][-2] and self.eval_metric.endswith("loss"))
                )):
                decreasing_quality_cnt += 1
            else:
                decreasing_quality_cnt = 0

            if self.early_stopping_rounds and decreasing_quality_cnt >= self.early_stopping_rounds:
                if self.verbose:
                    print(f"Early stopping at iteration {iter}")
                break
            iter += 1

        if use_best_model and self.early_stopping_rounds and decreasing_quality_cnt >= self.early_stopping_rounds:
            last_idx = iter - self.early_stopping_rounds + 1
            self.models = self.models[:last_idx]
            self.gammas = self.gammas[:last_idx]
            self.train_predictions = self.predict_raw(X_train)
            self.history["train_roc_auc"] = self.history["train_roc_auc"][:last_idx]
            self.history["train_loss"] = self.history["train_loss"][:last_idx]
            self.n_estimators = last_idx
            if eval_set is not None:
                self.history["eval_roc_auc"] = self.history["eval_roc_auc"][:last_idx]
                self.history["eval_loss"] = self.history["eval_loss"][:last_idx]

        # чтобы было удобнее смотреть
        for key in self.history:
            self.history[key] = np.array(self.history[key])

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        preds = np.zeros(X.shape[0])
        for model, gamma in zip(self.models, self.gammas):
            preds += gamma * model.predict(X)
        return preds
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        preds = self.predict_raw(X)
        return np.vstack([1 - self.sigmoid(preds), self.sigmoid(preds)]).T

    def _find_optimal_gamma(
        self,
        y: np.ndarray,
        old_predictions: np.ndarray, 
        new_predictions: np.ndarray
    ) -> float:
        gammas = np.linspace(start=0, stop=1, num=100)
        losses = [
            self.loss_fn(y, old_predictions + gamma * new_predictions)
            for gamma in gammas
        ]
        return gammas[np.argmin(losses)]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return roc_auc_score(y == 1, self.predict_proba(X)[:, 1])

    def plot_history(self, keys: str | Iterable[str]) -> None:
        if isinstance(keys, str):
            keys = [keys]
        for key in keys:
            plt.plot(self.history[key], label=key)
        plt.legend()
        plt.title("History")
        plt.xlabel("Iteration")
        plt.ylabel("Value")
        plt.show()
