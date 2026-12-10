from __future__ import annotations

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


class CatPrefixEncoder:
    def __init__(self, cat_features):
        self.cat_features = cat_features
        self.map = dict()
        self.global_mean = None

    def fit_transform(self, X, y):
        df = X.copy()
        df["sex"] = y > 0
        self.global_mean = df["sex"].mean()
        for col in self.cat_features:
            target_means = df.groupby(col)["sex"].mean()
            self.map[col] = target_means.to_dict()
            self.map[col][np.nan] = self.global_mean

        for col in self.cat_features:
            g = df.groupby(col)["sex"]
            pref_sums = g.cumsum() - df["sex"]
            pref_counts = g.cumcount()
            X[col] = pref_sums / pref_counts
            X[col] = X[col].fillna(0.5)

    def transform(self, X):
        for col in self.cat_features:
            X[col] = X[col].map(self.map[col]).fillna(self.global_mean)


class Quantizator:
    def __init__(self, quantization_type: str | None = None, nbins: int = 255):
        self.quantization_type = quantization_type
        self.nbins = nbins
        self.bin_edges = None
        self.num_features = None

    def fit(self, X, num_features):
        self.num_features = num_features
        self.bin_edges = dict()
        if self.quantization_type == "uniform":
            for col in num_features:
                self.bin_edges[col] = np.linspace(X[col].min(), X[col].max(), self.nbins + 1)
        elif self.quantization_type == "quantile":
            for col in num_features:
                self.bin_edges[col] = np.quantile(X[col], np.linspace(0, 1, self.nbins + 1))

    def transform(self, X):
        if self.quantization_type is not None:
            for col in self.num_features:
                X[col] = np.digitize(X[col], self.bin_edges[col][1:-1], right=True) + 1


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
        subsample: float = 1.0,
        bagging_temperature: float = 1.0,
        bootstrap_type: str | None = "Bernoulli",
        rsm: float = 1.0,
        goss: bool = False,
        goss_k: float = 0.2,
        goss_subsample: float = 0.3,
        enable_gain_importance: bool = False,
    ):
        super().__init__()

        self.base_model_class = base_model_class
        self.base_model_params = {} if base_model_params is None else base_model_params

        self.n_estimators = n_estimators
        self.learning_rate = learning_rate

        self.random_state = random_state
        self.base_model_params["random_state"] = random_state
        self.verbose = verbose

        self.early_stopping_rounds = early_stopping_rounds
        self.eval_metric = eval_metric

        self.subsample = subsample
        self.bagging_temperature = bagging_temperature
        self.bootstrap_type = bootstrap_type
        self.rsm = rsm

        self.goss = goss
        self.goss_k = goss_k
        self.goss_subsample = goss_subsample
        self.enable_gain_importance = enable_gain_importance

        self.sigmoid = lambda x: 1 / (1 + np.exp(-x))
        self.loss_fn = lambda y, z: -np.log(self.sigmoid(y * z)).mean()
        self.grad_fn = lambda y, z: -y * self.sigmoid(-y * z)

    def partial_fit(self, X: np.ndarray, y: np.ndarray) -> None:
        antigrad = -self.grad_fn(y, self.train_predictions)

        if self.goss:
            order = np.argsort(-np.abs(antigrad))
            n_large = int(self.goss_k * X.shape[0])
            large = order[:n_large]
            small = order[n_large:]
            small_mask = self.rng.binomial(1, self.goss_subsample, size=small.shape[0]).astype(bool)
            self.weights = np.zeros(X.shape[0])
            self.weights[large] = 1.0
            self.weights[small[small_mask]] = 1.0 / self.goss_subsample
        elif self.bootstrap_type == "Bernoulli":
            self.weights = np.zeros(X.shape[0])
            while not np.any(self.weights):
                self.weights = self.rng.binomial(1, self.subsample, size=X.shape[0])
        elif self.bootstrap_type == "Bayesian":
            self.weights = (-np.log(self.rng.uniform(size=X.shape[0]))) ** self.bagging_temperature
        else:
            self.weights = np.ones(X.shape[0])
        mask = self.weights > 0

        feature_mask = np.ones(X.shape[1], dtype=bool)
        if self.rsm < 1.0:
            feature_mask = self.rng.binomial(1, self.rsm, size=X.shape[1]).astype(bool)
            while not np.any(feature_mask):
                feature_mask = self.rng.binomial(1, self.rsm, size=X.shape[1]).astype(bool)     
        self.feature_masks.append(feature_mask)  

        model = self.base_model_class(**self.base_model_params)
        model.fit(X[mask][:, feature_mask], antigrad[mask], sample_weight=self.weights[mask])
        old_preds = self.train_predictions.copy()
        preds = model.predict(X[:, feature_mask])
        gamma = self._find_optimal_gamma(y, self.train_predictions, preds)
        self.models.append(model)
        self.gammas.append(gamma * self.learning_rate)
        self.train_predictions += self.gammas[-1] * preds

        feature_importances = np.zeros(X.shape[1])
        feature_importances[feature_mask] += model.feature_importances_ * self.gammas[-1]
        self.feature_importances.append(feature_importances)

        if self.enable_gain_importance:
            # adapted code from https://scikit-learn.org/stable/auto_examples/tree/plot_unveil_tree_structure.html
            gain_importances = np.zeros(X.shape[1])
            node_indicator = model.decision_path(X[:, feature_mask])
            feature = model.tree_.feature
            values = model.tree_.value

            for sample_id in range(X.shape[0]):
                # obtain ids of the nodes `sample_id` goes through, i.e., row `sample_id`
                node_index = node_indicator.indices[
                    node_indicator.indptr[sample_id] : node_indicator.indptr[sample_id + 1]
                ]
                prev_node_id = -1

                for node_id in node_index:
                    if prev_node_id != -1:
                        pos = np.where(feature_mask)[0][feature[prev_node_id]]
                        gain_importances[pos] -= (
                            self.grad_fn(y[sample_id], old_preds[sample_id]) * self.gammas[-1] * (values[node_id][0][0] - values[prev_node_id][0][0])
                        )

                    prev_node_id = node_id

            self.gain_importances.append(gain_importances)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, eval_set: tuple[np.ndarray] | None = None, use_best_model: bool = False) -> None:
        self.rng = np.random.default_rng(self.random_state)
        self.models = []
        self.gammas = []
        self.history = {"train_roc_auc": [], "train_loss": []}
        self.train_predictions = np.zeros(X_train.shape[0])
        self.feature_masks = []
        self.feature_importances = []
        self.gain_importances = []
        
        if eval_set is not None:
            X_eval, y_eval = eval_set
            self.history["eval_roc_auc"] = []
            self.history["eval_loss"] = []
            eval_predictions = np.zeros(X_eval.shape[0])

        self.classes_ = np.unique(y_train)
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
                eval_predictions += self.gammas[-1] * self.models[-1].predict(X_eval[:, self.feature_masks[-1]])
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
            self.feature_masks = self.feature_masks[:last_idx]
            self.feature_importances = self.feature_importances[:last_idx]
            self.gain_importances = self.gain_importances[:last_idx]

        for key in self.history:
            self.history[key] = np.array(self.history[key])

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        preds = np.zeros(X.shape[0])
        for model, gamma, mask in zip(self.models, self.gammas, self.feature_masks):
            preds += gamma * model.predict(X[:, mask])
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

    def get_feature_importance(self, type="split"):
        if type == "gain" and self.enable_gain_importance:
            sum_gain_importances = np.sum(self.gain_importances, axis=0)
            return sum_gain_importances / np.sum(sum_gain_importances)
        else:
            sum_feature_importances = np.sum(self.feature_importances, axis=0)
            return sum_feature_importances / np.sum(sum_feature_importances)
