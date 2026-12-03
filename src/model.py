"""Ridge-regression marketing mix model with adstock and saturation."""
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from .transforms import transform_channel


def mape(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.mean(np.abs((y - yhat) / y)))


def r2(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def nrmse(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.sqrt(np.mean((y - yhat) ** 2)) / (y.max() - y.min()))


class RidgeMMM:
    """log(Sales) = intercept + sum(beta_c * media_c) + sum(gamma_k * control_k)

    Multiplicative model: channel and control effects scale sales by a percentage,
    which fits retail sales better than a purely additive model.

    - media_c is spend after adstock (carry-over) and Hill saturation (diminishing returns)
    - Ridge penalty handles correlated channels (multicollinearity)
    - Media coefficients are forced to be >= 0, since advertising should not reduce sales
    """

    def __init__(self, channels, controls, params: dict, ridge_lambda: float):
        self.channels = list(channels)
        self.controls = list(controls)
        self.params = params  # {channel: (decay, half_sat, shape)}
        self.ridge_lambda = ridge_lambda

    # ---------- design matrix ----------
    def media_matrix(self, df: pd.DataFrame) -> np.ndarray:
        cols = []
        for c in self.channels:
            decay, half_sat, shape = self.params[c]
            cols.append(transform_channel(df[c].to_numpy(float), decay, half_sat, shape, self.scales_[c]))
        return np.column_stack(cols)

    def _controls(self, df: pd.DataFrame) -> np.ndarray:
        return (df[self.controls].to_numpy(float) - self.ctrl_mean_) / self.ctrl_std_

    # ---------- fit / predict ----------
    def fit(self, df: pd.DataFrame, y: np.ndarray, train_mask=None):
        """Fit on the rows in train_mask.

        Transforms are computed on the full series so that adstock carry-over flows
        correctly into later weeks; only training rows are used to estimate coefficients
        and scaling references.
        """
        y = np.asarray(y, float)
        mask = np.ones(len(df), bool) if train_mask is None else np.asarray(train_mask, bool)
        tr = df[mask]
        self.scales_ = {c: max(tr[c].max(), 1.0) for c in self.channels}
        ctrl = tr[self.controls].to_numpy(float)
        self.ctrl_mean_ = ctrl.mean(axis=0)
        self.ctrl_std_ = ctrl.std(axis=0) + 1e-9
        self.y_scale_ = 1.0

        M = self.media_matrix(df)[mask]
        C = self._controls(df)[mask]
        X = np.column_stack([np.ones(mask.sum()), M, C])
        ys = np.log(y[mask])

        n_media, n_ctrl = M.shape[1], C.shape[1]
        # Ridge penalty via augmented rows (intercept not penalised)
        pen = np.sqrt(self.ridge_lambda) * np.eye(X.shape[1])
        pen[0, 0] = 0
        X_aug = np.vstack([X, pen])
        y_aug = np.concatenate([ys, np.zeros(X.shape[1])])

        lower = np.r_[-np.inf, np.zeros(n_media), -np.inf * np.ones(n_ctrl)]
        upper = np.full(X.shape[1], np.inf)
        res = lsq_linear(X_aug, y_aug, bounds=(lower, upper), method="bvls")
        self.coef_ = res.x
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = np.column_stack([np.ones(len(df)), self.media_matrix(df), self._controls(df)])
        return np.exp(X @ self.coef_)

    def _predict_with_media(self, df, M):
        X = np.column_stack([np.ones(len(df)), M, self._controls(df)])
        return np.exp(X @ self.coef_)

    # ---------- interpretation ----------
    def contributions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Incremental weekly sales from each channel: prediction minus the prediction with
        that channel switched off. Baseline = predicted sales with all media switched off."""
        M = self.media_matrix(df)
        full = self._predict_with_media(df, M)
        contrib = {}
        for j, c in enumerate(self.channels):
            M0 = M.copy()
            M0[:, j] = 0
            contrib[c] = full - self._predict_with_media(df, M0)
        out = pd.DataFrame(contrib, index=df.index)
        out["baseline"] = self._predict_with_media(df, np.zeros_like(M))
        return out
