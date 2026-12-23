"""
numpy_models.py
----------------
Models implemented from scratch using NumPy only, compatible with the
scikit-learn API (fit / predict / predict_proba) so they can be placed inside
a Pipeline and evaluated using the exact same cross-validation protocol as
scikit-learn models.

1) NumpyRidge: Ridge regression via closed-form analytical solution (normal equations).
       min_w  ||y - Xw - b||^2 + alpha * ||w||^2     (the intercept b is not penalized)
   Solution: w = (Xc^T Xc + alpha I)^-1 Xc^T yc  with centered Xc, yc; b = mean(y) - mean(X) w

2) NumpyLogisticRegression: L2-regularized logistic regression (with class weights),
   optimized via Newton's method (IRLS).
       min_w  (1/n) * sum_i s_i * logloss(y_i, sigma(x_i w + b)) + (lam/2) ||w||^2
   with lam = 1 / (C * n): this matches the exact objective function of
   sklearn.linear_model.LogisticRegression(C=C, class_weight=...) up to a
   multiplicative constant, so both converge to the same coefficients.
"""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, ClassifierMixin


class NumpyRidge(BaseEstimator, RegressorMixin):
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        x_mean, y_mean = X.mean(axis=0), y.mean()
        Xc, yc = X - x_mean, y - y_mean
        p = X.shape[1]
        A = Xc.T @ Xc + self.alpha * np.eye(p)      # (p x p) symmetric positive-definite matrix
        # np.linalg.solve is more numerically stable than explicit matrix inversion
        self.coef_ = np.linalg.solve(A, Xc.T @ yc)
        self.intercept_ = y_mean - x_mean @ self.coef_
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_


def _sigmoid(z):
    # numerically stable implementation
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


class NumpyLogisticRegression(BaseEstimator, ClassifierMixin):
    def __init__(self, C=1.0, class_weight=None, max_iter=50, tol=1e-8):
        self.C = C
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        n, p = X.shape
        self.classes_ = np.array([0, 1])
        # sample weights ("balanced" = n / (2 * n_class), matching scikit-learn)
        if self.class_weight == "balanced":
            counts = np.bincount(y, minlength=2)
            s = (n / (2.0 * counts))[y]
        else:
            s = np.ones(n)
        lam = 1.0 / (self.C * n)
        Xb = np.hstack([X, np.ones((n, 1))])          # last column = intercept
        w = np.zeros(p + 1)
        R = lam * np.eye(p + 1)
        R[-1, -1] = 0.0                               # intercept is not regularized
        self.n_iter_ = 0
        for it in range(self.max_iter):
            prob = _sigmoid(Xb @ w)
            grad = Xb.T @ (s * (prob - y)) / n + R @ w
            H = (Xb * (s * prob * (1 - prob))[:, None]).T @ Xb / n + R   # Hessian
            step = np.linalg.solve(H, grad)
            w -= step                                  # Newton update step
            self.n_iter_ = it + 1
            if np.max(np.abs(step)) < self.tol:
                break
        self.coef_ = w[:-1][None, :]
        self.intercept_ = np.array([w[-1]])
        return self

    def decision_function(self, X):
        return np.asarray(X, dtype=float) @ self.coef_.ravel() + self.intercept_[0]

    def predict_proba(self, X):
        p1 = _sigmoid(self.decision_function(X))
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)
