"""Gaussian-process regression helpers.

Tasks 1a and 1b live here.  The public check uses a small precomputed reference
case; the full reference implementation is kept separately.

"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import cdist


def rbf_kernel(
    x1: np.ndarray,
    x2: np.ndarray,
    lengthscale: float = 40.0,
    signal_var: float = 1.0,
) -> np.ndarray:
    """Squared-exponential (RBF) kernel matrix between two point sets.

    Returns
    -------
    np.ndarray
        Kernel matrix of shape ``(n1, n2)`` with entries
        ``signal_var * exp(-0.5 * ||x1[i] - x2[j]||^2 / lengthscale^2)``.
    """
    x1 = np.atleast_2d(np.asarray(x1, dtype=float))
    x2 = np.atleast_2d(np.asarray(x2, dtype=float))
    d2 = cdist(x1, x2, "sqeuclidean")
    return float(signal_var) * np.exp(-0.5 * d2 / float(lengthscale) ** 2)


def gp_posterior(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    lengthscale: float,
    signal_var: float,
    noise_var: float,
    jitter: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the GP posterior mean and latent variance at ``X_test``.

    Parameters
    ----------
    X_train, X_test:
        Arrays of shape ``(n, d)``.
    y_train:
        Observations at ``X_train``, shape ``(n,)``.
    lengthscale, signal_var, noise_var:
        RBF kernel hyper-parameters.
    jitter:
        Small diagonal term added for numerical stability.

    Returns
    -------
    mean, var:
        Arrays of shape ``(m,)``.  ``mean`` is the posterior mean of the latent
        function at ``X_test``; ``var`` is the posterior variance (of the latent
        function, not of a noisy observation), clipped at zero.

    Hint
    ----
    Build ``K_nn``, ``K_sn`` and ``K_ss``; factorise ``K_nn`` with Cholesky;
    solve for ``alpha`` and for ``K_nn^{-1} K_ns``.  Clip tiny negative
    variances to zero.
    """
    raise NotImplementedError("Task 1a: implement gp_posterior")


def log_marginal_likelihood(
    X_train: np.ndarray,
    y_train: np.ndarray,
    lengthscale: float,
    signal_var: float,
    noise_var: float,
    jitter: float = 1e-8,
) -> float:
    """Return the log marginal likelihood of the observations.

    Returns
    -------
    float
        The scalar log marginal likelihood ``log p(y | X)``.

    Hint
    ----
    With ``K = K_nn + (noise_var + jitter) I`` and ``L = chol(K)``,

        log p(y | X) = -0.5 y^T K^{-1} y
                       - sum(log(diag(L)))
                       - n/2 log(2 pi).
    """
    raise NotImplementedError("Task 1b: implement log_marginal_likelihood")


def fit_lengthscale(
    X_train: np.ndarray,
    y_train: np.ndarray,
    signal_var: float = 1.0,
    noise_var: float = 0.01,
    bounds: tuple[float, float] = (1.0, 500.0),
) -> float:
    """Fit the RBF length-scale by maximising the marginal likelihood.

    This helper calls the student's ``log_marginal_likelihood``; it is used in
    P5 once Task 1b works.

    Returns
    -------
    float
        The fitted length-scale, in the same units as the coordinates.
    """

    def negative_lml(log_ell: float) -> float:
        ell = float(np.exp(log_ell))
        return -log_marginal_likelihood(
            X_train, y_train, ell, signal_var, noise_var
        )

    result = minimize_scalar(
        negative_lml,
        bounds=(np.log(bounds[0]), np.log(bounds[1])),
        method="bounded",
        options={"xatol": 1e-4},
    )
    return float(np.exp(result.x))
