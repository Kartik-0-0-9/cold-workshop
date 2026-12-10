"""Mutual-information teaching tasks.

Task 2a asks for the textbook log-determinant definition.  Task 2b asks for a
small experiment that checks the diminishing-returns inequality on nested sets.

"""

from __future__ import annotations

from typing import Iterable

import numpy as np


def rbf_cov(
    coords: np.ndarray,
    lengthscale: float,
    signal_var: float = 1.0,
    noise_var: float = 0.01,
) -> np.ndarray:
    """Build an RBF observation covariance matrix over 1-D or 2-D points.

    This is a small working helper (numpy-only) used to create demo data for
    the Task 2 plots; it is not part of the tasks.

    Returns
    -------
    np.ndarray
        Covariance matrix of shape ``(n, n)``: the RBF kernel plus
        ``noise_var * I`` on the diagonal.
    """
    coords = np.atleast_2d(np.asarray(coords, dtype=float))
    diff = coords[:, None, :] - coords[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    k = float(signal_var) * np.exp(-0.5 * d2 / float(lengthscale) ** 2)
    return k + float(noise_var) * np.eye(coords.shape[0])


def mutual_information(
    cov: np.ndarray,
    idx_a: Iterable[int] | None,
    idx_b: Iterable[int] | None,
) -> float:
    """Mutual information between observations at two index sets.

    Parameters
    ----------
    cov:
        Full ``(N, N)`` covariance matrix of the observations (including
        measurement noise).
    idx_a, idx_b:
        Index sets.  They may be empty.

    Returns
    -------
    float
        ``0.5 * (logdet(cov_AA) + logdet(cov_BB) - logdet(cov_AB))`` where
        ``AB`` is the union of the two index sets.

    Hint
    ----
    Use ``numpy.linalg.slogdet``.  An empty set has log-determinant zero.
    """
    raise NotImplementedError("Task 2a: implement mutual_information")


def submodularity_experiment(
    cov: np.ndarray,
    n_trials: int = 200,
    rng: np.random.Generator | None = None,
) -> dict:
    """Sample nested sets and measure the diminishing-returns gap.

    For each trial draw ``A``, then ``B`` with ``A subset B``, then an element
    ``x`` outside ``B``.  Compute

        gain_A = MI(A U {x}; rest) - MI(A; rest)
        gain_B = MI(B U {x}; rest) - MI(B; rest)

    and record whether ``gain_A >= gain_B - tolerance``.

    Returns
    -------
    dict
        ``gains_A`` (ndarray): marginal gain of adding ``x`` to ``A``, per trial.
        ``gains_B`` (ndarray): marginal gain of adding ``x`` to ``B``, per trial.
        ``violations`` (int): number of trials where ``gain_A < gain_B - tolerance``.
        ``max_violation`` (float): largest amount by which the inequality was violated.
        ``n_trials`` (int): number of trials recorded.
        ``tolerance`` (float): the tolerance used.

    Hint
    ----
    ``MI(S; rest)`` is the same log-determinant expression as Task 2a, with
    the second index set equal to the complement of ``S``.  Reuse your Task 2a
    function rather than writing a second MI routine.
    """
    raise NotImplementedError("Task 2b: implement submodularity_experiment")
