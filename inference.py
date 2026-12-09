import numpy as np
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture


def kmeans_from_scratch(
    X: np.ndarray, n_clusters: int = 3, max_iter: int = 100, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    rng = np.random.default_rng(seed)
    idx = rng.choice(X.shape[0], size=n_clusters, replace=False)
    centroids = X[idx].copy()
    inertia_history: list[float] = []

    for _ in range(max_iter):
        dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
        labels = np.argmin(dists, axis=1)
        inertia = float(
            np.sum((X - centroids[labels]) ** 2)
        )
        inertia_history.append(inertia)

        new_centroids = centroids.copy()
        for k in range(n_clusters):
            mask = labels == k
            if np.any(mask):
                new_centroids[k] = X[mask].mean(axis=0)
        if np.allclose(new_centroids, centroids, atol=1e-6):
            centroids = new_centroids
            break
        centroids = new_centroids

    return labels, centroids, inertia_history


class MicrogridGMMEM:
    """From-scratch multivariate Gaussian Mixture Model trained via Expectation-Maximization."""

    def __init__(
        self,
        n_regimes: int = 3,
        max_iter: int = 150,
        tol: float = 1e-6,
        reg_covar: float = 1e-6,
        seed: int = 42,
    ):
        self.K = n_regimes
        self.max_iter = max_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.seed = seed

        self.pi: np.ndarray | None = None
        self.mu: np.ndarray | None = None
        self.sigma: np.ndarray | None = None
        self.log_likelihood_history: list[float] = []

    def _log_gaussian_pdf(
        self, X: np.ndarray, mean: np.ndarray, cov: np.ndarray
    ) -> np.ndarray:
        n_samples, d = X.shape
        reg_cov = cov + self.reg_covar * np.eye(d)
        sign, logdet = np.linalg.slogdet(reg_cov)
        if sign <= 0:
            reg_cov = cov + 1e-4 * np.eye(d)
            _, logdet = np.linalg.slogdet(reg_cov)
        diff = X - mean
        solved = np.linalg.solve(reg_cov, diff.T).T
        maha = np.sum(diff * solved, axis=1)
        return -0.5 * (d * np.log(2.0 * np.pi) + logdet + maha)

    def _initialize(self, X: np.ndarray) -> None:
        labels, centroids, _ = kmeans_from_scratch(
            X, n_clusters=self.K, seed=self.seed
        )
        n_samples, d = X.shape
        self.pi = np.zeros(self.K)
        self.mu = centroids
        self.sigma = np.zeros((self.K, d, d))

        for k in range(self.K):
            subset = X[labels == k]
            if len(subset) > 1:
                self.pi[k] = len(subset) / n_samples
                self.sigma[k] = np.cov(subset, rowvar=False) + self.reg_covar * np.eye(d)
            else:
                self.pi[k] = 1.0 / self.K
                self.sigma[k] = np.cov(X, rowvar=False) + self.reg_covar * np.eye(d)
        self.pi /= self.pi.sum()

    def e_step(self, X: np.ndarray) -> tuple[np.ndarray, float]:
        assert self.pi is not None and self.mu is not None and self.sigma is not None
        n_samples = X.shape[0]
        log_weighted = np.zeros((n_samples, self.K))
        for k in range(self.K):
            log_pi_k = np.log(np.clip(self.pi[k], 1e-15, 1.0))
            log_weighted[:, k] = log_pi_k + self._log_gaussian_pdf(
                X, self.mu[k], self.sigma[k]
            )
        log_norm = logsumexp(log_weighted, axis=1, keepdims=True)
        log_gamma = log_weighted - log_norm
        gamma = np.exp(log_gamma)
        total_log_likelihood = float(np.sum(log_norm))
        return gamma, total_log_likelihood

    def m_step(self, X: np.ndarray, gamma: np.ndarray) -> None:
        n_samples, d = X.shape
        nk = np.sum(gamma, axis=0)
        self.pi = nk / n_samples
        new_mu = np.zeros((self.K, d))
        new_sigma = np.zeros((self.K, d, d))

        for k in range(self.K):
            if nk[k] > 1e-10:
                resp_k = gamma[:, k : k + 1]
                new_mu[k] = np.sum(resp_k * X, axis=0) / nk[k]
                diff = X - new_mu[k]
                new_sigma[k] = (
                    (resp_k * diff).T @ diff / nk[k]
                    + self.reg_covar * np.eye(d)
                )
            else:
                new_mu[k] = X[k % n_samples]
                new_sigma[k] = np.eye(d)

        self.mu = new_mu
        self.sigma = new_sigma

    def fit(self, X: np.ndarray) -> "MicrogridGMMEM":
        self._initialize(X)
        self.log_likelihood_history = []
        prev_ll = -np.inf

        for _ in range(self.max_iter):
            gamma, ll = self.e_step(X)
            self.log_likelihood_history.append(ll)
            if abs(ll - prev_ll) < self.tol:
                break
            prev_ll = ll
            self.m_step(X, gamma)

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        gamma, _ = self.e_step(X)
        return gamma

    def ordered_regime_indices(self) -> np.ndarray:
        """Orders regimes by ascending mean net load (solar surplus -> intermittency -> peak)."""
        assert self.mu is not None
        return np.argsort(self.mu[:, 0])


def compare_with_sklearn(X: np.ndarray, model: MicrogridGMMEM) -> dict:
    sk_gmm = GaussianMixture(
        n_components=model.K,
        covariance_type="full",
        tol=model.tol,
        max_iter=model.max_iter,
        reg_covar=model.reg_covar,
        random_state=model.seed,
    ).fit(X)
    sk_ll = float(sk_gmm.score(X) * X.shape[0])
    em_ll = float(model.log_likelihood_history[-1])
    return {
        "em_log_likelihood": em_ll,
        "sklearn_log_likelihood": sk_ll,
        "abs_ll_diff": abs(em_ll - sk_ll),
        "em_means": model.mu.tolist(),
        "sklearn_means": sk_gmm.means_.tolist(),
        "em_weights": model.pi.tolist(),
        "sklearn_weights": sk_gmm.weights_.tolist(),
    }


def variational_elbo_gaussian_posterior(
    x_obs: np.ndarray, mu_prior: np.ndarray, cov_prior: np.ndarray, n_steps: int = 200
) -> dict:
    """
    Mean-field / diagonal Gaussian Variational Inference maximizing ELBO = E_q[log p(x, z)] - E_q[log q(z)]
    using the reparameterization trick z = m + s * eps, eps ~ N(0, I).
    """
    rng = np.random.default_rng(7)
    d = len(mu_prior)
    m = np.zeros(d)
    log_s = np.zeros(d)
    lr = 0.03
    elbo_curve = []

    inv_cov = np.linalg.inv(cov_prior + 1e-6 * np.eye(d))
    _, logdet_cov = np.linalg.slogdet(cov_prior + 1e-6 * np.eye(d))

    for _ in range(n_steps):
        eps = rng.standard_normal(size=(64, d))
        s = np.exp(log_s)
        z = m[None, :] + s[None, :] * eps

        # Likelihood p(x | z) ~ N(z, 0.5^2 I) + Prior p(z) ~ N(mu_prior, cov_prior)
        recon_ll = -0.5 * np.sum(((x_obs[None, :] - z) / 0.5) ** 2, axis=1)
        diff_z = z - mu_prior[None, :]
        prior_lp = -0.5 * (
            d * np.log(2 * np.pi) + logdet_cov + np.sum((diff_z @ inv_cov) * diff_z, axis=1)
        )
        entropy_q = np.sum(log_s + 0.5 * np.log(2 * np.pi * np.e))
        elbo = float(np.mean(recon_ll + prior_lp) + entropy_q)
        elbo_curve.append(elbo)

        # Score/reparameterization gradient estimate
        grad_m = np.mean(((x_obs[None, :] - z) / 0.25) - (diff_z @ inv_cov), axis=0)
        grad_log_s = (
            np.mean(
                (((x_obs[None, :] - z) / 0.25) - (diff_z @ inv_cov)) * (s[None, :] * eps),
                axis=0,
            )
            + 1.0
        )
        m += lr * grad_m
        log_s += lr * grad_log_s

    return {"q_mean": m, "q_std": np.exp(log_s), "elbo_final": elbo_curve[-1]}


def metropolis_hastings_posterior(
    x_obs: np.ndarray, mu_prior: np.ndarray, cov_prior: np.ndarray, n_samples: int = 2000
) -> np.ndarray:
    """Metropolis-Hastings sampler for non-conjugate/custom likelihood tails."""
    rng = np.random.default_rng(19)
    d = len(mu_prior)
    current = mu_prior.copy()
    proposal_std = 0.25

    def log_target(z_vec: np.ndarray) -> float:
        diff_x = x_obs - z_vec
        ll = -0.5 * np.sum((diff_x / 0.6) ** 2)
        diff_z = z_vec - mu_prior
        lp = -0.5 * float(diff_z.T @ np.linalg.inv(cov_prior + 1e-6 * np.eye(d)) @ diff_z)
        return ll + lp

    samples = np.zeros((n_samples, d))
    cur_lp = log_target(current)
    for i in range(n_samples):
        proposal = current + rng.normal(0.0, proposal_std, size=d)
        prop_lp = log_target(proposal)
        if np.log(rng.uniform()) < (prop_lp - cur_lp):
            current = proposal
            cur_lp = prop_lp
        samples[i] = current
    return samples[n_samples // 4 :]