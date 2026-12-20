import numpy as np
from sklearn.svm import SVC


def margin_rebalanced_scores(
    classifier: SVC, x: np.ndarray, y_train: np.ndarray, tau: float
) -> tuple[np.ndarray, float]:
    beta = classifier.coef_[0].astype(np.float64)
    beta_norm = float(np.linalg.norm(beta))
    if beta_norm <= 0:
        raise RuntimeError("MR-SVM learned a zero normal vector")
    beta /= beta_norm
    support_labels = y_train[classifier.support_]
    positive_support = np.flatnonzero(support_labels == 1)
    negative_support = np.flatnonzero(support_labels == 0)
    if len(positive_support) == 0 or len(negative_support) == 0:
        raise RuntimeError("MR-SVM requires support vectors from both classes")
    official_pair = classifier.support_vectors_[[positive_support[0], negative_support[0]]]
    projected = official_pair @ beta
    beta0_tau = -float((projected[0] + tau * projected[1]) / (1.0 + tau))
    scores = x.astype(np.float64) @ beta + beta0_tau
    return (scores, beta0_tau)
