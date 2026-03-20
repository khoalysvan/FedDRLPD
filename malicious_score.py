import numpy as np


# =========================
# Flatten weights
# =========================

def flatten_weights(weight_dict):

    return np.concatenate([
        v.detach().cpu().numpy().flatten()
        for v in weight_dict.values()
    ])


# =========================
# Compute mean (μ)
# =========================

def compute_mean(weights_list):

    return np.mean(weights_list, axis=0)


# =========================
# Compute covariance (Cov)
# =========================

def compute_covariance(weights_list, mu):

    centered = weights_list - mu

    cov = np.dot(centered.T, centered) / len(weights_list)

    # tránh singular matrix
    cov += np.eye(cov.shape[0]) * 1e-6

    return cov


# =========================
# Mahalanobis Distance
# =========================

def mahalanobis_distance(w, mu, cov_inv):

    diff = w - mu
    return np.sqrt(diff.T @ cov_inv @ diff)


# =========================
# Compute all MD scores
# =========================

def compute_md_scores(weights_list):

    W = np.array(weights_list)

    mu = compute_mean(W)
    cov = compute_covariance(W, mu)
    cov_inv = np.linalg.inv(cov)

    md_scores = []

    for w in W:
        md = mahalanobis_distance(w, mu, cov_inv)
        md_scores.append(md)

    return np.array(md_scores)


# =========================
# Attacker Probability (Att_ip)
# =========================

def compute_attacker_prob(client_history, round_idx):

    """
    client_history[i] = số lần client i bị nghi là attacker
    """

    att_ip = []

    for count in client_history:
        val = 1 + count / max(1, round_idx)
        att_ip.append(val)

    return np.array(att_ip)


# =========================
# Final malicious score
# =========================

def compute_malicious_scores(weights_list,
                             client_history,
                             round_idx):

    md_scores = compute_md_scores(weights_list)

    att_ip = compute_attacker_prob(client_history, round_idx)

    malicious_scores = att_ip * md_scores

    return malicious_scores, md_scores, att_ip


# =========================
# Update attacker history
# =========================

def update_attacker_history(md_scores,
                            client_history,
                            threshold="mean"):

    if threshold == "mean":
        th = np.mean(md_scores)
    elif threshold == "median":
        th = np.median(md_scores)
    else:
        th = threshold

    for i in range(len(md_scores)):
        if md_scores[i] > th:
            client_history[i] += 1

    return client_history