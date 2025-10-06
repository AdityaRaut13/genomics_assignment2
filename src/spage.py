import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


def _zscore(X):
    mu = X.mean(0, keepdims=True)
    sd = X.std(0, keepdims=True) + 1e-8
    return (X - mu) / sd


def _precise_align(X_ref, X_query, n_pcs_ref=50, n_pcs_q=50, cos_threshold=0.3):
    X_ref = np.nan_to_num(X_ref, nan=0.0)
    X_query = np.nan_to_num(X_query, nan=0.0)
    pca_r = PCA(n_components=min(n_pcs_ref, X_ref.shape[1])).fit(X_ref)
    pca_q = PCA(n_components=min(n_pcs_q, X_query.shape[1])).fit(X_query)
    PCr = pca_r.components_
    PCq = pca_q.components_
    PCr_n = PCr / (np.linalg.norm(PCr, axis=1, keepdims=True) + 1e-8)
    PCq_n = PCq / (np.linalg.norm(PCq, axis=1, keepdims=True) + 1e-8)
    C = PCr_n @ PCq_n.T
    U, S, Vt = np.linalg.svd(C, full_matrices=False)
    PVr = U.T @ PCr
    keep = S >= cos_threshold
    PVr_k = PVr[keep]
    return X_ref @ PVr_k.T, X_query @ PVr_k.T


def spage_predict(
    X_ref_norm,
    X_query_norm,
    shared_idx,
    target_idx,
    n_pcs_ref=50,
    n_pcs_q=50,
    cos_threshold=0.3,
    k=50,
):
    Xr = np.nan_to_num(X_ref_norm[:, shared_idx], nan=0.0)
    Xq = np.nan_to_num(X_query_norm[:, shared_idx], nan=0.0)
    XrA, XqA = _precise_align(
        _zscore(Xr), _zscore(Xq), n_pcs_ref, n_pcs_q, cos_threshold
    )
    nn = NearestNeighbors(n_neighbors=min(k, XrA.shape[0]), metric="cosine").fit(XrA)
    dists, idx = nn.kneighbors(XqA, return_distance=True)
    sims = 1.0 - dists
    sims[sims < 0] = 0
    w = sims / (sims.sum(1, keepdims=True) + 1e-8)
    Xr_t = X_ref_norm[:, target_idx]
    Y = np.zeros((XqA.shape[0], Xr_t.shape[1]))
    for i in range(XqA.shape[0]):
        Y[i] = (w[i][:, None] * Xr_t[idx[i]]).sum(0)
    return Y
