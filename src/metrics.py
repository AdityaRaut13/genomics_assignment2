import numpy as np
from skimage.metrics import structural_similarity as ssim
import pandas as pd
import os
from pathlib import Path


def _compute_metrics(df_pred: pd.DataFrame, df_gt: pd.DataFrame):
    # Align rows/cols
    common_spots = df_pred.index.intersection(df_gt.index)
    if len(common_spots) == 0:
        raise ValueError(
            "No overlapping spot barcodes between predictions and ground-truth."
        )
    common_genes = df_pred.columns.intersection(df_gt.columns)
    if len(common_genes) == 0:
        raise ValueError("No overlapping genes between predictions and ground-truth.")

    P = df_pred.loc[common_spots, common_genes].values
    G = df_gt.loc[common_spots, common_genes].values
    # Global PCC & SSIM (your metrics.py expects matrices; OK with 2D arrays)
    pcc = (
        float(np.corrcoef(G.ravel(), P.ravel())[0, 1]) if G.size and P.size else np.nan
    )
    ssim_val = float(ssim_matrix(G, P)) if G.size and P.size else np.nan
    # Per-gene PCC (optional, handy for debugging)
    per_gene_pcc = {}
    for j, g in enumerate(common_genes):
        gj, pj = G[:, j], P[:, j]
        if np.std(gj) < 1e-12 or np.std(pj) < 1e-12:
            per_gene_pcc[str(g)] = np.nan
        else:
            per_gene_pcc[str(g)] = float(np.corrcoef(gj, pj)[0, 1])
    return {
        "n_spots_eval": int(len(common_spots)),
        "n_genes_eval": int(len(common_genes)),
        "pcc": pcc,
        "ssim": ssim_val,
        "per_gene_pcc": per_gene_pcc,
    }


def pcc_matrix(A, B):
    a = A.ravel()
    b = B.ravel()
    a = (a - a.mean()) / (a.std() + 1e-8)
    b = (b - b.mean()) / (b.std() + 1e-8)
    return float(np.clip((a * b).mean(), -1.0, 1.0))


def ssim_matrix(A, B):
    Amin, Amax = A.min(), A.max()
    Bmin, Bmax = B.min(), B.max()
    A1 = (A - Amin) / (Amax - Amin + 1e-8)
    B1 = (B - Bmin) / (Bmax - Bmin + 1e-8)
    return float(ssim(A1, B1, data_range=1.0))


def build_spatial_weights(coords, method="grid4", k=6, row_standardize=True):
    """
    Build sparse spatial weights W for Visium spots.
    coords: DataFrame indexed by barcode, must contain:
            ['array_row','array_col']  (for grid) and/or
            ['pxl_col_in_fullres','pxl_row_in_fullres'] (for kNN).
    method: "grid4" uses 4-neighborhood on array grid; "knn" uses pixel coords.
    Returns: (W_csr, index_order) where index_order is the coord index used (barcodes).
    """
    import numpy as np
    import scipy.sparse as sp

    coords = coords.copy()
    idx = coords.index.astype(str)
    n = len(idx)

    if method == "grid4":
        rows = coords["array_row"].astype(int).to_numpy()
        cols = coords["array_col"].astype(int).to_numpy()
        # map (r,c) -> position
        key = rows.astype(np.int64) << 32 | cols.astype(np.int64)
        pos = {k: i for i, k in enumerate(key)}
        edges_i = []
        edges_j = []
        # 4-neighbors (up, down, left, right)
        nbrs = [(0, 1), (0, -1), (1, 0), (-1, 0)]
        for i in range(n):
            r, c = rows[i], cols[i]
            for dr, dc in nbrs:
                k2 = (np.int64(r + dr) << 32) | np.int64(c + dc)
                j = pos.get(k2, None)
                if j is not None:
                    edges_i.append(i)
                    edges_j.append(j)
        data = np.ones(len(edges_i), dtype=float)

    elif method == "knn":
        from sklearn.neighbors import NearestNeighbors

        X = coords[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=float)
        nn = NearestNeighbors(n_neighbors=min(k + 1, n), metric="euclidean").fit(X)
        dists, inds = nn.kneighbors(X, return_distance=True)
        edges_i = []
        edges_j = []
        data = []
        for i in range(n):
            for jj, dist in zip(inds[i, 1:], dists[i, 1:]):  # skip self
                edges_i.append(i)
                edges_j.append(jj)
                data.append(1.0 / (dist + 1e-8))
    else:
        raise ValueError("method must be 'grid4' or 'knn'")

    W = sp.csr_matrix(
        (np.array(data, dtype=float), (np.array(edges_i), np.array(edges_j))),
        shape=(n, n),
    )
    # symmetrize (optional but common)
    W = W.maximum(W.T)
    # row-standardize so each row sums to 1 (Moran’s I formula becomes stable)
    if row_standardize:
        rs = np.array(W.sum(axis=1)).ravel()
        rs[rs == 0] = 1.0
        Dinv = sp.diags(1.0 / rs)
        W = Dinv @ W
    return W, idx


def compute_per_gene_metrics(df_pred, df_gt, coords, ssim_matrix, out_dir, k=5):
    """
    Compute per-gene PCC and SSIM between predicted and ground-truth matrices.

    Parameters
    ----------
    df_pred : pd.DataFrame
        (n_spots x n_genes) predicted imputed expression values.
    df_gt : pd.DataFrame
        (n_spots x n_genes) ground truth expression values.
    coords : pd.DataFrame
        Must contain columns ['array_row', 'array_col'] indexed by spot barcodes.
    ssim_matrix : callable
        Function that computes SSIM between two 2D matrices.
    out_dir : str
        Output directory to save rankings and shortlists.
    k : int, optional
        Number of top/bottom genes to return (default=5).

    Returns
    -------
    dict with top/bottom k genes for PCC and SSIM.
    """

    Path(out_dir).mkdir(parents=True, exist_ok=True)

    common_spots = df_pred.index.intersection(df_gt.index)
    df_pred = df_pred.loc[common_spots]
    df_gt = df_gt.loc[common_spots]
    common_genes = df_pred.columns.intersection(df_gt.columns)

    # ---------- Per-gene PCC ----------
    pcc_per_gene = {}
    for g in common_genes:
        p = df_pred[g].values.astype(float)
        t = df_gt[g].values.astype(float)
        if p.std() == 0 or t.std() == 0:
            continue
        r = np.corrcoef(p, t)[0, 1]
        if np.isfinite(r):
            pcc_per_gene[g] = float(r)

    # ---------- Per-gene SSIM ----------
    rows = coords.loc[common_spots, "array_row"].astype(int).values
    cols = coords.loc[common_spots, "array_col"].astype(int).values
    H = int(rows.max()) + 1
    W = int(cols.max()) + 1

    def _gene_to_image(vals):
        img = np.full((H, W), np.nan, dtype=float)
        img[rows, cols] = vals
        return np.nan_to_num(img, nan=0.0)

    ssim_per_gene = {}
    for g in common_genes:
        p = df_pred[g].values.astype(float)
        t = df_gt[g].values.astype(float)
        img_p = _gene_to_image(p)
        img_t = _gene_to_image(t)
        try:
            s = ssim_matrix(img_t, img_p)
            if np.isfinite(s):
                ssim_per_gene[g] = float(s)
        except Exception:
            pass

    # ---------- Rank and select top/bottom ----------
    def _top_bottom(d, k=5):
        if not d:
            return [], []
        items = sorted(d.items(), key=lambda kv: kv[1])
        bottom = items[:k]
        top = items[-k:][::-1]
        return top, bottom

    top_pcc, bottom_pcc = _top_bottom(pcc_per_gene, k)
    top_ssim, bottom_ssim = _top_bottom(ssim_per_gene, k)

    # ---------- Save outputs ----------
    pd.DataFrame(
        {"gene": list(pcc_per_gene.keys()), "pcc": list(pcc_per_gene.values())}
    ).sort_values("pcc", ascending=False).to_csv(
        os.path.join(out_dir, "per_gene_pcc.csv"), index=False
    )

    pd.DataFrame(
        {"gene": list(ssim_per_gene.keys()), "ssim": list(ssim_per_gene.values())}
    ).sort_values("ssim", ascending=False).to_csv(
        os.path.join(out_dir, "per_gene_ssim.csv"), index=False
    )

    with open(os.path.join(out_dir, "shortlists.json"), "w") as f:
        import json

        json.dump(
            {
                "top_pcc": top_pcc,
                "bottom_pcc": bottom_pcc,
                "top_ssim": top_ssim,
                "bottom_ssim": bottom_ssim,
            },
            f,
            indent=2,
        )

    print("\n=== Top 5 by PCC ===")
    for g, v in top_pcc:
        print(f"{g}\t{v:.4f}")
    print("=== Bottom 5 by PCC ===")
    for g, v in bottom_pcc:
        print(f"{g}\t{v:.4f}")
    print("\n=== Top 5 by SSIM ===")
    for g, v in top_ssim:
        print(f"{g}\t{v:.4f}")
    print("=== Bottom 5 by SSIM ===")
    for g, v in bottom_ssim:
        print(f"{g}\t{v:.4f}")

    return {
        "top_pcc": top_pcc,
        "bottom_pcc": bottom_pcc,
        "top_ssim": top_ssim,
        "bottom_ssim": bottom_ssim,
    }
