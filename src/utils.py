import os, json
from pathlib import Path
import anndata as ad
import scanpy as sc
import pandas as pd
import numpy as np
from scipy import sparse
import code


def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)


def save_json(obj, path):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_h5ad(path):
    return ad.read_h5ad(path)


def _read_gt_as_dataframe(gt_dir: Path) -> pd.DataFrame:
    """
    Load ground-truth as a DataFrame with rows=spots, cols=genes.
    Supports .h5ad or .csv.
    For CSV: first row = headers (genes), first column = spot barcodes.
    """
    # prefer h5ad if present, else csv
    gt_candidates = list(gt_dir.glob("*.h5ad")) or list(gt_dir.glob("*.csv"))
    if len(gt_candidates) == 0:
        raise FileNotFoundError(
            "No ground-truth file found in 'Ground truth for visium data/'"
        )

    gt_path = str(gt_candidates[0])
    if gt_path.endswith(".h5ad"):
        ad_gt = sc.read_h5ad(gt_path)
        # convert to DF (AnnData: obs = spots, var = genes)
        X = ad_gt.X.A if hasattr(ad_gt.X, "A") else ad_gt.X
        if sparse.issparse(X):
            X = X.toarray()
        elif not isinstance(X, np.ndarray):
            X = np.array(X)
        df_gt = pd.DataFrame(X, index=ad_gt.obs_names, columns=ad_gt.var_names)
        return df_gt

    # CSV path
    df = pd.read_csv(
        gt_path,
        sep="\t",
        header=0,  # first row are headers (genes)
        index_col=0,  # first col are spot barcodes
        keep_default_na=False,  # do NOT treat 'NA' gene names as NaN
        na_values=[],
    )
    # drop accidental "Unnamed" cols produced by Excel/Sheets
    df = df.loc[:, ~df.columns.str.match(r"^Unnamed")]
    # tidy whitespace
    df.columns = df.columns.astype(str).str.strip()
    df.index = df.index.astype(str).str.strip()
    # force numeric; coerce errors to NaN -> fill zeros
    df = df.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    # ensure uniqueness
    df = df.loc[~df.index.duplicated(keep="first")]
    df = df.loc[:, ~df.columns.duplicated()]
    return df


def _norm_log1p(adata):
    X = adata.X.A if hasattr(adata.X, "A") else adata.X
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = np.nan_to_num(X, nan=0.0)
    lib = X.sum(axis=1, keepdims=True) + 1e-8
    Xn = X / lib * np.median(lib)
    return np.log1p(Xn)


def _prepare_union_mats(ad_sp, ad_sc, target):
    shared = sorted(
        list(set(ad_sp.var_names).intersection(set(ad_sc.var_names)) - set(target))
    )
    union_genes = sorted(list(set(shared).union(set(target))))
    gi = {g: i for i, g in enumerate(union_genes)}
    shared_idx = np.array([gi[g] for g in shared], dtype=int)
    target_idx = np.array([gi[g] for g in target], dtype=int)

    Xq_full = _norm_log1p(ad_sp)
    Xr_full = _norm_log1p(ad_sc)
    Xq = np.zeros((ad_sp.n_obs, len(union_genes)), dtype=float)
    Xr = np.zeros((ad_sc.n_obs, len(union_genes)), dtype=float)

    for g in np.unique(ad_sp.var_names):
        if g not in gi:
            continue
        loc = ad_sp.var_names.get_loc(g)
        col = Xq_full[:, loc]
        if getattr(col, "ndim", 1) == 2:
            col = col.mean(axis=1)
        Xq[:, gi[g]] = col

    for g in np.unique(ad_sc.var_names):
        if g not in gi:
            continue
        loc = ad_sc.var_names.get_loc(g)
        col = Xr_full[:, loc]
        if getattr(col, "ndim", 1) == 2:
            col = col.mean(axis=1)
        Xr[:, gi[g]] = col

    return Xq, Xr, shared_idx, target_idx, union_genes
