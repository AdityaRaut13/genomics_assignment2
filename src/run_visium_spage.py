import os, argparse, numpy as np, pandas as pd, scanpy as sc
from pathlib import Path
from .spage import spage_predict
from .metrics import ssim_matrix
from .vis import spatial_feature_plot
from .utils import ensure_dir, save_json
import warnings
import scipy.sparse as sp


warnings.filterwarnings("ignore")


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--visium_dir", required=True, help="Folder with Visium subfolders")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--cos_threshold", type=float, default=0.0)
    ap.add_argument("--n_pcs_ref", type=int, default=50)
    ap.add_argument("--n_pcs_q", type=int, default=50)
    args = ap.parse_args()

    ensure_dir(args.out_dir)

    visium_root = Path(args.visium_dir)
    masked_dir = visium_root / "Masked visium data"
    gt_dir = visium_root / "Ground truth for visium data"
    rna_dir = visium_root / "RNA data"

    # Load masked spatial (query), reference scRNA, and ground-truth (as DF)
    sp_candidates = list(masked_dir.glob("*.h5ad"))
    sc_candidates = list(rna_dir.glob("*.h5ad"))
    if len(sp_candidates) == 0 or len(sc_candidates) == 0:
        raise FileNotFoundError(
            "Expected .h5ad in 'Masked visium data' and 'RNA data'."
        )

    ad_sp = sc.read_h5ad(str(sp_candidates[0]))
    ad_sc = sc.read_h5ad(str(sc_candidates[0]))
    df_gt = _read_gt_as_dataframe(gt_dir)  # <-- now robust to CSV/H5AD

    # Clean NaNs in spatial data (can occur in some Visium datasets)
    masked_genes_gt = set(df_gt.columns)
    ad_sp = ad_sp[:, ~ad_sp.var_names.isin(masked_genes_gt)].copy()

    # Shared genes (between masked spatial and scRNA reference) for alignment
    shared = sorted(list(set(ad_sp.var_names).intersection(set(ad_sc.var_names))))

    # Target (masked) genes: take from GT ∩ scRNA (ensures we can predict from reference)
    target = sorted(list(set(df_gt.columns).intersection(set(ad_sc.var_names))))

    # Union for matrix assembly
    union_genes = sorted(list(set(shared).union(set(target))))
    gi = {g: i for i, g in enumerate(union_genes)}
    shared_idx = np.array([gi[g] for g in shared], dtype=int)
    target_idx = np.array([gi[g] for g in target], dtype=int)

    # Normalize both datasets to comparable scale
    Xq_full = _norm_log1p(ad_sp)  # query/spatial (masked)
    Xr_full = _norm_log1p(ad_sc)  # reference scRNA

    # Build aligned (spots x union_genes) matrices
    Xq = np.zeros((ad_sp.n_obs, len(union_genes)), dtype=float)
    Xr = np.zeros((ad_sc.n_obs, len(union_genes)), dtype=float)

    # ---- fill Xq from masked spatial (handle duplicate genes by averaging) ----
    for g in np.unique(ad_sp.var_names):
        if g not in gi:
            continue
        loc = ad_sp.var_names.get_loc(g)  # can be int, slice, or array if duplicates
        col = Xq_full[:, loc]
        if isinstance(loc, (slice, np.ndarray, list)) or getattr(col, "ndim", 1) == 2:
            # multiple columns -> average across duplicates
            col = col.mean(axis=1)
        Xq[:, gi[g]] = col

    # ---- fill Xr from scRNA reference (same duplicate handling) ----
    for g in np.unique(ad_sc.var_names):
        if g not in gi:
            continue
        loc = ad_sc.var_names.get_loc(g)
        col = Xr_full[:, loc]
        if isinstance(loc, (slice, np.ndarray, list)) or getattr(col, "ndim", 1) == 2:
            col = col.mean(axis=1)
        Xr[:, gi[g]] = col

    # Predict target (masked) genes with SpaGE
    Y_pred = spage_predict(
        X_ref_norm=Xr,
        X_query_norm=Xq,
        shared_idx=shared_idx,
        target_idx=target_idx,
        n_pcs_ref=args.n_pcs_ref,
        n_pcs_q=args.n_pcs_q,
        cos_threshold=args.cos_threshold,
        k=args.k,
    )

    # Export predictions as (spots x genes) with same spot order as masked adata
    pred_genes = [union_genes[i] for i in target_idx]
    df_pred = pd.DataFrame(Y_pred, index=ad_sp.obs_names, columns=pred_genes)
    csv_path = os.path.join(args.out_dir, "SpaGE_Visium.csv")
    df_pred.to_csv(csv_path)

    # ---------- Metrics: align rows/cols between PRED and GT ----------
    # Row alignment (spots)
    common_spots = df_pred.index.intersection(df_gt.index)
    if len(common_spots) == 0:
        raise ValueError(
            "No overlapping spot barcodes between predictions and ground-truth."
        )

    # Column alignment (genes)
    common_genes = df_pred.columns.intersection(df_gt.columns)
    if len(common_genes) == 0:
        raise ValueError("No overlapping genes between predictions and ground-truth.")

    PRED = df_pred.loc[common_spots, common_genes].values
    GT = df_gt.loc[common_spots, common_genes].values

    # Metrics
    pcc = float(np.corrcoef(GT.ravel(), PRED.ravel())[0, 1])
    ssim_val = float(ssim_matrix(GT, PRED))
    save_json({"pcc": pcc}, os.path.join(args.out_dir, "pcc_spage_visium.json"))
    save_json({"ssim": ssim_val}, os.path.join(args.out_dir, "ssim_spage_visium.json"))

    # Optional: a few feature plots
    coords = ad_sp.obsm.get("spatial", None)
    if coords is not None:
        plot_dir = os.path.join(args.out_dir, "feature_plots")
        ensure_dir(plot_dir)
        for g in common_genes[:12]:
            spatial_feature_plot(
                coords,
                df_pred[g].loc[common_spots].values,
                os.path.join(plot_dir, f"{g}.png"),
                title=g,
            )

    print("Done. Wrote:", csv_path)
    print(f"Metrics | PCC: {pcc:.4f} | SSIM: {ssim_val:.4f}")


if __name__ == "__main__":
    main()
