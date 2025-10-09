import os, argparse, numpy as np, pandas as pd, scanpy as sc
from pathlib import Path
from .spage import spage_predict
from .metrics import _compute_metrics, compute_per_gene_metrics, ssim_matrix
from .vis import spatial_feature_plot, plot_imputed_vs_gt_batch
from .utils import (
    ensure_dir,
    save_json,
    _read_gt_as_dataframe,
    _prepare_union_mats,
)
import matplotlib.pyplot as plt
import warnings
import scipy.sparse as sp


warnings.filterwarnings("ignore")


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
    masked_genes_gt = set(df_gt.columns)
    target = sorted(list(set(df_gt.columns).intersection(set(ad_sc.var_names))))

    # Clean NaNs in spatial data (can occur in some Visium datasets)
    ad_sp = ad_sp[:, ~ad_sp.var_names.isin(masked_genes_gt)].copy()

    Xq, Xr, shared_idx, target_idx, union_genes = _prepare_union_mats(
        ad_sp, ad_sc, target
    )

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
    eval_json = _compute_metrics(df_pred, df_gt)
    eval_json["k"] = int(args.k)
    eval_json["n_pcs_ref"] = int(args.n_pcs_ref)
    eval_json["n_pcs_q"] = int(args.n_pcs_q)
    eval_json["cos_threshold"] = float(args.cos_threshold)
    eval_json["csv"] = str(csv_path)

    save_json(eval_json, os.path.join(args.out_dir, "ssim_spage_visium.json"))

    # ---------- Load spatial coordinates ----------
    positions_path = visium_root / "Spatial tissue images" / "tissue_positions_list.csv"
    coords = pd.read_csv(positions_path, header=None)
    coords.columns = [
        "barcode",
        "in_tissue",
        "array_row",
        "array_col",
        "pxl_row_in_fullres",
        "pxl_col_in_fullres",
    ]
    coords.set_index("barcode", inplace=True)

    rank_dir = os.path.join(args.out_dir, "gene_rankings")
    rankings = compute_per_gene_metrics(
        df_pred=df_pred,
        df_gt=df_gt,
        coords=coords,  # must include array_row/array_col
        ssim_matrix=ssim_matrix,  # from src.metrics
        out_dir=rank_dir,
        k=5,
    )

    # collect gene names
    for ith_order, ranks in rankings.items():
        genes_key = [g for g, _ in ranks]
        plot_imputed_vs_gt_batch(
            df_pred,
            df_gt,
            coords,
            genes_key,
            os.path.join(args.out_dir, "feature_plots", ith_order),
        )
    pcc, ssim = eval_json["pcc"], eval_json["ssim"]
    print("Done. Wrote:", csv_path)
    print(f"Metrics | PCC: {pcc:.4f} | SSIM: {ssim:.4f}")


if __name__ == "__main__":
    main()
