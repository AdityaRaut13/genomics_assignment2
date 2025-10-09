import os, argparse, numpy as np, pandas as pd, scanpy as sc
from pathlib import Path
from .spage import spage_predict
from .metrics import _compute_metrics, compute_per_gene_metrics, ssim_matrix
from .utils import (
    ensure_dir,
    save_json,
    _read_gt_as_dataframe,
    _prepare_union_mats,
)
from .vis import plot_imputed_vs_gt_batch
import warnings

warnings.filterwarnings("ignore")


def get_masked_genes(target_csv: Path):
    if not target_csv.exists():
        raise FileNotFoundError(f"Target CSV file not found: {target_csv}")
    df = pd.read_csv(target_csv, index_col=0)
    unique_genes = np.unique(df.columns)
    return unique_genes.tolist()


def _run_one_fold(
    xenium_root: Path,
    fold: int,
    out_dir: Path,
    k: int,
    n_pcs_ref: int,
    n_pcs_q: int,
    cos_threshold: float,
):
    fold_path = xenium_root / f"xenium_fold_{fold}.h5ad"
    sc_dir = xenium_root / "snRNA-seq"
    gt_dir = xenium_root / "gt"

    target = xenium_root / f"sample_submission_fold{fold}.csv"
    target = get_masked_genes(target)
    if len(target) == 0:
        raise ValueError("Could not detect masked/target genes in this fold.")

    sc_candidates = sorted(list(sc_dir.glob("*.h5")))
    if not fold_path.exists() or len(sc_candidates) == 0:
        raise FileNotFoundError(
            "Expected xenium_fold_{1,2,3}.h5ad and a 'snRNA-seq/*.h5ad' reference."
        )
    ad_sp = sc.read_h5ad(str(fold_path))
    ad_sc = sc.read_10x_h5(str(sc_candidates[0]))
    df_gt = _read_gt_as_dataframe(gt_dir)

    Xq, Xr, shared_idx, target_idx, union_genes = _prepare_union_mats(
        ad_sp, ad_sc, target
    )
    Y_pred = spage_predict(
        X_ref_norm=Xr,
        X_query_norm=Xq,
        shared_idx=shared_idx,
        target_idx=target_idx,
        n_pcs_ref=n_pcs_ref,
        n_pcs_q=n_pcs_q,
        cos_threshold=cos_threshold,
        k=k,
    )
    pred_genes = [union_genes[i] for i in target_idx]
    df_pred = pd.DataFrame(Y_pred, index=ad_sp.obs_names, columns=pred_genes)
    csv_path = out_dir / f"SpaGE_Xenium_fold{fold}.csv"
    df_pred.to_csv(csv_path)
    print(f"[fold {fold}] wrote:", csv_path)

    # metrics and writing it json.
    eval_json = _compute_metrics(df_pred, df_gt)
    eval_json["fold"] = fold
    eval_json["k"] = int(k)
    eval_json["n_pcs_ref"] = int(n_pcs_ref)
    eval_json["n_pcs_q"] = int(n_pcs_q)
    eval_json["cos_threshold"] = float(cos_threshold)
    eval_json["csv"] = str(csv_path)
    save_json(eval_json, str(out_dir / f"run_meta_fold{fold}.json"))
    coords = pd.DataFrame(
        ad_sp.obsm["spatial"], index=ad_sp.obs.index, columns=["array_row", "array_col"]
    )
    rank_dir = os.path.join(out_dir, "gene_rankings")
    rankings = compute_per_gene_metrics(
        df_pred=df_pred,
        df_gt=df_gt,
        coords=coords,  # must include array_row/array_col
        ssim_matrix=ssim_matrix,  # from src.metrics
        out_dir=rank_dir,
        k=5,
    )
    coords["pxl_col_in_fullres"] = coords["array_col"]
    coords["pxl_row_in_fullres"] = coords["array_row"]
    for ith_order, ranks in rankings.items():
        genes_key = [g for g, _ in ranks]
        plot_imputed_vs_gt_batch(
            df_pred,
            df_gt,
            coords,
            genes_key,
            os.path.join(out_dir, "feature_plots", ith_order),
        )
    pcc = eval_json["pcc"]
    ssim = eval_json["ssim"]

    print("Done. Wrote:", csv_path)
    print(f"Metrics | PCC: {pcc:.4f} | SSIM: {ssim:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--xenium_dir",
        required=True,
        help="Folder containing xenium_fold_*.h5ad and 'snRNA-seq/'"
        + "\n Also the folder contains target_gene values in the sample_submission_fold*.csv files",
    )
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--fold", type=str, default="all", help="1, 2, 3, or 'all'")
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--cos_threshold", type=float, default=0.3)
    ap.add_argument("--n_pcs_ref", type=int, default=50)
    ap.add_argument("--n_pcs_q", type=int, default=50)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)
    xenium_root = Path(args.xenium_dir)

    folds = [1, 2, 3] if str(args.fold).lower() == "all" else [int(args.fold)]
    for f in folds:
        fold_out = out_dir / f"fold_{f}"
        ensure_dir(fold_out)
        _run_one_fold(
            xenium_root=xenium_root,
            fold=f,
            out_dir=fold_out,
            k=args.k,
            n_pcs_ref=args.n_pcs_ref,
            n_pcs_q=args.n_pcs_q,
            cos_threshold=args.cos_threshold,
        )


if __name__ == "__main__":
    main()
