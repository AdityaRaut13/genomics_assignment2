# src/run_xenium_gimvi_scvi.py
import os
import argparse
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import scanpy as sc
import scvi
from scvi.external import GIMVI

from .utils import ensure_dir, save_json, _read_gt_as_dataframe, _prepare_union_mats
from .metrics import _compute_metrics, compute_per_gene_metrics, ssim_matrix
from .vis import plot_imputed_vs_gt_batch


def _get_masked_genes(target_csv: Path):
    """Read the challenge/sample_submission file to identify target/masked genes."""
    if not target_csv.exists():
        raise FileNotFoundError(f"Target CSV file not found: {target_csv}")
    df = pd.read_csv(target_csv, index_col=0)
    return np.unique(df.columns).tolist()


def _extract_spatial_matrix(gimvi_out, n_spots_expected):
    """
    scvi-tools' GIMVI.get_imputed_values API has varied across versions.
    Try to robustly pull the spatial imputation matrix.
    """
    # Common modern return: dict with 'imputed_spatial' or 'spatial'
    if isinstance(gimvi_out, dict):
        for k in ("imputed_spatial", "spatial", "adata_spatial", "X_spatial", "mu"):
            if k in gimvi_out and gimvi_out[k] is not None:
                return gimvi_out[k]
        # otherwise fallthrough to heuristic
        vals = list(gimvi_out.values())
    else:
        # older versions sometimes return a tuple/list
        vals = gimvi_out if isinstance(gimvi_out, (list, tuple)) else [gimvi_out]

    # Heuristic: pick the first 2D array whose first dimension matches n_spots
    for v in vals:
        try:
            shp = v.shape
        except Exception:
            continue
        if isinstance(shp, tuple) and len(shp) >= 2 and shp[0] == n_spots_expected:
            return v

    # Fallback: return the first thing; caller will handle/cast
    return vals[0]


def _run_one_fold(
    xenium_root: Path,
    fold: int,
    out_dir: Path,
    n_latent: int,
    max_epochs: int,
    early_stopping: bool,
):
    """
    One-fold runner:
      - loads Xenium fold + reference snRNA
      - preprocessing (SpaGE-style union gene set, log1p lib-norm)
      - trains GIMVI
      - outputs predictions on target genes
      - computes PCC/SSIM; per-gene ranks + plots
    """
    # --- inputs (match your SpaGE runner layout)
    fold_path = xenium_root / f"xenium_fold_{fold}.h5ad"
    sc_dir = xenium_root / "snRNA-seq"
    gt_dir = xenium_root / "gt"
    target_csv = xenium_root / f"sample_submission_fold{fold}.csv"

    target_genes = _get_masked_genes(target_csv)
    if len(target_genes) == 0:
        raise ValueError("Could not detect masked/target genes in this fold.")

    # Reference snRNA: prefer 10x .h5 (as in your SpaGE script)
    sc_candidates = sorted(list(sc_dir.glob("*.h5"))) or sorted(
        list(sc_dir.glob("*.h5ad"))
    )
    if not fold_path.exists() or not sc_candidates:
        raise FileNotFoundError(
            "Expected xenium_fold_{1,2,3}.h5ad and a 'snRNA-seq/*.h5 or *.h5ad' reference."
        )

    ad_sp = sc.read_h5ad(str(fold_path))
    if sc_candidates[0].suffix == ".h5":
        ad_sc = sc.read_10x_h5(str(sc_candidates[0]))
    else:
        ad_sc = sc.read_h5ad(str(sc_candidates[0]))

    # Ground truth (your helper handles .h5ad/.csv robustly)
    df_gt = _read_gt_as_dataframe(gt_dir)  # rows=spots, cols=genes

    # === SpaGE-style preprocessing / union gene logic (reuse your util) ===
    # Returns normalized (lib-size → median; log1p) dense matrices over UNION order,
    # and indices for shared/target inside that order.
    Xq, Xr, shared_idx, target_idx, union_genes = _prepare_union_mats(
        ad_sp, ad_sc, target_genes
    )

    # === Build AnnData for scvi-tools with identical var_names (UNION order) ===
    adata_seq = sc.AnnData(
        X=Xr,
        var=pd.DataFrame(index=pd.Index(union_genes, name="gene")),
    )
    adata_seq.obs["modality"] = "scRNA"

    adata_spa = sc.AnnData(
        X=Xq,
        var=pd.DataFrame(index=pd.Index(union_genes, name="gene")),
    )
    adata_spa.obs["modality"] = "spatial"

    # Keep coordinates for plotting/ranking if present (Xenium stores a grid in obsm["spatial"])
    if "spatial" in ad_sp.obsm_keys():
        # Your SpaGE script maps this directly to array grid for SSIM images
        adata_spa.obsm["spatial"] = ad_sp.obsm["spatial"]

    # === Train GIMVI (GPU if available; scvi auto-selects torch device) ===
    scvi.settings.seed = 0
    scvi.settings.logging_dir = str(out_dir / "scvi_logs")
    scvi.settings.dl_num_workers = max(2, os.cpu_count() - 2)  # tweak for Kaggle VM
    scvi.settings.dl_pin_memory = True
    os.environ["SCVI_LOGGING_DIR"] = str(out_dir / "scvi_logs")

    GIMVI.setup_anndata(adata_seq)
    GIMVI.setup_anndata(adata_spa)
    BATCH = 1024

    model = GIMVI(adata_seq, adata_spa, n_latent=n_latent)
    model.train(
        max_epochs=max_epochs,
        early_stopping=early_stopping,
        enable_checkpointing=False,
        batch_size=BATCH,
        n_hidden=256,
        accelerator="gpu",
        devices=1,
        precision="16-mixed",
        logger=False,
        log_every_n_steps=0,
        default_root_dir=str(out_dir),
    )

    # === Impute spatial for the FULL union; then select target columns ===
    try:
        out = model.get_imputed_values(adata=adata_spa)  # newer scvi
    except TypeError:
        out = model.get_imputed_values()  # older scvi

    mat = _extract_spatial_matrix(out, n_spots_expected=adata_spa.n_obs)

    # Cast to DataFrame with union gene columns
    if hasattr(mat, "toarray"):
        mat = mat.toarray()
    if isinstance(mat, pd.DataFrame):
        df_union_pred = mat.copy()
        # align columns if needed
        if df_union_pred.shape[1] != len(union_genes):
            df_union_pred.columns = union_genes[: df_union_pred.shape[1]]
        if df_union_pred.index.size != adata_spa.n_obs:
            df_union_pred.index = adata_spa.obs_names
    else:
        A = np.asarray(mat)
        df_union_pred = pd.DataFrame(
            A, index=adata_spa.obs_names, columns=union_genes[: A.shape[1]]
        )

    pred_genes = [
        union_genes[i] for i in target_idx if union_genes[i] in df_union_pred.columns
    ]
    if len(pred_genes) == 0:
        raise ValueError("No target genes found in GIMVI output columns.")

    df_pred = df_union_pred.loc[:, pred_genes].copy()
    # match original Xenium spot names
    df_pred.index = ad_sp.obs_names.astype(str)

    # === Save predictions ===
    csv_path = out_dir / f"GIMVI_Xenium_fold{fold}.csv"
    df_pred.to_csv(csv_path)
    print(f"[fold {fold}] wrote:", csv_path)

    # === Metrics (global PCC & SSIM) ===
    eval_json = _compute_metrics(df_pred, df_gt)
    eval_json.update(
        {
            "fold": int(fold),
            "n_latent": int(n_latent),
            "max_epochs": int(max_epochs),
            "early_stopping": bool(early_stopping),
            "csv": str(csv_path),
        }
    )
    save_json(eval_json, str(out_dir / f"run_meta_fold{fold}.json"))

    # === Per-gene rankings + the SAME side-by-side plots as SpaGE ===
    # Build coords DataFrame to match your plotting expectations
    if "spatial" in adata_spa.obsm_keys():
        coords = pd.DataFrame(
            adata_spa.obsm["spatial"],
            index=ad_sp.obs.index,
            columns=["array_row", "array_col"],
        )
        # ranking (expects array_row/array_col)
        rank_dir = os.path.join(out_dir, "gene_rankings")
        rankings = compute_per_gene_metrics(
            df_pred=df_pred,
            df_gt=df_gt,
            coords=coords,
            ssim_matrix=ssim_matrix,
            out_dir=rank_dir,
            k=5,
        )

        # plotting (expects pixel-style columns; mirror SpaGE runner trick)
        coords["pxl_col_in_fullres"] = coords["array_col"]
        coords["pxl_row_in_fullres"] = coords["array_row"]
        for key, pairs in rankings.items():
            genes_to_plot = [g for g, _ in pairs]
            plot_imputed_vs_gt_batch(
                df_pred,
                df_gt,
                coords,
                genes_to_plot,
                os.path.join(out_dir, "feature_plots", key),
            )

    pcc = eval_json["pcc"]
    ssim = eval_json["ssim"]
    print(f"[fold {fold}] Metrics | PCC: {pcc:.4f} | SSIM: {ssim:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--xenium_dir",
        required=True,
        help="Folder with xenium_fold_{1,2,3}.h5ad, 'snRNA-seq/', 'gt/', and sample_submission_fold*.csv",
    )
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--fold", type=str, default="all", help="1, 2, 3, or 'all'")
    ap.add_argument("--n_latent", type=int, default=10)
    ap.add_argument("--max_epochs", type=int, default=400)
    ap.add_argument("--early_stopping", action="store_true")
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
            n_latent=args.n_latent,
            max_epochs=args.max_epochs,
            early_stopping=args.early_stopping,
        )


if __name__ == "__main__":
    main()
