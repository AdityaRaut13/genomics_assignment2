# src/run_visium_gimvi_scvi.py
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


def _extract_spatial_matrix(gimvi_out, n_spots_expected):
    """
    Robustly pull the spatial imputation matrix from various scvi-tools versions.
    Preference: dict keys ['imputed_spatial','spatial','adata_spatial','X_spatial','mu'].
    Else, pick the first 2D array whose first dim == n_spots_expected.
    """
    if isinstance(gimvi_out, dict):
        for k in ("imputed_spatial", "spatial", "adata_spatial", "X_spatial", "mu"):
            if k in gimvi_out and gimvi_out[k] is not None:
                return gimvi_out[k]
        vals = list(gimvi_out.values())
    else:
        vals = gimvi_out if isinstance(gimvi_out, (list, tuple)) else [gimvi_out]

    for v in vals:
        try:
            shp = v.shape
        except Exception:
            continue
        if isinstance(shp, tuple) and len(shp) >= 2 and shp[0] == n_spots_expected:
            return v
    return vals[0]


def _load_visium_coords(visium_root: Path):
    """
    Load Visium spot coordinates to support per-gene metrics + plotting.
    Matches your SpaGE runner expectations for columns.
    """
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
    return coords


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--visium_dir", required=True, help="Folder with Visium subfolders")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_latent", type=int, default=10)
    ap.add_argument("--max_epochs", type=int, default=400)
    ap.add_argument("--early_stopping", action="store_true")
    args = ap.parse_args()

    ensure_dir(args.out_dir)
    out_dir = Path(args.out_dir)

    visium_root = Path(args.visium_dir)
    masked_dir = visium_root / "Masked visium data"
    gt_dir = visium_root / "Ground truth for visium data"
    rna_dir = visium_root / "RNA data"

    # ---------- Load masked spatial (query), reference scRNA, and ground-truth ----------
    sp_candidates = list(masked_dir.glob("*.h5ad"))
    sc_candidates = list(rna_dir.glob("*.h5ad")) or list(rna_dir.glob("*.h5"))
    if len(sp_candidates) == 0 or len(sc_candidates) == 0:
        raise FileNotFoundError(
            "Expected .h5ad in 'Masked visium data' and scRNA in 'RNA data'."
        )

    ad_sp = sc.read_h5ad(str(sp_candidates[0]))
    if sc_candidates[0].suffix == ".h5":
        ad_sc = sc.read_10x_h5(str(sc_candidates[0]))
    else:
        ad_sc = sc.read_h5ad(str(sc_candidates[0]))

    df_gt = _read_gt_as_dataframe(gt_dir)  # rows=spots, cols=masked/target genes
    target = sorted(list(set(df_gt.columns).intersection(set(ad_sc.var_names))))

    # Drop masked GT genes from spatial (align with SpaGE runner)
    ad_sp = ad_sp[:, ~ad_sp.var_names.isin(df_gt.columns)].copy()

    # ---------- SpaGE-style preprocessing: union-gene matrices, shared/target indices ----------
    Xq, Xr, shared_idx, target_idx, union_genes = _prepare_union_mats(
        ad_sp, ad_sc, target
    )

    # ---------- Build AnnData for GIMVI (identical var order = union) ----------
    adata_seq = sc.AnnData(
        X=Xr, var=pd.DataFrame(index=pd.Index(union_genes, name="gene"))
    )
    adata_seq.obs["modality"] = "scRNA"

    adata_spa = sc.AnnData(
        X=Xq, var=pd.DataFrame(index=pd.Index(union_genes, name="gene"))
    )
    adata_spa.obs["modality"] = "spatial"

    # ---------- Train GIMVI (GPU auto if torch.cuda available) ----------
    scvi.settings.seed = 0
    scvi.settings.logging_dir = str(out_dir / "scvi_logs")
    scvi.settings.dl_num_workers = max(2, os.cpu_count() - 2)  # tweak for Kaggle VM
    scvi.settings.dl_pin_memory = True
    os.environ["SCVI_LOGGING_DIR"] = str(out_dir / "scvi_logs")

    GIMVI.setup_anndata(adata_seq)
    GIMVI.setup_anndata(adata_spa)
    BATCH = 1024

    model = GIMVI(
        adata_seq,
        adata_spa,
        n_latent=args.n_latent,
        # n_hidden=256,
    )
    model.train(
        max_epochs=args.max_epochs,
        early_stopping=args.early_stopping,
        enable_checkpointing=False,
        batch_size=BATCH,
        accelerator="gpu",
        devices=1,
        precision="16-mixed",
        logger=False,
        log_every_n_steps=0,
        default_root_dir=str(out_dir),
    )

    # ---------- Impute spatial for full union; then subset to target genes ----------
    try:
        out = model.get_imputed_values(adata=adata_spa)
    except TypeError:
        out = model.get_imputed_values()

    mat = _extract_spatial_matrix(out, n_spots_expected=adata_spa.n_obs)
    if hasattr(mat, "toarray"):
        mat = mat.toarray()

    if isinstance(mat, pd.DataFrame):
        df_union_pred = mat.copy()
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
    if not pred_genes:
        raise ValueError("No target genes found in GIMVI output columns.")

    df_pred = df_union_pred.loc[:, pred_genes].copy()
    df_pred.index = ad_sp.obs_names.astype(str)

    # ---------- Save predictions ----------
    csv_path = os.path.join(args.out_dir, "GIMVI_Visium.csv")
    df_pred.to_csv(csv_path)

    # ---------- Global metrics: PCC & SSIM (aligned to GT) ----------
    eval_json = _compute_metrics(df_pred, df_gt)
    eval_json.update(
        {
            "n_latent": int(args.n_latent),
            "max_epochs": int(args.max_epochs),
            "early_stopping": bool(args.early_stopping),
            "csv": str(csv_path),
        }
    )
    save_json(eval_json, os.path.join(args.out_dir, "metrics_gimvi_visium.json"))

    # ---------- Per-gene rankings + SAME plotting as SpaGE ----------
    coords = _load_visium_coords(visium_root)  # has array_row/array_col + pixel cols
    rank_dir = os.path.join(args.out_dir, "gene_rankings")
    rankings = compute_per_gene_metrics(
        df_pred=df_pred,
        df_gt=df_gt,
        coords=coords,
        ssim_matrix=ssim_matrix,
        out_dir=rank_dir,
        k=5,
    )

    # plot top-k per ranking key
    for key, pairs in rankings.items():
        genes_to_plot = [g for g, _ in pairs]
        plot_imputed_vs_gt_batch(
            df_pred,
            df_gt,
            coords,  # expects pxl_row_in_fullres / pxl_col_in_fullres present; already loaded
            genes_to_plot,
            os.path.join(args.out_dir, "feature_plots", key),
        )

    print("Done. Wrote:", csv_path)
    print(f"Metrics | PCC: {eval_json['pcc']:.4f} | SSIM: {eval_json['ssim']:.4f}")


if __name__ == "__main__":
    main()
