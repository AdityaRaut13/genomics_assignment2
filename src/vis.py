import os, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
import code


def spatial_feature_plot(coords, values, out_path, title=None):
    Path(os.path.dirname(out_path)).mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 6))
    sc = plt.scatter(coords[:, 0], coords[:, 1], c=values, s=8)
    plt.gca().invert_yaxis()
    plt.axis("equal")
    if title:
        plt.title(title)
    plt.colorbar(sc)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_imputed_vs_gt_batch(df_pred, df_gt, coords, genes, out_dir):
    """
    Save side-by-side spatial plots for each gene in `genes`.
    Uses pixel coords: ['pxl_col_in_fullres','pxl_row_in_fullres'] in `coords`.
    """
    import os, numpy as np, matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)

    common_spots = df_pred.index.intersection(df_gt.index).intersection(coords.index)
    if len(common_spots) == 0:
        print("No overlapping spots between pred/gt/coords.")
        return

    x = coords.loc[common_spots]["pxl_col_in_fullres"].values
    y = coords.loc[common_spots]["pxl_row_in_fullres"].values

    for gene in genes:
        if gene not in df_pred.columns or gene not in df_gt.columns:
            continue
        ip = df_pred.loc[common_spots, gene].values.astype(float)
        gt = df_gt.loc[common_spots, gene].values.astype(float)

        vmin = min(ip.min(), gt.min())
        vmax = max(ip.max(), gt.max())

        fig, axes = plt.subplots(1, 2, figsize=(10, 5), dpi=150)
        plt.subplots_adjust(wspace=0.05)

        sc1 = axes[0].scatter(x, y, c=ip, s=8, cmap="viridis", vmin=vmin, vmax=vmax)
        axes[0].invert_yaxis()
        axes[0].axis("off")
        axes[0].set_title(f"{gene} — Imputed")

        sc2 = axes[1].scatter(x, y, c=gt, s=8, cmap="viridis", vmin=vmin, vmax=vmax)
        axes[1].invert_yaxis()
        axes[1].axis("off")
        axes[1].set_title(f"{gene} — Ground Truth")

        cbar = fig.colorbar(
            sc2, ax=axes, orientation="vertical", fraction=0.02, pad=0.02
        )
        cbar.set_label("Expression")

        plt.savefig(
            os.path.join(out_dir, f"{gene}_imputed_vs_gt.png"), bbox_inches="tight"
        )
        plt.close()
