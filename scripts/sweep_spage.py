# scripts/sweep_spage.py
import argparse, subprocess, json, os, sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def run_once(visium_dir, out_dir, n_pcs_ref, n_pcs_q, cos_threshold, k):
    out_k = Path(out_dir) / f"k_{k}"
    out_k.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "src.run_visium_spage",
        "--visium_dir",
        visium_dir,
        "--out_dir",
        str(out_k),
        "--n_pcs_ref",
        str(n_pcs_ref),
        "--n_pcs_q",
        str(n_pcs_q),
        "--cos_threshold",
        str(cos_threshold),
        "--k",
        str(k),
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    # read metrics
    with open(out_k / "pcc_spage_visium.json") as f:
        pcc = json.load(f).get("pcc", None)
    with open(out_k / "ssim_spage_visium.json") as f:
        ssim = json.load(f).get("ssim", None)
    return pcc, ssim, out_k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--visium_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--k_vals", default="30,60,90,120,150,200")
    ap.add_argument("--n_pcs_ref", type=int, default=100)
    ap.add_argument("--n_pcs_q", type=int, default=100)
    ap.add_argument("--cos_threshold", type=float, default=0.0)
    args = ap.parse_args()

    k_list = [int(x) for x in args.k_vals.split(",")]
    rows = []
    for k in k_list:
        pcc, ssim, out_k = run_once(
            args.visium_dir,
            args.out_dir,
            args.n_pcs_ref,
            args.n_pcs_q,
            args.cos_threshold,
            k,
        )
        rows.append({"k": k, "pcc": pcc, "ssim": ssim, "out_dir": str(out_k)})

    df = pd.DataFrame(rows).sort_values("k")
    csv_path = Path(args.out_dir) / "metrics_k_sweep.csv"
    df.to_csv(csv_path, index=False)
    print("Saved:", csv_path)

    # Plot (twin y-axes)
    plt.figure(figsize=(7, 4))
    ax1 = plt.gca()
    ax2 = ax1.twinx()
    ax1.plot(df["k"], df["pcc"], marker="o", label="PCC")
    ax2.plot(df["k"], df["ssim"], marker="s", label="SSIM")

    ax1.set_xlabel("k (neighbors)")
    ax1.set_ylabel("PCC")
    ax2.set_ylabel("SSIM")
    ax1.grid(True, alpha=0.3)
    plt.title("SpaGE: PCC and SSIM vs k")
    # Simple legend
    lines, labels = [], []
    for ax in (ax1, ax2):
        L = ax.get_legend_handles_labels()
        lines += L[0]
        labels += L[1]
    ax1.legend(lines, labels, loc="best")
    png_path = Path(args.out_dir) / "metrics_k_sweep.png"
    plt.tight_layout()
    plt.savefig(png_path, dpi=200)
    print("Saved:", png_path)


if __name__ == "__main__":
    main()
