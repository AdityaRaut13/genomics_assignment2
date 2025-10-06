import os, argparse, numpy as np, pandas as pd, scanpy as sc
from pathlib import Path
from gimvi_runner import setup_and_train_gimvi
from metrics import ssim_matrix
from utils import ensure_dir, save_json

def impute_fold(sp_path, sc_path, out_dir):
    ad_sp=sc.read_h5ad(sp_path); ad_sc=sc.read_h5ad(sc_path)
    model, ad_all, shared=setup_and_train_gimvi(ad_sp, ad_sc, latent_dim=20,
                                            max_epochs=100,use_cuda=False)
    n_sp=ad_sp.n_obs
    X_hat=model.get_normalized_expression(adata=ad_all)[:n_sp,:]
    var=ad_sp.var.copy()
    if 'masked' in var.columns:
        masked_genes=list(var.index[var['masked'].astype(bool)])
    else:
        masked_genes=[g for g in var.index if (ad_sp.X[:, ad_sp.var_names.get_loc(g)].sum()==0)]
    if len(masked_genes)==0:
        masked_genes=[g for g in shared if g not in ad_sp.var_names]
    cols=[g for g in masked_genes if g in shared]
    idxs=[shared.index(g) for g in cols]
    Y=X_hat[:, idxs]
    df=pd.DataFrame(Y, index=ad_sp.obs_names, columns=cols)
    ensure_dir(out_dir)
    ds_name=Path(sp_path).stem
    csv_path=os.path.join(out_dir, f'gimVI_{ds_name}.csv')
    df.to_csv(csv_path)
    ssim_out=None
    if 'ground_truth' in ad_sp.layers:
        GT=ad_sp.layers['ground_truth'][:, [ad_sp.var_names.get_loc(c) for c in cols]].toarray()
        ssim_out=float(ssim_matrix(GT, Y))
    return csv_path, ssim_out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--xenium_dir', required=True)
    ap.add_argument('--sc_path', required=True)
    ap.add_argument('--out_dir', required=True)
    args=ap.parse_args()
    ensure_dir(args.out_dir)
    folds=['xenium_fold_1.h5ad','xenium_fold_2.h5ad','xenium_fold_3.h5ad']
    results={}
    for f in folds:
        sp=os.path.join(args.xenium_dir, f)
        if not os.path.exists(sp):
            print(f'WARNING: missing {sp}, skipping'); continue
        csv_path, ssim_val=impute_fold(sp, args.sc_path, args.out_dir)
        results[f]={'csv':csv_path,'ssim':ssim_val}
    save_json(results, os.path.join(args.out_dir, 'ssim_gimVI_xenium_folds.json'))

if __name__=='__main__':
    main()
