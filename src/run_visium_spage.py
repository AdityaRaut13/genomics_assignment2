import os, argparse, numpy as np, pandas as pd, scanpy as sc
from pathlib import Path
from .spage import spage_predict
from .metrics import ssim_matrix
from .vis import spatial_feature_plot
from .utils import ensure_dir, save_json

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--visium_dir', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--k', type=int, default=50)
    ap.add_argument('--cos_threshold', type=float, default=0.3)
    ap.add_argument('--n_pcs_ref', type=int, default=50)
    ap.add_argument('--n_pcs_q', type=int, default=50)
    args=ap.parse_args()
    ensure_dir(args.out_dir)
    masked_dir=Path(args.visium_dir)/'Masked visium data'
    gt_dir=Path(args.visium_dir)/'Ground truth for visium data'
    rna_dir=Path(args.visium_dir)/'RNA data'
    sp_candidates=list(masked_dir.glob('*.h5ad'))
    sc_candidates=list(rna_dir.glob('*.h5ad'))
    gt_candidates=list(gt_dir.glob('*.h5ad'))
    if len(sp_candidates)==0 or len(sc_candidates)==0 or len(gt_candidates)==0:
        raise FileNotFoundError('Expected .h5ad files in subfolders not found.')
    ad_sp=sc.read_h5ad(str(sp_candidates[0]))
    ad_sc=sc.read_h5ad(str(sc_candidates[0]))
    ad_gt=sc.read_h5ad(str(gt_candidates[0]))
    shared=sorted(list(set(ad_sp.var_names).intersection(set(ad_sc.var_names))))
    if 'masked_genes' in ad_sp.uns:
        masked_genes=list(ad_sp.uns['masked_genes'])
    else:
        masked_genes=[g for g in ad_gt.var_names if g in ad_sc.var_names]
    target=[g for g in masked_genes if g in ad_sc.var_names]
    union_genes=sorted(list(set(shared).union(set(target))))
    gi={g:i for i,g in enumerate(union_genes)}
    shared_idx=np.array([gi[g] for g in shared])
    target_idx=np.array([gi[g] for g in target])
    def norm(adata):
        X=adata.X.A if hasattr(adata.X,'A') else adata.X
        lib=(X.sum(axis=1, keepdims=True)+1e-8)
        Xn=X/lib*np.median(lib)
        return np.log1p(Xn)
    Xq=np.zeros((ad_sp.n_obs, len(union_genes)))
    Xr=np.zeros((ad_sc.n_obs, len(union_genes)))
    Xq_full=norm(ad_sp); Xr_full=norm(ad_sc)
    for g in ad_sp.var_names: Xq[:, gi[g]] = Xq_full[:, ad_sp.var_names.get_loc(g)]
    for g in ad_sc.var_names: Xr[:, gi[g]] = Xr_full[:, ad_sc.var_names.get_loc(g)]
    Y_pred=spage_predict(X_ref_norm=Xr, X_query_norm=Xq, shared_idx=shared_idx, target_idx=target_idx,
                         n_pcs_ref=args.n_pcs_ref, n_pcs_q=args.n_pcs_q, cos_threshold=args.cos_threshold, k=args.k)
    df=pd.DataFrame(Y_pred, index=ad_sp.obs_names, columns=[union_genes[i] for i in target_idx])
    csv_path=os.path.join(args.out_dir,'SpaGE_Visium.csv'); df.to_csv(csv_path)
    gt_mat=ad_gt[:, df.columns].X; GT=gt_mat.A if hasattr(gt_mat,'A') else gt_mat
    pcc=float(np.corrcoef(GT.ravel(), df.values.ravel())[0,1]); ssim_val=float(ssim_matrix(GT, df.values))
    save_json({'pcc':pcc}, os.path.join(args.out_dir,'pcc_spage_visium.json'))
    save_json({'ssim':ssim_val}, os.path.join(args.out_dir,'ssim_spage_visium.json'))
    coords=ad_sp.obsm.get('spatial', None)
    if coords is not None:
        plot_dir=os.path.join(args.out_dir,'feature_plots'); ensure_dir(plot_dir)
        for g in df.columns[:12]:
            spatial_feature_plot(coords, df[g].values, os.path.join(plot_dir, f'{g}.png'), title=g)
    print('Done. Wrote:', csv_path)

if __name__=='__main__':
    main()
