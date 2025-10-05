import argparse, json, numpy as np, pandas as pd, scanpy as sc
from src.metrics import ssim_matrix

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--gt_h5ad', required=True)
    ap.add_argument('--pred_csv', required=True)
    ap.add_argument('--out_json', required=True)
    args=ap.parse_args()
    ad_gt=sc.read_h5ad(args.gt_h5ad)
    df=pd.read_csv(args.pred_csv, index_col=0)
    GT=ad_gt[:, df.columns].X; GT=GT.A if hasattr(GT,'A') else GT
    pred=df.values
    res={'pcc': float(np.corrcoef(GT.ravel(), pred.ravel())[0,1]), 'ssim': float(ssim_matrix(GT, pred))}
    with open(args.out_json,'w') as f: json.dump(res, f, indent=2)

if __name__=='__main__':
    main()
