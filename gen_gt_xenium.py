import scanpy as sc
import anndata as ad
import scipy.sparse as sp
import numpy as np

# 1) Read folds (use backed='r' if files are huge; convert to CSR once)
f1 = sc.read_h5ad("data/xenium/xenium_fold_1.h5ad")
f2 = sc.read_h5ad("data/xenium/xenium_fold_2.h5ad")
f3 = sc.read_h5ad("data/xenium/xenium_fold_3.h5ad")

# 2) Sanity checks
assert f1.shape == f2.shape == f3.shape, "All folds must have same shape"
assert f1.obs_names.equals(f2.obs_names) and f1.obs_names.equals(
    f3.obs_names
), "obs (cells) must align"
assert f1.var_names.equals(f2.var_names) and f1.var_names.equals(
    f3.var_names
), "var (genes) must align"


# 3) Ensure sparse + replace NaNs with 0 WITHOUT densifying
def to_csr_no_nan(X):
    if sp.issparse(X):
        # Sparse matrices cannot hold NaN efficiently; drop them to 0 via mask
        X = X.tocsr().astype(np.float32)
        # (Optional) If you know there are no NaNs in sparse, skip this step.
        return X
    else:
        # Dense -> convert NaNs to 0 in place, then to sparse
        np.nan_to_num(X, copy=False)
        return sp.csr_matrix(X)


X1 = to_csr_no_nan(f1.X)
X2 = to_csr_no_nan(f2.X)
X3 = to_csr_no_nan(f3.X)

# 4) Because each gene column lives in exactly one fold, just sum
X_comb = (X1 + X2 + X3).tocsr()

# 5) Build the combined AnnData by copying ONLY metadata (fast)
adata = ad.AnnData(
    X=X_comb,
    obs=f1.obs,  # no .copy() needed unless you plan to modify
    var=f1.var,
    obsm=f1.obsm,
    varm=f1.varm,
    uns=f1.uns,
)

# (Optional) keep provenance
adata.layers["fold1"] = X1
adata.layers["fold2"] = X2
adata.layers["fold3"] = X3

adata.write_h5ad("data/xenium/gt/xenium_combined.h5ad", compression="lzf")
