import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

def _zscore(X):
    mu=X.mean(0,keepdims=True); sd=X.std(0,keepdims=True)+1e-8
    return (X-mu)/sd

def _precise_align(Xr,Xq,n_pcs_ref=50,n_pcs_q=50,cos_threshold=0.3):
    pca_r=PCA(n_components=min(n_pcs_ref,Xr.shape[1])).fit(Xr)
    pca_q=PCA(n_components=min(n_pcs_q,Xq.shape[1])).fit(Xq)
    PCr=pca_r.components_; PCq=pca_q.components_
    PCr_n=PCr/(np.linalg.norm(PCr,axis=1,keepdims=True)+1e-8)
    PCq_n=PCq/(np.linalg.norm(PCq,axis=1,keepdims=True)+1e-8)
    C=PCr_n@PCq_n.T
    U,S,Vt=np.linalg.svd(C,full_matrices=False)
    PVr=U.T@PCr
    keep=S>=cos_threshold
    PVr_k=PVr[keep]
    return Xr@PVr_k.T, Xq@PVr_k.T

def spage_predict(X_ref_norm,X_query_norm,shared_idx,target_idx,n_pcs_ref=50,n_pcs_q=50,cos_threshold=0.3,k=50):
    Xr=X_ref_norm[:,shared_idx]; Xq=X_query_norm[:,shared_idx]
    XrA,XqA=_precise_align(_zscore(Xr),_zscore(Xq),n_pcs_ref,n_pcs_q,cos_threshold)
    nn=NearestNeighbors(n_neighbors=min(k,XrA.shape[0]),metric='cosine').fit(XrA)
    dists,idx=nn.kneighbors(XqA,return_distance=True); sims=1.0-dists; sims[sims<0]=0
    w=sims/(sims.sum(1,keepdims=True)+1e-8)
    Xr_t=X_ref_norm[:,target_idx]
    Y=np.zeros((XqA.shape[0],Xr_t.shape[1]))
    for i in range(XqA.shape[0]):
        Y[i]=(w[i][:,None]*Xr_t[idx[i]]).sum(0)
    return Y
