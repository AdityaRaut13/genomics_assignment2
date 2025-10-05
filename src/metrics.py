import numpy as np
from skimage.metrics import structural_similarity as ssim

def pcc_matrix(A,B):
    a=A.ravel(); b=B.ravel()
    a=(a-a.mean())/(a.std()+1e-8); b=(b-b.mean())/(b.std()+1e-8)
    return float(np.clip((a*b).mean(),-1.0,1.0))

def ssim_matrix(A,B):
    Amin,Amax=A.min(),A.max(); Bmin,Bmax=B.min(),B.max()
    A1=(A-Amin)/(Amax-Amin+1e-8); B1=(B-Bmin)/(Bmax-Bmin+1e-8)
    return float(ssim(A1,B1,data_range=1.0))
