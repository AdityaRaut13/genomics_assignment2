import scanpy as sc, scvi
import torch 

def setup_and_train_gimvi(adata_sp, adata_sc, shared_genes=None, latent_dim=20, max_epochs=200, use_cuda=True, seed=42):
    scvi.settings.seed=seed
    use_gpu = use_cuda and torch.cuda.is_available()
    if shared_genes is None:
        shared_genes=list(set(adata_sp.var_names).intersection(adata_sc.var_names))
    adata_sp=adata_sp[:,shared_genes].copy(); adata_sc=adata_sc[:,shared_genes].copy()
    adata_sp.obs['modality']='spatial'; adata_sc.obs['modality']='scRNA'
    adata=adata_sp.concatenate(adata_sc,batch_key='concat_batch',batch_categories=['spatial','scRNA'])
    scvi.data.setup_anndata(adata,batch_key='concat_batch')
    model=scvi.model.GIMVI(adata,n_latent=latent_dim)
    model.train(max_epochs=max_epochs,use_gpu=use_cuda)
    return model, adata, shared_genes
