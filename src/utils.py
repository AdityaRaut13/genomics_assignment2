import os, json
from pathlib import Path
import anndata as ad

def ensure_dir(p): Path(p).mkdir(parents=True, exist_ok=True)

def save_json(obj, path):
    ensure_dir(os.path.dirname(path))
    with open(path, 'w', encoding='utf-8') as f: json.dump(obj, f, indent=2)

def load_h5ad(path): return ad.read_h5ad(path)
