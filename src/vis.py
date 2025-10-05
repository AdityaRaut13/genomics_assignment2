import os, numpy as np, matplotlib.pyplot as plt
from pathlib import Path

def spatial_feature_plot(coords, values, out_path, title=None):
    Path(os.path.dirname(out_path)).mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6,6))
    sc=plt.scatter(coords[:,0], coords[:,1], c=values, s=8)
    plt.gca().invert_yaxis(); plt.axis('equal')
    if title: plt.title(title)
    plt.colorbar(sc); plt.tight_layout(); plt.savefig(out_path, dpi=200); plt.close()
