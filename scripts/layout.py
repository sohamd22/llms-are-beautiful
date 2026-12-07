"""Place all 65,536 features on a 2D map so that similar features sit near each other.

Each feature has a direction in the model's 8,192-dimensional activation space (a row of the
sparse autoencoder's decoder). Features whose directions point the same way mean similar
things to the model. UMAP flattens those directions to 2D while keeping neighbors together.

Input:  raw/sae/sae.pt   (Goodfire/Llama-3.3-70B-Instruct-SAE-l50 from Hugging Face)
Output: data/sky.js      (window.SKY: int16 x,y pairs, base64)

Run:  uv run --python 3.12 --with torch --with umap-learn --with numpy python -I scripts/layout.py
The slow steps are cached in raw/. Pass --fresh to run UMAP again.
"""
import base64
import json
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
SAE = ROOT / "raw" / "sae" / "sae.pt"
OUT = ROOT / "data" / "sky.js"
KNN = ROOT / "raw" / "knn40.npz"     # cached neighbors
NPY = ROOT / "raw" / "sky_xy.npy"    # cached UMAP positions


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def decoder_directions():
    """One unit-length direction per feature."""
    # weights_only=True: the file is a download, so never unpickle arbitrary objects from it.
    weights = torch.load(SAE, map_location="cpu", weights_only=True, mmap=True)
    key = next(k for k in weights if "decoder" in k and "weight" in k)
    w = weights[key].float()
    if w.shape[0] < w.shape[1]:  # stored as (d_model, n_features)
        w = w.T
    w = w.contiguous()
    log("decoder", tuple(w.shape))
    return torch.nn.functional.normalize(w, dim=1)


def neighbors(k=40):
    """Each feature's k nearest neighbors by cosine similarity, and a rough 2D start for UMAP.

    The search is exact, in the full 8,192 dimensions. Reducing dimensions first (PCA) loses
    almost everything here: feature directions are close to orthogonal, so 64 components keep
    only ~12% of the variance.
    """
    if KNN.exists():
        d = np.load(KNN)
        return d["idx"], d["dist"], d["init"]
    w = decoder_directions()
    wd = w.to("mps" if torch.backends.mps.is_available() else "cpu")
    idx, sim = [], []
    for i in range(0, wd.shape[0], 2048):
        v, j = torch.topk(wd[i : i + 2048] @ wd.T, k, dim=1)
        idx.append(j.cpu())
        sim.append(v.cpu())
        if i % 16384 == 0:
            log("  neighbors", i)
    idx = torch.cat(idx).numpy().astype(np.int32)
    dist = np.clip(1 - torch.cat(sim).numpy(), 0, 2).astype(np.float32)

    # UMAP expects each point to be its own first neighbor at distance 0.
    rows = np.arange(idx.shape[0])
    for r in np.where(idx[:, 0] != rows)[0]:
        keep = idx[r] != r
        idx[r] = np.concatenate([[r], idx[r][keep][: k - 1]])
        dist[r] = np.concatenate([[0], dist[r][keep][: k - 1]])
    dist[:, 0] = 0

    # A 2D starting position from the two strongest directions of variation.
    wc = w - w.mean(0, keepdim=True)
    _, _, v = torch.pca_lowrank(wc, q=8, center=False, niter=4)
    init = (wc @ v[:, :2]).numpy().astype(np.float32)

    np.savez(KNN, idx=idx, dist=dist, init=init)
    return idx, dist, init


def run_umap(idx, dist, init, n_neighbors=30):
    import umap

    # Start from the PCA positions: small groups of features that only neighbor each other
    # would otherwise be flung far from the main body.
    init = init / np.abs(init).max() * 10
    knn = (np.ascontiguousarray(idx[:, :n_neighbors]), np.ascontiguousarray(dist[:, :n_neighbors]), None)
    # The neighbors are already known, so UMAP never looks at the data it is given.
    # It only needs an array with one row per feature.
    placeholder = np.zeros((idx.shape[0], 4), dtype=np.float32) + init[:, :1]
    log("running UMAP")
    return umap.UMAP(
        n_neighbors=n_neighbors, min_dist=0.5, spread=1.5, metric="cosine",
        init=init, precomputed_knn=knn, random_state=7, verbose=False,
    ).fit_transform(placeholder)


def write_map(xy):
    # Center, scale so 95% of points fall inside radius 0.8, and squash the stragglers
    # smoothly into the rim between 0.8 and 1.
    xy = xy - np.median(xy, axis=0)
    r = np.linalg.norm(xy, axis=1)
    xy = xy / np.percentile(r, 95) * 0.8
    r = np.linalg.norm(xy, axis=1)
    over = r > 0.8
    xy[over] *= ((0.8 + 0.2 * np.tanh((r[over] - 0.8) / 0.5)) / r[over])[:, None]

    q = np.round(np.clip(xy, -1, 1) * 32767).astype("<i2")
    packed = {"n": int(q.shape[0]), "xy": base64.b64encode(q.tobytes()).decode()}
    OUT.write_text("window.SKY = " + json.dumps(packed) + ";\n")
    log("wrote", OUT, OUT.stat().st_size // 1024, "KB")


def main():
    if NPY.exists() and "--fresh" not in sys.argv:
        xy = np.load(NPY)
    else:
        xy = run_umap(*neighbors())
        np.save(NPY, xy)
    write_map(xy)


if __name__ == "__main__":
    main()
