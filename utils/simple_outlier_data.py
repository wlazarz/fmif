import numpy as np
import pandas as pd


def _bin_to_categorical(arr, n_bins=10, prefix="A"):
    """Discretize a 1D array into n_bins and return string categories."""
    bins = np.linspace(arr.min(), arr.max(), n_bins + 1)
    idx = np.clip(np.digitize(arr, bins, right=False) - 1, 0, n_bins - 1)
    return np.array([f"{prefix}{i+1}" for i in idx], dtype=object)


def _add_outliers(xy, outlier_rate, xlim=None, ylim=None, rng=None):
    """Append uniformly random outliers within a rectangle covering xy (or given limits)."""
    rng = np.random.default_rng(rng)
    n_in = xy.shape[0]
    n_out = max(1, int(round(outlier_rate * n_in)))
    if xlim is None:
        pad_x = 0.1 * (xy[:,0].max() - xy[:,0].min() + 1e-9)
        xlim = (xy[:,0].min() - pad_x, xy[:,0].max() + pad_x)
    if ylim is None:
        pad_y = 0.1 * (xy[:,1].max() - xy[:,1].min() + 1e-9)
        ylim = (xy[:,1].min() - pad_y, xy[:,1].max() + pad_y)
    out = np.column_stack([
        rng.uniform(xlim[0], xlim[1], size=n_out),
        rng.uniform(ylim[0], ylim[1], size=n_out),
    ])
    xy_all = np.vstack([xy, out])
    y = np.concatenate([np.ones(n_in, dtype=int), -np.ones(n_out, dtype=int)])  # 1=inlier, -1=outlier
    return xy_all, y


def _to_dataframe(xy, y, n_bins=10):
    """Return DataFrame with numeric x,y, categorical x_cat,y_cat, and label."""
    x_cat = _bin_to_categorical(xy[:,0], n_bins=n_bins, prefix="X")
    y_cat = _bin_to_categorical(xy[:,1], n_bins=n_bins, prefix="Y")
    return pd.DataFrame({"x": xy[:,0], "y": xy[:,1], "x_cat": x_cat, "y_cat": y_cat, "label": y})


def make_one_blob(n_in=3000, outlier_rate=0.15, rng=42):
    r = np.random.default_rng(rng)
    xy = r.normal(loc=(0,0), scale=(1.0,1.0), size=(n_in, 2))
    xy, y = _add_outliers(xy, outlier_rate, rng=r)
    return _to_dataframe(xy, y)


def make_two_blobs(n_in=3000, outlier_rate=0.15, rng=43):
    r = np.random.default_rng(rng)
    n1, n2 = n_in//2, n_in - n_in//2
    corner1 = (0, 0)
    corner2 = (10, 10)
    blob1 = r.normal(loc=corner1, scale=1.0, size=(n1, 2))
    blob2 = r.normal(loc=corner2, scale=1.0, size=(n2, 2))
    xy = np.vstack([blob1, blob2])
    xy, y = _add_outliers(xy, outlier_rate, rng=r)
    return _to_dataframe(xy, y)


def make_spatial(n_in=3000, outlier_rate=0.15, rng=44, n_cells=5, per_cell=120, jitter=0.15):
    """Many small local blobs on a coarse grid ('spatial')."""
    r = np.random.default_rng(rng)
    centers = [(i, j) for i in range(n_cells) for j in range(n_cells)]
    pts = []
    for cx, cy in centers:
        m = min(per_cell, max(1, n_in // len(centers)))
        pts.append(r.normal(loc=(cx, cy), scale=(jitter, jitter), size=(m, 2)))
    xy = np.vstack(pts)[:n_in]
    xy = (xy - np.mean(xy,0)) / np.std(xy,0)  # normalize
    xy, y = _add_outliers(xy, outlier_rate, rng=r)
    return _to_dataframe(xy, y)


def make_big_plus_small_blob(n_in=3000, outlier_rate=0.15, rng=45):
    r = np.random.default_rng(rng)
    n_big = int(0.85 * n_in)
    n_small = n_in - n_big
    big  = r.normal(loc=(0,0),   scale=(1.0,1.0), size=(n_big,2))
    small= r.normal(loc=(3.5,0), scale=(0.25,0.25), size=(n_small,2))
    xy = np.vstack([big, small])
    xy, y = _add_outliers(xy, outlier_rate, rng=r)
    return _to_dataframe(xy, y)


def make_sinusoidal(n_in=3000, outlier_rate=0.15, rng=48,
                    x_range=(0.0, 24.0), periods=3.5,
                    amplitude=10, noise=0.05, n_bins=12):
    """
    2D dataset: x ~ uniform in x_range, y ≈ A * sin(2π * periods * normalized_x) + noise.
    Outliers are uniform in a padded rectangle. Labels: 1=inlier, -1=outlier.
    """
    r = np.random.default_rng(rng)
    x = r.uniform(x_range[0], x_range[1], size=n_in)
    x_norm = (x - x_range[0]) / (x_range[1] - x_range[0] + 1e-12)
    y = amplitude * np.sin(2*np.pi*periods * x_norm) + r.normal(0, noise, size=n_in)

    xy = np.column_stack([x, y])
    xy, labels = _add_outliers(xy, outlier_rate, rng=r)
    return _to_dataframe(xy, labels, n_bins=n_bins)


def make_irregular(n_in=3000, outlier_rate=0.15, rng=47):
    """Two moons (non-convex) for 'irregular' shape."""
    r = np.random.default_rng(rng)
    n1 = n_in//2
    t1 = r.uniform(0, np.pi, size=n1)
    moon1 = np.column_stack([np.cos(t1), np.sin(t1)]) + r.normal(0,0.08,(n1,2))
    t2 = r.uniform(0, np.pi, size=n_in-n1)
    moon2 = np.column_stack([1 - np.cos(t2), 1 - np.sin(t2) - 0.5]) + r.normal(0,0.08,(n_in-n1,2))
    xy = np.vstack([moon1, moon2])
    xy, y = _add_outliers(xy, outlier_rate, rng=r)
    return _to_dataframe(xy, y)


def generate_all(outlier_rate=0.15, n_inliers=3000, n_bins=12):
    """Return dict of name -> DataFrame(x,y,x_cat,y_cat,label)."""
    ds = {
        "one_blob":            make_one_blob(n_in=n_inliers, outlier_rate=outlier_rate),
        "two_blobs":           make_two_blobs(n_in=n_inliers, outlier_rate=outlier_rate),
        "spatial":             make_spatial(n_in=n_inliers, outlier_rate=outlier_rate),
        "big_plus_small_blob": make_big_plus_small_blob(n_in=n_inliers, outlier_rate=outlier_rate),
        "sigmoidal":           make_sinusoidal(n_in=n_inliers, outlier_rate=outlier_rate),
        "irregular":           make_irregular(n_in=n_inliers, outlier_rate=outlier_rate),
    }

    for k, df in ds.items():
        df["x_cat"] = _bin_to_categorical(df["x"].to_numpy(), n_bins=n_bins, prefix="X")
        df["y_cat"] = _bin_to_categorical(df["y"].to_numpy(), n_bins=n_bins, prefix="Y")
    return ds


if __name__ == "__main__":
    datasets = generate_all(outlier_rate=0.18, n_inliers=2000, n_bins=10)
