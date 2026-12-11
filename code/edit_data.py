import geopandas as gpd
import numpy as np

def place_decimal(nr, n):
    """
    Place a decimal point after the nth digit of a large number.

    Parameters:
    nr (int or str): The large number.
    n (int): The position after which to place the decimal point.

    Returns:
    float: The number with the decimal point placed at the desired position.
    """
    # Convert the number to a string
    nr_str = str(nr)
    
    # Ensure n is within bounds
    if n >= len(nr_str) or n < 0:
        raise ValueError("n must be between 0 and the length of the number - 1")
        
    # Insert the decimal point
    result = nr_str[:n] + '.' + nr_str[n:]
    
    # Convert the result to a float and return
    return float(result)

def make_coord(r):
    import sys
    if sys.version_info >= (3, 9):  # Check if Python version is 3.9 or higher
        r = r.removeprefix('(').removesuffix(')')
    else:  # Fallback for older Python versions
        r = r.lstrip('(').rstrip(')')
    
    if r != ',':
        return tuple(sorted([float(a) for a in r.split(',')], reverse=True))
    else:
        return (None, None)
    
def check_within_cb(c):
    (x,y) = c
    if x==None or y==None:
        return False
    if (x>=105.2662811369778 and x<=106.83769989744934 ) and (y>=22.356613156048248 and y<=23.11961745645401):
        return True
    else: return False
    
def yx_to_xy(c):
    y,x = c
    return x,y

def add_randoms_costs(edges, ratio20yr=0.35, ratio100yr=0.5, amp=1):
    import random
    import pandas as pd
    import warnings
    warnings.simplefilter(action='ignore', category=FutureWarning)
    
    edges['costs_20'] =0
    edges['costs_100']=0
    
    if 'length' not in edges.columns:
        edges['length']= amp

    atr = random.sample(list(set(edges.index)), round(ratio20yr*len(edges)))
    edges.loc[atr, 'costs_20'] = pd.Series([l*0.5*random.random() for l in edges.loc[atr, 'length']], index=atr)

    atr2 = atr+random.sample([i for i in edges.index if i not in atr], round((ratio100yr-ratio20yr)*len(edges)))
    edges.loc[atr2, 'costs_100']= pd.Series([l*random.random()+p for l,p in zip(edges.loc[atr2, 'length'], edges.loc[atr2,'costs_20'])], index=atr2)
    
    return edges['costs_20'],edges['costs_100']


def add_randoms_risks(edges, ratio20yr=0.35, ratio100yr=0.5):
    import random
    import pandas as pd
    import warnings
    warnings.simplefilter(action='ignore', category=FutureWarning)
    
    edges['risk_20'] =0
    edges['risk_100']=0

    atr = random.sample(list(set(edges.index)), round(ratio20yr*len(edges)))
    edges.loc[atr, 'risk_20'] = pd.Series([0.5*random.random() for i in edges.loc[atr, 'length']], index=atr)

    atr2 = atr+random.sample([i for i in edges.index if i not in atr], round((ratio100yr-ratio20yr)*len(edges)))
    edges.loc[atr2, 'risk_100']= pd.Series([random.random()+p for p in edges.loc[atr2,'risk_20']], index=atr2)
    
    return edges['risk_20'],edges['risk_100']


def find_min_distance(s):
    return float(min([j for j in (abs(s)).unique() if j!= 0]))

def list_coords_to_Points(l):
    from shapely import Point
    return [Point(c) for c in l]

def add_missing_coordinates_random_value(df, polygon, CREATE_BOXES=True):
    import pandas as pd
    import geopandas as gpd
    import numpy as np
    from itertools import product
    from shapely import union_all, Point
    
    # Define grid resolution (adjust if needed)
    grid_resolution_lat = find_min_distance(df.latitude- df.latitude[0])
    grid_resolution_lon = find_min_distance(df.longitude-df.longitude[0])

    # Square the points that exist
    expected_coords = set(product(df.longitude,df.latitude))
    pts = list_coords_to_Points(expected_coords)
    already_covered_area = union_all(pts)
    t_min_lon, t_min_lat, t_max_lon, t_max_lat = already_covered_area.bounds

    # Get min/max coordinates from the dataset
    x, y = t_min_lon, t_min_lat
    min_lon, min_lat, max_lon, max_lat = polygon.bounds
    min_lon = x + np.ceil((min_lon - x) / grid_resolution_lon) * grid_resolution_lon
    max_lon = x + np.floor((max_lon - x) / grid_resolution_lon) * grid_resolution_lon
    min_lat = y + np.ceil((min_lat - y) / grid_resolution_lat) * grid_resolution_lat
    max_lat = y + np.floor((max_lat - y) / grid_resolution_lat) * grid_resolution_lat

    # Generate full grid of possible coordinates
    lat_values = np.arange(min_lat, max_lat, grid_resolution_lat)
    lon_values = np.arange(min_lon, max_lon, grid_resolution_lon)
    lst=list(set(product(lon_values,lat_values)))
    expected_coords2 = {(float(x),float(y)) for x,y in tqdm(lst) if (((x<t_min_lon) or (x>t_max_lon)) or ((y<t_min_lat) or (y>t_max_lat)))}

    # Get existing coordinates in the dataset
    existing_coords = set(zip( df['longitude'], df['latitude']))

    # Combine the two 
    missing_coords = (expected_coords.union(expected_coords2)).difference(existing_coords)

    # Create new rows with random values
    new_rows = pd.DataFrame(list(missing_coords), columns=['longitude', 'latitude'])
    new_rows['normalized_rwi'] = np.random.normal(0.5, 0.12, len(new_rows))
    new_rows['error'] = np.random.normal(df['error'].min(), df['error'].max(), len(new_rows))
    new_rows['geometry'] = [Point(y,x) for x,y in zip(new_rows.latitude, new_rows.longitude)]
    new_rows = gpd.GeoDataFrame(new_rows, geometry='geometry', crs=4326)

    # Reset polygon to exclude areas that already contain 
    new_rows = new_rows[new_rows.geometry.within(polygon)]
    
    df = gpd.GeoDataFrame(pd.concat([df, new_rows], ignore_index=True), crs=4326)
    if CREATE_BOXES:
        df['geometry'] = df.buffer(max(grid_resolution_lat,grid_resolution_lon)/2, cap_style = 3)
    return df

def assign_rwi_value_to_pop(rwi, df_pop):
    from scipy.spatial import KDTree
    # Convert RWI data to a KDTree for fast nearest-neighbor search
    rwi_tree = KDTree([(x,y) for x,y in zip(rwi.geometry.centroid.x, rwi.geometry.centroid.y)])

    # Find the nearest RWI point for each population point
    distances, indices = rwi_tree.query([(x,y) for x,y in zip(df_pop.geometry.x, df_pop.geometry.y)])
    # Assign the nearest RWI value to each population point
    return rwi.iloc[indices].normalized_rwi.values

def find_grid_dist(rwi):
    for dec in range(-1,9):
        x = rwi[(rwi.latitude==rwi.loc[50].latitude) & (rwi.longitude.round(1)==106+dec/10)].longitude.to_list()

        res = {}
        for x1 in x:
            for x2 in x:
                y = x1-x2
                if y>0:
                    res[(x1,x2)] = y

        try:
            print(min(res.values()),[k for k,v in res.items() if v == min(res.values())])
        except: continue
    return res

def interpolate_to_grid(gdf: gpd.GeoDataFrame,value_col: str,resolution: float = None,variogram_model: str = "auto", kriging_type: str = "universal",     drift_terms: list = None,  normalize: bool = True,padding: float = 0.2,bbox: tuple = None,crs=None,plot_diagnostics: bool = True,) :
    
    """
    Interpolate/extrapolate sparse point data to a regular grid using Kriging,
    with better range preservation and diagnostics.

    Parameters
    ----------
    gdf             : Input GeoDataFrame with Point geometries
    value_col       : Column to interpolate
    resolution      : Grid spacing in CRS units (auto if None)
    variogram_model : Variogram model name, or 'auto' to select best fit
    kriging_type    : 'ordinary' or 'universal' (better for trended data)
    drift_terms     : Universal Kriging drift terms, default ['regional_linear']
    normalize       : Apply quantile normalisation before Kriging (recommended
                      for skewed data like wealth indices) — back-transformed
                      automatically in output
    padding         : Fractional expansion beyond data bounds
    bbox            : Explicit (xmin, ymin, xmax, ymax) output extent
    crs             : Output CRS (defaults to input CRS)
    plot_diagnostics: Plot variogram fit + value distribution comparison

    Returns
    -------
    GeoDataFrame with columns [value_col, 'variance', 'is_extrapolated']
    """
    import numpy as np
    import geopandas as gpd
    from shapely.geometry import Point, MultiPoint
    from pykrige.ok import OrdinaryKriging
    from pykrige.uk import UniversalKriging
    from sklearn.preprocessing import QuantileTransformer
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    import warnings


    
    def fit_and_diagnose_variogram(x, y, z, models=("spherical", "gaussian", "exponential", "linear")):
        """
        Fit multiple variogram models and return RMSE for each so you can
        pick the best one.
        """
        from pykrige.ok import OrdinaryKriging
        results = {}
        for model in models:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    ok = OrdinaryKriging(x, y, z, variogram_model=model,
                                         verbose=False, enable_plotting=False)
                # Leave-one-out cross validation (approximate, using nugget effect)
                z_pred, _ = ok.execute("points", x, y)
                rmse = np.sqrt(np.mean((z - z_pred) ** 2))
                results[model] = {"rmse": rmse, "ok": ok}
            except Exception as e:
                results[model] = {"rmse": np.inf, "error": str(e)}

        best = min(results, key=lambda k: results[k]["rmse"])
        print("\n── Variogram model comparison ───────────────────────────────")
        for m, r in results.items():
            marker = " ✓ best" if m == best else ""
            print(f"  {m:<14} RMSE: {r['rmse']:.5f}{marker}")
        print()
        return best, results

    def _plot_diagnostics(z_raw, z_pred, krig, variogram_model, value_col):
        """Plot variogram fit and value distribution comparison."""
        fig = plt.figure(figsize=(14, 4))
        gs = gridspec.GridSpec(1, 3, figure=fig)

        # 1. Experimental vs fitted variogram
        ax1 = fig.add_subplot(gs[0])
        lags = krig.lags
        semivariance = krig.semivariance
        ax1.scatter(lags, semivariance, s=30, color="steelblue", label="Experimental", zorder=3)
        lag_fine = np.linspace(0, lags.max(), 200)
        fitted = krig.variogram_function(krig.variogram_model_parameters, lag_fine)
        ax1.plot(lag_fine, fitted, "r-", lw=2, label=f"Fitted ({variogram_model})")
        ax1.set_xlabel("Lag distance")
        ax1.set_ylabel("Semivariance")
        ax1.set_title("Variogram fit")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. Input distribution
        ax2 = fig.add_subplot(gs[1])
        ax2.hist(z_raw, bins=30, color="steelblue", alpha=0.7, edgecolor="white")
        ax2.axvline(z_raw.min(), color="red", ls="--", lw=1, label=f"min {z_raw.min():.3f}")
        ax2.axvline(z_raw.max(), color="green", ls="--", lw=1, label=f"max {z_raw.max():.3f}")
        ax2.set_title("Input distribution")
        ax2.set_xlabel(value_col)
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)

        # 3. Output distribution
        ax3 = fig.add_subplot(gs[2])
        ax3.hist(z_pred, bins=30, color="coral", alpha=0.7, edgecolor="white")
        ax3.axvline(z_pred.min(), color="red", ls="--", lw=1, label=f"min {z_pred.min():.3f}")
        ax3.axvline(z_pred.max(), color="green", ls="--", lw=1, label=f"max {z_pred.max():.3f}")
        ax3.set_title("Output distribution")
        ax3.set_xlabel(value_col)
        ax3.legend(fontsize=8)
        ax3.grid(True, alpha=0.3)

        plt.suptitle("Kriging diagnostics", fontweight="bold")
        plt.tight_layout()
        plt.savefig("kriging_diagnostics.png", dpi=150, bbox_inches="tight")
        plt.show()
        print("\n  Diagnostics saved → kriging_diagnostics.png")


    gdf = gdf.dropna(subset=[value_col]).copy()
    x = gdf.geometry.x.values
    y = gdf.geometry.y.values
    z_raw = gdf[value_col].values.astype(float)

    print(f"── Input data ────────────────────────────────────────────────")
    print(f"  Points     : {len(z_raw)}")
    print(f"  Value range: [{z_raw.min():.4f}, {z_raw.max():.4f}]")
    print(f"  Mean / Std : {z_raw.mean():.4f} / {z_raw.std():.4f}")

    # --- Optional: quantile-normalise to Gaussian before kriging -----------
    # Kriging assumes normally distributed residuals; this helps a lot for
    # skewed wealth-index type data
    qt = None
    if normalize:
        qt = QuantileTransformer(output_distribution="normal", random_state=0)
        z = qt.fit_transform(z_raw.reshape(-1, 1)).ravel()
        print(f"\n  After normalisation: [{z.min():.3f}, {z.max():.3f}]")
    else:
        z = z_raw.copy()

    # --- Variogram model selection -----------------------------------------
    if variogram_model == "auto":
        best_model, _ = fit_and_diagnose_variogram(x, y, z)
        variogram_model = best_model
    else:
        print(f"\n  Variogram model: {variogram_model} (manual)")

    # --- Determine output extent -------------------------------------------
    if bbox is not None:
        xmin, ymin, xmax, ymax = bbox
    else:
        xr, yr = x.max() - x.min(), y.max() - y.min()
        xmin, xmax = x.min() - padding * xr, x.max() + padding * xr
        ymin, ymax = y.min() - padding * yr, y.max() + padding * yr
    print(f"\n  Output extent: x[{xmin:.3f} → {xmax:.3f}]  y[{ymin:.3f} → {ymax:.3f}]")

    if resolution is None:
        resolution = (x.max() - x.min()) / 50
        print(f"  Auto resolution: {resolution:.4f}")

    grid_x = np.arange(xmin, xmax + resolution, resolution)
    grid_y = np.arange(ymin, ymax + resolution, resolution)
    print(f"  Grid: {len(grid_x)} × {len(grid_y)} = {len(grid_x)*len(grid_y):,} cells")

    # --- Kriging -----------------------------------------------------------
    if drift_terms is None:
        drift_terms = ["regional_linear"]

    if kriging_type == "universal":
        print(f"\n  Kriging type: Universal (drift: {drift_terms})")
        krig = UniversalKriging(
            x, y, z,
            variogram_model=variogram_model,
            drift_terms=drift_terms,
            verbose=False, enable_plotting=False,
        )
    else:
        print(f"\n  Kriging type: Ordinary")
        krig = OrdinaryKriging(
            x, y, z,
            variogram_model=variogram_model,
            verbose=False, enable_plotting=False,
        )

    z_grid, var_grid = krig.execute("grid", grid_x, grid_y)

    # --- Back-transform if normalised -------------------------------------
    z_flat = np.array(z_grid).ravel()
    v_flat = np.array(var_grid).ravel()

    if qt is not None:
        z_flat = qt.inverse_transform(z_flat.reshape(-1, 1)).ravel()

    # --- Extrapolation flag -----------------------------------------------
    gx, gy = np.meshgrid(grid_x, grid_y)
    flat_x, flat_y = gx.ravel(), gy.ravel()
    data_hull = MultiPoint(list(zip(x, y))).convex_hull
    points = [Point(xi, yi) for xi, yi in zip(flat_x, flat_y)]
    is_extrap = np.array([not data_hull.contains(p) for p in points])

    print(f"\n── Output data ───────────────────────────────────────────────")
    print(f"  Value range : [{z_flat.min():.4f}, {z_flat.max():.4f}]")
    print(f"  Extrapolated: {is_extrap.sum():,} / {len(is_extrap):,} cells "
          f"({100*is_extrap.mean():.1f}%)")

    out_gdf = gpd.GeoDataFrame(
        {value_col: z_flat, "variance": v_flat, "is_extrapolated": is_extrap},
        geometry=points,
        crs=crs or gdf.crs,
    )

    # --- Diagnostics plot -------------------------------------------------
    if plot_diagnostics:
        _plot_diagnostics(z_raw, z_flat, krig, variogram_model, value_col)

    return out_gdf
