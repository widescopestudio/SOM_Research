import os, sys, gc, random, warnings
os.environ['PYTHONHASHSEED'] = '42'
import numpy as np
np.random.seed(42)
random.seed(42)
warnings.filterwarnings('ignore')

import subprocess
def _pip(*pkgs):
    subprocess.check_call(
        [sys.executable, '-m', 'pip', 'install', '-q', *pkgs])

try:
    import pyreadstat
except ImportError:
    _pip('pyreadstat'); import pyreadstat

try:
    import geopandas as gpd
except ImportError:
    _pip('geopandas'); import geopandas as gpd

try:
    import folium
except ImportError:
    _pip('folium'); import folium

try:
    from minisom import MiniSom
except ImportError:
    _pip('minisom'); from minisom import MiniSom

import pandas as pd
from pathlib import Path
from scipy import sparse
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score)
from sklearn.impute import SimpleImputer
from sklearn.neighbors import BallTree
from sklearn.metrics.pairwise import euclidean_distances
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import matplotlib.colors as mcolors

print("✓ All packages loaded.\n")

BASE = Path('')

PATHS = {
    2011: {
        'ir' : BASE / 'BD_2011_DHS_05232026_1412_236689/BDIR61SV/BDIR61FL.SAV',
        'hr' : BASE / 'BD_2011_DHS_05232026_1412_236689/BDHR61SV/BDHR61FL.SAV',
        'shp': BASE / 'BD_2011_DHS_05232026_1412_236689/BDGE61FL/BDGE61FL.shp',
    },
    2014: {
        'ir' : BASE / 'BD_2014_DHS_05232026_1412_236689/BDIR72SV/BDIR72FL.SAV',
        'hr' : BASE / 'BD_2014_DHS_05232026_1412_236689/BDHR72SV/BDHR72FL.SAV',
        'shp': BASE / 'BD_2014_DHS_05232026_1412_236689/BDGE71FL/BDGE71FL.shp',
    },
    2018: {
        'ir' : BASE / 'BD_2017-18_DHS_05232026_1411_236689/BDIR7RSV/BDIR7RFL.SAV',
        'hr' : BASE / 'BD_2017-18_DHS_05232026_1411_236689/BDHR7RSV/BDHR7RFL.SAV',
        'shp': BASE / 'BD_2017-18_DHS_05232026_1411_236689/BDGE7SFL/BDGE7SFL.shp',
    },
    2022: {
        'ir' : BASE / 'BD_2022_DHS_05232026_149_236689/BDIR81SV/BDIR81FL.SAV',
        'hr' : BASE / 'BD_2022_DHS_05232026_149_236689/BDHR81SV/BDHR81FL.SAV',
        'shp': BASE / 'BD_2022_DHS_05232026_149_236689/BDGE81FL/BDGE81FL.shp',
    },
}

OUT_DIR = Path('/kaggle/working')
FIG_DIR = OUT_DIR / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)

IR_COLS = [
    'v001', 'v002', 'v005',
    'v012',
    'v013',
    'v024',
    'v025',
    'v106',
    'v190',
    'v201',
    'v218',
    'v312',
    'v445',
    'm14',
]
ANC_COLS = ['m14$1', 'm14_1', 'm14']

HR_COLS = [
    'hv001', 'hv002',
    'hv201',
    'hv205',
    'hv206',
    'hv213',
    'hv270',
    'hv271',
]

SOM_ROWS   = 30
SOM_COLS   = 20
SOM_EPOCHS = 5000
SOM_SIGMA  = 3.0
SOM_LR     = 0.5
SOM_SEED   = 42
N_CLUSTERS = 12
N_BOOT     = 50
N_PERM     = 999

DIVISION_NAMES = {
    1:'Barisal', 2:'Chittagong', 3:'Dhaka',    4:'Khulna',
    5:'Mymensingh', 6:'Rajshahi', 7:'Rangpur', 8:'Sylhet',
}
WAVE_LABEL = {2011:'2011', 2014:'2014', 2018:'2017–18', 2022:'2022'}

WATER_UNPROT      = [32, 42, 43, 96]
TOILET_OPEN_DEF   = [31]
TOILET_UNIMPROVED = [14, 23, 42, 43, 96]
FLOOR_NAT_MAX     = 19

ANALYSIS_VARS = [
    'v013', 'v025', 'v024', 'v106', 'v190',
    'anc_visits', 'bmi', 'parity', 'wealth_score',
    'no_facility', 'water_unprot', 'no_elec', 'nat_floor',
    'v312', 'v218',
]

TAB20 = [mcolors.rgb2hex(c) for c in plt.cm.tab20.colors]

def _knn_weights(lons, lats, k=5):
    rad  = np.deg2rad(np.column_stack([lats, lons]))
    bt   = BallTree(rad, metric='haversine')
    _, idx = bt.query(rad, k=k + 1)
    n    = len(lons)
    rows = np.repeat(np.arange(n), k)
    cols = idx[:, 1:].flatten()
    W    = sparse.csr_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(n, n))
    rs   = np.array(W.sum(axis=1)).flatten()
    rs[rs == 0] = 1
    W    = sparse.diags(1.0 / rs) @ W
    return W, float(W.sum())


def global_moran(vals, W, S0, n_perm=N_PERM, seed=SOM_SEED):
    rng  = np.random.default_rng(seed)
    z    = vals - vals.mean()
    denom = float(z @ z)
    if denom == 0:
        return dict(I=np.nan, p_sim=np.nan, z_sim=np.nan)
    n  = len(z)
    I  = (n / S0) * float(z @ (W @ z)) / denom
    EI = -1.0 / (n - 1)
    ps = []
    for _ in range(n_perm):
        p  = rng.permutation(z)
        ps.append((n / S0) * float(p @ (W @ p)) / float(p @ p))
    ps = np.array(ps)
    p_sim = (np.sum(np.abs(ps - EI) >= abs(I - EI)) + 1) / (n_perm + 1)
    z_sim = (I - ps.mean()) / (ps.std() + 1e-12)
    return dict(I=round(I,4), p_sim=round(p_sim,4), z_sim=round(z_sim,3))


def local_moran(vals, W, n_perm=199, seed=SOM_SEED):
    rng = np.random.default_rng(seed)
    z   = vals - vals.mean()
    s2  = float(z @ z) / max(len(z), 1)
    if s2 == 0:
        n = len(z)
        return np.zeros(n), np.ones(n), np.array(['HL']*n)
    Wz    = np.array(W @ z).flatten()
    Is    = (z * Wz) / s2
    count = np.zeros(len(z))
    for _ in range(n_perm):
        p   = rng.permutation(z)
        Isp = (z * np.array(W @ p).flatten()) / s2
        count += (np.abs(Isp) >= np.abs(Is))
    p_sim = (count + 1) / (n_perm + 1)
    quad  = np.where((z>0)&(Wz>0),'HH',
            np.where((z<0)&(Wz<0),'LL',
            np.where((z<0)&(Wz>0),'LH','HL')))
    return Is, p_sim, quad


def w_mean(s, w):
    m = s.notna() & w.notna() & (w > 0)
    return float(np.average(s[m], weights=w[m])) if m.sum() > 0 else np.nan

def w_pct(mask, w):
    d = float(w.sum())
    return np.nan if d == 0 else 100.0 * float(w[mask].sum()) / d

def w_pct_val(s, v, w):
    return w_pct(s == v, w)


def _safe_usecols(path, wanted):
    _, meta = pyreadstat.read_sav(str(path), metadataonly=True)

    lc_map = {c.lower(): c for c in meta.column_names}

    actual = [lc_map[w.lower()] for w in wanted if w.lower() in lc_map]

    for anc in ANC_COLS:
        orig = lc_map.get(anc.lower())
        if orig and orig not in actual:
            actual.append(orig)

    if not actual:
        print(f"    WARNING: no wanted columns found in {Path(path).name}; "
              f"loading all columns.")
        df, _ = pyreadstat.read_sav(str(path), apply_value_formats=False)
    else:
        df, _ = pyreadstat.read_sav(str(path), usecols=actual,
                                     apply_value_formats=False)

    df.columns = [str(c).lower() for c in df.columns]
    return df


def load_wave(wave):
    p = PATHS[wave]
    print(f"\n  ── Wave {WAVE_LABEL[wave]} ──")

    ir = _safe_usecols(p['ir'], IR_COLS)
    hr = _safe_usecols(p['hr'], HR_COLS)
    print(f"     IR {ir.shape[0]:,}×{ir.shape[1]}  "
          f"HR {hr.shape[0]:,}×{hr.shape[1]}")

    ir['hhid'] = (ir['v001'].astype(str).str.zfill(3) +
                  ir['v002'].astype(str).str.zfill(3))
    hr['hhid'] = (hr['hv001'].astype(str).str.zfill(3) +
                  hr['hv002'].astype(str).str.zfill(3))
    df = ir.merge(hr, on='hhid', how='left', suffixes=('', '_hh'))
    del ir, hr; gc.collect()

    df = df[(df['v012'] >= 15) & (df['v012'] <= 49)].copy()
    df['wave']     = wave
    df['weight']   = df['v005'] / 1_000_000
    df['v001_int'] = df['v001'].astype(int)

    df['anc_visits'] = np.nan
    for col in ANC_COLS:
        c = col.lower().replace('$', '$')
        if c in df.columns:
            df['anc_visits'] = df[c].replace(98, np.nan).clip(0, 20)
            break

    if 'v445' in df.columns:
        df['bmi'] = df['v445'].where(df['v445'].between(1200, 6000)) / 100
    else:
        df['bmi'] = np.nan

    df['parity'] = df.get('v201', np.nan)

    if 'hv205' in df.columns:
        df['no_facility']    = df['hv205'].isin(TOILET_OPEN_DEF).astype('int8')
        df['unimproved_san'] = df['hv205'].isin(TOILET_UNIMPROVED).astype('int8')
    else:
        df['no_facility'] = df['unimproved_san'] = np.nan

    df['water_unprot'] = (df['hv201'].isin(WATER_UNPROT).astype('int8')
                          if 'hv201' in df.columns else np.nan)

    df['no_elec'] = ((df['hv206'] == 0).astype('int8')
                     if 'hv206' in df.columns else np.nan)

    df['nat_floor'] = (df['hv213'].between(10, FLOOR_NAT_MAX).astype('int8')
                       if 'hv213' in df.columns else np.nan)

    if 'hv271' in df.columns:
        df['wealth_score'] = df['hv271']
    elif 'hv270' in df.columns:
        df['wealth_score'] = df['hv270']
    else:
        df['wealth_score'] = np.nan

    if 'v024' in df.columns:
        df['division_name'] = df['v024'].map(DIVISION_NAMES)

    drop_cols = ['hv001', 'hv002', 'hv201', 'hv205', 'hv206',
                 'hv213', 'hv270', 'hv271', 'hhid', 'v005']
    df.drop(columns=[c for c in drop_cols if c in df.columns],
            inplace=True)
    gc.collect()

    n_anc = df['anc_visits'].notna().sum()
    print(f"     n={len(df):,}  cols={df.shape[1]}  "
          f"ANC non-missing={n_anc:,} ({100*n_anc/len(df):.1f}%)")
    print(f"     RAM: ~{df.memory_usage(deep=True).sum()/1e6:.0f} MB")
    return df


def build_X(df, extra_vars=None):
    vars_ = ANALYSIS_VARS + (extra_vars or [])
    avail = [v for v in vars_ if v in df.columns]
    X = StandardScaler().fit_transform(
        SimpleImputer(strategy='median').fit_transform(
            df[avail].values)).astype(np.float32)
    return X, avail


def train_som(X, epochs=SOM_EPOCHS, seed=SOM_SEED):
    np.random.seed(seed)
    som = MiniSom(SOM_ROWS, SOM_COLS, X.shape[1],
                  sigma=SOM_SIGMA, learning_rate=SOM_LR,
                  neighborhood_function='gaussian',
                  topology='rectangular',
                  random_seed=seed)
    som.random_weights_init(X)
    try:
        som.train_batch(X, epochs, verbose=False)
    except AttributeError:
        som.train(X, epochs * len(X))
    return som, som.quantization_error(X), som.topographic_error(X)


def extract_clusters(som, X, k=N_CLUSTERS, seed=SOM_SEED):
    protos = som.get_weights().reshape(-1, X.shape[1])
    np.random.seed(seed)
    km     = KMeans(n_clusters=k, init='k-means++',
                    n_init=10, random_state=seed)
    plbl   = km.fit_predict(protos)
    sil    = silhouette_score(protos, plbl)
    labels = np.array([
        int(plbl[som.winner(x)[0] * SOM_COLS + som.winner(x)[1]]) + 1
        for x in X], dtype=np.int8)
    return labels, sil, protos, plbl


def profile_clusters(df, k):
    tw   = df['weight'].sum()
    rows = []
    for c in range(1, k + 1):
        cd = df[df['cluster'] == c]
        if len(cd) == 0:
            continue
        w = cd['weight']
        r = {
            'cluster'         : c,
            'N'               : len(cd),
            'freq_pct'        : round(100 * w.sum() / tw, 2),
            'anc_mean'        : round(w_mean(cd['anc_visits'], w), 2),
            'bmi_mean'        : round(w_mean(cd['bmi'], w), 1),
            'parity'          : round(w_mean(cd['parity'], w), 2),
            'age_mean'        : round(w_mean(cd['v012'], w), 1) if 'v012' in cd else np.nan,
            'rural_pct'       : round(w_pct(cd['v025'] == 2, w), 1) if 'v025' in cd else np.nan,
            'no_ed_pct'       : round(w_pct_val(cd['v106'], 0, w), 1) if 'v106' in cd else np.nan,
            'sec_plus_pct'    : round(w_pct(cd['v106'] >= 2, w), 1) if 'v106' in cd else np.nan,
            'poorest_pct'     : round(w_pct_val(cd['v190'], 1, w), 1) if 'v190' in cd else np.nan,
            'richest_pct'     : round(w_pct_val(cd['v190'], 5, w), 1) if 'v190' in cd else np.nan,
            'no_facility_pct' : round(w_pct(cd['no_facility'] == 1, w), 2) if 'no_facility' in cd else np.nan,
            'unimp_san_pct'   : round(w_pct(cd['unimproved_san'] == 1, w), 2) if 'unimproved_san' in cd else np.nan,
            'water_unprot_pct': round(w_pct(cd['water_unprot'] == 1, w), 2) if 'water_unprot' in cd else np.nan,
            'no_elec_pct'     : round(w_pct(cd['no_elec'] == 1, w), 2) if 'no_elec' in cd else np.nan,
            'nat_floor_pct'   : round(w_pct(cd['nat_floor'] == 1, w), 1) if 'nat_floor' in cd else np.nan,
        }
        if 'division_name' in cd.columns:
            vc = cd['division_name'].value_counts()
            r['top_division'] = vc.idxmax() if len(vc) else 'N/A'
        rows.append(r)
    return pd.DataFrame(rows)


def run_pillar2_wave(wave):
    df = load_wave(wave)

    X, avail = build_X(df)
    print(f"    Features: {len(avail)}  X shape: {X.shape}")

    print(f"    Training SOM …", end='', flush=True)
    som, qe, te = train_som(X)
    print(f"  QE={qe:.4f}  TE={te:.4f} ({100*te:.1f}%)")

    labels, sil, protos, plbl = extract_clusters(som, X)
    df['cluster'] = labels.astype(int)
    print(f"    k={N_CLUSTERS}  Silhouette={sil:.4f}")

    prof = profile_clusters(df, N_CLUSTERS)
    prof['wave'] = wave
    prof.to_csv(OUT_DIR / f'wave_som_profiles_{wave}.csv', index=False)

    keep_cols = ([v for v in ANALYSIS_VARS if v in df.columns]
                 + ['cluster', 'wave', 'weight', 'v001_int']
                 + (['division_name'] if 'division_name' in df.columns else []))
    df[keep_cols].to_parquet(
        OUT_DIR / f'wave_features_{wave}.parquet', index=False)

    df[['v001_int', 'cluster']].to_parquet(
        OUT_DIR / f'wave_gps_cluster_{wave}.parquet', index=False)

    print(f"    Saved: wave_som_profiles_{wave}.csv  "
          f"wave_features_{wave}.parquet  wave_gps_cluster_{wave}.parquet")

    del df, X; gc.collect()
    return sil, protos, plbl


def run_pillar2(waves):
    print("\n" + "="*70)
    print("PILLAR 2 — LONGITUDINAL ARCHETYPE TRACKING")
    print("="*70)

    protos_ = {}
    plbls_  = {}
    sils_   = {}

    for wave in waves:
        print(f"\n  Wave {WAVE_LABEL[wave]}:")
        sil, proto, plbl = run_pillar2_wave(wave)
        protos_[wave] = proto
        plbls_[wave]  = plbl
        sils_[wave]   = sil

    print("\n  Computing pairwise prototype ARI …")
    ari_mat = pd.DataFrame(index=waves, columns=waves, dtype=float)
    for w1 in waves:
        for w2 in waves:
            if w1 == w2:
                ari_mat.loc[w1, w2] = 1.0
            else:
                dists  = euclidean_distances(protos_[w1], protos_[w2])
                mapped = plbls_[w2][dists.argmin(axis=1)]
                ari_mat.loc[w1, w2] = round(
                    adjusted_rand_score(plbls_[w1], mapped), 3)
    ari_mat.to_csv(OUT_DIR / 'longitudinal_ari_matrix.csv')
    print("  ARI matrix:\n", ari_mat.to_string())

    rows = []
    for wave in waves:
        prof = pd.read_csv(OUT_DIR / f'wave_som_profiles_{wave}.csv')
        for _, row in prof.iterrows():
            rows.append({'wave': wave, 'wave_label': WAVE_LABEL[wave],
                         **{c: row.get(c, np.nan) for c in
                            ['cluster','freq_pct','anc_mean','no_elec_pct',
                             'water_unprot_pct','nat_floor_pct',
                             'poorest_pct','rural_pct']}})
    pd.DataFrame(rows).to_csv(
        OUT_DIR / 'archetype_size_trends.csv', index=False)

    _fig_pillar2(waves, sils_)
    _fig_ari_heatmap(waves, ari_mat)

    del protos_, plbls_; gc.collect()
    return sils_, ari_mat


def run_pillar1(waves):
    print("\n" + "="*70)
    print("PILLAR 1 — POOLED CROSS-WAVE SOM (2011–2022)")
    print("="*70)

    parts = [pd.read_parquet(OUT_DIR / f'wave_features_{w}.parquet')
             for w in waves]
    pooled = pd.concat(parts, ignore_index=True)
    del parts; gc.collect()
    pooled['wave_ord'] = pooled['wave'].map(
        {2011:1, 2014:2, 2018:3, 2022:4})
    print(f"  Pooled n={len(pooled):,}  "
          f"RAM~{pooled.memory_usage(deep=True).sum()/1e6:.0f}MB")

    X, avail = build_X(pooled, extra_vars=['wave_ord'])
    print(f"  Features: {len(avail)}")
    print(f"  Training pooled SOM {SOM_ROWS}×{SOM_COLS}, {SOM_EPOCHS} epochs …")
    som, qe, te = train_som(X)
    print(f"  QE={qe:.4f}  TE={te:.4f} ({100*te:.1f}%)")

    protos = som.get_weights().reshape(-1, X.shape[1])
    print(f"\n  Cluster validation (k=12–16):")
    print(f"  {'k':>4}  {'Silhouette':>11}  {'DB':>9}  {'CH':>10}")
    for k in range(12, 17):
        np.random.seed(SOM_SEED)
        lbl = KMeans(n_clusters=k, init='k-means++',
                     n_init=10, random_state=SOM_SEED).fit_predict(protos)
        s = silhouette_score(protos, lbl)
        d = davies_bouldin_score(protos, lbl)
        c = calinski_harabasz_score(protos, lbl)
        mark = " ← selected" if k == N_CLUSTERS else ""
        print(f"  {k:>4}  {s:>11.4f}  {d:>9.4f}  {c:>10.1f}{mark}")

    labels, sil, protos, plbl = extract_clusters(som, X, k=N_CLUSTERS)
    pooled['cluster'] = labels.astype(int)
    print(f"\n  k={N_CLUSTERS}  Silhouette={sil:.4f}")

    wc = pd.crosstab(pooled['cluster'], pooled['wave'],
                     normalize='index') * 100
    wc.to_csv(OUT_DIR / 'pooled_cluster_wave_composition.csv')

    rows = []
    for c in range(1, N_CLUSTERS + 1):
        cd   = pooled[pooled['cluster'] == c]
        wpct = cd['wave'].value_counts(normalize=True) * 100
        rows.append({
            'cluster'   : c,
            'persistent': all(wpct.get(w, 0) > 5
                              for w in [2011, 2014, 2018, 2022]),
            **{f'pct_{w}': round(wpct.get(w, 0), 1)
               for w in [2011, 2014, 2018, 2022]},
        })
    pd.DataFrame(rows).to_csv(
        OUT_DIR / 'pooled_archetype_persistence.csv', index=False)

    prof = profile_clusters(pooled, N_CLUSTERS)
    prof['wave'] = 'pooled'
    prof.to_csv(OUT_DIR / 'pooled_som_profiles.csv', index=False)
    print("  Saved: pooled_som_profiles.csv  pooled_archetype_persistence.csv")

    _fig_pooled_heatmap(prof)

    del pooled, X, som; gc.collect()
    return sil


def run_bootstrap(waves, n_iter=N_BOOT):
    print(f"\n  Bootstrap stability ({n_iter} iters, 80% subsample) …")
    parts = [pd.read_parquet(OUT_DIR / f'wave_features_{w}.parquet')
             for w in waves]
    pooled = pd.concat(parts, ignore_index=True)
    del parts; gc.collect()
    pooled['wave_ord'] = pooled['wave'].map(
        {2011:1, 2014:2, 2018:3, 2022:4})
    X, _ = build_X(pooled, extra_vars=['wave_ord'])
    del pooled; gc.collect()

    n_sub = int(0.8 * len(X))
    som_ref, _, _ = train_som(X, epochs=2000)
    ref_lbl, _, _, _ = extract_clusters(som_ref, X)
    del som_ref; gc.collect()

    scores = []
    for i in range(n_iter):
        np.random.seed(SOM_SEED + i)
        idx   = np.random.choice(len(X), size=n_sub, replace=False)
        som_s, _, _ = train_som(X[idx], epochs=2000, seed=SOM_SEED + i)
        lbl_s, _, _, _ = extract_clusters(som_s, X[idx])
        scores.append(adjusted_rand_score(ref_lbl[idx], lbl_s))
        del som_s; gc.collect()
        if (i + 1) % 10 == 0:
            print(f"    iter {i+1}/{n_iter}  "
                  f"mean ARI={np.mean(scores):.3f}")

    del X; gc.collect()
    print(f"  Bootstrap ARI: mean={np.mean(scores):.3f}  "
          f"SD={np.std(scores):.3f}  "
          f"[{np.min(scores):.3f}, {np.max(scores):.3f}]")
    pd.DataFrame({'ari': scores}).to_csv(
        OUT_DIR / 'bootstrap_ari_scores.csv', index=False)


def run_pillar3(waves):
    print("\n" + "="*70)
    print("PILLAR 3 — GEOSPATIAL CHANGE MAPPING")
    print("="*70)

    moran_rows  = []
    spatial_key = {}

    for wave in waves:
        print(f"\n  Wave {WAVE_LABEL[wave]}:")

        shp = PATHS[wave]['shp']
        if not Path(shp).exists():
            print(f"    WARNING: shapefile not found — {shp}"); continue
        gdf = gpd.read_file(str(shp))
        gdf.columns = gdf.columns.str.upper()
        if 'DHSCLUST' not in gdf.columns:
            gdf = gdf.rename(columns={'CLUSTER': 'DHSCLUST'})
        gdf['DHSCLUST'] = gdf['DHSCLUST'].astype(int)
        print(f"    GPS EAs: {len(gdf)}")

        gps2  = pd.read_parquet(OUT_DIR / f'wave_gps_cluster_{wave}.parquet')
        feat2 = pd.read_parquet(OUT_DIR / f'wave_features_{wave}.parquet')
        combined = feat2.copy()
        combined['v001_int'] = gps2['v001_int'].values
        del feat2, gps2; gc.collect()

        ea_clust = (combined.groupby('v001_int')['cluster']
                             .agg(lambda x: x.mode().iloc[0])
                             .reset_index()
                             .rename(columns={'v001_int':'DHSCLUST',
                                               'cluster':'modal_cluster'}))
        ea_stats = combined.groupby('v001_int').agg(
            anc_mean   =('anc_visits','mean'),
            no_elec_pct=('no_elec',   'mean'),
            water_pct  =('water_unprot','mean'),
            floor_pct  =('nat_floor',  'mean'),
        ).reset_index().rename(columns={'v001_int':'DHSCLUST'})
        for c in ['no_elec_pct','water_pct','floor_pct']:
            ea_stats[c] *= 100
        del combined; gc.collect()

        merged = gdf.merge(ea_clust, on='DHSCLUST', how='left')
        merged = merged.merge(ea_stats, on='DHSCLUST', how='left')
        merged['wave'] = wave
        merged = merged[(merged['LATNUM'].abs() > 0.01) |
                        (merged['LONGNUM'].abs() > 0.01)]
        del gdf, ea_clust, ea_stats; gc.collect()
        print(f"    Valid EAs: {len(merged)}")

        slim = merged[['DHSCLUST','LATNUM','LONGNUM',
                        'modal_cluster','anc_mean','no_elec_pct']].copy()
        slim['wave'] = wave
        spatial_key[wave] = slim

        valid = merged.dropna(subset=['anc_mean','no_elec_pct'])
        if len(valid) >= 15:
            try:
                W, S0 = _knn_weights(valid['LONGNUM'].values,
                                     valid['LATNUM'].values, k=5)
                mi_anc  = global_moran(valid['anc_mean'].values,   W, S0)
                mi_elec = global_moran(valid['no_elec_pct'].values, W, S0)
                moran_rows.append({
                    'wave'        : wave,
                    'wave_label'  : WAVE_LABEL[wave],
                    'n_ea'        : len(valid),
                    'moran_i_anc' : mi_anc['I'],  'p_anc' : mi_anc['p_sim'],
                    'z_anc'       : mi_anc['z_sim'],
                    'moran_i_elec': mi_elec['I'], 'p_elec': mi_elec['p_sim'],
                    'z_elec'      : mi_elec['z_sim'],
                })
                print(f"    Moran's I (ANC) ={mi_anc['I']:.4f} "
                      f"p={mi_anc['p_sim']:.4f}")
                print(f"    Moran's I (Elec)={mi_elec['I']:.4f} "
                      f"p={mi_elec['p_sim']:.4f}")

                Is, p_sim, quad = local_moran(
                    valid['anc_mean'].values, W, n_perm=199)
                sig     = p_sim < 0.05
                hotspot = np.where(sig&(quad=='HH'),'High-ANC hotspot',
                          np.where(sig&(quad=='LL'),'Low-ANC coldspot',
                                   'Not significant'))
                lisa_df = valid[['DHSCLUST','LATNUM','LONGNUM']].copy()
                lisa_df['Is']      = Is
                lisa_df['p_sim']   = p_sim
                lisa_df['quad']    = quad
                lisa_df['sig']     = sig
                lisa_df['hotspot'] = hotspot
                lisa_df['wave']    = wave
                lisa_df.to_csv(
                    OUT_DIR / f'lisa_hotspots_{wave}.csv', index=False)
                print(f"    LISA: {sig.sum()} sig EAs  "
                      f"({(hotspot=='High-ANC hotspot').sum()} hotspots  "
                      f"{(hotspot=='Low-ANC coldspot').sum()} coldspots)")
                del W, S0, Is, p_sim, quad, sig, hotspot, lisa_df
                gc.collect()
            except Exception as e:
                print(f"    WARNING — spatial stats: {e}")

        try:
            _folium_map(merged, wave)
        except Exception as e:
            print(f"    WARNING — folium: {e}")

        del merged, valid; gc.collect()

    if moran_rows:
        pd.DataFrame(moran_rows).to_csv(
            OUT_DIR / 'moran_results.csv', index=False)
        print("\n  Saved: moran_results.csv")

    if 2011 in spatial_key and 2022 in spatial_key:
        _spatial_shift(spatial_key[2011], spatial_key[2022])

    _static_maps(spatial_key, waves)
    _change_map()
    if moran_rows:
        _moran_trend(pd.DataFrame(moran_rows))

    del spatial_key; gc.collect()
    return moran_rows


def _fig_pooled_heatmap(prof):
    heat_vars = ['anc_mean','bmi_mean','parity','rural_pct','no_ed_pct',
                 'no_facility_pct','water_unprot_pct','no_elec_pct',
                 'nat_floor_pct','poorest_pct']
    hd = prof.set_index('cluster')[heat_vars].T
    z  = hd.apply(lambda r: (r - r.mean()) / (r.std() + 1e-9), axis=1)
    fig, ax = plt.subplots(figsize=(16, 6))
    im = ax.imshow(z.values, aspect='auto', cmap='RdYlGn_r',
                   vmin=-2.5, vmax=2.5)
    ax.set_xticks(range(N_CLUSTERS))
    ax.set_xticklabels([f'C{c}' for c in range(1, N_CLUSTERS+1)], fontsize=10)
    ax.set_yticks(range(len(heat_vars)))
    ax.set_yticklabels(heat_vars, fontsize=10)
    plt.colorbar(im, ax=ax, label='Z-score')
    ax.set_title(f'Pooled SOM — cluster profiles (k={N_CLUSTERS}, 2011–2022)',
                 fontsize=13)
    plt.tight_layout()
    fig.savefig(FIG_DIR / 'pillar1_pooled_heatmap.png', dpi=300)
    plt.close(fig)
    print("  Figure: pillar1_pooled_heatmap.png")


def _fig_pillar2(waves, sils_):
    wave_lbls = [WAVE_LABEL[w] for w in waves]
    dep, adq  = [], []
    for wave in waves:
        prof = pd.read_csv(OUT_DIR / f'wave_som_profiles_{wave}.csv')
        prof = prof.dropna(subset=['anc_mean'])
        dep.append(prof['anc_mean'].min())
        adq.append(prof['anc_mean'].max())
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(wave_lbls, dep, 'o-', color='#d62728', lw=2, ms=8,
                 label='Most deprived cluster')
    axes[0].plot(wave_lbls, adq, 's-', color='#2ca02c', lw=2, ms=8,
                 label='Least deprived cluster')
    axes[0].axhline(4, color='navy', ls='--', lw=1.2, label='WHO 4+ threshold')
    axes[0].set_ylabel('Mean ANC visits')
    axes[0].set_title('ANC range across waves')
    axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].bar(wave_lbls, [sils_[w] for w in waves],
                color='steelblue', alpha=0.8)
    axes[1].set_ylabel('Silhouette'); axes[1].set_ylim(0, 0.5)
    axes[1].set_title(f'SOM quality (k={N_CLUSTERS}) per wave')
    axes[1].grid(alpha=0.3, axis='y')
    plt.suptitle('Pillar 2 — Longitudinal SOM tracking', fontsize=13,
                 fontweight='bold')
    plt.tight_layout()
    fig.savefig(FIG_DIR / 'pillar2_longitudinal_trends.png', dpi=300)
    plt.close(fig)
    print("  Figure: pillar2_longitudinal_trends.png")


def _fig_ari_heatmap(waves, ari_mat):
    fig, ax = plt.subplots(figsize=(6, 5))
    vals = ari_mat.values.astype(float)
    im   = ax.imshow(vals, cmap='YlOrRd', vmin=0, vmax=1)
    ax.set_xticks(range(len(waves)))
    ax.set_xticklabels([WAVE_LABEL[w] for w in waves])
    ax.set_yticks(range(len(waves)))
    ax.set_yticklabels([WAVE_LABEL[w] for w in waves])
    for i in range(len(waves)):
        for j in range(len(waves)):
            ax.text(j, i, f'{vals[i,j]:.2f}', ha='center', va='center',
                    fontsize=11,
                    color='white' if vals[i,j] > 0.6 else 'black')
    plt.colorbar(im, ax=ax, label='Adjusted Rand Index')
    ax.set_title('Prototype ARI — cross-wave stability')
    plt.tight_layout()
    fig.savefig(FIG_DIR / 'pillar2_ari_heatmap.png', dpi=300)
    plt.close(fig)
    print("  Figure: pillar2_ari_heatmap.png")


def _folium_map(merged, wave):
    valid = merged.dropna(subset=['modal_cluster','LATNUM','LONGNUM'])
    if len(valid) == 0:
        return
    m    = folium.Map(location=[23.7, 90.4], zoom_start=7,
                      tiles='CartoDB positron')
    cmap = plt.cm.get_cmap('tab20', N_CLUSTERS)
    for _, row in valid.iterrows():
        c     = int(row['modal_cluster'])
        color = mcolors.rgb2hex(cmap(c - 1)[:3])
        folium.CircleMarker(
            location=[row['LATNUM'], row['LONGNUM']],
            radius=6, color=color, fill=True,
            fill_color=color, fill_opacity=0.75,
            tooltip=folium.Tooltip(
                f"<b>EA {int(row['DHSCLUST'])}</b><br>"
                f"Cluster: C{c}<br>"
                f"ANC: {row.get('anc_mean',float('nan')):.1f}<br>"
                f"No elec: {row.get('no_elec_pct',float('nan')):.1f}%",
                sticky=True)
        ).add_to(m)
    leg = ('<div style="position:fixed;bottom:30px;left:30px;z-index:1000;'
           'background:white;padding:10px;border:1px solid grey;'
           'border-radius:5px;font-size:11px">'
           f'<b>BDHS {WAVE_LABEL[wave]}</b><br>')
    for c in range(1, N_CLUSTERS + 1):
        col = mcolors.rgb2hex(cmap(c - 1)[:3])
        leg += (f'<span style="background:{col};display:inline-block;'
                f'width:10px;height:10px;margin-right:3px"></span>C{c}<br>')
    leg += '</div>'
    m.get_root().html.add_child(folium.Element(leg))
    m.save(str(OUT_DIR / f'spatial_cluster_map_{wave}.html'))
    print(f"    Saved: spatial_cluster_map_{wave}.html")


def _spatial_shift(g11, g22):
    rad11 = np.deg2rad(g11[['LATNUM','LONGNUM']].values)
    rad22 = np.deg2rad(g22[['LATNUM','LONGNUM']].values)
    bt    = BallTree(rad11, metric='haversine')
    dist, idx = bt.query(rad22, k=1)
    shift = g22.copy()
    shift['anc_2011']    = g11.iloc[idx[:,0]]['anc_mean'].values
    shift['elec_2011']   = g11.iloc[idx[:,0]]['no_elec_pct'].values
    shift['cluster_2011']= g11.iloc[idx[:,0]]['modal_cluster'].values
    shift['dist_km']     = dist[:,0] * 6371
    shift['anc_change']  = shift['anc_mean']    - shift['anc_2011']
    shift['elec_change'] = shift['no_elec_pct'] - shift['elec_2011']
    shift.to_csv(OUT_DIR / 'archetype_shift_2011_2022.csv', index=False)
    print(f"\n  Saved: archetype_shift_2011_2022.csv")
    print(f"  ANC change: mean Δ={shift['anc_change'].mean():.2f}  "
          f"% EAs improved={100*(shift['anc_change']>0).mean():.1f}%")
    print(f"  Elec change: mean Δ={shift['elec_change'].mean():.2f} pp  "
          f"% EAs improved={100*(shift['elec_change']<0).mean():.1f}%")


def _static_maps(spatial_key, waves):
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    axes = axes.flatten()
    cmap = ListedColormap(TAB20[:N_CLUSTERS])
    for i, wave in enumerate(waves):
        ax = axes[i]
        if wave not in spatial_key:
            ax.set_title(f'{WAVE_LABEL[wave]} (no data)'); continue
        gdf = spatial_key[wave].dropna(subset=['modal_cluster'])
        ax.scatter(gdf['LONGNUM'], gdf['LATNUM'],
                   c=gdf['modal_cluster'].astype(int) - 1,
                   cmap=cmap, vmin=0, vmax=N_CLUSTERS-1,
                   s=30, alpha=0.85, lw=0.3, edgecolors='white')
        ax.set_title(f'BDHS {WAVE_LABEL[wave]} — vulnerability archetype',
                     fontsize=11)
        ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude')
        ax.set_aspect('equal'); ax.grid(alpha=0.2)
    patches = [mpatches.Patch(color=TAB20[c], label=f'C{c+1}')
               for c in range(N_CLUSTERS)]
    fig.legend(handles=patches, loc='lower center', ncol=6, fontsize=9,
               title='Cluster', bbox_to_anchor=(0.5, 0.005))
    plt.suptitle('Pillar 3 — Spatial distribution of vulnerability archetypes '
                 '(2011–2022)', fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(FIG_DIR / 'pillar3_spatial_maps.png',
                dpi=300, bbox_inches='tight')
    plt.close(fig)
    print("  Figure: pillar3_spatial_maps.png")


def _change_map():
    fp = OUT_DIR / 'archetype_shift_2011_2022.csv'
    if not fp.exists():
        return
    shift = pd.read_csv(fp).dropna(subset=['anc_change','LATNUM','LONGNUM'])
    if len(shift) == 0:
        return
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    v0  = max(abs(np.nanquantile(shift['anc_change'], [0.05, 0.95]))) + .1
    sc0 = axes[0].scatter(shift['LONGNUM'], shift['LATNUM'],
                           c=shift['anc_change'], cmap='RdYlGn',
                           vmin=-v0, vmax=v0, s=35, alpha=0.85,
                           edgecolors='white', lw=0.3)
    plt.colorbar(sc0, ax=axes[0], label='Δ ANC visits (2022−2011)')
    axes[0].set_title('ANC change per EA (2011→2022)', fontsize=11)
    axes[0].set_xlabel('Longitude'); axes[0].set_ylabel('Latitude')
    axes[0].grid(alpha=0.2)
    v1  = max(abs(np.nanquantile(shift['elec_change'], [0.05, 0.95]))) + .1
    sc1 = axes[1].scatter(shift['LONGNUM'], shift['LATNUM'],
                           c=shift['elec_change'], cmap='RdYlGn_r',
                           vmin=-v1, vmax=v1, s=35, alpha=0.85,
                           edgecolors='white', lw=0.3)
    plt.colorbar(sc1, ax=axes[1],
                 label='Δ no-electricity % (negative = improved)')
    axes[1].set_title('Electricity deprivation change (2011→2022)', fontsize=11)
    axes[1].set_xlabel('Longitude'); axes[1].grid(alpha=0.2)
    plt.suptitle('Pillar 3 — Spatial change in maternal vulnerability',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    fig.savefig(FIG_DIR / 'pillar3_change_map.png', dpi=300,
                bbox_inches='tight')
    plt.close(fig)
    print("  Figure: pillar3_change_map.png")


def _moran_trend(df):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(df['wave_label'], df['moran_i_anc'], 'o-',
            color='#1f77b4', lw=2, ms=8, label="Moran's I — ANC visits")
    ax.plot(df['wave_label'], df['moran_i_elec'], 's--',
            color='#d62728', lw=2, ms=8, label="Moran's I — No electricity")
    ax.axhline(0, color='grey', lw=0.8, ls=':')
    ax.set_ylabel("Moran's I"); ax.set_xlabel('Survey wave')
    ax.set_title("Spatial autocorrelation trend 2011–2022")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIG_DIR / 'pillar3_moran_trend.png', dpi=300)
    plt.close(fig)
    print("  Figure: pillar3_moran_trend.png")


def verify_paths():
    print("Verifying input file paths …")
    ok = True
    for wave, files in PATHS.items():
        for key, path in files.items():
            exists = Path(path).exists()
            print(f"  {WAVE_LABEL[wave]} {key}: "
                  f"{'✓' if exists else '✗ MISSING'}  {path}")
            if not exists:
                ok = False
    if not ok:
        raise FileNotFoundError(
            "\nRun:  !find /kaggle/input -name '*.SAV' | head -20")
    print("All paths verified ✓\n")


def main():
    print("="*70)
    print("BDHS 2011–2022  MULTI-WAVE SOM  — THREE-PILLAR FRAMEWORK")
    print("Memory-safe: usecols + sequential waves + parquet checkpoints")
    print("="*70)

    verify_paths()
    waves = [2011, 2014, 2018, 2022]

    print("\n[1/4] Pillar 2 — Per-wave SOMs (sequential, memory-safe) …")
    sils_, ari_mat = run_pillar2(waves)

    print("\n[2/4] Pillar 1 — Pooled cross-wave SOM …")
    pooled_sil = run_pillar1(waves)

    print("\n[3/4] Bootstrap stability …")
    run_bootstrap(waves)

    print("\n[4/4] Pillar 3 — Geospatial mapping …")
    moran_rows = run_pillar3(waves)

    print("\n" + "="*70)
    print("COMPLETE — /kaggle/working/")
    print("="*70)
    for line in [
        "Pillar 1: pooled_som_profiles.csv",
        "          pooled_archetype_persistence.csv",
        "          pooled_cluster_wave_composition.csv",
        "          figures/pillar1_pooled_heatmap.png",
        "Pillar 2: wave_som_profiles_{2011,2014,2018,2022}.csv",
        "          longitudinal_ari_matrix.csv",
        "          archetype_size_trends.csv",
        "          bootstrap_ari_scores.csv",
        "          figures/pillar2_longitudinal_trends.png",
        "          figures/pillar2_ari_heatmap.png",
        "Pillar 3: spatial_cluster_map_{2011,2014,2018,2022}.html",
        "          moran_results.csv",
        "          lisa_hotspots_{2011,2014,2018,2022}.csv",
        "          archetype_shift_2011_2022.csv",
        "          figures/pillar3_spatial_maps.png",
        "          figures/pillar3_change_map.png",
        "          figures/pillar3_moran_trend.png",
    ]:
        print(f"  {line}")


if __name__ == '__main__':
    main()
