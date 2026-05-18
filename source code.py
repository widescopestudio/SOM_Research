
import sys
try:
    import pyreadstat
except ModuleNotFoundError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pyreadstat"])
    import pyreadstat

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from minisom import MiniSom
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION — ALL VERIFIED AGAINST DHS-7 v2 AND DHS-8 GUIDES
# ============================================================================
RANDOM_SEED   = 42
N_CLUSTERS    = 12
SOM_ROWS      = 30
SOM_COLS      = 20
SOM_EPOCHS    = 5000
SOM_SIGMA     = 3.0       
SOM_LR        = 0.5

np.random.seed(RANDOM_SEED)

DIVISION_NAMES = {
    1: 'Barisal', 2: 'Chittagong', 3: 'Dhaka',   4: 'Khulna',
    5: 'Mymensingh', 6: 'Rajshahi', 7: 'Rangpur', 8: 'Sylhet'
}
EDUCATION_LABELS = {0: 'No Education', 1: 'Primary', 2: 'Secondary', 3: 'Higher'}
WEALTH_LABELS    = {1: 'Poorest', 2: 'Poorer', 3: 'Middle', 4: 'Richer', 5: 'Richest'}


WATER_UNPROTECTED = [32, 42, 43, 96]

# Toilet codes (DHS-7 p.2.22, DHS-8 p.16.5)
TOILET_OPEN_DEF  = [31]           # open defecation / no facility
TOILET_UNIMPROVED = [14, 23, 42, 43, 96]   # unimproved but some facility

# Floor codes (DHS standard recode)
# Natural (earth/sand/dung/palm/bamboo): 10-19
# Rudimentary (rough wood): 20-29
# Finished (parquet/vinyl/ceramic/cement): 30-39
FLOOR_NATURAL_MAX = 19

# 15 analysis variables (corrected)
ANALYSIS_VARS = [
    'v013',        # Age group (5-yr, ordinal 1-7)
    'v025',        # Urban/rural (1=urban, 2=rural)
    'v024',        # Division (1-8)
    'v106',        # Education (0=none..3=higher)
    'v190',        # Wealth quintile (ordinal 1-5)
    'anc_visits',  # ANC visits (m14$1, DHS-8 last-2yr births)
    'bmi',         # BMI (v445/100)
    'parity',      # Children ever born (v201)
    'wealth_score',# Wealth factor score (hv271 continuous) 
    'no_facility', # Open defecation (hv205==31)        
    'water_unprot',# Unprotected water (hv201∈[32,42,43,96])
    'no_elec',     # No electricity (hv206==0)          
    'nat_floor',   # Natural floor (hv213 in 10-19)     
    'v312',        # Contraceptive method (current use)
    'v218',        # Number of living children
]

# Plot styling
plt.rcParams.update({
    'figure.dpi': 300, 'savefig.dpi': 300,
    'font.size': 10, 'font.family': 'sans-serif',
    'axes.labelsize': 11, 'axes.titlesize': 12,
    'xtick.labelsize': 9, 'ytick.labelsize': 9,
    'legend.fontsize': 9,
})

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
def w_mean(series, weights):
    mask = series.notna() & weights.notna() & (weights > 0)
    if mask.sum() == 0:
        return np.nan
    return float(np.average(series[mask], weights=weights[mask]))

def w_pct(bool_series, weights):
    d = float(weights.sum())
    return np.nan if d == 0 else 100.0 * float(weights[bool_series].sum()) / d

def w_pct_val(series, value, weights):
    return w_pct(series == value, weights)

print("=" * 80)
print("BDHS 2022 CORRECTED ANALYSIS — FIGURES & TABLES")
print("Variable codes verified against DHS-7 v2 and DHS-8 guides")
print("=" * 80)

# ============================================================================
# 1. LOAD AND MERGE DATA
# ============================================================================
print("\n[1/12] Loading DHS data files...")
ir, _ = pyreadstat.read_sav("/kaggle/input/bdir81flsav/BDIR81FL.SAV")
hr, _ = pyreadstat.read_sav("/kaggle/input/bdhr81flsav/BDHR81FL.SAV")
ir.columns = ir.columns.str.lower()
hr.columns = hr.columns.str.lower()

ir['hhid'] = ir['v001'].astype(str).str.zfill(3) + ir['v002'].astype(str).str.zfill(3)
hr['hhid'] = hr['hv001'].astype(str).str.zfill(3) + hr['hv002'].astype(str).str.zfill(3)

df = ir.merge(hr, on='hhid', how='left', suffixes=('', '_hh'))
df = df[(df['v012'] >= 15) & (df['v012'] <= 49)].copy()
df['weight']    = df['v005'] / 1_000_000
total_weight    = df['weight'].sum()
df['division_name'] = df['v024'].map(DIVISION_NAMES)
print(f"  Analytical sample: {len(df):,} women aged 15–49")

# ============================================================================
# 2. CREATE CORRECT VARIABLES
# ============================================================================
print("\n[2/12] Creating corrected analysis variables...")


if 'm14$1' in df.columns:
    df['anc_visits'] = df['m14$1'].replace(98, np.nan).clip(0, 20)
elif 'm14_1' in df.columns:
    df['anc_visits'] = df['m14_1'].replace(98, np.nan).clip(0, 20)
else:
    df['anc_visits'] = np.nan
    print("  WARNING: m14 column not found")
nn_anc = df['anc_visits'].notna().sum()
print(f"  ANC: non-missing={nn_anc:,} ({100*nn_anc/len(df):.1f}%) — 83% missing is expected (DHS-8 2-yr window)")


df['bmi'] = df['v445'].where(df['v445'].between(1200, 6000)) / 100 if 'v445' in df.columns else np.nan
print(f"  BMI: non-missing={df['bmi'].notna().sum():,} ({100*df['bmi'].notna().mean():.1f}%) — ~67% missing expected (non-pregnant non-postpartum only)")

# Parity (v201)
df['parity'] = df['v201'] if 'v201' in df.columns else np.nan

# Age (v012)
df['age'] = df['v012'] if 'v012' in df.columns else np.nan

# Education (v106)
df['education_label'] = df['v106'].map(EDUCATION_LABELS) if 'v106' in df.columns else np.nan
df['no_education']    = (df['v106'] == 0).astype(int) if 'v106' in df.columns else np.nan
df['secondary_plus']  = (df['v106'] >= 2).astype(int) if 'v106' in df.columns else np.nan

# TOILET — CORRECTED: hv205 (not hv206)
if 'hv205' in df.columns:
    df['no_facility']    = df['hv205'].isin(TOILET_OPEN_DEF).astype(int)
    df['unimproved_san'] = df['hv205'].isin(TOILET_UNIMPROVED).astype(int)
    df['any_unimproved'] = df['hv205'].isin(TOILET_OPEN_DEF + TOILET_UNIMPROVED).astype(int)
    print(f"  Toilet (hv205): open defecation={df['no_facility'].sum():,} ({100*df['no_facility'].mean():.2f}%), "
          f"unimproved={df['unimproved_san'].sum():,} ({100*df['unimproved_san'].mean():.2f}%)")
else:
    df['no_facility'] = df['unimproved_san'] = df['any_unimproved'] = np.nan
    print("  WARNING: hv205 not found")


if 'hv201' in df.columns:
    df['water_unprot'] = df['hv201'].isin(WATER_UNPROTECTED).astype(int)
    print(f"  Unprotected water (hv201∈[32,42,43,96]): n={df['water_unprot'].sum():,} ({100*df['water_unprot'].mean():.2f}%)")
else:
    df['water_unprot'] = np.nan


if 'hv206' in df.columns:
    df['no_elec']       = (df['hv206'] == 0).astype(int)
    df['has_elec']      = (df['hv206'] == 1).astype(int)
    print(f"  No electricity (hv206==0): n={df['no_elec'].sum():,} ({100*df['no_elec'].mean():.2f}%)")
else:
    df['no_elec'] = df['has_elec'] = np.nan
    print("  WARNING: hv206 not found")

if 'hv213' in df.columns:
    df['nat_floor'] = df['hv213'].between(10, FLOOR_NATURAL_MAX).astype(int)
    print(f"  Natural floor (hv213 in 10-19): n={df['nat_floor'].sum():,} ({100*df['nat_floor'].mean():.2f}%)")
else:
    df['nat_floor'] = np.nan
    print("  WARNING: hv213 not found")


if 'hv271' in df.columns:
    df['wealth_score'] = df['hv271']
    print(f"  Wealth score (hv271 continuous): mean={df['wealth_score'].mean():.0f}, SD={df['wealth_score'].std():.0f}")
elif 'hv270' in df.columns:
    df['wealth_score'] = df['hv270']
    print("  NOTE: hv271 not found, falling back to hv270 (quintile)")
else:
    df['wealth_score'] = np.nan


df['rural']          = (df['v025'] == 2).astype(int) if 'v025' in df.columns else np.nan
df['wealth_quintile'] = df['v190'].map(WEALTH_LABELS) if 'v190' in df.columns else np.nan

# Contraception — v312 (current method; modern = codes 1-13 per DHS-7/8)
# DHS modern methods: pill=1, IUD=2, injections=3, diaphragm=4, condom=5,
# female sterilization=6, male sterilization=7, implants=11, etc.
MODERN_CONTRACEPTIVE_CODES = [1, 2, 3, 4, 5, 6, 7, 11, 13]
if 'v312' in df.columns:
    df['modern_contraception'] = df['v312'].isin(MODERN_CONTRACEPTIVE_CODES).astype(int)
else:
    df['modern_contraception'] = 0

# ============================================================================
# 3. FEATURE MATRIX
# ============================================================================
print("\n[3/12] Building feature matrix...")
avail_vars = [v for v in ANALYSIS_VARS if v in df.columns]
miss_vars  = [v for v in ANALYSIS_VARS if v not in df.columns]
if miss_vars:
    print(f"  WARNING — missing vars: {miss_vars}")

X_raw   = df[avail_vars].copy()
imputer = SimpleImputer(strategy='median')
scaler  = StandardScaler()
X       = scaler.fit_transform(imputer.fit_transform(X_raw))
print(f"  Feature matrix: {X.shape[0]:,} × {X.shape[1]}")
print("  Imputation rates for key variables:")
for v in ['anc_visits', 'bmi', 'v312']:
    if v in df.columns:
        print(f"    {v}: {100*df[v].isna().mean():.1f}% imputed")

# ============================================================================
# 4. TRAIN SOM
# ============================================================================
print(f"\n[4/12] Training SOM ({SOM_ROWS}×{SOM_COLS}, {SOM_EPOCHS} epochs, sigma={SOM_SIGMA}, lr={SOM_LR})...")
np.random.seed(RANDOM_SEED)
try:
    som = MiniSom(SOM_ROWS, SOM_COLS, X.shape[1],
                  sigma=SOM_SIGMA, learning_rate=SOM_LR,
                  neighborhood_function='gaussian', topology='rectangular',
                  random_seed=RANDOM_SEED)
except TypeError:
    som = MiniSom(SOM_ROWS, SOM_COLS, X.shape[1],
                  sigma=SOM_SIGMA, learning_rate=SOM_LR,
                  neighborhood_function='gaussian', topology='rectangular')

som.random_weights_init(X)
try:
    som.train_batch(X, SOM_EPOCHS, verbose=False)
except AttributeError:
    som.train(X, SOM_EPOCHS * len(X))

qe = som.quantization_error(X)
te = som.topographic_error(X)
print(f"  QE={qe:.4f}, TE={te:.4f} ({100*te:.1f}%)")

# ============================================================================
# 5. CLUSTER EXTRACTION — k=8..15 VALIDATION
# ============================================================================
print(f"\n[5/12] Extracting clusters with multi-metric validation (k=8..15)...")
prototypes = som.get_weights().reshape(SOM_ROWS * SOM_COLS, X.shape[1])

print(f"  {'k':>3}  {'Silhouette':>12}  {'Davies-Bouldin':>15}  {'Calinski-Harabasz':>18}")
print("  " + "-" * 55)
val_results = {}
for k in range(8, 16):
    np.random.seed(RANDOM_SEED)
    lbl = KMeans(n_clusters=k, init='k-means++', n_init=10,
                 random_state=RANDOM_SEED).fit_predict(prototypes)
    val_results[k] = {
        'sil': silhouette_score(prototypes, lbl),
        'db' : davies_bouldin_score(prototypes, lbl),
        'ch' : calinski_harabasz_score(prototypes, lbl),
    }
    m = " <-- selected" if k == N_CLUSTERS else ""
    print(f"  {k:>3}  {val_results[k]['sil']:>12.4f}  {val_results[k]['db']:>15.4f}  {val_results[k]['ch']:>18.1f}{m}")

np.random.seed(RANDOM_SEED)
kmeans        = KMeans(n_clusters=N_CLUSTERS, init='k-means++', n_init=10, random_state=RANDOM_SEED)
proto_labels  = kmeans.fit_predict(prototypes)
sil_final     = val_results[N_CLUSTERS]['sil']

assignments = []
for x in X:
    w = som.winner(x)
    assignments.append(int(proto_labels[w[0] * SOM_COLS + w[1]]) + 1)
df['cluster'] = assignments
colors20 = plt.cm.tab20(np.linspace(0, 1, N_CLUSTERS))
print(f"\n  Final silhouette (k={N_CLUSTERS}): {sil_final:.4f}")

# ============================================================================
# 6. CLUSTER PROFILES
# ============================================================================
print("\n[6/12] Building cluster profiles...")
profiles = []
for c in sorted(df['cluster'].unique()):
    cd = df[df['cluster'] == c]
    w  = cd['weight']
    row = {
        'Cluster':           c,
        'N':                 len(cd),
        'Freq_%':            round(100 * w.sum() / total_weight, 1),
        'ANC_mean':          round(w_mean(cd['anc_visits'], w), 2),
        'BMI_mean':          round(w_mean(cd['bmi'], w), 1),
        'Parity_mean':       round(w_mean(cd['parity'], w), 2),
        'Age_mean':          round(w_mean(cd['age'], w), 1) if 'age' in cd else np.nan,
        'NoEd_%':            round(w_pct(cd['no_education'] == 1, w), 1),
        'SecPlus_%':         round(w_pct(cd['secondary_plus'] == 1, w), 1),
        'ModContracept_%':   round(w_pct(cd['modern_contraception'] == 1, w), 1),
        # CORRECTED WASH variables
        'NoFacility_%':      round(w_pct(cd['no_facility'] == 1, w), 2),    # hv205==31
        'UnimpSan_%':        round(w_pct(cd['unimproved_san'] == 1, w), 2), # hv205∈[14,23,42,43,96]
        'UnprotWater_%':     round(w_pct(cd['water_unprot'] == 1, w), 2),
        'NoElec_%':          round(w_pct(cd['no_elec'] == 1, w), 2),       
        'NatFloor_%':        round(w_pct(cd['nat_floor'] == 1, w), 1),      
        'Rural_%':           round(w_pct(cd['rural'] == 1, w), 1),
        'Top_Division':      cd['division_name'].value_counts().idxmax() if 'division_name' in cd.columns and len(cd) > 0 else 'N/A',
    }
    if 'v190' in cd.columns:
        row['Poorest_%'] = round(w_pct_val(cd['v190'], 1, w), 1)
        row['Richest_%'] = round(w_pct_val(cd['v190'], 5, w), 1)
    profiles.append(row)

profile_df = pd.DataFrame(profiles)
profile_df.to_csv('/kaggle/working/cluster_profiles_corrected.csv', index=False)
print("  ✓ Saved: cluster_profiles_corrected.csv")

# ============================================================================
# TABLE 1 — Publication-quality cluster profiles image
# ============================================================================
print("\n  Generating Table 1 image...")
table1_cols = ['Cluster', 'N', 'Freq_%', 'ANC_mean', 'BMI_mean', 'Parity_mean',
               'Age_mean', 'NoEd_%', 'SecPlus_%', 'NoFacility_%', 'UnimpSan_%',
               'UnprotWater_%', 'NoElec_%', 'NatFloor_%', 'Rural_%', 'Top_Division']
t1 = profile_df[table1_cols]

fig, ax = plt.subplots(figsize=(22, 7))
ax.axis('off')
tbl = ax.table(cellText=t1.values, colLabels=t1.columns, cellLoc='center', loc='center')
tbl.auto_set_font_size(False)
tbl.set_fontsize(7.5)
tbl.scale(1, 2.0)
header_color = '#2E5F9E'
for j in range(len(t1.columns)):
    tbl[(0, j)].set_facecolor(header_color)
    tbl[(0, j)].set_text_props(weight='bold', color='white')
for i in range(1, len(t1) + 1):
    for j in range(len(t1.columns)):
        tbl[(i, j)].set_facecolor('#EEF2F8' if i % 2 == 0 else 'white')


wash_cols = [table1_cols.index(c) for c in ['NoFacility_%', 'UnimpSan_%', 'UnprotWater_%', 'NoElec_%', 'NatFloor_%']]
for i in range(1, len(t1) + 1):
    for j in wash_cols:
        tbl[(i, j)].set_facecolor('#FFF3CD' if i % 2 == 0 else '#FFFBF0')

ax.set_title(
    'Table 1: Comprehensive Cluster Profiles —  (Weighted Statistics)\n'
    'Note: WASH variables use correct DHS codes — toilet=hv205, electricity=hv206, floor=hv213',
    fontsize=11, fontweight='bold', pad=12)
plt.tight_layout()
plt.savefig('/kaggle/working/Table1_ClusterProfiles_Corrected.png', dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ Saved: Table1_ClusterProfiles_Corrected.png")

# ============================================================================
# FIGURE 1 — Cluster size distribution (bar + pie)
# ============================================================================
print("\n[7/12] Generating figures...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Figure 1: Cluster Size Distribution', fontsize=14, fontweight='bold')

bars = ax1.bar(profile_df['Cluster'], profile_df['Freq_%'],
               color=colors20, edgecolor='black', linewidth=0.5)
for bar, pct in zip(bars, profile_df['Freq_%']):
    ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
             f'{pct:.1f}%', ha='center', va='bottom', fontsize=8)
ax1.set_xlabel('Cluster'); ax1.set_ylabel('Percentage (%)')
ax1.set_title('(a) Frequency Distribution'); ax1.grid(axis='y', alpha=0.3)
ax1.set_xticks(profile_df['Cluster'])

wedges, texts, autotexts = ax2.pie(
    profile_df['Freq_%'],
    labels=[f'C{i}' for i in profile_df['Cluster']],
    autopct='%1.1f%%', colors=colors20, startangle=90, pctdistance=0.8)
for at in autotexts:
    at.set_fontsize(7)
ax2.set_title('(b) Composition')
plt.tight_layout()
plt.savefig('/kaggle/working/Fig1_ClusterSize.png', dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ Fig1_ClusterSize.png")

# ============================================================================
# FIGURE 2 — Six-panel maternal health indicators
# ============================================================================
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Figure 2: Maternal Health Indicators by Cluster', fontsize=14, fontweight='bold')

# ANC
axes[0, 0].bar(profile_df['Cluster'], profile_df['ANC_mean'], color=colors20, edgecolor='black', lw=0.5)
axes[0, 0].axhline(4, color='red', ls='--', lw=1.5, label='WHO 4+ visits')
axes[0, 0].set_title('(a) Mean ANC Visits'); axes[0, 0].set_ylabel('Visits')
axes[0, 0].legend(fontsize=8); axes[0, 0].grid(axis='y', alpha=0.3)
axes[0, 0].set_xticks(profile_df['Cluster'])

# BMI
axes[0, 1].bar(profile_df['Cluster'], profile_df['BMI_mean'], color=colors20, edgecolor='black', lw=0.5)
axes[0, 1].axhline(18.5, color='orange', ls='--', lw=1, label='Underweight')
axes[0, 1].axhline(25.0, color='red',    ls='--', lw=1, label='Overweight')
axes[0, 1].axhline(30.0, color='darkred',ls='--', lw=1, label='Obese')
axes[0, 1].set_title('(b) Mean BMI'); axes[0, 1].set_ylabel('BMI (kg/m²)')
axes[0, 1].legend(fontsize=7); axes[0, 1].grid(axis='y', alpha=0.3)
axes[0, 1].set_xticks(profile_df['Cluster'])

# Parity
axes[0, 2].bar(profile_df['Cluster'], profile_df['Parity_mean'], color=colors20, edgecolor='black', lw=0.5)
axes[0, 2].axhline(profile_df['Parity_mean'].mean(), color='navy', ls=':', lw=1, label='Sample mean')
axes[0, 2].set_title('(c) Mean Parity'); axes[0, 2].set_ylabel('Children Born')
axes[0, 2].legend(fontsize=8); axes[0, 2].grid(axis='y', alpha=0.3)
axes[0, 2].set_xticks(profile_df['Cluster'])

# Age
axes[1, 0].bar(profile_df['Cluster'], profile_df['Age_mean'], color=colors20, edgecolor='black', lw=0.5)
axes[1, 0].set_title('(d) Mean Age'); axes[1, 0].set_ylabel('Age (years)')
axes[1, 0].grid(axis='y', alpha=0.3); axes[1, 0].set_xticks(profile_df['Cluster'])

# Secondary+ Education
axes[1, 1].bar(profile_df['Cluster'], profile_df['SecPlus_%'], color=colors20, edgecolor='black', lw=0.5)
axes[1, 1].set_title('(e) Secondary+ Education'); axes[1, 1].set_ylabel('Percentage (%)')
axes[1, 1].grid(axis='y', alpha=0.3); axes[1, 1].set_xticks(profile_df['Cluster'])

# Rural Residence
axes[1, 2].bar(profile_df['Cluster'], profile_df['Rural_%'], color=colors20, edgecolor='black', lw=0.5)
axes[1, 2].set_title('(f) Rural Residence'); axes[1, 2].set_ylabel('Percentage (%)')
axes[1, 2].grid(axis='y', alpha=0.3); axes[1, 2].set_xticks(profile_df['Cluster'])

for ax in axes.flat:
    ax.set_xlabel('Cluster')
plt.tight_layout()
plt.savefig('/kaggle/working/Fig2_MaternalHealthIndicators.png', dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ Fig2_MaternalHealthIndicators.png")

# ============================================================================
# FIGURE 3 — WASH indicators (4-panel) 
# ============================================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(
    'Figure 3: WASH Infrastructure Indicators by Cluster\n'
    '(Corrected: toilet=hv205, electricity=hv206, floor=hv213)',
    fontsize=13, fontweight='bold')


axes[0, 0].barh(profile_df['Cluster'], profile_df['NoFacility_%'],
                color=colors20, edgecolor='black', lw=0.5)
axes[0, 0].set_title('(a) Open Defecation / No Toilet Facility\n(hv205==31) [CORRECTED]')
axes[0, 0].set_xlabel('Percentage (%)'); axes[0, 0].set_ylabel('Cluster')
axes[0, 0].invert_yaxis(); axes[0, 0].grid(axis='x', alpha=0.3)

# Unimproved sanitation (hv205∈[14,23,42,43,96])
axes[0, 1].barh(profile_df['Cluster'], profile_df['UnimpSan_%'],
                color=colors20, edgecolor='black', lw=0.5)
axes[0, 1].set_title('(b) Unimproved Sanitation\n(hv205∈[14,23,42,43,96])')
axes[0, 1].set_xlabel('Percentage (%)'); axes[0, 1].set_ylabel('Cluster')
axes[0, 1].invert_yaxis(); axes[0, 1].grid(axis='x', alpha=0.3)

# Unprotected water (hv201∈[32,42,43,96])
axes[1, 0].barh(profile_df['Cluster'], profile_df['UnprotWater_%'],
                color=colors20, edgecolor='black', lw=0.5)
axes[1, 0].set_title('(c) Unprotected Water\n(hv201∈[32,42,43,96]; 43=surface water, not tanker)')
axes[1, 0].set_xlabel('Percentage (%)'); axes[1, 0].set_ylabel('Cluster')
axes[1, 0].invert_yaxis(); axes[1, 0].grid(axis='x', alpha=0.3)


axes[1, 1].barh(profile_df['Cluster'], profile_df['NoElec_%'],
                color=colors20, edgecolor='black', lw=0.5)
axes[1, 1].set_title('(d) No Electricity\n(hv206==0) [CORRECTED]')
axes[1, 1].set_xlabel('Percentage (%)'); axes[1, 1].set_ylabel('Cluster')
axes[1, 1].invert_yaxis(); axes[1, 1].grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('/kaggle/working/Fig3_WASH_Indicators.png', dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ Fig3_WASH_Indicators.png")

# ============================================================================
# FIGURE 4 — WASH heatmap 
# ============================================================================
wash_data = profile_df.set_index('Cluster')[['NoFacility_%', 'UnimpSan_%', 'UnprotWater_%',
                                              'NoElec_%', 'NatFloor_%']].T
wash_data.index = ['Open Defecation\n(hv205=31)', 'Unimproved\nSanitation\n(hv205∈[14,23,42,43,96])',
                   'Unprotected\nWater', 'No Electricity\n(hv206=0)', 'Natural Floor\n(hv213=10-19)']

fig, ax = plt.subplots(figsize=(14, 6))
sns.heatmap(wash_data, annot=True, fmt='.1f', cmap='YlOrRd',
            cbar_kws={'label': 'Percentage (%)'}, linewidths=0.5, ax=ax)
ax.set_title(
    'Figure 4: WASH Indicators Heatmap by Cluster\n'
    '(Correct variables: hv205=toilet, hv206=electricity, hv213=floor)',
    fontsize=12, fontweight='bold')
ax.set_xlabel('Cluster'); ax.set_ylabel('WASH Indicator')
plt.tight_layout()
plt.savefig('/kaggle/working/Fig4_WASH_Heatmap.png', dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ Fig4_WASH_Heatmap.png")

# ============================================================================
# FIGURE 5 — Geographic distribution (stacked bar)
# ============================================================================
if 'division_name' in df.columns:
    div_order   = [DIVISION_NAMES[i] for i in sorted(DIVISION_NAMES)]
    div_crosstab = (pd.crosstab(df['division_name'], df['cluster'],
                                values=df['weight'], aggfunc='sum',
                                normalize='columns') * 100)
    div_crosstab = div_crosstab.reindex([d for d in div_order if d in div_crosstab.index])
    div_crosstab.to_csv('/kaggle/working/division_distribution_corrected.csv')

    fig, ax = plt.subplots(figsize=(14, 8))
    div_crosstab.T.plot(kind='bar', stacked=True, ax=ax, colormap='tab20')
    ax.set_title('Figure 5: Geographic Distribution by Cluster', fontsize=14, fontweight='bold')
    ax.set_xlabel('Cluster'); ax.set_ylabel('Percentage (%)')
    ax.set_xticklabels([f'C{i}' for i in range(1, N_CLUSTERS + 1)], rotation=0)
    ax.legend(title='Division', bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('/kaggle/working/Fig5_DivisionDistribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Fig5_DivisionDistribution.png")

    # Division heatmap
    fig, ax = plt.subplots(figsize=(13, 6))
    sns.heatmap(div_crosstab, annot=True, fmt='.1f', cmap='YlGnBu',
                cbar_kws={'label': 'Percentage (%)'}, linewidths=0.5, ax=ax)
    ax.set_title('Figure 6: Division–Cluster Distribution Heatmap', fontsize=12, fontweight='bold')
    ax.set_xlabel('Cluster'); ax.set_ylabel('Division')
    plt.tight_layout()
    plt.savefig('/kaggle/working/Fig6_DivisionHeatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Fig6_DivisionHeatmap.png")

# ============================================================================
# FIGURE 7 — Wealth quintile distribution
# ============================================================================
if 'wealth_quintile' in df.columns:
    wealth_order   = ['Poorest', 'Poorer', 'Middle', 'Richer', 'Richest']
    wealth_crosstab = (pd.crosstab(df['wealth_quintile'], df['cluster'],
                                   values=df['weight'], aggfunc='sum',
                                   normalize='columns') * 100)
    wealth_crosstab = wealth_crosstab.reindex(wealth_order)
    wealth_crosstab.to_csv('/kaggle/working/wealth_distribution_corrected.csv')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle('Figure 7: Wealth Quintile Distribution by Cluster', fontsize=14, fontweight='bold')

    wealth_crosstab.T.plot(kind='bar', stacked=True, ax=ax1,
                           color=['#d73027', '#fc8d59', '#fee090', '#91bfdb', '#4575b4'])
    ax1.set_title('(a) Stacked Bar Chart'); ax1.set_xlabel('Cluster'); ax1.set_ylabel('Percentage (%)')
    ax1.set_xticklabels([f'C{i}' for i in range(1, N_CLUSTERS + 1)], rotation=0)
    ax1.legend(title='Wealth Quintile', bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(axis='y', alpha=0.3)

    sns.heatmap(wealth_crosstab, annot=True, fmt='.1f', cmap='RdYlGn_r',
                cbar_kws={'label': '%'}, linewidths=0.5, ax=ax2)
    ax2.set_title('(b) Heatmap'); ax2.set_xlabel('Cluster'); ax2.set_ylabel('Wealth Quintile')
    plt.tight_layout()
    plt.savefig('/kaggle/working/Fig7_WealthDistribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Fig7_WealthDistribution.png")

# ============================================================================
# FIGURE 8 — Education distribution
# ============================================================================
if 'education_label' in df.columns:
    educ_order   = ['No Education', 'Primary', 'Secondary', 'Higher']
    educ_crosstab = (pd.crosstab(df['education_label'], df['cluster'],
                                 values=df['weight'], aggfunc='sum',
                                 normalize='columns') * 100)
    educ_crosstab = educ_crosstab.reindex(educ_order)
    educ_crosstab.to_csv('/kaggle/working/education_distribution_corrected.csv')

    fig, ax = plt.subplots(figsize=(14, 7))
    educ_crosstab.T.plot(kind='bar', stacked=True, ax=ax,
                         color=['#d73027', '#fc8d59', '#91bfdb', '#4575b4'])
    ax.set_title('Figure 8: Education Level Distribution by Cluster', fontsize=14, fontweight='bold')
    ax.set_xlabel('Cluster'); ax.set_ylabel('Percentage (%)')
    ax.set_xticklabels([f'C{i}' for i in range(1, N_CLUSTERS + 1)], rotation=0)
    ax.legend(title='Education Level', bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('/kaggle/working/Fig8_EducationDistribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    educ_crosstab.to_csv('/kaggle/working/education_distribution_corrected.csv')
    print("  ✓ Fig8_EducationDistribution.png")

# ============================================================================
# FIGURE 9 — Comprehensive standardised heatmap
# ============================================================================
comp_vars = ['ANC_mean', 'BMI_mean', 'Parity_mean', 'Age_mean',
             'SecPlus_%', 'ModContracept_%', 'NoFacility_%',
             'UnimpSan_%', 'UnprotWater_%', 'NoElec_%', 'NatFloor_%', 'Rural_%']
comp_data = profile_df[['Cluster'] + comp_vars].set_index('Cluster')
comp_z    = (comp_data - comp_data.mean()) / comp_data.std()

row_labels = ['ANC Visits', 'BMI', 'Parity', 'Age',
              'Secondary+ Educ.', 'Modern Contracept.',
              'Open Defecation\n(hv205=31)',
              'Unimproved\nSanitation',
              'Unprotected Water',
              'No Electricity\n(hv206=0)',
              'Natural Floor\n(hv213)',
              'Rural Residence']

fig, ax = plt.subplots(figsize=(14, 9))
im = sns.heatmap(comp_z.T, cmap='RdYlGn', center=0, annot=True, fmt='.2f',
                 cbar_kws={'label': 'Z-Score'}, linewidths=0.5, ax=ax,
                 yticklabels=row_labels)
ax.set_title(
    'Figure 9: Comprehensive Cluster Comparison (Standardized)\n'
    'WASH variables use corrected DHS codes',
    fontsize=12, fontweight='bold')
ax.set_xlabel('Cluster'); ax.set_ylabel('Indicator')
plt.tight_layout()
plt.savefig('/kaggle/working/Fig9_ComprehensiveHeatmap.png', dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ Fig9_ComprehensiveHeatmap.png")

# ============================================================================
# FIGURE 10 — Cluster validation: multi-metric across k values
# ============================================================================
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Figure 10: Cluster Validation Metrics (k = 8 to 15)', fontsize=14, fontweight='bold')

k_vals = list(val_results.keys())
sils   = [val_results[k]['sil'] for k in k_vals]
dbs    = [val_results[k]['db']  for k in k_vals]
chs    = [val_results[k]['ch']  for k in k_vals]

axes[0].plot(k_vals, sils, 'bo-', lw=2)
axes[0].axvline(N_CLUSTERS, color='red', ls='--', label=f'Selected k={N_CLUSTERS}')
axes[0].set_title('Silhouette Score\n(higher = better)')
axes[0].set_xlabel('k'); axes[0].set_ylabel('Score')
axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(k_vals, dbs, 'gs-', lw=2)
axes[1].axvline(N_CLUSTERS, color='red', ls='--', label=f'Selected k={N_CLUSTERS}')
axes[1].set_title('Davies–Bouldin Index\n(lower = better)')
axes[1].set_xlabel('k'); axes[1].set_ylabel('Score')
axes[1].legend(); axes[1].grid(alpha=0.3)

axes[2].plot(k_vals, chs, 'r^-', lw=2)
axes[2].axvline(N_CLUSTERS, color='red', ls='--', label=f'Selected k={N_CLUSTERS}')
axes[2].set_title('Calinski–Harabasz Score\n(higher = better)')
axes[2].set_xlabel('k'); axes[2].set_ylabel('Score')
axes[2].legend(); axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('/kaggle/working/Fig10_ValidationMetrics.png', dpi=300, bbox_inches='tight')
plt.close()
print("  ✓ Fig10_ValidationMetrics.png")

# ============================================================================
# FIGURE 11 — ANC distribution by division (box plots)
# ============================================================================
if 'division_name' in df.columns:
    div_order_plot = [DIVISION_NAMES[i] for i in sorted(DIVISION_NAMES)]
    valid_divs = [d for d in div_order_plot if d in df['division_name'].unique()]
    fig, ax = plt.subplots(figsize=(14, 6))
    data_by_div = [df.loc[df['division_name'] == d, 'anc_visits'].dropna().values for d in valid_divs]
    bp = ax.boxplot(data_by_div, labels=valid_divs, patch_artist=True, notch=False)
    div_colors = plt.cm.Set2(np.linspace(0, 1, len(valid_divs)))
    for patch, col in zip(bp['boxes'], div_colors):
        patch.set_facecolor(col)
    ax.axhline(4, color='red', ls='--', lw=1.5, label='WHO 4+ visits')
    ax.set_title('Figure 11: ANC Visits Distribution by Division', fontsize=13, fontweight='bold')
    ax.set_xlabel('Division'); ax.set_ylabel('ANC Visits')
    ax.legend(); ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('/kaggle/working/Fig11_ANC_by_Division.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Fig11_ANC_by_Division.png")

# ============================================================================
# DIVISION SUMMARY TABLE
# ============================================================================
div_summary_rows = []
for div in [DIVISION_NAMES[i] for i in sorted(DIVISION_NAMES)]:
    cd = df[df['division_name'] == div] if 'division_name' in df.columns else pd.DataFrame()
    if len(cd) == 0:
        continue
    w = cd['weight']
    div_summary_rows.append({
        'Division':       div,
        'N':              len(cd),
        'ANC_mean':       round(w_mean(cd['anc_visits'], w), 2),
        'BMI_mean':       round(w_mean(cd['bmi'], w), 1),
        'Parity_mean':    round(w_mean(cd['parity'], w), 2),
        'OpenDefec_%':    round(w_pct(cd['no_facility'] == 1, w), 2),
        'UnimpSan_%':     round(w_pct(cd['unimproved_san'] == 1, w), 2),
        'UnprotWater_%':  round(w_pct(cd['water_unprot'] == 1, w), 2),
        'NoElec_%':       round(w_pct(cd['no_elec'] == 1, w), 2),
        'NatFloor_%':     round(w_pct(cd['nat_floor'] == 1, w), 1),
        'Rural_%':        round(w_pct(cd['rural'] == 1, w), 1),
    })
div_summary_df = pd.DataFrame(div_summary_rows)
div_summary_df.to_csv('/kaggle/working/division_summary_corrected.csv', index=False)
print("\n  ✓ Saved: division_summary_corrected.csv")

# ============================================================================
# CLUSTER ASSIGNMENTS
# ============================================================================
df[['hhid', 'cluster', 'weight', 'division_name']].to_csv(
    '/kaggle/working/cluster_assignments_corrected.csv', index=False)
print("  ✓ Saved: cluster_assignments_corrected.csv")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "=" * 80)
print("✅ CORRECTED ANALYSIS COMPLETE")
print("=" * 80)
print(f"  Sample:             {len(df):,} women aged 15–49")
print(f"  SOM grid:           {SOM_ROWS}×{SOM_COLS}, sigma={SOM_SIGMA}, lr={SOM_LR}")
print(f"  Epochs:             {SOM_EPOCHS}")
print(f"  Features:           {X.shape[1]}")
print(f"  QE:                 {qe:.4f}")
print(f"  TE:                 {te:.4f} ({100*te:.1f}%)")
print(f"  Silhouette (k=12):  {sil_final:.4f}")
print()
print("  VARIABLE CORRECTIONS APPLIED:")
print("  [TOILET]  hv205==31 (open defecation)  ← was hv206==0 (electricity)")
print("  [ELEC]    hv206==0  (no electricity)   ← was hv246 (livestock)")
print("  [FLOOR]   hv213∈10-19 (natural floor)  ← was hv244 (agricultural land)")
print("  [WEALTH]  hv271 (continuous score)     ← was hv270 (quintile category)")
print("  [WATER]   code 43 = surface water, NOT tanker truck; tanker=61/62=IMPROVED")
print("  [ANC]     83% missingness correct (DHS-8 2-yr birth window)")
print()
print("  📄 CSV FILES:")
for f_name in ['cluster_profiles_corrected.csv', 'cluster_assignments_corrected.csv',
               'division_distribution_corrected.csv', 'wealth_distribution_corrected.csv',
               'education_distribution_corrected.csv', 'division_summary_corrected.csv']:
    print(f"    {f_name}")
print()
print("  📊 FIGURES:")
for fig_name in [
    'Table1_ClusterProfiles_Corrected.png',
    'Fig1_ClusterSize.png',
    'Fig2_MaternalHealthIndicators.png',
    'Fig3_WASH_Indicators.png     ← corrected hv205/hv206/hv213',
    'Fig4_WASH_Heatmap.png        ← corrected labels',
    'Fig5_DivisionDistribution.png',
    'Fig6_DivisionHeatmap.png',
    'Fig7_WealthDistribution.png',
    'Fig8_EducationDistribution.png',
    'Fig9_ComprehensiveHeatmap.png← corrected WASH rows',
    'Fig10_ValidationMetrics.png  ← 3 metrics: sil/DB/CH',
    'Fig11_ANC_by_Division.png',
]:
    print(f"    {fig_name}")
print("=" * 80)

print("\n  CLUSTER PROFILES SUMMARY:")
print(profile_df[['Cluster', 'N', 'Freq_%', 'ANC_mean', 'BMI_mean',
                  'NoFacility_%', 'UnimpSan_%', 'NoElec_%', 'NatFloor_%',
                  'Rural_%', 'Top_Division']].to_string(index=False))
print("=" * 80)