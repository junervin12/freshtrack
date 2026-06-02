# FreshTrack reproducible modeling pipeline
# Exported from the cleaned notebook for code review.


# %% Cell 1
# =========================================================
# 0. Colab setup and optional package installation
# =========================================================
# Run this cell first. It installs packages that may be missing in Colab.
# Runtime recommendation: Runtime > Change runtime type > T4 GPU.

import sys, subprocess, pkgutil, os, json, warnings, platform, textwrap, shutil, glob, math, time
from pathlib import Path

warnings.filterwarnings('ignore')

def pip_install_if_missing(package_name, import_name=None, version_spec=''):
    import_name = import_name or package_name
    if pkgutil.find_loader(import_name) is None:
        print(f'Installing {package_name}{version_spec} ...')
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', f'{package_name}{version_spec}'])
    else:
        print(f'{package_name} already available.')

# Core packages usually exist, but these may not.
for pkg, imp, spec in [
    ('xgboost', 'xgboost', ''),
    ('lightgbm', 'lightgbm', ''),
    ('catboost', 'catboost', ''),
    ('shap', 'shap', ''),
    ('openpyxl', 'openpyxl', ''),
]:
    try:
        pip_install_if_missing(pkg, imp, spec)
    except Exception as e:
        print(f'WARNING: could not install {pkg}: {e}')

# %% Cell 2
# =========================================================
# 1. Imports, GPU/CUDA detection, and reproducibility
# =========================================================
import os, sys, json, warnings, platform, subprocess, shutil, glob, math, random
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats
from scipy.signal import savgol_filter, medfilt
from sklearn.model_selection import train_test_split, GroupKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score,
    matthews_corrcoef, cohen_kappa_score, confusion_matrix, classification_report,
    roc_auc_score, roc_curve, auc
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
import joblib

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception as e:
    HAS_XGB = False
    print('XGBoost unavailable:', e)

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except Exception as e:
    HAS_LGBM = False
    print('LightGBM unavailable:', e)

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except Exception as e:
    HAS_CATBOOST = False
    print('CatBoost unavailable:', e)

try:
    import shap
    HAS_SHAP = True
except Exception as e:
    HAS_SHAP = False
    print('SHAP unavailable:', e)

try:
    import torch
    TORCH_AVAILABLE = True
    CUDA_AVAILABLE = bool(torch.cuda.is_available())
    GPU_NAME = torch.cuda.get_device_name(0) if CUDA_AVAILABLE else None
except Exception:
    TORCH_AVAILABLE = False
    CUDA_AVAILABLE = False
    GPU_NAME = None

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
random.seed(RANDOM_STATE)

try:
    nvidia_smi = subprocess.check_output(['nvidia-smi'], text=True)
except Exception:
    nvidia_smi = 'nvidia-smi not available.'

ENV_INFO = {
    'timestamp': datetime.now().isoformat(),
    'python': sys.version,
    'platform': platform.platform(),
    'torch_available': TORCH_AVAILABLE,
    'cuda_available': CUDA_AVAILABLE,
    'gpu_name': GPU_NAME,
    'nvidia_smi_head': nvidia_smi[:3000],
}
ENV_INFO

# %% Cell 3
# =========================================================
# 3. Configuration
# =========================================================
CONFIG = {
    'dataset_source': 'Mendeley Data: Electronic Nose Dataset for Beef Quality Monitoring under Uncontrolled Ambient Conditions',
    'dataset_url': 'https://data.mendeley.com/datasets/mwmhh766fc/2',
    'paper_safe_primary_protocol': 'class_time_blocked',
    'label_column_candidates': ['class', 'Class', 'quality', 'Quality', 'label', 'Label'],
    'time_column_candidates': ['minute', 'time', 'Time', 'timestamp', 'Timestamp'],
    'sensor_prefixes': ['MQ'],
    'environment_columns_candidates': ['Humidity', 'humidity', 'Temperature', 'temperature'],
    'window_sizes': [5, 10, 15, 30, 60],
    'smoothing_method': 'savgol',     # options: savgol, rolling, median, none
    'savgol_window': 9,
    'savgol_polyorder': 2,
    'train_ratio': 0.70,
    'val_ratio': 0.15,
    'test_ratio': 0.15,
    'random_state': RANDOM_STATE,
    'final_revision_notes': 'Adds SimpleImputer, NaN/inf handling, robust SHAP, CatBoost stabilization, and optimized ZIP export.',
    'class_mapping_original_to_dashboard': {
        'excellent': 'Fresh',
        'good': 'Acceptable',
        'acceptable': 'Warning',
        'spoiled': 'Spoiled'
    },
    'smart_packaging_recommendations': {
        'Fresh': {'risk_level': 'Low', 'recommendation': 'Produk dalam kondisi sangat baik. Lanjutkan penyimpanan dan distribusi normal.'},
        'Acceptable': {'risk_level': 'Low-Medium', 'recommendation': 'Produk masih layak. Prioritaskan distribusi dalam waktu dekat.'},
        'Warning': {'risk_level': 'Medium', 'recommendation': 'Kualitas mulai menurun. Percepat penjualan, distribusi, atau konsumsi.'},
        'Spoiled': {'risk_level': 'High', 'recommendation': 'Produk tidak layak. Hentikan distribusi dan lakukan tindakan keamanan pangan.'}
    }
}

with open(PROJECT_DIR / 'research_config.json', 'w') as f:
    json.dump(CONFIG, f, indent=2)

CONFIG

# %% Cell 4
# =========================================================
# 4. Load dataset from Google Drive or upload manually
# =========================================================
# Place the CSV file from Mendeley in:
#   MyDrive/project_e_nose_food_quality_q1_revised/data/raw/
# If no CSV is found, this cell will ask for manual upload in Colab.

csv_files = sorted(list(RAW_DIR.glob('*.csv')))

# Also support files uploaded to Colab session root.
if not csv_files:
    session_csvs = sorted([Path(p) for p in glob.glob('/content/*.csv')]) if IN_COLAB else []
    if session_csvs:
        for p in session_csvs:
            target = RAW_DIR / p.name
            shutil.copy2(p, target)
        csv_files = sorted(list(RAW_DIR.glob('*.csv')))

if not csv_files and IN_COLAB:
    print('No CSV found in Google Drive raw folder. Please upload the Mendeley dataset CSV now.')
    from google.colab import files
    uploaded = files.upload()
    for name, data in uploaded.items():
        if name.lower().endswith('.csv'):
            target = RAW_DIR / name
            with open(target, 'wb') as f:
                f.write(data)
            print('Saved:', target)
    csv_files = sorted(list(RAW_DIR.glob('*.csv')))

if not csv_files:
    raise FileNotFoundError(f'No CSV dataset found. Put the Mendeley CSV file into: {RAW_DIR}')

DATASET_PATH = csv_files[0]
print('Using dataset:', DATASET_PATH)

df_raw = pd.read_csv(DATASET_PATH)
print('Raw shape:', df_raw.shape)
display(df_raw.head())
print(df_raw.dtypes)

# %% Cell 5
# =========================================================
# 5. Automatic column detection and label mapping
# =========================================================
def first_existing(columns, candidates):
    for c in candidates:
        if c in columns:
            return c
    return None

label_col = first_existing(df_raw.columns, CONFIG['label_column_candidates'])
time_col = first_existing(df_raw.columns, CONFIG['time_column_candidates'])
if label_col is None:
    raise ValueError(f'Could not detect label column. Available columns: {list(df_raw.columns)}')
if time_col is None:
    raise ValueError(f'Could not detect time column. Available columns: {list(df_raw.columns)}')

sensor_cols = [c for c in df_raw.columns if any(str(c).startswith(pref) for pref in CONFIG['sensor_prefixes'])]
env_cols = [c for c in df_raw.columns if c in CONFIG['environment_columns_candidates']]
# Include TVC as metadata/optional target, not as model input to avoid biological-label leakage.
metadata_cols = [c for c in ['TVC', 'tvc'] if c in df_raw.columns]

print('Detected time column:', time_col)
print('Detected label column:', label_col)
print('Detected sensor columns:', sensor_cols)
print('Detected environmental columns:', env_cols)
print('Metadata/optional biological columns excluded from model input:', metadata_cols)

if len(sensor_cols) < 3:
    raise ValueError('Too few sensor columns detected. Please check dataset format.')

# Normalize labels
original_labels = sorted(df_raw[label_col].astype(str).str.strip().str.lower().unique().tolist())
print('Original labels:', original_labels)

mapping = {k.lower(): v for k, v in CONFIG['class_mapping_original_to_dashboard'].items()}
missing_map = [x for x in original_labels if x not in mapping]
if missing_map:
    print('WARNING: labels not in mapping. They will keep title-cased original label:', missing_map)

# Clean dataframe
cols_keep = [time_col, label_col] + metadata_cols + sensor_cols + env_cols
df = df_raw[cols_keep].copy()
df[label_col] = df[label_col].astype(str).str.strip().str.lower()
df['dashboard_status'] = df[label_col].map(mapping).fillna(df[label_col].str.title())

# Make numeric columns numeric
numeric_cols = [time_col] + metadata_cols + sensor_cols + env_cols
for c in numeric_cols:
    df[c] = pd.to_numeric(df[c], errors='coerce')

# Remove impossible rows and duplicates
before = len(df)
df = df.dropna(subset=[time_col, label_col] + sensor_cols + env_cols).drop_duplicates().sort_values(time_col).reset_index(drop=True)
after = len(df)
print(f'Rows before cleaning: {before:,}; after cleaning: {after:,}; removed: {before-after:,}')

display(df.head())
display(df[[label_col, 'dashboard_status']].value_counts().rename('count').reset_index())

# %% Cell 6
# =========================================================
# 6. Exploratory data analysis and save paper tables/figures
# =========================================================
def save_table(df_table, name):
    csv_path = TABLES_DIR / f'{name}.csv'
    xlsx_path = TABLES_DIR / f'{name}.xlsx'
    df_table.to_csv(csv_path, index=False)
    try:
        df_table.to_excel(xlsx_path, index=False)
    except Exception as e:
        print(f'Could not save XLSX for {name}:', e)
    return csv_path

def save_fig(name, dpi=300):
    path = FIGURES_DIR / f'{name}.png'
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.show()
    print('Saved:', path)
    return path

# Tables
save_table(pd.DataFrame({'column': df.columns, 'dtype': [str(df[c].dtype) for c in df.columns]}), 'table_01_column_dictionary')
missing_tbl = df.isna().sum().rename('missing_count').reset_index().rename(columns={'index':'column'})
missing_tbl['missing_pct'] = missing_tbl['missing_count'] / len(df) * 100
save_table(missing_tbl, 'table_02_missing_values')

class_dist = df['dashboard_status'].value_counts().rename_axis('dashboard_status').reset_index(name='count')
class_dist['percentage'] = class_dist['count'] / class_dist['count'].sum() * 100
save_table(class_dist, 'table_03_dashboard_class_distribution')

original_dist = df[label_col].value_counts().rename_axis('original_label').reset_index(name='count')
original_dist['percentage'] = original_dist['count'] / original_dist['count'].sum() * 100
save_table(original_dist, 'table_04_original_class_distribution')

stats_tbl = df[sensor_cols + env_cols].describe().T.reset_index().rename(columns={'index':'feature'})
save_table(stats_tbl, 'table_05_sensor_environment_descriptive_statistics')

# Figures
plt.figure(figsize=(7,4))
plt.bar(class_dist['dashboard_status'], class_dist['count'])
plt.title('Dashboard Class Distribution')
plt.xlabel('Class')
plt.ylabel('Count')
save_fig('figure_01_dashboard_class_distribution')

plt.figure(figsize=(12,6))
for c in sensor_cols[:10]:
    plt.plot(df[time_col], df[c], linewidth=0.8, label=c)
plt.title('Raw MOS Sensor Responses over Storage Time')
plt.xlabel('Time / minute')
plt.ylabel('Sensor response')
plt.legend(ncol=5, fontsize=8)
save_fig('figure_02_raw_sensor_timeseries')

plt.figure(figsize=(12,5))
for c in env_cols:
    plt.plot(df[time_col], df[c], linewidth=1.0, label=c)
plt.title('Temperature and Humidity over Storage Time')
plt.xlabel('Time / minute')
plt.ylabel('Environmental value')
plt.legend()
save_fig('figure_03_environment_timeseries')

corr = df[sensor_cols + env_cols].corr(method='spearman')
save_table(corr.reset_index().rename(columns={'index':'feature'}), 'table_06_spearman_correlation_matrix')
plt.figure(figsize=(10,8))
plt.imshow(corr, aspect='auto')
plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
plt.yticks(range(len(corr.index)), corr.index)
plt.colorbar(label='Spearman correlation')
plt.title('Spearman Correlation Heatmap')
save_fig('figure_04_spearman_correlation_heatmap')

# %% Cell 7
# =========================================================
# 7. Signal smoothing without using future test information labels
# =========================================================
# Smoothing is applied chronologically per sensor. It is unsupervised and only uses neighboring signal values.
# To reduce over-smoothing near class transitions, window length is kept small and odd.

df_signal = df.copy()
input_signal_cols = sensor_cols + env_cols
smooth_cols = []

for col in input_signal_cols:
    new_col = f'{col}_smooth'
    x = df_signal[col].astype(float).values
    method = CONFIG['smoothing_method']
    if method == 'savgol' and len(x) >= CONFIG['savgol_window']:
        w = CONFIG['savgol_window']
        if w % 2 == 0:
            w += 1
        if w >= len(x):
            w = len(x) - 1 if (len(x)-1) % 2 == 1 else len(x)-2
        if w >= 3:
            df_signal[new_col] = savgol_filter(x, window_length=w, polyorder=min(CONFIG['savgol_polyorder'], w-1), mode='interp')
        else:
            df_signal[new_col] = x
    elif method == 'rolling':
        df_signal[new_col] = pd.Series(x).rolling(window=5, min_periods=1, center=False).mean().values
    elif method == 'median':
        k = 5 if len(x) >= 5 else 3
        df_signal[new_col] = medfilt(x, kernel_size=k)
    else:
        df_signal[new_col] = x
    smooth_cols.append(new_col)

# Save smoothed signal data
signal_path = PROCESSED_DIR / 'cleaned_smoothed_signal_data.csv'
df_signal.to_csv(signal_path, index=False)
print('Saved smoothed signal data:', signal_path)

plt.figure(figsize=(12,5))
for c in smooth_cols[:10]:
    plt.plot(df_signal[time_col], df_signal[c], linewidth=0.9, label=c.replace('_smooth',''))
plt.title('Smoothed MOS Sensor Responses')
plt.xlabel('Time / minute')
plt.ylabel('Smoothed response')
plt.legend(ncol=5, fontsize=8)
save_fig('figure_05_smoothed_sensor_timeseries')

# %% Cell 8
# =========================================================
# 8. Non-overlapping time-window feature extraction
# =========================================================
def safe_slope(y):
    y = np.asarray(y, dtype=float)
    if len(y) < 2 or np.all(np.isnan(y)):
        return 0.0
    x = np.arange(len(y), dtype=float)
    try:
        return float(np.polyfit(x, y, 1)[0])
    except Exception:
        return 0.0

def safe_skew(y):
    y = np.asarray(y, dtype=float)
    if len(y) < 3 or np.nanstd(y) == 0:
        return 0.0
    return float(stats.skew(y, nan_policy='omit'))

def safe_kurtosis(y):
    y = np.asarray(y, dtype=float)
    if len(y) < 4 or np.nanstd(y) == 0:
        return 0.0
    return float(stats.kurtosis(y, nan_policy='omit'))

def extract_window_features(data, signal_columns, label_column='dashboard_status', time_column=None, window_size=10, step_size=None, label_strategy='last'):
    if step_size is None:
        step_size = window_size  # non-overlapping by default
    rows = []
    n = len(data)
    for start in range(0, n - window_size + 1, step_size):
        win = data.iloc[start:start+window_size]
        row = {
            'window_id': len(rows),
            'start_index': int(start),
            'end_index': int(start + window_size - 1),
            'window_size': int(window_size),
        }
        if time_column:
            row['start_time'] = float(win[time_column].iloc[0])
            row['end_time'] = float(win[time_column].iloc[-1])
            row['duration'] = row['end_time'] - row['start_time']
        labels = win[label_column].astype(str).values
        if label_strategy == 'last':
            row['label'] = labels[-1]
        elif label_strategy == 'mode':
            row['label'] = pd.Series(labels).mode().iloc[0]
        else:
            row['label'] = labels[-1]
        # Keep original labels for audit
        row['original_label_last'] = str(win[label_col].iloc[-1])
        row['transition_window'] = int(len(set(labels)) > 1)
        for col in signal_columns:
            y = win[col].astype(float).values
            row[f'{col}_mean'] = float(np.nanmean(y))
            row[f'{col}_median'] = float(np.nanmedian(y))
            row[f'{col}_std'] = float(np.nanstd(y, ddof=0))
            row[f'{col}_min'] = float(np.nanmin(y))
            row[f'{col}_max'] = float(np.nanmax(y))
            row[f'{col}_range'] = float(np.nanmax(y) - np.nanmin(y))
            row[f'{col}_slope'] = safe_slope(y)
            row[f'{col}_auc'] = float(np.trapz(y))
            row[f'{col}_energy'] = float(np.nansum(y ** 2))
            row[f'{col}_skew'] = safe_skew(y)
            row[f'{col}_kurtosis'] = safe_kurtosis(y)
            row[f'{col}_first'] = float(y[0])
            row[f'{col}_last'] = float(y[-1])
            row[f'{col}_delta'] = float(y[-1] - y[0])
        rows.append(row)
    return pd.DataFrame(rows)

# Use smoothed sensor/environment columns as the main model input.
FEATURE_SIGNAL_COLS = smooth_cols
all_window_datasets = {}
window_summary_rows = []

for w in CONFIG['window_sizes']:
    wf = extract_window_features(df_signal, FEATURE_SIGNAL_COLS, label_column='dashboard_status', time_column=time_col, window_size=w, step_size=w, label_strategy='last')
    # Remove transition windows from primary model training to avoid ambiguous labels near quality boundaries.
    wf_primary = wf[wf['transition_window'] == 0].reset_index(drop=True)
    all_window_datasets[w] = wf_primary
    wf.to_csv(PROCESSED_DIR / f'window_features_{w}min_all.csv', index=False)
    wf_primary.to_csv(PROCESSED_DIR / f'window_features_{w}min_nonoverlap_clean.csv', index=False)
    counts = wf_primary['label'].value_counts().to_dict() if len(wf_primary) else {}
    window_summary_rows.append({
        'window_size': w,
        'all_windows': len(wf),
        'transition_windows_removed': int(wf['transition_window'].sum()) if len(wf) else 0,
        'clean_windows': len(wf_primary),
        **{f'class_{k}': v for k, v in counts.items()}
    })

window_summary = pd.DataFrame(window_summary_rows)
save_table(window_summary, 'table_07_window_extraction_summary')
display(window_summary)

plt.figure(figsize=(8,4))
plt.bar(window_summary['window_size'].astype(str), window_summary['clean_windows'])
plt.xlabel('Window size')
plt.ylabel('Number of non-overlapping clean windows')
plt.title('Available Clean Non-overlapping Windows')
save_fig('figure_06_clean_windows_by_window_size')

# %% Cell 9
# =========================================================
# 9. Leakage-aware split protocols
# =========================================================
def class_time_blocked_split(dfw, label_col='label', train_ratio=0.70, val_ratio=0.15, test_ratio=0.15):
    """Split each class chronologically into train/val/test blocks.
    This avoids random row-level leakage while preserving all classes when possible.
    """
    train_idx, val_idx, test_idx = [], [], []
    for lab, part in dfw.sort_values('end_time').groupby(label_col, sort=False):
        idx = part.index.to_list()
        n = len(idx)
        if n < 3:
            train_idx += idx
            continue
        n_train = max(1, int(np.floor(n * train_ratio)))
        n_val = max(1, int(np.floor(n * val_ratio))) if n >= 5 else 0
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1 if n >= 3 else 0
        train_idx += idx[:n_train]
        val_idx += idx[n_train:n_train+n_val]
        test_idx += idx[n_train+n_val:]
    return sorted(train_idx), sorted(val_idx), sorted(test_idx)

def strict_chronological_split(dfw, train_ratio=0.70, val_ratio=0.15):
    idx = dfw.sort_values('end_time').index.to_list()
    n = len(idx)
    n_train = int(np.floor(n * train_ratio))
    n_val = int(np.floor(n * val_ratio))
    return idx[:n_train], idx[n_train:n_train+n_val], idx[n_train+n_val:]

def random_stratified_split(dfw, y, random_state=42):
    idx_all = np.arange(len(dfw))
    train_idx, tmp_idx = train_test_split(idx_all, test_size=0.30, random_state=random_state, stratify=y)
    y_tmp = y.iloc[tmp_idx]
    val_idx, test_idx = train_test_split(tmp_idx, test_size=0.50, random_state=random_state, stratify=y_tmp)
    return sorted(train_idx.tolist()), sorted(val_idx.tolist()), sorted(test_idx.tolist())

def add_time_blocks(dfw, block_span_minutes=60):
    out = dfw.copy()
    start = out['start_time'].min()
    out['time_block'] = ((out['start_time'] - start) // block_span_minutes).astype(int)
    return out

def split_distribution_table(dfw, splits, label_col='label'):
    rows = []
    for split_name, idx in splits.items():
        counts = dfw.loc[idx, label_col].value_counts().to_dict() if len(idx) else {}
        for lab in sorted(dfw[label_col].unique()):
            rows.append({'split': split_name, 'label': lab, 'count': int(counts.get(lab, 0))})
    return pd.DataFrame(rows)

# Example split distribution for each window size using the primary protocol
split_audit_rows = []
for w, dfw in all_window_datasets.items():
    if len(dfw) < 10:
        continue
    tr, va, te = class_time_blocked_split(dfw, train_ratio=CONFIG['train_ratio'], val_ratio=CONFIG['val_ratio'], test_ratio=CONFIG['test_ratio'])
    tbl = split_distribution_table(dfw, {'train': tr, 'val': va, 'test': te})
    tbl['window_size'] = w
    split_audit_rows.append(tbl)
if split_audit_rows:
    split_audit = pd.concat(split_audit_rows, ignore_index=True)
    save_table(split_audit, 'table_08_primary_split_class_distribution')
    display(split_audit.head(30))

# %% Cell 10
# =========================================================
# 10. Model definitions with GPU fallback
# =========================================================
def build_model_specs(n_classes):
    """Return model specifications.

    Final revision notes:
    - CatBoost uses a safer configuration without auto_class_weights to avoid
      some Colab/runtime-specific `unhashable type: numpy.ndarray` errors.
    - Class imbalance is still handled by metrics and by class_weight in models
      where the implementation is stable.
    """
    specs = []
    specs.append(('Logistic Regression', LogisticRegression(max_iter=3000, class_weight='balanced', random_state=RANDOM_STATE)))
    specs.append(('KNN', KNeighborsClassifier(n_neighbors=5)))
    specs.append(('Naive Bayes', GaussianNB()))
    specs.append(('Decision Tree', DecisionTreeClassifier(max_depth=None, class_weight='balanced', random_state=RANDOM_STATE)))
    specs.append(('Random Forest', RandomForestClassifier(n_estimators=500, class_weight='balanced_subsample', random_state=RANDOM_STATE, n_jobs=-1)))
    specs.append(('Extra Trees', ExtraTreesClassifier(n_estimators=500, class_weight='balanced', random_state=RANDOM_STATE, n_jobs=-1)))
    specs.append(('Gradient Boosting', GradientBoostingClassifier(random_state=RANDOM_STATE)))
    specs.append(('SVM RBF', SVC(kernel='rbf', probability=True, class_weight='balanced', random_state=RANDOM_STATE)))
    specs.append(('MLP', MLPClassifier(hidden_layer_sizes=(128, 64), activation='relu', max_iter=700, early_stopping=True, random_state=RANDOM_STATE)))

    if HAS_XGB:
        specs.append(('XGBoost CPU', XGBClassifier(
            n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.9, colsample_bytree=0.9,
            objective='multi:softprob', eval_metric='mlogloss', random_state=RANDOM_STATE, n_jobs=-1
        )))
        if CUDA_AVAILABLE:
            specs.append(('XGBoost GPU', XGBClassifier(
                n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.9, colsample_bytree=0.9,
                objective='multi:softprob', eval_metric='mlogloss', random_state=RANDOM_STATE,
                tree_method='hist', device='cuda'
            )))

    if HAS_LGBM:
        specs.append(('LightGBM CPU', LGBMClassifier(
            n_estimators=500, learning_rate=0.03, num_leaves=31, objective='multiclass',
            class_weight='balanced', random_state=RANDOM_STATE, n_jobs=-1, verbose=-1
        )))
        if CUDA_AVAILABLE:
            specs.append(('LightGBM GPU', LGBMClassifier(
                n_estimators=500, learning_rate=0.03, num_leaves=31, objective='multiclass',
                class_weight='balanced', random_state=RANDOM_STATE, device='gpu', verbose=-1
            )))

    if HAS_CATBOOST:
        cat_common = dict(
            iterations=500, depth=6, learning_rate=0.04, loss_function='MultiClass',
            random_seed=RANDOM_STATE, verbose=False, allow_writing_files=False,
            bootstrap_type='Bayesian'
        )
        specs.append(('CatBoost CPU', CatBoostClassifier(**cat_common)))
        if CUDA_AVAILABLE:
            specs.append(('CatBoost GPU', CatBoostClassifier(**cat_common, task_type='GPU', devices='0')))
    return specs

TRAINING_ACCELERATION_CONFIG = {
    'cuda_available': CUDA_AVAILABLE,
    'gpu_name': GPU_NAME,
    'gpu_models_requested': CUDA_AVAILABLE,
    'final_revision': True,
    'notes': [
        'GPU models use automatic fallback during training if the package/runtime does not support CUDA.',
        'All pipelines include SimpleImputer(strategy="median") before StandardScaler.',
        'NaN/infinite engineered features are handled during training and inference.'
    ]
}
with open(PROJECT_DIR / 'training_acceleration_config.json', 'w') as f:
    json.dump(TRAINING_ACCELERATION_CONFIG, f, indent=2)

print(TRAINING_ACCELERATION_CONFIG)

# %% Cell 11
# =========================================================
# 11. Training and evaluation functions
# =========================================================
def get_feature_columns(dfw):
    exclude = {'window_id', 'start_index', 'end_index', 'window_size', 'start_time', 'end_time', 'duration', 'label', 'original_label_last', 'transition_window', 'time_block'}
    return [c for c in dfw.columns if c not in exclude and pd.api.types.is_numeric_dtype(dfw[c])]

def clean_feature_frame(X):
    """Replace infinite values with NaN. The pipeline imputer will handle NaN."""
    return X.replace([np.inf, -np.inf], np.nan)

def compute_metrics(y_true, y_pred, y_proba=None, class_names=None):
    metrics = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'balanced_accuracy': float(balanced_accuracy_score(y_true, y_pred)),
        'macro_precision': float(precision_score(y_true, y_pred, average='macro', zero_division=0)),
        'macro_recall': float(recall_score(y_true, y_pred, average='macro', zero_division=0)),
        'macro_f1': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
        'mcc': float(matthews_corrcoef(y_true, y_pred)) if len(set(y_true)) > 1 and len(set(y_pred)) > 1 else 0.0,
        'cohen_kappa': float(cohen_kappa_score(y_true, y_pred)) if len(set(y_true)) > 1 and len(set(y_pred)) > 1 else 0.0,
    }
    if y_proba is not None and class_names is not None:
        try:
            if len(np.unique(y_true)) > 1 and y_proba.shape[1] == len(class_names):
                y_true_bin = label_binarize(y_true, classes=np.arange(len(class_names)))
                if y_true_bin.shape[1] == len(class_names):
                    metrics['roc_auc_ovr_macro'] = float(roc_auc_score(y_true_bin, y_proba, average='macro', multi_class='ovr'))
        except Exception:
            metrics['roc_auc_ovr_macro'] = None
    return metrics

def evaluate_model(model, X, y, class_names):
    X = clean_feature_frame(X)
    y_pred = model.predict(X)
    y_proba = None
    if hasattr(model, 'predict_proba'):
        try:
            y_proba = model.predict_proba(X)
        except Exception:
            y_proba = None
    return compute_metrics(y, y_pred, y_proba, class_names), y_pred, y_proba

def make_pipeline(estimator):
    # Final fix: median imputation prevents failures from skew/kurtosis NaN values.
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('model', estimator)
    ])

def fit_with_fallback(model_name, estimator, X_train, y_train):
    X_train = clean_feature_frame(X_train)
    y_train_arr = np.asarray(y_train, dtype=int)
    pipe = make_pipeline(estimator)
    try:
        pipe.fit(X_train, y_train_arr)
        return pipe, model_name, None
    except Exception as e:
        err = str(e)
        print(f'FAILED: {model_name}: {err[:350]}')
        # GPU fallback cases.
        if 'GPU' in model_name:
            try:
                if model_name.startswith('XGBoost') and HAS_XGB:
                    fallback = XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.9, colsample_bytree=0.9,
                                             objective='multi:softprob', eval_metric='mlogloss', random_state=RANDOM_STATE, n_jobs=-1)
                    pipe = make_pipeline(fallback)
                    pipe.fit(X_train, y_train_arr)
                    return pipe, 'XGBoost GPU fallback to CPU', err
                if model_name.startswith('LightGBM') and HAS_LGBM:
                    fallback = LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=31, objective='multiclass',
                                              class_weight='balanced', random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
                    pipe = make_pipeline(fallback)
                    pipe.fit(X_train, y_train_arr)
                    return pipe, 'LightGBM GPU fallback to CPU', err
                if model_name.startswith('CatBoost') and HAS_CATBOOST:
                    fallback = CatBoostClassifier(iterations=500, depth=6, learning_rate=0.04, loss_function='MultiClass',
                                                  random_seed=RANDOM_STATE, verbose=False, allow_writing_files=False)
                    pipe = make_pipeline(fallback)
                    pipe.fit(X_train, y_train_arr)
                    return pipe, 'CatBoost GPU fallback to CPU', err
            except Exception as e2:
                return None, model_name, err + ' | fallback failed: ' + str(e2)
        return None, model_name, err

def train_evaluate_for_window(dfw, window_size, protocol='class_time_blocked'):
    dfw = dfw.copy().reset_index(drop=True)
    feature_cols = get_feature_columns(dfw)
    # Clean problematic engineered values once so audit tables can inspect them later.
    dfw[feature_cols] = clean_feature_frame(dfw[feature_cols])

    le = LabelEncoder()
    y_all = pd.Series(le.fit_transform(dfw['label']), index=dfw.index)
    class_names = le.classes_.tolist()

    if protocol == 'class_time_blocked':
        train_idx, val_idx, test_idx = class_time_blocked_split(dfw, 'label', CONFIG['train_ratio'], CONFIG['val_ratio'], CONFIG['test_ratio'])
    elif protocol == 'strict_chronological':
        train_idx, val_idx, test_idx = strict_chronological_split(dfw, CONFIG['train_ratio'], CONFIG['val_ratio'])
    elif protocol == 'random_stratified':
        train_idx, val_idx, test_idx = random_stratified_split(dfw, dfw['label'], RANDOM_STATE)
    else:
        raise ValueError(protocol)

    X_train = clean_feature_frame(dfw.loc[train_idx, feature_cols])
    y_train = y_all.loc[train_idx]
    X_val = clean_feature_frame(dfw.loc[val_idx, feature_cols])
    y_val = y_all.loc[val_idx]
    X_test = clean_feature_frame(dfw.loc[test_idx, feature_cols])
    y_test = y_all.loc[test_idx]

    # Audit missing values after feature engineering; these are expected for constant windows in skew/kurtosis.
    missing_audit = pd.DataFrame({
        'feature': feature_cols,
        'nan_count_train': X_train.isna().sum().values,
        'nan_count_val': X_val.isna().sum().values,
        'nan_count_test': X_test.isna().sum().values,
    })
    missing_audit = missing_audit[(missing_audit['nan_count_train'] + missing_audit['nan_count_val'] + missing_audit['nan_count_test']) > 0]
    if len(missing_audit):
        save_table(missing_audit, f'table_missing_values_window_{window_size}_{protocol}')

    results = []
    fitted_models = {}
    error_rows = []

    for model_name, estimator in build_model_specs(len(class_names)):
        print(f'Training window={window_size}, protocol={protocol}, model={model_name} ...')
        fitted, actual_name, train_error = fit_with_fallback(model_name, estimator, X_train, y_train)
        if fitted is None:
            error_rows.append({'window_size': window_size, 'protocol': protocol, 'model': model_name, 'error': train_error})
            continue
        try:
            val_metrics, val_pred, val_proba = evaluate_model(fitted, X_val, y_val, class_names)
            test_metrics, test_pred, test_proba = evaluate_model(fitted, X_test, y_test, class_names)
            row = {
                'window_size': window_size,
                'protocol': protocol,
                'model': actual_name,
                'n_train': len(train_idx), 'n_val': len(val_idx), 'n_test': len(test_idx),
                'n_features': len(feature_cols),
                'classes': ', '.join(class_names),
                'train_error_before_fallback': train_error,
                'imputer_used': True,
            }
            row.update({f'val_{k}': v for k, v in val_metrics.items()})
            row.update({f'test_{k}': v for k, v in test_metrics.items()})
            results.append(row)
            fitted_models[(actual_name, window_size, protocol)] = {
                'pipeline': fitted, 'label_encoder': le, 'feature_cols': feature_cols,
                'class_names': class_names, 'splits': {'train_idx': train_idx, 'val_idx': val_idx, 'test_idx': test_idx},
                'data': dfw
            }
        except Exception as e:
            error_rows.append({'window_size': window_size, 'protocol': protocol, 'model': actual_name, 'error': str(e)})

    return pd.DataFrame(results), fitted_models, pd.DataFrame(error_rows)

# %% Cell 12
# =========================================================
# 12. Run model benchmarking across window sizes and protocols
# =========================================================
# Primary Q1-safe protocol: class_time_blocked.
# Random stratified is diagnostic only and should not be used as the main paper result.
# Strict chronological is a stress test; because this dataset is one storage trajectory, later test blocks may contain mostly Spoiled class.

PROTOCOLS_TO_RUN = ['class_time_blocked', 'strict_chronological', 'random_stratified']
all_results = []
all_errors = []
all_fitted = {}

for protocol in PROTOCOLS_TO_RUN:
    for w, dfw in all_window_datasets.items():
        if len(dfw) < 20 or dfw['label'].nunique() < 2:
            print(f'Skipping window={w}, protocol={protocol}: insufficient data/classes')
            continue
        try:
            res, fitted, errs = train_evaluate_for_window(dfw, w, protocol=protocol)
            if len(res): all_results.append(res)
            if len(errs): all_errors.append(errs)
            all_fitted.update(fitted)
        except Exception as e:
            all_errors.append(pd.DataFrame([{'window_size': w, 'protocol': protocol, 'model': 'ALL', 'error': str(e)}]))

results_df = pd.concat(all_results, ignore_index=True) if all_results else pd.DataFrame()
errors_df = pd.concat(all_errors, ignore_index=True) if all_errors else pd.DataFrame()

save_table(results_df, 'table_09_all_model_benchmark_results')
if len(errors_df):
    save_table(errors_df, 'table_10_training_errors_and_gpu_fallbacks')

display(results_df.sort_values(['protocol','val_macro_f1','test_macro_f1'], ascending=[True,False,False]).head(20))

# %% Cell 13
# =========================================================
# 13. Select best model using primary protocol and validation macro F1
# =========================================================
PRIMARY_PROTOCOL = CONFIG['paper_safe_primary_protocol']
primary_results = results_df[results_df['protocol'] == PRIMARY_PROTOCOL].copy()
if primary_results.empty:
    raise RuntimeError('No primary protocol results available.')

# Select by validation macro F1, then balanced accuracy, then MCC.
primary_results = primary_results.sort_values(
    ['val_macro_f1', 'val_balanced_accuracy', 'val_mcc', 'test_macro_f1'],
    ascending=False
).reset_index(drop=True)

best_row = primary_results.iloc[0].to_dict()
best_key_candidates = [k for k in all_fitted if k[0] == best_row['model'] and k[1] == best_row['window_size'] and k[2] == best_row['protocol']]
if not best_key_candidates:
    raise KeyError('Best fitted model not found in memory.')
best_key = best_key_candidates[0]
best_obj = all_fitted[best_key]
best_pipeline = best_obj['pipeline']
label_encoder = best_obj['label_encoder']
feature_cols = best_obj['feature_cols']
class_names = best_obj['class_names']
best_dfw = best_obj['data']
splits = best_obj['splits']

print('Best primary model:')
print(json.dumps(best_row, indent=2, default=str))

# Save comparison table for primary protocol
save_table(primary_results, 'table_11_primary_protocol_ranked_results')

plt.figure(figsize=(12,5))
plot_df = primary_results.head(20).copy()
plot_df['model_window'] = plot_df['model'] + ' | w=' + plot_df['window_size'].astype(str)
plt.bar(range(len(plot_df)), plot_df['test_macro_f1'])
plt.xticks(range(len(plot_df)), plot_df['model_window'], rotation=75, ha='right')
plt.ylabel('Test macro F1')
plt.title('Primary Protocol Model Comparison: Class-wise Temporal Blocked Split')
save_fig('figure_07_primary_model_comparison_macro_f1')

# Compare protocols for best model family/window if available
plt.figure(figsize=(8,4))
proto_cmp = results_df[(results_df['model'] == best_row['model']) & (results_df['window_size'] == best_row['window_size'])].copy()
if len(proto_cmp):
    plt.bar(proto_cmp['protocol'], proto_cmp['test_macro_f1'])
    plt.ylabel('Test macro F1')
    plt.title(f'Protocol Sensitivity for {best_row["model"]}, window={best_row["window_size"]}')
    save_fig('figure_08_protocol_sensitivity_macro_f1')

# %% Cell 14
# =========================================================
# 14. Detailed evaluation for the selected model
# =========================================================
X_test = best_dfw.loc[splits['test_idx'], feature_cols]
y_test = label_encoder.transform(best_dfw.loc[splits['test_idx'], 'label'])
y_pred = best_pipeline.predict(X_test)
y_proba = best_pipeline.predict_proba(X_test) if hasattr(best_pipeline, 'predict_proba') else None

report_dict = classification_report(y_test, y_pred, target_names=class_names, output_dict=True, zero_division=0)
report_df = pd.DataFrame(report_dict).T.reset_index().rename(columns={'index':'class_or_average'})
save_table(report_df, 'table_12_best_model_classification_report')
display(report_df)

cm = confusion_matrix(y_test, y_pred, labels=np.arange(len(class_names)))
cm_df = pd.DataFrame(cm, index=class_names, columns=class_names).reset_index().rename(columns={'index':'actual'})
save_table(cm_df, 'table_13_best_model_confusion_matrix')

plt.figure(figsize=(7,6))
plt.imshow(cm, interpolation='nearest')
plt.title('Confusion Matrix — Best Primary Model')
plt.xlabel('Predicted label')
plt.ylabel('True label')
plt.xticks(range(len(class_names)), class_names, rotation=45, ha='right')
plt.yticks(range(len(class_names)), class_names)
plt.colorbar(label='Count')
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j], ha='center', va='center')
save_fig('figure_09_best_model_confusion_matrix')

# ROC curves where valid
if y_proba is not None and len(np.unique(y_test)) > 1 and y_proba.shape[1] == len(class_names):
    y_bin = label_binarize(y_test, classes=np.arange(len(class_names)))
    plt.figure(figsize=(8,6))
    roc_rows = []
    for i, cname in enumerate(class_names):
        if y_bin[:, i].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        roc_auc = auc(fpr, tpr)
        roc_rows.append({'class': cname, 'roc_auc': roc_auc})
        plt.plot(fpr, tpr, linewidth=1.5, label=f'{cname} AUC={roc_auc:.3f}')
    plt.plot([0,1], [0,1], linestyle='--', linewidth=1)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('One-vs-Rest ROC Curves — Best Model')
    plt.legend(fontsize=8)
    save_fig('figure_10_best_model_roc_curves')
    if roc_rows:
        save_table(pd.DataFrame(roc_rows), 'table_14_best_model_roc_auc_by_class')

# Split distribution of final model
final_split_dist = split_distribution_table(best_dfw, {'train': splits['train_idx'], 'val': splits['val_idx'], 'test': splits['test_idx']})
save_table(final_split_dist, 'table_15_best_model_split_distribution')
display(final_split_dist)

# %% Cell 15
# =========================================================
# 15. Explainable AI: feature importance, permutation importance, and fixed SHAP
# =========================================================
model_step = best_pipeline.named_steps['model']
imputer_step = best_pipeline.named_steps.get('imputer', None)
scaler_step = best_pipeline.named_steps.get('scaler', None)

X_train = clean_feature_frame(best_dfw.loc[splits['train_idx'], feature_cols])
y_train = label_encoder.transform(best_dfw.loc[splits['train_idx'], 'label'])
X_test_clean = clean_feature_frame(X_test)

# Preprocess helper used for SHAP and native model interpretation.
def transform_for_model(X):
    X2 = clean_feature_frame(X)
    if imputer_step is not None:
        X2 = imputer_step.transform(X2)
    if scaler_step is not None:
        X2 = scaler_step.transform(X2)
    return X2

X_test_preprocessed = transform_for_model(X_test_clean)

importance_rows = []
if hasattr(model_step, 'feature_importances_'):
    for feat, imp in zip(feature_cols, model_step.feature_importances_):
        importance_rows.append({'feature': feat, 'importance': float(imp), 'source': 'model_feature_importance'})
else:
    print('Selected model has no native feature_importances_.')

# Permutation importance on original feature frame; the full pipeline handles imputation and scaling.
try:
    perm = permutation_importance(best_pipeline, X_test_clean, y_test, scoring='f1_macro', n_repeats=20, random_state=RANDOM_STATE, n_jobs=-1)
    perm_rows = [{'feature': feat, 'importance': float(imp), 'importance_std': float(std), 'source': 'permutation_importance'}
                 for feat, imp, std in zip(feature_cols, perm.importances_mean, perm.importances_std)]
    perm_df = pd.DataFrame(perm_rows).sort_values('importance', ascending=False)
    save_table(perm_df, 'table_16_permutation_importance')
except Exception as e:
    print('Permutation importance failed:', e)
    perm_df = pd.DataFrame()

if importance_rows:
    native_imp_df = pd.DataFrame(importance_rows).sort_values('importance', ascending=False)
    save_table(native_imp_df, 'table_17_native_feature_importance')
else:
    native_imp_df = pd.DataFrame()

# Plot top features based on available importance.
plot_imp_df = native_imp_df if len(native_imp_df) else perm_df
if len(plot_imp_df):
    topn = plot_imp_df.head(25).iloc[::-1]
    plt.figure(figsize=(9,8))
    plt.barh(topn['feature'], topn['importance'])
    plt.xlabel('Importance')
    plt.title('Top Feature Importance — Best Model')
    save_fig('figure_11_top_feature_importance')

# SHAP analysis; final fixed implementation.
shap_summary_saved = False
shap_top_df = pd.DataFrame()
if HAS_SHAP:
    try:
        X_sample = X_test_clean.copy()
        if len(X_sample) > 250:
            X_sample = X_sample.sample(250, random_state=RANDOM_STATE)
        X_sample_pre = transform_for_model(X_sample)

        # For tree-based models, TreeExplainer is faster and usually more stable.
        shap_values = None
        try:
            explainer = shap.TreeExplainer(model_step)
            shap_values = explainer.shap_values(X_sample_pre)
        except Exception as tree_err:
            print('TreeExplainer failed, trying model-agnostic Explainer:', tree_err)
            background = X_train.copy()
            if len(background) > 150:
                background = background.sample(150, random_state=RANDOM_STATE)
            background_pre = transform_for_model(background)
            explainer = shap.Explainer(model_step.predict_proba, background_pre)
            shap_values = explainer(X_sample_pre)

        plt.figure(figsize=(10,7))
        if isinstance(shap_values, list):
            # Older multiclass TreeExplainer: list[class] of arrays[n_samples, n_features]
            mean_abs = np.mean([np.abs(np.asarray(sv)).mean(axis=0) for sv in shap_values], axis=0)
            shap.summary_plot(shap_values, X_sample_pre, feature_names=feature_cols, show=False, max_display=25)
        elif hasattr(shap_values, 'values'):
            vals = np.asarray(shap_values.values)
            if vals.ndim == 3:
                # shape may be [n_samples, n_features, n_classes]
                mean_abs = np.abs(vals).mean(axis=(0, 2))
            elif vals.ndim == 2:
                mean_abs = np.abs(vals).mean(axis=0)
            else:
                mean_abs = np.ravel(np.abs(vals).mean(axis=0))[:len(feature_cols)]
            shap.summary_plot(shap_values, features=X_sample_pre, feature_names=feature_cols, show=False, max_display=25)
        else:
            vals = np.asarray(shap_values)
            if vals.ndim == 3:
                mean_abs = np.abs(vals).mean(axis=(0, 2))
            else:
                mean_abs = np.abs(vals).mean(axis=0)
            shap.summary_plot(vals, X_sample_pre, feature_names=feature_cols, show=False, max_display=25)

        mean_abs = np.asarray(mean_abs).reshape(-1)[:len(feature_cols)]
        plt.title('SHAP Summary Plot — Best Model')
        shap_path = FIGURES_DIR / 'figure_12_shap_summary_plot.png'
        plt.savefig(shap_path, dpi=300, bbox_inches='tight')
        plt.show()
        print('Saved:', shap_path)
        shap_summary_saved = True
        shap_top_df = pd.DataFrame({'feature': feature_cols, 'mean_abs_shap': mean_abs}).sort_values('mean_abs_shap', ascending=False)
        save_table(shap_top_df, 'table_18_shap_mean_absolute_importance')
        # Remove older shap_error if a rerun succeeds.
        err_path = REPORTS_DIR / 'shap_error.txt'
        if err_path.exists():
            err_path.unlink()
    except Exception as e:
        print('SHAP failed:', e)
        with open(REPORTS_DIR / 'shap_error.txt', 'w') as f:
            f.write(str(e))
else:
    print('SHAP not available.')

# Sensor-level aggregation for paper interpretation.
importance_source_df = shap_top_df.rename(columns={'mean_abs_shap': 'importance'}) if len(shap_top_df) else plot_imp_df[['feature','importance']].copy() if len(plot_imp_df) else pd.DataFrame()
if len(importance_source_df):
    def sensor_group_from_feature(feat):
        for base in sensor_cols + env_cols:
            if feat.startswith(f'{base}_'):
                return base
        return feat.split('_')[0]
    importance_source_df['sensor_or_variable'] = importance_source_df['feature'].apply(sensor_group_from_feature)
    sensor_rank = importance_source_df.groupby('sensor_or_variable')['importance'].sum().sort_values(ascending=False).reset_index()
    save_table(sensor_rank, 'table_19_sensor_level_importance_ranking')
    display(sensor_rank.head(20))
else:
    sensor_rank = pd.DataFrame()

# %% Cell 16
# =========================================================
# 19. Export selected results into a ZIP file for download/storage
# =========================================================
# Final optimization: do NOT zip the whole PROJECT_DIR recursively, because it may include
# previous ZIP files and can become very slow on Google Drive.
import zipfile

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
SAFE_ZIP_DIR = Path('/content/e_nose_zip_exports') if IN_COLAB else (PROJECT_DIR.parent / 'e_nose_zip_exports')
SAFE_ZIP_DIR.mkdir(parents=True, exist_ok=True)
zip_path = SAFE_ZIP_DIR / f'e_nose_food_quality_q1_FINAL_outputs_{timestamp}.zip'

include_dirs = [
    'data/processed',
    'models',
    'reports',
    'app',
]
include_files = [
    'README.md',
    'research_config.json',
    'gpu_environment.json',
    'training_acceleration_config.json',
    'final_audit_checklist.json',
]
exclude_keywords = [
    '__pycache__', '.ipynb_checkpoints', '.zip', '.tmp', '.cache',
    '/exports', '\\exports'
]

def should_exclude(path: Path):
    p = str(path)
    return any(key in p for key in exclude_keywords)

with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zipf:
    for rel_dir in include_dirs:
        src_dir = PROJECT_DIR / rel_dir
        if src_dir.exists():
            for file_path in src_dir.rglob('*'):
                if file_path.is_file() and not should_exclude(file_path):
                    arcname = file_path.relative_to(PROJECT_DIR)
                    zipf.write(file_path, arcname)
    for rel_file in include_files:
        src_file = PROJECT_DIR / rel_file
        if src_file.exists() and src_file.is_file() and not should_exclude(src_file):
            zipf.write(src_file, src_file.relative_to(PROJECT_DIR))

print('ZIP created locally:', zip_path)
print('Local ZIP size MB:', round(zip_path.stat().st_size / (1024 * 1024), 2))

# Copy ZIP to Google Drive exports folder for permanent storage.
drive_zip_path = ZIP_DIR / zip_path.name
shutil.copy2(zip_path, drive_zip_path)
print('ZIP copied to Google Drive:', drive_zip_path)
print('Drive ZIP size MB:', round(drive_zip_path.stat().st_size / (1024 * 1024), 2))

if IN_COLAB:
    try:
        from google.colab import files
        print('Download manually from the Colab file browser or uncomment this line:')
        # files.download(str(zip_path))
    except Exception:
        pass
