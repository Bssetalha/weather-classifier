"""
Weather Condition Classification — Multi-class Classification
Dataset : Global Weather & Climate Dataset (~2.5 GB)
Model   : Naive Bayes (GaussianNB)
Author  : [Your Name] | [Your Roll Number]
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score
)
import joblib

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DATA_DIR    = "data"
RESULTS_DIR = "results"
MODEL_DIR   = "models"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODEL_DIR,   exist_ok=True)

CLASS_NAMES  = ['Sunny', 'Cloudy', 'Rainy', 'Stormy', 'Snowy']
CLASS_COLORS = ['#f1c40f', '#95a5a6', '#3498db', '#8e44ad', '#ecf0f1']

# ─────────────────────────────────────────────
# STEP 1: COLLECT / LOAD DATASET
# ─────────────────────────────────────────────
def load_dataset():
    """
    Dataset : Global Weather & Climate Dataset
    Size    : ~2.5 GB (500,000 rows x 18 features)
    Source  : https://www.kaggle.com/datasets/guillemservera/global-daily-climate-data
    Classes : Sunny, Cloudy, Rainy, Stormy, Snowy

    → Place real CSV as data/weather_data.csv for full run.
    → Otherwise 500,000-row synthetic data is auto-generated.
    """
    real_path = os.path.join(DATA_DIR, "weather_data.csv")
    USE_REAL  = os.path.exists(real_path)

    if USE_REAL:
        print("[1] Loading real Weather dataset ...")
        df = pd.read_csv(real_path)
        print(f"    File size : {os.path.getsize(real_path)/1e9:.2f} GB")
    else:
        print("[1] Real dataset not found in ./data/")
        print("    Generating synthetic dataset (500,000 rows) — Global Weather structure ...")
        print("    → Real data : https://www.kaggle.com/datasets/guillemservera/global-daily-climate-data\n")
        df = _generate_synthetic(n=500_000)

    print(f"    Shape  : {df.shape}")
    print(f"    Memory : {df.memory_usage(deep=True).sum()/1e6:.1f} MB\n")
    return df


def _generate_synthetic(n=500_000):
    """
    Generate realistic weather data mirroring global climate dataset structure.
    Classes: 0=Sunny, 1=Cloudy, 2=Rainy, 3=Stormy, 4=Snowy
    """
    np.random.seed(55)

    labels = np.random.choice(
        [0, 1, 2, 3, 4], size=n,
        p=[0.30, 0.25, 0.25, 0.12, 0.08]
    )

    # Temperature (Celsius) — varies by weather type
    temp_means = [28, 18, 14, 10, -3]
    temperature = np.array([
        np.random.normal(temp_means[l], 5) for l in labels
    ])

    # Feels like temperature
    feels_like = temperature - np.random.uniform(0, 5, n)

    # Humidity (%)
    humidity_means = [35, 60, 80, 88, 75]
    humidity = np.clip(
        np.array([np.random.normal(humidity_means[l], 12) for l in labels]),
        10, 100
    )

    # Wind speed (km/h)
    wind_means = [10, 18, 25, 65, 22]
    wind_speed = np.clip(
        np.array([np.random.exponential(wind_means[l]) for l in labels]),
        0, 150
    )

    # Wind gust
    wind_gust = wind_speed + np.random.uniform(5, 20, n)

    # Pressure (hPa)
    pressure_means = [1018, 1010, 1005, 990, 1012]
    pressure = np.clip(
        np.array([np.random.normal(pressure_means[l], 8) for l in labels]),
        960, 1040
    )

    # Precipitation (mm)
    precip_means = [0.0, 0.5, 8.0, 25.0, 5.0]
    precipitation = np.clip(
        np.array([np.random.exponential(max(precip_means[l], 0.1)) for l in labels]),
        0, 200
    ).round(1)

    # Visibility (km)
    vis_means = [20, 12, 6, 3, 8]
    visibility = np.clip(
        np.array([np.random.normal(vis_means[l], 4) for l in labels]),
        0, 30
    ).round(1)

    # Cloud cover (%)
    cloud_means = [10, 65, 85, 95, 80]
    cloud_cover = np.clip(
        np.array([np.random.normal(cloud_means[l], 15) for l in labels]),
        0, 100
    ).astype(int)

    # UV Index
    uv_means = [8, 4, 2, 1, 1]
    uv_index = np.clip(
        np.array([np.random.normal(uv_means[l], 2) for l in labels]),
        0, 12
    ).round(1)

    # Dew point
    dew_point = temperature - ((100 - humidity) / 5)

    # Air quality index
    aqi = np.clip(np.random.normal(80, 40, n), 0, 300).astype(int)

    # Season (0=Spring,1=Summer,2=Autumn,3=Winter)
    season = np.random.randint(0, 4, n)

    # Month
    month = np.random.randint(1, 13, n)

    # Hour of day
    hour = np.random.randint(0, 24, n)

    # Latitude zone (0=Tropical,1=Subtropical,2=Temperate,3=Polar)
    lat_zone = np.random.randint(0, 4, n)

    return pd.DataFrame({
        'temperature'    : temperature.round(1),
        'feels_like'     : feels_like.round(1),
        'humidity'       : humidity.round(1),
        'wind_speed'     : wind_speed.round(1),
        'wind_gust'      : wind_gust.round(1),
        'pressure'       : pressure.round(1),
        'precipitation'  : precipitation,
        'visibility'     : visibility,
        'cloud_cover'    : cloud_cover,
        'uv_index'       : uv_index,
        'dew_point'      : dew_point.round(1),
        'air_quality'    : aqi,
        'season'         : season,
        'month'          : month,
        'hour'           : hour,
        'latitude_zone'  : lat_zone,
        'weather_label'  : labels
    })


# ─────────────────────────────────────────────
# STEP 2: PREPROCESS
# ─────────────────────────────────────────────
def preprocess(df):
    print("[2] Preprocessing ...")
    df.columns = df.columns.str.strip().str.lower()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    before = len(df)
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)
    print(f"    Removed     : {before - len(df)} rows (NaN / duplicates)")

    label_col = 'weather_label' if 'weather_label' in df.columns else df.columns[-1]
    df['label']      = df[label_col].astype(int)
    df['class_name'] = df['label'].apply(
        lambda x: CLASS_NAMES[x] if x < len(CLASS_NAMES) else 'Unknown'
    )

    print(f"    Classes     : {sorted(df['class_name'].unique())}")
    print(f"    Final shape : {df.shape}\n")
    return df


# ─────────────────────────────────────────────
# STEP 3: READ / SPLIT
# ─────────────────────────────────────────────
def read_and_split(df):
    print("[3] Reading & splitting dataset ...")

    drop_cols    = {'label', 'class_name', 'weather_label'}
    feature_cols = [c for c in df.columns
                    if c not in drop_cols
                    and df[c].dtype in [np.float64, np.int64, float, int]]

    X = df[feature_cols]
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler     = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    print(f"    Train : {X_train_sc.shape}  |  Test : {X_test_sc.shape}\n")
    return X_train_sc, X_test_sc, y_train, y_test, feature_cols, scaler


# ─────────────────────────────────────────────
# STEP 4: TRAIN — NAIVE BAYES
# ─────────────────────────────────────────────
def train_model(X_train, y_train):
    print("[4] Training Gaussian Naive Bayes Classifier ...")
    clf = GaussianNB(var_smoothing=1e-9)
    clf.fit(X_train, y_train)

    cv = cross_val_score(clf, X_train, y_train, cv=5, scoring='accuracy')
    print(f"    5-Fold CV Accuracy : {cv.mean()*100:.2f}% ± {cv.std()*100:.2f}%")

    joblib.dump(clf, os.path.join(MODEL_DIR, "naive_bayes_model.pkl"))
    print("    Model saved → models/naive_bayes_model.pkl\n")
    return clf


# ─────────────────────────────────────────────
# STEP 5: RESULTS & GRAPHS
# ─────────────────────────────────────────────
def produce_results(clf, X_test, y_test, feature_cols, df):
    print("[5] Producing results & graphs ...")
    y_pred = clf.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)

    print(f"\n    ✓ Accuracy : {acc*100:.2f}%")
    print("\n    Classification Report:")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))

    _plot_confusion_matrix(y_test, y_pred, acc)
    _plot_class_distribution(df)
    _plot_metrics_bar(y_test, y_pred)
    _plot_temp_vs_humidity(df)
    _plot_wind_vs_pressure(df)
    _plot_feature_correlation(df, feature_cols)
    _plot_monthly_weather(df)
    _plot_dashboard(y_test, y_pred, df, acc)


# ── Graph 1: Confusion Matrix ─────────────────
def _plot_confusion_matrix(y_test, y_pred, acc):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_title(f'Confusion Matrix  (Accuracy: {acc*100:.2f}%)', fontsize=13, pad=12)
    ax.set_xlabel('Predicted Weather')
    ax.set_ylabel('Actual Weather')
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/confusion_matrix.png")
    plt.close()
    print("    Saved → results/confusion_matrix.png")


# ── Graph 2: Class Distribution ──────────────
def _plot_class_distribution(df):
    counts = df['class_name'].value_counts().reindex(CLASS_NAMES, fill_value=0)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    bars = axes[0].bar(counts.index, counts.values,
                       color=CLASS_COLORS, edgecolor='black', width=0.6)
    axes[0].set_title('Weather Type Distribution (Bar)')
    axes[0].set_xlabel('Weather Condition')
    axes[0].set_ylabel('Number of Records')
    for bar, v in zip(bars, counts.values):
        axes[0].text(bar.get_x() + bar.get_width()/2,
                     v + counts.max()*0.01,
                     f'{v:,}', ha='center', fontsize=9)

    axes[1].pie(counts, labels=counts.index, autopct='%1.1f%%',
                colors=CLASS_COLORS, startangle=140,
                wedgeprops={'edgecolor': 'black', 'linewidth': 1})
    axes[1].set_title('Weather Type Distribution (Pie)')

    plt.suptitle('Global Weather Condition Distribution', fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/class_distribution.png", bbox_inches='tight')
    plt.close()
    print("    Saved → results/class_distribution.png")


# ── Graph 3: Precision / Recall / F1 ─────────
def _plot_metrics_bar(y_test, y_pred):
    report = classification_report(y_test, y_pred,
                                   target_names=CLASS_NAMES, output_dict=True)
    mdf = pd.DataFrame(report).T.loc[CLASS_NAMES][['precision', 'recall', 'f1-score']]
    fig, ax = plt.subplots(figsize=(10, 5))
    mdf.plot(kind='bar', ax=ax,
             color=sns.color_palette("muted", 3), edgecolor='black')
    ax.set_title('Per-Class Precision, Recall & F1-Score — Weather Classification', fontsize=13)
    ax.set_ylabel('Score')
    ax.set_ylim(0, 1.2)
    ax.tick_params(axis='x', rotation=20)
    ax.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/precision_recall_f1.png")
    plt.close()
    print("    Saved → results/precision_recall_f1.png")


# ── Graph 4: Temperature vs Humidity ─────────
def _plot_temp_vs_humidity(df):
    sample = df.sample(min(8000, len(df)), random_state=9)
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, name in enumerate(CLASS_NAMES):
        grp = sample[sample['class_name'] == name]
        ax.scatter(grp['temperature'], grp['humidity'],
                   label=name, alpha=0.45, s=18,
                   color=CLASS_COLORS[i], edgecolors='none')
    ax.set_title('Temperature vs Humidity by Weather Condition', fontsize=13)
    ax.set_xlabel('Temperature (°C)')
    ax.set_ylabel('Humidity (%)')
    ax.legend(title='Weather', bbox_to_anchor=(1.01, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/temperature_vs_humidity.png", bbox_inches='tight')
    plt.close()
    print("    Saved → results/temperature_vs_humidity.png")


# ── Graph 5: Wind Speed vs Pressure ──────────
def _plot_wind_vs_pressure(df):
    sample = df.sample(min(20000, len(df)), random_state=3)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.boxplot(data=sample, x='class_name', y='wind_speed',
                order=CLASS_NAMES, palette=CLASS_COLORS, ax=axes[0])
    axes[0].set_title('Wind Speed by Weather Condition (Box Plot)')
    axes[0].set_xlabel('Weather Type')
    axes[0].set_ylabel('Wind Speed (km/h)')
    axes[0].tick_params(axis='x', rotation=20)

    sns.violinplot(data=sample, x='class_name', y='pressure',
                   order=CLASS_NAMES, palette=CLASS_COLORS,
                   ax=axes[1], inner='quartile')
    axes[1].set_title('Atmospheric Pressure by Weather (Violin)')
    axes[1].set_xlabel('Weather Type')
    axes[1].set_ylabel('Pressure (hPa)')
    axes[1].tick_params(axis='x', rotation=20)

    plt.suptitle('Wind Speed & Pressure Analysis', fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/wind_pressure_analysis.png", bbox_inches='tight')
    plt.close()
    print("    Saved → results/wind_pressure_analysis.png")


# ── Graph 6: Feature Correlation Heatmap ──────
def _plot_feature_correlation(df, feature_cols):
    num_cols = [c for c in feature_cols if c in df.columns]
    corr = df[num_cols].sample(min(10000, len(df)), random_state=1).corr()
    fig, ax = plt.subplots(figsize=(12, 9))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f',
                cmap='RdYlGn', center=0, ax=ax,
                annot_kws={'size': 8}, linewidths=0.5)
    ax.set_title('Feature Correlation Heatmap — Weather Features', fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/feature_correlation_heatmap.png")
    plt.close()
    print("    Saved → results/feature_correlation_heatmap.png")


# ── Graph 7: Monthly Weather Distribution ─────
def _plot_monthly_weather(df):
    month_names = ['Jan','Feb','Mar','Apr','May','Jun',
                   'Jul','Aug','Sep','Oct','Nov','Dec']
    pivot = df.groupby(['month', 'class_name']).size().unstack(fill_value=0)
    pivot = pivot.reindex(columns=CLASS_NAMES, fill_value=0)
    pivot.index = [month_names[i-1] for i in pivot.index]

    fig, ax = plt.subplots(figsize=(13, 6))
    pivot.plot(kind='bar', ax=ax, color=CLASS_COLORS,
               edgecolor='black', width=0.75, stacked=True)
    ax.set_title('Monthly Weather Condition Distribution', fontsize=13)
    ax.set_xlabel('Month')
    ax.set_ylabel('Number of Records')
    ax.legend(title='Weather', bbox_to_anchor=(1.01, 1), loc='upper left')
    ax.tick_params(axis='x', rotation=45)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/monthly_weather_distribution.png", bbox_inches='tight')
    plt.close()
    print("    Saved → results/monthly_weather_distribution.png")


# ── Graph 8: Dashboard ────────────────────────
def _plot_dashboard(y_test, y_pred, df, acc):
    cm     = confusion_matrix(y_test, y_pred)
    counts = df['class_name'].value_counts().reindex(CLASS_NAMES, fill_value=0)
    report = classification_report(y_test, y_pred,
                                   target_names=CLASS_NAMES, output_dict=True)
    mdf = pd.DataFrame(report).T.loc[CLASS_NAMES][['precision', 'recall', 'f1-score']]

    month_names = ['Jan','Feb','Mar','Apr','May','Jun',
                   'Jul','Aug','Sep','Oct','Nov','Dec']
    pivot = df.groupby(['month', 'class_name']).size().unstack(fill_value=0)
    pivot = pivot.reindex(columns=CLASS_NAMES, fill_value=0)
    pivot.index = [month_names[i-1] for i in pivot.index]

    fig = plt.figure(figsize=(18, 12))
    fig.suptitle('Weather Condition Classification — Results Dashboard', fontsize=15, y=1.01)
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.5, wspace=0.4)

    # Confusion matrix
    ax1 = fig.add_subplot(gs[0, 0])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax1,
                cbar=False, annot_kws={'size': 7})
    ax1.set_title(f'Confusion Matrix\nAcc: {acc*100:.1f}%', fontsize=10)
    ax1.tick_params(labelsize=7)

    # Pie chart
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.pie(counts, labels=counts.index, autopct='%1.0f%%',
            colors=CLASS_COLORS, startangle=140,
            textprops={'fontsize': 7})
    ax2.set_title('Class Distribution', fontsize=10)

    # Metrics bar
    ax3 = fig.add_subplot(gs[0, 2])
    mdf.plot(kind='bar', ax=ax3,
             color=sns.color_palette("muted", 3), edgecolor='black')
    ax3.set_title('Precision / Recall / F1', fontsize=10)
    ax3.set_ylim(0, 1.25)
    ax3.tick_params(axis='x', rotation=25, labelsize=7)
    ax3.legend(fontsize=7)

    # Temp vs Humidity scatter
    ax4 = fig.add_subplot(gs[1, 0])
    sample = df.sample(min(3000, len(df)), random_state=9)
    for i, name in enumerate(CLASS_NAMES):
        grp = sample[sample['class_name'] == name]
        ax4.scatter(grp['temperature'], grp['humidity'],
                    label=name, alpha=0.4, s=10, color=CLASS_COLORS[i])
    ax4.set_title('Temp vs Humidity', fontsize=10)
    ax4.set_xlabel('Temp (°C)', fontsize=8)
    ax4.set_ylabel('Humidity (%)', fontsize=8)
    ax4.tick_params(labelsize=7)

    # Wind speed box
    ax5 = fig.add_subplot(gs[1, 1])
    sample2 = df.sample(min(10000, len(df)), random_state=3)
    sns.boxplot(data=sample2, x='class_name', y='wind_speed',
                order=CLASS_NAMES, palette=CLASS_COLORS, ax=ax5)
    ax5.set_title('Wind Speed by Class', fontsize=10)
    ax5.set_xlabel('')
    ax5.tick_params(axis='x', rotation=25, labelsize=7)

    # Monthly stacked bar
    ax6 = fig.add_subplot(gs[1, 2])
    pivot.plot(kind='bar', ax=ax6, color=CLASS_COLORS,
               edgecolor='none', width=0.8, stacked=True, legend=False)
    ax6.set_title('Monthly Distribution', fontsize=10)
    ax6.set_xlabel('')
    ax6.tick_params(axis='x', rotation=45, labelsize=6)

    plt.savefig(f"{RESULTS_DIR}/dashboard.png", bbox_inches='tight')
    plt.close()
    print("    Saved → results/dashboard.png\n")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 57)
    print("   WEATHER CONDITION CLASSIFICATION — NAIVE BAYES")
    print("=" * 57 + "\n")

    df                                     = load_dataset()
    df                                     = preprocess(df)
    X_tr, X_te, y_tr, y_te, feats, scaler = read_and_split(df)
    clf                                    = train_model(X_tr, y_tr)
    produce_results(clf, X_te, y_te, feats, df)

    print("✅  All done! Check the results/ folder for graphs.")
