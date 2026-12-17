import platform
import time
import tracemalloc
import numpy as np
import pandas as pd
import psutil
import matplotlib.pyplot as plt
import sklearn
from codecarbon import EmissionsTracker
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# 0. SYSTEM & ENVIRONMENT INFO
print("=== SYSTEM & ENVIRONMENT INFO ===")
print(f"OS       : {platform.system()} {platform.release()}")
print(f"CPU      : {platform.processor()}")
print(f"RAM (GB) : {psutil.virtual_memory().total / (1024**3):.2f}")
print(f"Python   : {platform.python_version()}")
print(f"sklearn  : {sklearn.__version__}")
print("=" * 35)

# 1. PREPARE DATASET
internet_firewall = fetch_openml(name="internet_firewall", version=1, as_frame=True)
X = internet_firewall.data
y = (internet_firewall.target != "allow").astype(int)  # Binary target: 0 = allow, 1 = block

# 2. EXPERIMENT SETTINGS
FRACTIONS = [0.2, 0.4, 0.6, 0.8, 1.0]
SEEDS = [8, 18, 28, 38, 48]
N_RUNS = len(SEEDS)

def get_models(seed):
    return {
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=seed),
        "Random Forest": RandomForestClassifier(
            n_estimators=10,
            max_depth=6,
            min_samples_split=2,
            max_features="log2",
            random_state=seed,
            n_jobs=1,
        ),
    }

# 3. EXPERIMENT LOOP (Data size x Model x 5 runs)
records = []

# Start a single CodeCarbon tracker for the entire experiment
tracker = EmissionsTracker(log_level="error", save_to_file=False)
tracker.start()

for frac in FRACTIONS:
    print(f"\n>>> Running data fraction: {int(frac * 100)}% ...")
    if frac < 1.0:
        X_sub, _, y_sub, _ = train_test_split(
            X, y, train_size=frac, random_state=42, stratify=y
        )
    else:
        X_sub, y_sub = X, y

    for seed in SEEDS:
        X_train, X_test, y_train, y_test = train_test_split(
            X_sub, y_sub, test_size=0.2, random_state=seed, stratify=y_sub
        )

        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_test_sc = scaler.transform(X_test)

        models = get_models(seed)
        for model_name, model in models.items():
            # --- TRAINING ---
            tracker.start_task(f"{model_name}_{int(frac * 100)}_s{seed}_train")
            tracemalloc.start()
            t0 = time.perf_counter()

            model.fit(X_train_sc, y_train)

            train_time = time.perf_counter() - t0
            _, train_peak_ram = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            train_task = tracker.stop_task()
            train_energy_mwh = train_task.energy_consumed * 1e6  # kWh to mWh

            # --- INFERENCE ---
            tracker.start_task(f"{model_name}_{int(frac * 100)}_s{seed}_inf")
            tracemalloc.start()
            t0 = time.perf_counter()

            y_pred = model.predict(X_test_sc)

            inf_time = time.perf_counter() - t0
            _, inf_peak_ram = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            inf_task = tracker.stop_task()
            inf_energy_mwh = inf_task.energy_consumed * 1e6  # kWh to mWh

            records.append({
                "Model": model_name,
                "Fraction": int(frac * 100),
                "Samples": len(X_sub),
                "Seed": seed,
                "Train_Time_s": train_time,
                "Inf_Time_s": inf_time,
                "Train_RAM_MB": train_peak_ram / (1024**2),
                "Inf_RAM_MB": inf_peak_ram / (1024**2),
                "Train_Energy_mWh": train_energy_mwh,
                "Inf_Energy_mWh": inf_energy_mwh,
                "Accuracy": accuracy_score(y_test, y_pred),
                "F1": f1_score(y_test, y_pred),
            })

# Stop the single CodeCarbon tracker
tracker.stop()

# 4. SAVE RESULTS (Mean ± Std)
df_raw = pd.DataFrame(records)
df_raw.to_csv("scaling_results_raw.csv", index=False)

summary = df_raw.groupby(["Model", "Fraction"]).agg(["mean", "std"]).reset_index()
summary.to_csv("scaling_results_summary.csv", index=False)

print(f"\n=== FULL DATASET (100%) RESULTS: MEAN ± STD ({N_RUNS} RUNS) ===")
df_100 = df_raw[df_raw["Fraction"] == 100]
metrics = [
    "Train_Time_s", "Inf_Time_s",
    "Train_RAM_MB", "Inf_RAM_MB",
    "Train_Energy_mWh", "Inf_Energy_mWh",
    "Accuracy", "F1",
]
for model_name in ["KNN", "Decision Tree", "Random Forest"]:
    sub = df_100[df_100["Model"] == model_name]
    print(f"\n--- {model_name} ---")
    for m in metrics:
        print(f"  {m:18s}: {sub[m].mean():.4f} ± {sub[m].std():.4f}")

# 5. SCALING GRAPHS (Data size vs Time / RAM / Energy / Performance)
colors = {"KNN": "#e41a1c", "Decision Tree": "#4daf4a", "Random Forest": "#377eb8"}

# 1st window: Training & Inference Time + RAM
fig1, axes1 = plt.subplots(2, 2, figsize=(12, 7.5))
fig1.suptitle(f"Scaling Analysis: Time & Peak RAM (Mean ± Std, {N_RUNS} Runs)", fontsize=13)

plot_specs_1 = [
    (axes1[0, 0], "Train_Time_s", "Training Time (s)", "Time (s)"),
    (axes1[0, 1], "Inf_Time_s", "Inference Time (s)", "Time (s)"),
    (axes1[1, 0], "Train_RAM_MB", "Training Peak RAM (MB)", "Memory (MB)"),
    (axes1[1, 1], "Inf_RAM_MB", "Inference Peak RAM (MB)", "Memory (MB)"),
]

for ax, col, title, ylabel in plot_specs_1:
    for m_name in ["KNN", "Decision Tree", "Random Forest"]:
        g = df_raw[df_raw["Model"] == m_name].groupby("Fraction")[col].agg(["mean", "std"])
        ax.errorbar(
            g.index, g["mean"], yerr=g["std"],
            label=m_name, marker="o", capsize=4, linewidth=2, color=colors[m_name]
        )
    ax.set_title(title)
    ax.set_xlabel("Dataset Size (%)")
    ax.set_ylabel(ylabel)
    ax.set_xticks([20, 40, 60, 80, 100])
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend()

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("scaling_time_ram.png", dpi=200)

# 2nd window: Energy & Performance
fig2, axes2 = plt.subplots(2, 2, figsize=(12, 7.5))
fig2.suptitle(f"Scaling Analysis: Energy & Performance (Mean ± Std, {N_RUNS} Runs)", fontsize=13)

plot_specs_2 = [
    (axes2[0, 0], "Train_Energy_mWh", "Training Energy (mWh)", "Energy (mWh)"),
    (axes2[0, 1], "Inf_Energy_mWh", "Inference Energy (mWh)", "Energy (mWh)"),
    (axes2[1, 0], "Accuracy", "Test Accuracy", "Accuracy"),
    (axes2[1, 1], "F1", "Test F1-Score", "F1-Score"),
]

for ax, col, title, ylabel in plot_specs_2:
    for m_name in ["KNN", "Decision Tree", "Random Forest"]:
        g = df_raw[df_raw["Model"] == m_name].groupby("Fraction")[col].agg(["mean", "std"])
        ax.errorbar(
            g.index, g["mean"], yerr=g["std"],
            label=m_name, marker="o", capsize=4, linewidth=2, color=colors[m_name]
        )
    ax.set_title(title)
    ax.set_xlabel("Dataset Size (%)")
    ax.set_ylabel(ylabel)
    ax.set_xticks([20, 40, 60, 80, 100])
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend()

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("scaling_energy_perf.png", dpi=200)

plt.show()