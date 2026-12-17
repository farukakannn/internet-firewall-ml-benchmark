# 1. IMPORTS & DATA PREP
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt
import time
import tracemalloc
from codecarbon import EmissionsTracker

internet_firewall = fetch_openml(name="internet_firewall", version=1, as_frame=True)

X = internet_firewall.data #features
y = (internet_firewall.target != 'allow').astype(int) #Binary target: 0 = allow, 1 = block (deny, drop, reset-both)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=8)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# HYPERPARAMETER TUNING : max_depth, max_features, min_samples_split, n_estimators

base_params = {
    "n_estimators": 50,
    "max_depth": 6,
    "min_samples_split": 2,
    "max_features": "sqrt",
    "random_state": 42,
    "n_jobs": 1,
}

# 4 Hyperparameter and its values
tuning_grid = {
    "n_estimators": [10, 25, 50, 100, 150],
    "max_depth": [2, 4, 6, 8, 10, None],
    "min_samples_split": [2, 5, 10, 20],
    "max_features": ["sqrt", "log2", 0.5, None],
}

# CREATE 2x2 subplot grid for Hyperparameters
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle("Random Forest Hyperparameter Tuning (internet_firewall)", fontsize=14)

for ax, (param_name, values) in zip(axes.flat, tuning_grid.items()):
    accuracies = []
    labels = [str(v) for v in values]

    for val in values:
        params = base_params.copy()
        params[param_name] = val
        model = RandomForestClassifier(**params)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        accuracies.append(accuracy_score(y_test, y_pred))

    ax.plot(labels, accuracies, marker="o", linewidth=2)
    ax.set_title(f"{param_name} vs Accuracy")
    ax.set_xlabel(param_name)
    ax.set_ylabel("Accuracy")
    ax.grid(True, linestyle="--", alpha=0.6)

plt.tight_layout(rect=[0, 0, 1, 0.96])

# 3. TRAINING MEASUREMENTS
train_tracker = EmissionsTracker(log_level="error", save_to_file=False)

train_tracker.start()       # Start the Emission Tracker
tracemalloc.start()         # Start the RAM counter
t0 = time.perf_counter()    # Start the stopwatch

rf = RandomForestClassifier(
    n_estimators=10,
    max_depth=6,
    min_samples_split=2,
    max_features="log2",
    random_state=42,
    n_jobs=1
)
rf.fit(X_train, y_train)

train_time = (time.perf_counter() - t0)
_, train_peak_ram = tracemalloc.get_traced_memory()

tracemalloc.stop()                                                  # Stop the RAM counter
train_emissions = train_tracker.stop()                              # CO2 (kg)
train_energy = train_tracker.final_emissions_data.energy_consumed   # Energy (kWh)

# 4. INFERENCE MEASUREMENTS
inf_tracker = EmissionsTracker(log_level="error", save_to_file=False)

inf_tracker.start()         # Start the Emission Tracker
tracemalloc.start()         # Start the RAM counter
t0 = time.perf_counter()    # Start the stopwatch

y_pred = rf.predict(X_test)

inf_time = (time.perf_counter() - t0)
_, inf_peak_ram = tracemalloc.get_traced_memory()

tracemalloc.stop()                                                  # Stop the RAM counter
inf_emissions = inf_tracker.stop()                                  # CO2 (kg)
inf_energy = inf_tracker.final_emissions_data.energy_consumed       # Energy (kWh)

y_prob = rf.predict_proba(X_test)[:, 1]  # For ROC-AUC

# 5. RANDOM FOREST BENCHMARK: Metrics, Execution Time, Peak RAM & Energy
metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
metric_values = [
    accuracy_score(y_test, y_pred),
    precision_score(y_test, y_pred),
    recall_score(y_test, y_pred),
    f1_score(y_test, y_pred),
    roc_auc_score(y_test, y_prob)
]

phases = ['Train', 'Predict']
times = [train_time, inf_time]
rams_mb = [train_peak_ram / (1024**2), inf_peak_ram / (1024**2)]
energies_mwh = [train_energy * 1e6, inf_energy * 1e6]  # Convert kWh to mWh for readability

# Create 2x2 subplot grid
fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))

# Top-Left: Classification Metrics
bars1 = axes[0, 0].bar(metric_names, metric_values, color='#2b7bba')
axes[0, 0].set_title('Random Forest Performance Metrics')
axes[0, 0].set_ylim(0.95, 1.005)
axes[0, 0].grid(axis='y', linestyle='--', alpha=0.6)
axes[0, 0].bar_label(bars1, fmt='%.4f', padding=3)

# Top-Right: Execution Time (s)
bars2 = axes[0, 1].bar(phases, times, color=['#4daf4a', '#e41a1c'])
axes[0, 1].set_title('Random Forest Execution Time (s)')
axes[0, 1].set_ylabel('Time (s)')
axes[0, 1].grid(axis='y', linestyle='--', alpha=0.6)
axes[0, 1].bar_label(bars2, fmt='%.4f s', padding=3)

# Bottom-Left: Peak RAM Usage (MB)
bars3 = axes[1, 0].bar(phases, rams_mb, color=['#984ea3', '#ff7f00'])
axes[1, 0].set_title('Random Forest Peak RAM Usage (MB)')
axes[1, 0].set_ylabel('Memory (MB)')
axes[1, 0].grid(axis='y', linestyle='--', alpha=0.6)
axes[1, 0].bar_label(bars3, fmt='%.2f MB', padding=3)

# Bottom-Right: Energy Consumption (mWh)
bars4 = axes[1, 1].bar(phases, energies_mwh, color=['#377eb8', '#a65628'])
axes[1, 1].set_title('Random Forest Energy Consumption (mWh)')
axes[1, 1].set_ylabel('Energy (mWh)')
axes[1, 1].grid(axis='y', linestyle='--', alpha=0.6)
axes[1, 1].bar_label(bars4, fmt='%.2f mWh', padding=3)

for ax in [axes[0, 1], axes[1, 0], axes[1, 1]]:
    ax.margins(y=0.15)

plt.tight_layout()
plt.show()