"""
main.py
Intelligent Firewall Log Anomaly Detection System
Combines: Random Forest · SVM · Isolation Forest · Neural Network (PyTorch)
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from sklearn.model_selection import train_test_split

# ── local modules ──
from data.generate_dataset      import *   # builds the CSV
from src.preprocessing          import load_and_clean, encode_labels, scale_features
from src.features               import engineer_features, get_feature_list
from src.models                 import (train_random_forest, train_svm,
                                         train_isolation_forest, isolation_forest_predict,
                                         train_neural_network, nn_predict)
from src.evaluation             import full_report, binary_anomaly_report
from dashboard.visualization    import (plot_eda, plot_confusion_matrices,
                                         plot_model_comparison, plot_feature_importance,
                                         plot_nn_loss)

print("=" * 65)
print("  INTELLIGENT FIREWALL LOG ANOMALY DETECTION SYSTEM")
print("  Big Data Security Project | CICIDS2017-style Dataset")
print("=" * 65)


# 1. DATA
print("\n[1/6] Loading & Preprocessing Data...")
df = load_and_clean("data/network_logs.csv")
df = engineer_features(df)
df, le = encode_labels(df)

label_names = list(le.classes_)
print(f"   Labels : {label_names}")
print(f"   Samples: {len(df)}")
for lbl in label_names:
    n = (df["Label"] == lbl).sum()
    print(f"     {lbl:<12} {n:>5}  ({n/len(df)*100:.1f}%)")


# 2. EDA VISUALIZATION

print("\n[2/6] Generating EDA Dashboard...")
plot_eda(df, save_path="eda_dashboard.png")

# 
# 3. PREPARE FEATURES
# 
print("\n[3/6] Feature Engineering & Splitting...")
feature_list = get_feature_list()
X = df[feature_list].values
y = df["Label_enc"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

X_train_s, X_test_s, _ = scale_features(X_train, X_test)
print(f"   Train: {len(X_train)}  |  Test: {len(X_test)}")
print(f"   Features used: {len(feature_list)}")

# 
# 4. TRAIN & EVALUATE 4 MODELS
# 
print("\n[4/6] Training & Evaluating Models...")
results = []

#  Model 1: Random Forest 
print("\n  Training Random Forest...")
rf = train_random_forest(X_train, y_train)
rf_pred = rf.predict(X_test)
res_rf = full_report(y_test, rf_pred, label_names, "Random Forest")
results.append(res_rf)

#  Model 2: SVM 
print("\n  Training SVM (RBF kernel)...")
svm = train_svm(X_train_s, y_train)
svm_pred = svm.predict(X_test_s)
res_svm = full_report(y_test, svm_pred, label_names, "Support Vector Machine")
results.append(res_svm)

#  Model 3: Isolation Forest 
print("\n  Training Isolation Forest (anomaly detection)...")
iso = train_isolation_forest(X_train)
iso_pred = isolation_forest_predict(iso, X_test)
y_test_binary = (y_test != label_names.index("NORMAL") if "NORMAL" in label_names
                 else (y_test > 0)).astype(int)
# Recompute: NORMAL class index
normal_idx = list(le.classes_).index("NORMAL")
y_test_binary = (y_test != normal_idx).astype(int)
res_iso = binary_anomaly_report(y_test_binary, iso_pred, "Isolation Forest")
results.append(res_iso)

#  Model 4: Neural Network (PyTorch) 
print("\n  Training Neural Network (PyTorch)...")
num_classes = len(label_names)
nn_model, losses = train_neural_network(X_train_s, y_train, num_classes, epochs=50)
nn_pred = nn_predict(nn_model, X_test_s)
res_nn = full_report(y_test, nn_pred, label_names, "Neural Network (PyTorch)")
results.append(res_nn)

# 
# 5. VISUALIZATIONS
# 
print("\n[5/6] Generating Visualizations...")
plot_confusion_matrices(results, label_names, save_path="confusion_matrices.png")
plot_model_comparison(results,                save_path="model_comparison.png")
plot_feature_importance(rf, feature_list,     save_path="feature_importance.png")
plot_nn_loss(losses,                          save_path="nn_training_loss.png")

# 
# 6. FINAL SUMMARY
# 
print("\n[6/6] Final Summary")
print("=" * 65)
print(f"  {'Model':<30} {'Accuracy':>10} {'F1-Score':>10}")
print(f"  {'─'*50}")
for r in results:
    print(f"  {r['model']:<30} {r['accuracy']*100:>9.2f}%  {r['f1']*100:>9.2f}%")

best = max(results, key=lambda r: r["f1"])
print(f"\n  Best model → {best['model']}  (F1: {best['f1']*100:.2f}%)")

print("\n  Output files:")
for f in ["data/network_logs.csv", "eda_dashboard.png", "confusion_matrices.png",
          "model_comparison.png", "feature_importance.png", "nn_training_loss.png"]:
    print(f"    ✓ {f}")
print("=" * 65)
