import sys
import os
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_curve, auc
)
from sklearn.preprocessing import label_binarize
from itertools import cycle
import json

DATA_DIR = os.path.join(BASE_DIR, 'data')
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')
FIGURES_DIR = os.path.join(BASE_DIR, 'report', 'figures')
MODEL_DIR = os.path.join(BASE_DIR, 'model')

os.makedirs(FIGURES_DIR, exist_ok=True)

DEFECT_NAMES = {
    0: 'Sin defecto',
    1: 'Grieta superficial',
    2: 'Deformaci\u00f3n',
    3: 'Corrosi\u00f3n',
    4: 'Impureza material',
}

def load_results():
    with open(os.path.join(REPORTS_DIR, 'test_results.json'), 'r') as f:
        results = json.load(f)
    test_probs = np.load(os.path.join(REPORTS_DIR, 'test_probs.npy'))
    test_targets = np.load(os.path.join(REPORTS_DIR, 'test_targets.npy'))
    test_preds = np.load(os.path.join(REPORTS_DIR, 'test_preds.npy'))
    history = np.load(os.path.join(REPORTS_DIR, 'history.npz'), allow_pickle=True)
    return results, test_probs, test_targets, test_preds, history

def plot_learning_curves(history, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history['train_loss'], label='Train Loss', linewidth=2)
    axes[0].plot(history['val_loss'], label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Curvas de P\u00e9rdida (Loss)', fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history['train_acc'], label='Train Accuracy', linewidth=2)
    axes[1].plot(history['val_acc'], label='Val Accuracy', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].set_title('Curvas de Precisi\u00f3n (Accuracy)', fontsize=13, fontweight='bold')
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Learning curves saved to {save_path}")

def plot_confusion_matrix(cm, save_path):
    plt.figure(figsize=(10, 8))
    labels = [DEFECT_NAMES[i] for i in range(cm.shape[0])]

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels,
                annot_kws={'size': 12})
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title('Matriz de Confusi\u00f3n', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right', fontsize=10)
    plt.yticks(rotation=0, fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix saved to {save_path}")

def plot_roc_curves(test_targets, test_probs, save_path):
    n_classes = test_probs.shape[1]
    y_bin = label_binarize(test_targets, classes=range(n_classes))

    fpr, tpr, roc_auc = {}, {}, {}
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], test_probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    plt.figure(figsize=(10, 8))
    colors = cycle(['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])

    for i, color in zip(range(n_classes), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2,
                 label=f'{DEFECT_NAMES[i]} (AUC = {roc_auc[i]:.3f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Curvas ROC (One-vs-Rest)', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"ROC curves saved to {save_path}")

def print_classification_report(test_targets, test_preds):
    target_names = [DEFECT_NAMES[i] for i in sorted(DEFECT_NAMES.keys())]
    report = classification_report(test_targets, test_preds,
                                   target_names=target_names, digits=4)
    print("\nClassification Report:")
    print(report)

    with open(os.path.join(REPORTS_DIR, 'classification_report.txt'), 'w') as f:
        f.write("Classification Report\n")
        f.write("=" * 60 + "\n")
        f.write(report)
    print("Classification report saved to reports/classification_report.txt")

if __name__ == '__main__':
    results, test_probs, test_targets, test_preds, history = load_results()

    print("=== EVALUATION RESULTS ===")
    print(f"Test Accuracy:  {results['test_accuracy']:.4f}")
    print(f"Precision:      {results['test_precision_weighted']:.4f}")
    print(f"Recall:         {results['test_recall_weighted']:.4f}")
    print(f"F1-Score:       {results['test_f1_weighted']:.4f}")

    print_classification_report(test_targets, test_preds)

    cm = np.array(results['confusion_matrix'])
    plot_confusion_matrix(cm, os.path.join(FIGURES_DIR, 'confusion_matrix.png'))

    plot_learning_curves(history, os.path.join(FIGURES_DIR, 'learning_curve.png'))

    plot_roc_curves(test_targets, test_probs, os.path.join(FIGURES_DIR, 'roc_curves.png'))

    print("\nAll evaluation figures generated in report/figures/")
