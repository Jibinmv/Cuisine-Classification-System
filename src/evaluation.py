import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
import os


def evaluate_models(models: dict, X_test, y_test) -> pd.DataFrame:
    """Evaluate multiple models and return a comparison DataFrame."""
    print("\n" + "="*60)
    print("STEP 6: MODEL EVALUATION")
    print("="*60)
    
    results = []
    
    for name, pipeline in models.items():
        y_pred = pipeline.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        results.append({
            'Model': name,
            'Accuracy': round(acc, 4),
            'Precision': round(prec, 4),
            'Recall': round(rec, 4),
            'F1-Score': round(f1, 4)
        })
        
        print(f"\n--- {name} ---")
        print(f"Accuracy:  {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall:    {rec:.4f}")
        print(f"F1-Score:  {f1:.4f}")
    
    comparison_df = pd.DataFrame(results)
    
    print("\n" + "-"*65)
    print(f"{'Model':<25} {'Accuracy':<12} {'Precision':<12} {'Recall':<10} {'F1':<10}")
    print("-"*65)
    for _, row in comparison_df.iterrows():
        print(f"{row['Model']:<25} {row['Accuracy']:<12} {row['Precision']:<12} {row['Recall']:<10} {row['F1-Score']:<10}")
    print("-"*65)
    
    return comparison_df


def cuisine_performance_analysis(pipeline, X_test, y_test) -> pd.DataFrame:
    """Analyze model performance for each cuisine class."""
    print("\n" + "="*60)
    print("STEP 7: CUISINE-WISE PERFORMANCE ANALYSIS")
    print("="*60)
    
    y_pred = pipeline.predict(X_test)
    
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    
    cuisine_data = []
    for cuisine, metrics in report.items():
        if cuisine in ['accuracy', 'macro avg', 'weighted avg']:
            continue
        cuisine_data.append({
            'Cuisine': cuisine,
            'Samples': int(metrics['support']),
            'Precision': round(metrics['precision'], 4),
            'Recall': round(metrics['recall'], 4),
            'F1-Score': round(metrics['f1-score'], 4)
        })
    
    cuisine_df = pd.DataFrame(cuisine_data).sort_values('Cuisine').reset_index(drop=True)
    
    print(f"\nTotal cuisine classes evaluated: {len(cuisine_df)}")
    print(f"\nTop 15 cuisines by sample count:")
    top15 = cuisine_df.sort_values('Samples', ascending=False).head(15)
    print(top15.to_string(index=False))
    
    # Identify low-support classes
    low_support = cuisine_df[cuisine_df['Samples'] < 10]
    if len(low_support) > 0:
        print(f"\n[!] {len(low_support)} cuisine classes have fewer than 10 test samples.")
        print("  Performance metrics for these classes may be unreliable.")
    
    print("\n--- Factors Affecting Classification Performance ---")
    print("- Class imbalance: Some cuisines have significantly more restaurants than others.")
    print("- Multi-cuisine restaurants: The original Cuisines field contains multiple cuisines;")
    print("  using only the primary cuisine loses information and introduces noise.")
    print("- Feature overlap: Restaurants across different cuisines may share similar")
    print("  attributes (cost, rating, city), making them hard to distinguish.")
    print("- Insufficient samples: Rare cuisines have too few examples for reliable learning.")
    print("- Noisy labels: Cuisine categorization can be subjective and inconsistent.")
    
    return cuisine_df


def get_classification_report_df(pipeline, X_test, y_test) -> pd.DataFrame:
    """Get classification report as a DataFrame."""
    y_pred = pipeline.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report).transpose()
    report_df = report_df.round(4)
    return report_df


def get_predictions_df(pipeline, X_test, y_test) -> pd.DataFrame:
    """Create a DataFrame with actual vs predicted cuisines and probabilities."""
    y_pred = pipeline.predict(X_test)
    
    pred_df = pd.DataFrame({
        'Actual_Cuisine': y_test.values,
        'Predicted_Cuisine': y_pred
    })
    
    if hasattr(pipeline, 'predict_proba'):
        try:
            probas = pipeline.predict_proba(X_test)
            classes = pipeline.classes_
            # Add probability of the predicted class
            pred_proba = []
            for i, pred in enumerate(y_pred):
                idx = list(classes).index(pred)
                pred_proba.append(round(probas[i][idx], 4))
            pred_df['Prediction_Probability'] = pred_proba
        except Exception:
            pass
    
    return pred_df


def get_feature_importance_df(pipeline, feature_names: list) -> pd.DataFrame:
    """Extract feature importances from a Random Forest pipeline."""
    classifier = pipeline.named_steps['classifier']
    importances = classifier.feature_importances_
    
    fi_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=False).reset_index(drop=True)
    
    return fi_df


# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================

def plot_cuisine_distribution(y: pd.Series, output_dir: str, top_n: int = 15) -> None:
    """Plot distribution of top N primary cuisines."""
    os.makedirs(output_dir, exist_ok=True)
    
    counts = y.value_counts().head(top_n)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.barh(counts.index[::-1], counts.values[::-1], color=sns.color_palette('viridis', top_n))
    ax.set_xlabel('Number of Restaurants', fontsize=12)
    ax.set_ylabel('Primary Cuisine', fontsize=12)
    ax.set_title(f'Top {top_n} Cuisine Distribution', fontsize=14, fontweight='bold')
    
    # Add count labels
    for bar, val in zip(bars, counts.values[::-1]):
        ax.text(bar.get_width() + 5, bar.get_y() + bar.get_height()/2,
                str(val), va='center', fontsize=9)
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, 'cuisine_distribution.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filepath}")


def plot_model_comparison(comparison_df: pd.DataFrame, output_dir: str) -> None:
    """Plot model comparison bar chart."""
    os.makedirs(output_dir, exist_ok=True)
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    x = np.arange(len(metrics))
    width = 0.3
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for i, (_, row) in enumerate(comparison_df.iterrows()):
        values = [row[m] for m in metrics]
        offset = (i - (len(comparison_df) - 1) / 2) * width
        bars = ax.bar(x + offset, values, width, label=row['Model'], alpha=0.85)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=9)
    
    ax.set_xlabel('Metric', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Comparison: Logistic Regression vs Random Forest', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, min(1.0, comparison_df[metrics].max().max() + 0.15))
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, 'model_comparison.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filepath}")


def plot_confusion_matrix(pipeline, X_test, y_test, output_dir: str, top_n: int = 15) -> None:
    """Plot confusion matrix for the model. Shows top N classes by support for readability."""
    os.makedirs(output_dir, exist_ok=True)
    
    y_pred = pipeline.predict(X_test)
    
    # Get top N classes by frequency in test set
    top_classes = y_test.value_counts().head(top_n).index.tolist()
    
    # Filter to only include top classes
    mask = y_test.isin(top_classes) & pd.Series(y_pred, index=y_test.index).isin(top_classes)
    y_test_filtered = y_test[mask]
    y_pred_filtered = pd.Series(y_pred, index=y_test.index)[mask]
    
    labels = sorted(top_classes)
    cm = confusion_matrix(y_test_filtered, y_pred_filtered, labels=labels)
    
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels, ax=ax,
                linewidths=0.5, linecolor='gray')
    ax.set_xlabel('Predicted Cuisine', fontsize=12)
    ax.set_ylabel('Actual Cuisine', fontsize=12)
    ax.set_title(f'Confusion Matrix - Random Forest (Top {top_n} Cuisines)', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, 'confusion_matrix.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filepath}")


def plot_cuisine_performance(cuisine_df: pd.DataFrame, output_dir: str, top_n: int = 15) -> None:
    """Plot precision, recall, F1 for top N cuisines by sample count."""
    os.makedirs(output_dir, exist_ok=True)
    
    top = cuisine_df.sort_values('Samples', ascending=False).head(top_n)
    
    fig, ax = plt.subplots(figsize=(14, 7))
    x = np.arange(len(top))
    width = 0.25
    
    ax.bar(x - width, top['Precision'], width, label='Precision', color='#2196F3', alpha=0.85)
    ax.bar(x, top['Recall'], width, label='Recall', color='#4CAF50', alpha=0.85)
    ax.bar(x + width, top['F1-Score'], width, label='F1-Score', color='#FF9800', alpha=0.85)
    
    ax.set_xlabel('Cuisine', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title(f'Classification Performance by Cuisine (Top {top_n})', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(top['Cuisine'], rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, 1.1)
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, 'cuisine_performance.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filepath}")


def plot_feature_importance(fi_df: pd.DataFrame, output_dir: str, top_n: int = 20) -> None:
    """Plot top N feature importances."""
    os.makedirs(output_dir, exist_ok=True)
    
    top = fi_df.head(top_n)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    bars = ax.barh(top['Feature'][::-1], top['Importance'][::-1],
                   color=sns.color_palette('magma', top_n))
    ax.set_xlabel('Importance', fontsize=12)
    ax.set_ylabel('Feature', fontsize=12)
    ax.set_title(f'Top {top_n} Feature Importances (Random Forest)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, 'feature_importance.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filepath}")


def save_results(comparison_df, cuisine_df, pred_df, fi_df,
                 lr_report_df, rf_report_df, output_dir: str) -> None:
    """Save all result DataFrames to CSV."""
    print("\n" + "="*60)
    print("STEP 8: SAVING RESULTS")
    print("="*60)
    
    os.makedirs(output_dir, exist_ok=True)
    
    files = {
        'model_comparison.csv': comparison_df,
        'cuisine_performance.csv': cuisine_df,
        'predictions.csv': pred_df,
        'feature_importance.csv': fi_df,
        'classification_report_logistic_regression.csv': lr_report_df,
        'classification_report_random_forest.csv': rf_report_df,
    }
    
    for filename, df in files.items():
        filepath = os.path.join(output_dir, filename)
        df.to_csv(filepath, index=True)
        print(f"Saved: {filepath}")
