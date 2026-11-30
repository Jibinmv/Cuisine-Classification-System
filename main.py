
import os
import sys
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import joblib

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.preprocessing import load_data, explore_data, preprocess_data, get_features_and_target
from src.model import split_data, train_models, save_model, get_feature_names
from src.evaluation import (
    evaluate_models, cuisine_performance_analysis,
    get_classification_report_df, get_predictions_df, get_feature_importance_df,
    plot_cuisine_distribution, plot_model_comparison,
    plot_confusion_matrix, plot_cuisine_performance,
    plot_feature_importance, save_results
)


def main():
    """Execute the complete cuisine classification pipeline."""
    
    # Project paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_PATH = os.path.join(BASE_DIR, 'data', 'restaurants.csv')
    FIGURES_DIR = os.path.join(BASE_DIR, 'outputs', 'figures')
    RESULTS_DIR = os.path.join(BASE_DIR, 'outputs', 'results')
    MODEL_DIR = os.path.join(BASE_DIR, 'models')
    MODEL_PATH = os.path.join(MODEL_DIR, 'random_forest_cuisine_classifier.joblib')
    
    # Ensure output directories exist
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # Header
    print("\n" + "="*60)
    print("   COGNIFYZ TECHNOLOGIES - ML INTERNSHIP")
    print("   TASK 3: CUISINE CLASSIFICATION")
    print("="*60)
    
    # ----- STEP 1: Load and Explore -----
    df = load_data(DATA_PATH)
    explore_data(df)
    
    # ----- STEP 2: Preprocess -----
    df = preprocess_data(df)
    
    # ----- STEP 3: Feature Selection -----
    X, y, numerical_features, categorical_features = get_features_and_target(df)
    
    # ----- STEP 4: Train/Test Split -----
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # ----- STEP 5: Model Training -----
    lr_pipeline, rf_pipeline = train_models(
        X_train, y_train, numerical_features, categorical_features
    )
    
    # ----- STEP 6: Model Evaluation -----
    models = {
        'Logistic Regression': lr_pipeline,
        'Random Forest': rf_pipeline
    }
    comparison_df = evaluate_models(models, X_test, y_test)
    
    # ----- STEP 7: Cuisine-wise Performance -----
    cuisine_df = cuisine_performance_analysis(rf_pipeline, X_test, y_test)
    
    # ----- Generate Visualizations -----
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    
    plot_cuisine_distribution(y, FIGURES_DIR)
    plot_model_comparison(comparison_df, FIGURES_DIR)
    plot_confusion_matrix(rf_pipeline, X_test, y_test, FIGURES_DIR)
    plot_cuisine_performance(cuisine_df, FIGURES_DIR)
    
    # Feature importance
    feature_names = get_feature_names(rf_pipeline)
    fi_df = get_feature_importance_df(rf_pipeline, feature_names)
    plot_feature_importance(fi_df, FIGURES_DIR)
    
    # ----- STEP 8: Save Results -----
    lr_report_df = get_classification_report_df(lr_pipeline, X_test, y_test)
    rf_report_df = get_classification_report_df(rf_pipeline, X_test, y_test)
    pred_df = get_predictions_df(rf_pipeline, X_test, y_test)
    
    save_results(
        comparison_df, cuisine_df, pred_df, fi_df,
        lr_report_df, rf_report_df, RESULTS_DIR
    )
    
    # Save trained model
    save_model(rf_pipeline, MODEL_PATH)
    
    # Also save feature columns metadata for app.py
    import json
    import sklearn
    metadata = {
        'numerical_features': numerical_features,
        'categorical_features': categorical_features,
        'feature_columns': list(X.columns),
        'package_versions': {
            'python': sys.version,
            'scikit-learn': sklearn.__version__,
            'joblib': joblib.__version__,
            'numpy': np.__version__,
            'pandas': pd.__version__,
        }
    }
    metadata_path = os.path.join(MODEL_DIR, 'model_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Model metadata saved to: {metadata_path}")
    
    # Final summary
    print("\n" + "="*60)
    print("   PROJECT EXECUTION COMPLETED SUCCESSFULLY")
    print("="*60)
    print(f"\nResults saved to:")
    print(f"  {RESULTS_DIR}")
    print(f"\nFigures saved to:")
    print(f"  {FIGURES_DIR}")
    print(f"\nTrained model saved to:")
    print(f"  {MODEL_PATH}")
    print(f"\nTo launch the Streamlit app:")
    print(f"  python -m streamlit run app.py")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()
