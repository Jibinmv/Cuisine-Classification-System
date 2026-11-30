import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import joblib
import os


def build_preprocessor(numerical_features: list, categorical_features: list) -> ColumnTransformer:
    """Build a ColumnTransformer for numerical and categorical features."""
    numerical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_pipeline, numerical_features),
            ('cat', categorical_pipeline, categorical_features)
        ],
        remainder='drop'
    )
    
    return preprocessor


def split_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42):
    """Split data into train/test sets with stratification if possible."""
    print("\n" + "="*60)
    print("STEP 4: TRAIN/TEST SPLIT")
    print("="*60)
    
    # Check minimum class frequency for stratification
    class_counts = y.value_counts()
    min_count = class_counts.min()
    
    # Filter out classes with very few samples (< 2) to enable stratification
    if min_count < 2:
        valid_classes = class_counts[class_counts >= 2].index
        mask = y.isin(valid_classes)
        X = X[mask]
        y = y[mask]
        removed = (~mask).sum()
        print(f"Removed {removed} samples from {(class_counts < 2).sum()} classes with < 2 samples for stratification.")
    
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        print("Stratified split: Yes")
    except ValueError as e:
        print(f"Stratified split failed ({e}), using random split.")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        print("Stratified split: No (fallback to random)")
    
    print(f"\nTraining samples: {X_train.shape[0]}")
    print(f"Testing samples: {X_test.shape[0]}")
    print(f"Number of cuisine classes: {y.nunique()}")
    
    return X_train, X_test, y_train, y_test


def train_models(X_train, y_train, numerical_features, categorical_features):
    """Train Logistic Regression and Random Forest models."""
    print("\n" + "="*60)
    print("STEP 5: MODEL TRAINING")
    print("="*60)
    
    preprocessor = build_preprocessor(numerical_features, categorical_features)
    
    # Logistic Regression
    print("\nTraining Logistic Regression...")
    lr_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(
            max_iter=1000,
            random_state=42,
            class_weight='balanced',
            solver='lbfgs'
        ))
    ])
    lr_pipeline.fit(X_train, y_train)
    print("Logistic Regression training complete.")
    
    # Random Forest
    print("\nTraining Random Forest...")
    rf_pipeline = Pipeline([
        ('preprocessor', build_preprocessor(numerical_features, categorical_features)),
        ('classifier', RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight='balanced_subsample',
            n_jobs=-1
        ))
    ])
    rf_pipeline.fit(X_train, y_train)
    print("Random Forest training complete.")
    
    return lr_pipeline, rf_pipeline


def save_model(pipeline, filepath: str) -> None:
    """Save a trained pipeline to disk using joblib."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(pipeline, filepath)
    print(f"Model saved to: {filepath}")


def load_model(filepath: str):
    """Load a trained pipeline from disk."""
    return joblib.load(filepath)


def get_feature_names(pipeline) -> list:
    """Extract feature names from a fitted pipeline's ColumnTransformer."""
    preprocessor = pipeline.named_steps['preprocessor']
    feature_names = []
    
    for name, transformer, columns in preprocessor.transformers_:
        if name == 'num':
            feature_names.extend(columns)
        elif name == 'cat':
            encoder = transformer.named_steps['encoder']
            cat_features = encoder.get_feature_names_out(columns)
            feature_names.extend(cat_features)
    
    return feature_names
