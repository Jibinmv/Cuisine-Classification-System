import pandas as pd
import numpy as np

def load_data(filepath: str) -> pd.DataFrame:
    """Load CSV with encoding fallback (utf-8, then latin-1)."""
    for enc in ['utf-8', 'latin-1']:
        try:
            df = pd.read_csv(filepath, encoding=enc)
            return df
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Cannot read {filepath} with supported encodings.")


def explore_data(df: pd.DataFrame) -> None:
    """Print dataset shape, columns, dtypes, missing values, duplicates, and descriptive stats."""
    print("\n" + "="*60)
    print("STEP 1: DATA LOADING AND EXPLORATION")
    print("="*60)
    print(f"\nDataset Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"\nColumn Names:\n{list(df.columns)}")
    print(f"\nData Types:")
    print(df.dtypes.to_string())
    print(f"\nMissing Values:")
    missing = df.isnull().sum()
    print(missing[missing > 0].to_string() if missing.sum() > 0 else "No missing values found.")
    print(f"\nDuplicate Rows: {df.duplicated().sum()}")
    print(f"\nDescriptive Statistics (Numerical):")
    print(df.describe().to_string())


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and preprocess the dataset."""
    print("\n" + "="*60)
    print("STEP 2: DATA PREPROCESSING")
    print("="*60)
    
    df = df.copy()
    
    # Strip whitespace and BOM characters from column names
    df.columns = df.columns.str.strip().str.lstrip('\ufeff')
    
    # Remove duplicate rows
    n_dupes = df.duplicated().sum()
    if n_dupes > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"Removed {n_dupes} duplicate rows.")
    else:
        print("No duplicate rows found.")
    
    # Create Primary_Cuisine from Cuisines
    df['Primary_Cuisine'] = df['Cuisines'].astype(str).str.split(',').str[0].str.strip()
    
    # Remove rows with missing/invalid Primary_Cuisine
    invalid_mask = (
        df['Primary_Cuisine'].isna() |
        (df['Primary_Cuisine'] == '') |
        (df['Primary_Cuisine'] == 'nan') |
        (df['Primary_Cuisine'] == 'NaN')
    )
    n_removed = invalid_mask.sum()
    df = df[~invalid_mask].reset_index(drop=True)
    print(f"Removed {n_removed} rows with missing/invalid Primary_Cuisine.")
    print(f"Unique cuisines: {df['Primary_Cuisine'].nunique()}")
    
    # Convert Yes/No columns to binary (1/0)
    yes_no_cols = ['Has Table booking', 'Has Online delivery', 'Is delivering now', 'Switch to order menu']
    for col in yes_no_cols:
        if col in df.columns:
            df[col] = df[col].map({'Yes': 1, 'No': 0})
            print(f"Converted '{col}' from Yes/No to 1/0.")
    
    # Clean string columns
    str_cols = df.select_dtypes(include='object').columns
    for col in str_cols:
        df[col] = df[col].str.strip()
    
    print(f"\nPreprocessed dataset shape: {df.shape}")
    print(f"Primary Cuisine distribution (top 10):")
    print(df['Primary_Cuisine'].value_counts().head(10).to_string())
    
    return df


def get_features_and_target(df: pd.DataFrame):
    """Select features and target. Returns X, y, numerical_features, categorical_features."""
    print("\n" + "="*60)
    print("STEP 3: FEATURE SELECTION")
    print("="*60)
    
    # Columns to exclude from features
    exclude_cols = [
        'Restaurant ID', 'Restaurant Name', 'Cuisines', 'Primary_Cuisine',
        'Address', 'Locality', 'Locality Verbose',
        'Longitude', 'Latitude',  # geographic coords are noisy without geo-encoding
        'Rating color', 'Rating text',  # derived from Aggregate rating
        'Currency',  # high cardinality, correlates with Country Code
        'Country Code',  # will use City instead which is more granular
        'Switch to order menu'  # almost all 0, no variance
    ]
    
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    
    # Separate numerical and categorical
    numerical_features = []
    categorical_features = []
    
    for col in feature_cols:
        if pd.api.types.is_numeric_dtype(df[col]):
            numerical_features.append(col)
        elif pd.api.types.is_string_dtype(df[col]) or df[col].dtype == 'object':
            categorical_features.append(col)
    
    X = df[feature_cols]
    y = df['Primary_Cuisine']
    
    print(f"\nNumerical features ({len(numerical_features)}): {numerical_features}")
    print(f"Categorical features ({len(categorical_features)}): {categorical_features}")
    print(f"Target: Primary_Cuisine")
    print(f"Total features: {len(feature_cols)}")
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    
    return X, y, numerical_features, categorical_features
