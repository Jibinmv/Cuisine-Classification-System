

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os

# Page configuration
st.set_page_config(
    page_title="Cuisine Classification System",
    page_icon="🍽️",
    layout="wide"
)

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'random_forest_cuisine_classifier.joblib')
METADATA_PATH = os.path.join(BASE_DIR, 'models', 'model_metadata.json')
RESULTS_DIR = os.path.join(BASE_DIR, 'outputs', 'results')


@st.cache_resource
def load_model():
    """Load the trained model and metadata."""
    if not os.path.exists(MODEL_PATH):
        return None, None
    pipeline = joblib.load(MODEL_PATH)
    with open(METADATA_PATH, 'r') as f:
        metadata = json.load(f)
    return pipeline, metadata


def load_metrics():
    """Load evaluation metrics from saved results."""
    try:
        comparison = pd.read_csv(os.path.join(RESULTS_DIR, 'model_comparison.csv'), index_col=0)
        return comparison
    except FileNotFoundError:
        return None


def main():
    st.title("🍽️ Cuisine Classification System")
    st.markdown("**Cognifyz Technologies - ML Internship | Task 3**")
    st.markdown("---")
    
    # Load model
    pipeline, metadata = load_model()
    
    if pipeline is None:
        st.error(
            "⚠️ Trained model not found. Please run `python main.py` first to train the model."
        )
        return
    
    # Get unique values for categorical inputs from the training data
    # Load the original dataset for reference values
    data_path = os.path.join(BASE_DIR, 'data', 'restaurants.csv')
    try:
        ref_df = pd.read_csv(data_path, encoding='latin-1')
    except Exception:
        ref_df = pd.read_csv(data_path)
    
    # Sidebar - Restaurant Information
    st.sidebar.header("🏪 Restaurant Information")
    st.sidebar.markdown("Enter restaurant details to predict its cuisine.")
    
    # City input
    if 'City' in metadata.get('categorical_features', []):
        cities = sorted(ref_df['City'].dropna().unique().tolist())
        city = st.sidebar.selectbox("City", cities, index=0)
    
    # Numerical inputs
    avg_cost = st.sidebar.number_input(
        "Average Cost for Two", min_value=0, max_value=999999, value=500, step=50
    )
    
    price_range = st.sidebar.slider("Price Range", min_value=1, max_value=4, value=2)
    
    agg_rating = st.sidebar.slider(
        "Aggregate Rating", min_value=0.0, max_value=5.0, value=3.5, step=0.1
    )
    
    votes = st.sidebar.number_input(
        "Votes", min_value=0, max_value=100000, value=100, step=10
    )
    
    # Binary inputs
    has_online_delivery = st.sidebar.selectbox("Has Online Delivery", ["No", "Yes"])
    has_table_booking = st.sidebar.selectbox("Has Table Booking", ["No", "Yes"])
    is_delivering_now = st.sidebar.selectbox("Is Delivering Now", ["No", "Yes"])
    
    # Build input DataFrame matching feature columns
    input_data = {}
    feature_cols = metadata.get('feature_columns', [])
    
    for col in feature_cols:
        if col == 'City':
            input_data[col] = city
        elif col == 'Average Cost for two':
            input_data[col] = avg_cost
        elif col == 'Price range':
            input_data[col] = price_range
        elif col == 'Aggregate rating':
            input_data[col] = agg_rating
        elif col == 'Votes':
            input_data[col] = votes
        elif col == 'Has Online delivery':
            input_data[col] = 1 if has_online_delivery == "Yes" else 0
        elif col == 'Has Table booking':
            input_data[col] = 1 if has_table_booking == "Yes" else 0
        elif col == 'Is delivering now':
            input_data[col] = 1 if is_delivering_now == "Yes" else 0
        else:
            # Default for any other numerical feature
            if col in metadata.get('numerical_features', []):
                input_data[col] = 0
            else:
                input_data[col] = 'Unknown'
    
    input_df = pd.DataFrame([input_data])
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Predict button
        if st.button("🔮 Predict Cuisine", type="primary", use_container_width=True):
            prediction = pipeline.predict(input_df)[0]
            
            st.success(f"### 🎯 Predicted Cuisine: **{prediction}**")
            
            # Show top 3 probabilities
            if hasattr(pipeline, 'predict_proba'):
                try:
                    probas = pipeline.predict_proba(input_df)[0]
                    classes = pipeline.classes_
                    top_indices = np.argsort(probas)[::-1][:3]
                    
                    st.markdown("#### Top 3 Predicted Cuisines")
                    st.caption("*These are model probabilities, not guaranteed real-world accuracy.*")
                    
                    for rank, idx in enumerate(top_indices, 1):
                        prob = probas[idx]
                        cuisine = classes[idx]
                        emoji = ["🥇", "🥈", "🥉"][rank - 1]
                        st.markdown(f"{emoji} **{cuisine}** — {prob:.1%}")
                        st.progress(float(prob))
                except Exception:
                    pass
    
    with col2:
        # Model metrics
        st.markdown("### 📊 Model Performance (Test Set)")
        metrics_df = load_metrics()
        if metrics_df is not None:
            rf_row = metrics_df[metrics_df['Model'] == 'Random Forest']
            if not rf_row.empty:
                row = rf_row.iloc[0]
                st.metric("Accuracy", f"{row['Accuracy']:.2%}")
                st.metric("Precision", f"{row['Precision']:.2%}")
                st.metric("Recall", f"{row['Recall']:.2%}")
                st.metric("F1-Score", f"{row['F1-Score']:.2%}")
        else:
            st.info("Run `python main.py` first to generate metrics.")
    
    # How the Model Works
    st.markdown("---")
    st.markdown("### 🔧 How the Model Works")
    st.markdown("""
    ```
    Restaurant Features (City, Cost, Rating, Votes, ...)
            ↓
    Data Preprocessing (Imputation, Scaling, Encoding)
            ↓
    Encoded Features (Numerical + One-Hot Encoded)
            ↓
    Random Forest Classifier (200 trees, balanced classes)
            ↓
    Predicted Cuisine
    ```
    """)
    
    # Model Limitations
    st.markdown("### ⚠️ Model Limitations")
    st.markdown("""
    - **Class Imbalance**: Some cuisines have significantly more training samples than others,
      which can bias predictions toward majority classes.
    - **Multi-Cuisine Restaurants**: Many restaurants serve multiple cuisines; only the primary
      (first listed) cuisine is used as the target, losing some information.
    - **Limited Features**: The model uses a small number of restaurant attributes. Richer
      features (menu items, ingredients, reviews) could improve accuracy.
    - **Noisy Labels**: Cuisine categorization is subjective and may vary across data sources.
    - **Dataset-Specific**: Performance is measured on and specific to this particular dataset
      and may not generalize to other restaurant datasets or regions.
    """)
    
    # Footer
    st.markdown("---")
    st.caption("Cognifyz Technologies — ML Internship Task 3 | Cuisine Classification System")


if __name__ == '__main__':
    main()
