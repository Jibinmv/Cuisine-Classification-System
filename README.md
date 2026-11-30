<<<<<<< HEAD
# 🍽️ Cuisine Classification System

**Cognifyz Technologies — Machine Learning Internship | Task 3**

---

## 📋 Project Objective

Develop a machine learning classification model that predicts the **primary cuisine** of a restaurant based on its attributes such as city, average cost, price range, rating, votes, and service options.

---

## 📝 Task 3 Description

The task requires:

1. Preprocessing the dataset by handling missing values and encoding categorical variables.
2. Splitting the dataset into training and testing sets.
3. Selecting and training classification algorithms (Logistic Regression and Random Forest).
4. Evaluating the model using accuracy, precision, recall, and F1-score.
5. Analyzing model performance across different cuisine classes.
6. Identifying challenges, limitations, and biases in the classification results.

---

## 📊 Dataset

- **File**: `data/restaurants.csv`
- **Rows**: ~9,551 restaurants
- **Columns**: 21 features including Restaurant ID, Name, City, Cuisines, Average Cost for Two, Price Range, Aggregate Rating, Votes, and service flags.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.8+ | Programming language |
| pandas | Data manipulation |
| NumPy | Numerical operations |
| scikit-learn | Machine learning |
| Matplotlib | Visualizations |
| Seaborn | Statistical visualizations |
| Streamlit | Interactive web application |
| joblib | Model serialization |

---

## 🔧 Data Preprocessing

- Stripped whitespace from column names and string values.
- Removed duplicate rows.
- Created `Primary_Cuisine` by extracting the first cuisine from the comma-separated `Cuisines` field.
- Removed rows with missing or invalid `Primary_Cuisine`.
- Converted Yes/No binary columns (`Has Table booking`, `Has Online delivery`, `Is delivering now`) to 1/0.
- Handled missing numerical values with median imputation.
- Handled missing categorical values with most-frequent imputation.

---

## 🎯 Target Variable

**`Primary_Cuisine`** — the first cuisine listed in the `Cuisines` column.

Example: `"North Indian, Chinese"` → `"North Indian"`

---

## ⚙️ Feature Engineering

- **Numerical features**: Average Cost for Two, Price Range, Aggregate Rating, Votes, Has Table Booking, Has Online Delivery, Is Delivering Now
- **Categorical features**: City
- **Pipeline**: `ColumnTransformer` with `StandardScaler` for numerical and `OneHotEncoder(handle_unknown='ignore')` for categorical features.
- Preprocessing is fitted **only on training data** to prevent data leakage.

---

## ✂️ Train/Test Split

- **Training**: 80%
- **Testing**: 20%
- **Stratification**: Applied (with fallback for rare classes)
- **Random state**: 42

---

## 🤖 Models Used

### 1. Logistic Regression (Baseline)
- `max_iter=1000`, `class_weight='balanced'`, `solver='lbfgs'`, `multi_class='multinomial'`

### 2. Random Forest Classifier (Main Model)
- `n_estimators=200`, `class_weight='balanced'`, `random_state=42`

---

## 📈 Evaluation Metrics

- **Accuracy**: Overall correctness
- **Precision** (weighted): Proportion of correct positive predictions
- **Recall** (weighted): Proportion of actual positives correctly identified
- **F1-Score** (weighted): Harmonic mean of precision and recall
- **Classification Report**: Per-class precision, recall, F1, and support
- **Confusion Matrix**: Visual error analysis

---

## 🍜 Cuisine-wise Analysis

Performance is analyzed per cuisine class. Factors affecting results:

- **Class imbalance**: Dominant cuisines (e.g., North Indian) have more training samples.
- **Multi-cuisine restaurants**: Only the primary cuisine is used; secondary cuisines are lost.
- **Feature overlap**: Restaurants of different cuisines may share similar costs, ratings, and locations.
- **Insufficient samples**: Rare cuisines have too few examples for reliable prediction.
- **Noisy labels**: Cuisine categorization can be subjective and inconsistent.

---

## 📊 Results

All results are saved in `outputs/results/`:

| File | Description |
|---|---|
| `model_comparison.csv` | Accuracy, Precision, Recall, F1 for both models |
| `classification_report_logistic_regression.csv` | Per-class metrics for LR |
| `classification_report_random_forest.csv` | Per-class metrics for RF |
| `cuisine_performance.csv` | Per-cuisine performance analysis |
| `predictions.csv` | Actual vs. predicted cuisines |
| `feature_importance.csv` | Feature importances from Random Forest |

Visualization figures are saved in `outputs/figures/`.

---

## ⚠️ Limitations

- The model relies on a limited set of restaurant attributes; richer data (menus, reviews, ingredients) could improve accuracy.
- Class imbalance means rare cuisines are harder to predict.
- Multi-cuisine restaurants introduce label noise since only the first cuisine is used.
- Performance is specific to this dataset and may not generalize to other regions or data sources.
- The model treats each city as a separate category; geographic clustering could be more effective.

---

## 🚀 Future Improvements

- Use multi-label classification to handle multiple cuisines per restaurant.
- Incorporate NLP features from restaurant names or reviews.
- Apply oversampling (SMOTE) or undersampling for class imbalance.
- Experiment with gradient boosting models (XGBoost, LightGBM).
- Add geographic features (country, region clustering).
- Use hyperparameter tuning (GridSearchCV, RandomizedSearchCV).

---

## 💻 Installation

```bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (macOS/Linux)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## ▶️ How to Run

### Train the model and generate results:

```bash
python main.py
```

### Launch the interactive Streamlit app:

```bash
python -m streamlit run app.py
```

---

## 📁 Project Structure

```
Cognifyz_Task3_Cuisine_Classification/
│
├── data/
│   └── restaurants.csv              # Restaurant dataset
│
├── src/
│   ├── __init__.py                  # Package initializer
│   ├── preprocessing.py             # Data loading, cleaning, feature selection
│   ├── model.py                     # Model building, training, saving
│   └── evaluation.py                # Evaluation, visualization, result saving
│
├── outputs/
│   ├── figures/                     # Generated visualization PNGs
│   └── results/                     # Generated CSV results
│
├── models/                          # Saved trained model (.joblib)
│
├── main.py                          # Main execution script
├── app.py                           # Streamlit interactive application
├── requirements.txt                 # Python dependencies
├── README.md                        # Project documentation
└── .gitignore                       # Git ignore rules
```

---

*Developed as part of Cognifyz Technologies Machine Learning Internship — Task 3*
=======
🍽️ Cuisine Classification System

A machine learning application that predicts a restaurant's primary
cuisine from restaurant attributes such as location, pricing, customer
ratings, votes, and available services. The project includes a
model-training pipeline and an interactive Streamlit prediction
interface.

Overview

This project treats cuisine prediction as a multi-class classification
problem. The target, Primary_Cuisine, is created by extracting the
first cuisine listed in the dataset's Cuisines column.

Objectives

- Explore and preprocess restaurant data.
- Handle missing values and encode categorical features.
- Prepare numerical and categorical inputs.
- Split data into training and testing sets.
- Train and compare classification models.
- Evaluate overall and cuisine-wise performance.
- Predict cuisine through a Streamlit application.

Dataset

Dataset: restaurants.csv

The dataset includes restaurant city, average cost for two, price range,
aggregate rating, votes, table booking, online delivery, and cuisine
information.

Target variable: Primary_Cuisine
Machine Learning Workflow
Restaurant Dataset
        ↓
Data Exploration
        ↓
Data Cleaning & Preprocessing
        ↓
Feature Engineering
        ↓
Train / Test Split
        ↓
Model Training
        ↓
Model Evaluation
        ↓
Cuisine-wise Analysis
        ↓
Saved Model
        ↓
Streamlit Prediction App
Models & Evaluation
The project compares:
- Logistic Regression
- Random Forest Classifier
Evaluation metrics:
- Accuracy
- Precision
- Recall
- F1-score
Recorded Random Forest Results
  Metric        Test Result
  Accuracy           23.36%
Precision          23.99%
Recall             23.36%
F1-score           23.37%

The dataset contains many cuisine classes with an uneven distribution.
Rare cuisine categories have fewer training examples, which can affect
model performance. Therefore, cuisine-wise results should be considered
alongside the overall metrics.
Streamlit Application
The interactive application allows users to enter restaurant details and
view:
- Predicted primary cuisine
- Top-three cuisine predictions with probabilities
- Model performance metrics
- A summary of the model workflow and limitations
Project Structure
COGNIFYZ_TASK3_CUISINE_CLASSIFICATION/
│
├── data/                  # Dataset and supporting data
├── models/                # Saved models and metadata
├── outputs/               # Evaluation results and visualizations
├── ScreenShots/           # Application screenshots
│
├── src/
│   ├── __init__.py
│   ├── evaluation.py      # Model evaluation utilities
│   ├── model.py           # Model training logic
│   └── preprocessing.py   # Data loading and preprocessing
│
├── venv/                  # Local virtual environment (do not upload)
├── .gitignore
├── app.py                 # Streamlit application
├── main.py                # Main training pipeline
├── README.md
└── requirements.txt       # Python dependencies
Technologies
- Python
- Pandas and NumPy
- Scikit-learn
- Streamlit
- Matplotlib / Seaborn (if used in the current pipeline)
- Joblib
Installation & Setup
1. Clone the repository
git clone https://github.com/jibinmv/Cuisine-Classification-System.git
cd Cuisine-Classification-System
2. Create and activate a virtual environment
Windows PowerShell:
python -m venv venv
.\venv\Scripts\Activate.ps1
Windows Command Prompt / Git Bash:
venv\Scripts\activate
Linux / macOS:
source venv/bin/activate
3. Install dependencies
pip install -r requirements.txt
4. Train and evaluate the models
python main.py
5. Run the Streamlit application
python -m streamlit run app.py
Open the local URL printed in the terminal (usually
http://localhost:8501).
Run main.py first if the trained model files required by the
application are not present.

Outputs
- models/ --- trained model files and metadata.
- outputs/ --- evaluation results, predictions, and visualizations
  generated by the pipeline.
Exact filenames depend on the current implementation.
Limitations
- The dataset contains many cuisine classes, including rare
  categories.
- Restaurants may offer multiple cuisines, but the target uses only
  the first listed cuisine.
- Restaurant attributes may not fully represent cuisine.
- Dataset-specific patterns may not generalize to every restaurant or
  region.
Future Improvements
- Better handling of multi-cuisine restaurants.
- Class-imbalance strategies for rare cuisines.
- Additional restaurant and location features.
- Hyperparameter tuning and cross-validation.
- More detailed per-cuisine evaluation.
- Deployment to a hosting platform.
Author
Jibin
B.Tech Computer Science Engineering Student
If you find this project useful, consider giving the repository a ⭐.
>>>>>>> e7736c56b2cf8a5588bd5beff8a5e7d66a15f434
