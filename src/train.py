import os
import sys
import joblib
import pandas as pd
import numpy as np

# Ensure the src directory is in Python's search path for relative imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

# Try to import xgboost; if not available, fallback to GradientBoostingClassifier
try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

from preprocessing import load_and_clean_data, prepare_data, get_preprocessor

def train_and_evaluate():
    print("Loading and cleaning dataset...")
    df = load_and_clean_data()
    
    print("Splitting dataset into train and test sets...")
    X_train, X_test, y_train, y_test, num_features, cat_features = prepare_data(df)
    
    print("Building preprocessing pipeline...")
    preprocessor = get_preprocessor(cat_features, num_features)
    
    # Fit the preprocessor on training data to transform features for individual model comparison
    X_train_trans = preprocessor.fit_transform(X_train)
    X_test_trans = preprocessor.transform(X_test)
    
    # Define models to compare
    # Using class_weight='balanced' for scikit-learn models to address class imbalance
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, class_weight='balanced', random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42, n_jobs=-1),
    }
    
    if HAS_XGBOOST:
        # Calculate scale_pos_weight for imbalance: ratio of negative to positive cases
        ratio = (len(y_train) - sum(y_train)) / sum(y_train)
        models["XGBoost"] = XGBClassifier(
            n_estimators=100,
            scale_pos_weight=ratio,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        )
    else:
        models["Gradient Boosting"] = GradientBoostingClassifier(n_estimators=100, random_state=42)
        
    best_f1 = 0
    best_model_name = None
    best_model_obj = None
    
    results = {}
    
    print("\n--- Evaluating Models ---")
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train_trans, y_train)
        
        # Predictions
        y_pred = model.predict(X_test_trans)
        y_prob = model.predict_proba(X_test_trans)[:, 1]
        
        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred)
        
        results[name] = {
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-score": f1,
            "ROC-AUC": roc_auc,
            "Confusion Matrix": cm
        }
        
        print(f"Results for {name}:")
        print(f"  Accuracy  : {acc:.4f}")
        print(f"  Precision : {prec:.4f}")
        print(f"  Recall    : {rec:.4f}")
        print(f"  F1-Score  : {f1:.4f}")
        print(f"  ROC-AUC   : {roc_auc:.4f}")
        print(f"  Confusion Matrix:\n{cm}")
        
        # Select best model based on F1-score to balance Precision and Recall under class imbalance
        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model_obj = model
            
    print(f"\nBest Model: {best_model_name} with F1-Score: {best_f1:.4f}")
    
    # Save the best model along with the preprocessor in a unified pipeline
    print("\nCreating final model pipeline...")
    final_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', best_model_obj)
    ])
    
    # Re-fit the whole pipeline on the full training data
    # (Since preprocessor fitting doesn't change target y, we can directly fit the pipeline)
    final_pipeline.fit(X_train, y_train)
    
    # Ensure models directory exists
    if not os.path.exists("models"):
        os.makedirs("models")
        
    model_path = os.path.join("models", "churn_model.pkl")
    print(f"Saving final pipeline to {model_path}...")
    joblib.dump(final_pipeline, model_path)
    print("Model saved successfully.")
    
    return results, best_model_name

if __name__ == "__main__":
    train_and_evaluate()
