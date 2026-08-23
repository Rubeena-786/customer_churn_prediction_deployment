import os
import urllib.request
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

DATA_URL = "https://raw.githubusercontent.com/plotly/datasets/master/telco-customer-churn-by-IBM.csv"
DATA_PATH = os.path.join("data", "customer_churn.csv")

def download_dataset():
    """Downloads the Telco Customer Churn dataset if it does not exist locally."""
    if not os.path.exists("data"):
        os.makedirs("data")
    if not os.path.exists(DATA_PATH):
        print(f"Downloading dataset from {DATA_URL}...")
        try:
            urllib.request.urlretrieve(DATA_URL, DATA_PATH)
            print("Download complete.")
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            raise e
    else:
        print("Dataset already exists locally.")

def load_and_clean_data(file_path=DATA_PATH):
    """Loads the dataset and performs initial data cleaning."""
    if not os.path.exists(file_path):
        download_dataset()
    
    df = pd.read_csv(file_path)
    
    # Drop customerID as it is unique and does not contribute to prediction
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])
        
    # Drop duplicates
    df = df.drop_duplicates()
    
    # Handle TotalCharges missing/empty values
    # Empty strings in TotalCharges correspond to customers with tenure = 0
    df['TotalCharges'] = df['TotalCharges'].replace(r'^\s*$', np.nan, regex=True)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    # Fill NaN values in TotalCharges with 0.0 (since tenure is 0)
    df['TotalCharges'] = df['TotalCharges'].fillna(0.0)
    
    # Convert SeniorCitizen to string category to treat it as categorical feature
    if 'SeniorCitizen' in df.columns:
        df['SeniorCitizen'] = df['SeniorCitizen'].map({0: 'No', 1: 'Yes'})
        
    return df

def get_preprocessor(categorical_features, numerical_features):
    """Returns a scikit-learn ColumnTransformer for scaling and encoding."""
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False), categorical_features)
        ],
        remainder='drop'
    )
    return preprocessor

def prepare_data(df, target_col='Churn'):
    """Prepares features and target, and splits them into train and test sets."""
    # Encode target column to binary numeric (1 for Yes, 0 for No)
    if target_col in df.columns:
        df[target_col] = df[target_col].map({'Yes': 1, 'No': 0})
        
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Categorize features
    numerical_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
    categorical_features = [col for col in X.columns if col not in numerical_features]
    
    # Perform stratified split to maintain target class distribution
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    return X_train, X_test, y_train, y_test, numerical_features, categorical_features

if __name__ == "__main__":
    download_dataset()
    df = load_and_clean_data()
    print(f"Data shape: {df.shape}")
    print(f"Churn distribution:\n{df['Churn'].value_counts(normalize=True)}")
