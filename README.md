# Customer Churn Prediction System

An end-to-end Machine Learning system that predicts whether a telecom customer is likely to churn. This project leverages demographics, subscription services, contract details, and billing information to calculate individual risk levels and suggest tailored business recommendations.

---

## 🔮 Project Overview & Problem Statement

Customer churn is one of the most critical metrics for subscription-based businesses. Retaining an existing customer is significantly cheaper than acquiring a new one. This project aims to:
1. **Identify** high-risk churn candidates using demographic, billing, and subscription behaviors.
2. **Understand** the key drivers of churn (e.g., contract types, internet service types, tech support presence).
3. **Automate** retention decision-making by suggesting personalized, context-specific recommendations to business operators via a responsive Streamlit dashboard.

---

## 📊 Dataset & Features

This system utilizes the standard **IBM Telco Customer Churn** dataset. The features include:

### 👤 Demographic Information
- `gender`: Female or Male
- `SeniorCitizen`: Yes or No (whether the customer is a senior citizen)
- `Partner`: Yes or No (whether the customer has a partner)
- `Dependents`: Yes or No (whether the customer has dependents)

### 🌐 Subscription Services
- `tenure`: Number of months the customer has stayed with the company
- `PhoneService`: Yes or No
- `MultipleLines`: Yes, No, or No phone service
- `InternetService`: DSL, Fiber optic, or No
- `OnlineSecurity`: Yes, No, or No internet service
- `OnlineBackup`: Yes, No, or No internet service
- `DeviceProtection`: Yes, No, or No internet service
- `TechSupport`: Yes, No, or No internet service
- `StreamingTV`: Yes, No, or No internet service
- `StreamingMovies`: Yes, No, or No internet service

### 💳 Billing & Account Details
- `Contract`: Month-to-month, One year, Two year
- `PaperlessBilling`: Yes or No
- `PaymentMethod`: Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic)
- `MonthlyCharges`: The amount charged to the customer monthly
- `TotalCharges`: The total amount charged to the customer

---

## 🛠️ Machine Learning Workflow

The workflow is structured into modular python files to support reliability and production scaling:

```
├── data/                    # Dataset storage
│   └── customer_churn.csv   # Telco Churn dataset
├── notebooks/               # Jupyter notebooks for visual analysis
│   └── churn_analysis.ipynb # Exploratory Data Analysis (EDA) notebook
├── models/                  # Serialized pipelines
│   └── churn_model.pkl      # Trained best model pipeline (joblib)
├── src/                     # Source python modules
│   ├── preprocessing.py     # Data cleaning and pipeline transformer build
│   ├── train.py             # Model training, comparison, and export
│   └── predict.py           # Real-time inference & recommendation logic
├── app.py                   # Streamlit dashboard
├── requirements.txt         # Package dependencies
├── Dockerfile               # Production container config
└── README.md                # Documentation
```

### 1. Data Preprocessing & Cleaning (`src/preprocessing.py`)
- Missing values in `TotalCharges` (occurring for customers with 0 tenure) are imputed with `0.0`.
- Categorical features are encoded using `OneHotEncoder` (with `drop='first'` to avoid collinearity).
- Numerical variables (`tenure`, `MonthlyCharges`, `TotalCharges`) are standardized using `StandardScaler`.
- Data is split into 80% training and 20% test sets using **stratified splitting** to maintain target class distribution.

### 2. Model Training & Selection (`src/train.py`)
Because customer churn is an imbalanced dataset (~26.4% churn rate), relying on accuracy alone is misleading. We evaluate and compare models on **F1-Score** and **ROC-AUC**:
- **Logistic Regression** (with class-weight balancing)
- **Decision Tree Classifier** (balanced depth-5 tree)
- **Random Forest Classifier** (ensemble model with balanced trees)
- **XGBoost Classifier / Gradient Boosting Classifier** (gradient boosted trees)

The best model is combined with the fitted preprocessing step into a single scikit-learn `Pipeline` and saved as `models/churn_model.pkl`.

---

## 🚀 How to Run Locally

### Prerequisites
- Python 3.11+
- Git

### 1. Clone & Set Up Directory
```bash
git clone <your-repo-url>
cd customer-churn-prediction
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run Data Retrieval & Training Pipeline
This script automatically downloads the public dataset, cleans the files, compares the models, and saves the final serialized model.
```bash
python src/train.py
```

### 4. Run the Streamlit Dashboard
```bash
streamlit run app.py
```
This opens the web interface in your local browser (typically `http://localhost:8501`).

---

## 🐳 Running with Docker

You can run the entire system inside a Docker container:

### 1. Build the Docker Image
```bash
docker build -t customer-churn-app .
```

### 2. Run the Container
```bash
docker run -p 8501:8501 customer-churn-app
```
Access the application at `http://localhost:8501`.

---

## ☁️ Deploying to Streamlit Community Cloud

To deploy this project to the public web for free:
1. Push this project folder to your GitHub profile.
2. Visit [Streamlit Community Cloud](https://share.streamlit.io/).
3. Connect your GitHub repository.
4. Select the branch, set the Main file path to `app.py`, and click **Deploy**.
5. Streamlit will read `requirements.txt`, install dependencies, and spin up your app!

---

## 💡 Future Improvements
- **Hyperparameter Tuning**: Run Grid Search or Random Search on the Random Forest / XGBoost models.
- **Model Explainability**: Integrate SHAP or LIME to explain predictions visually inside the dashboard.
- **Batch Predictions**: Allow uploading a CSV file to make batch predictions and download the output dataset.
