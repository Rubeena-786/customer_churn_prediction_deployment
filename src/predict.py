import os
import sys
import joblib
import pandas as pd

# Ensure src directory is in path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Define model path relative to this script
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "churn_model.pkl")

def get_risk_level(probability):
    """Determines customer churn risk level based on probability thresholds."""
    if probability < 0.30:
        return "Low"
    elif probability < 0.60:
        return "Medium"
    else:
        return "High"

def get_recommendation(input_data, risk_level, churn_prediction):
    """Generates targeted business recommendations depending on the customer's profile."""
    if churn_prediction == 0:
        return "Standard engagement. Customer has low churn risk. Continue monitoring usage behavior."
    
    recommendations = []
    
    # Contract Type Recommendation
    contract = input_data.get("Contract", "Month-to-month")
    if contract == "Month-to-month":
        recommendations.append("Offer a discount/promo to transition customer to a 1-year or 2-year contract.")
        
    # Internet Service Recommendation
    internet = input_data.get("InternetService", "No")
    if internet == "Fiber optic":
        recommendations.append("Check connection quality & speed ratings in their area; fiber optic churn is typically higher.")
        
    # Tech Support / Online Security Upsell
    online_security = input_data.get("OnlineSecurity", "No")
    tech_support = input_data.get("TechSupport", "No")
    if online_security == "No" or tech_support == "No":
        recommendations.append("Bundle Online Security and Tech Support features into their subscription to boost stickiness.")
        
    # Billing / Cost Recommendation
    monthly_charges = input_data.get("MonthlyCharges", 0)
    if monthly_charges > 75:
        recommendations.append("High monthly charges. Propose lower-tier loyalty bundles or service adjustments to retain them.")
        
    # Tenure / Seniority
    tenure = input_data.get("tenure", 1)
    if tenure < 6:
        recommendations.append("New customer onboarding period. Set up automated check-ins/engagement during these critical early months.")
        
    if not recommendations:
        recommendations.append("Deploy targeted feedback surveys and proactively offer loyalty reward points.")
        
    return " | ".join(recommendations)

class ChurnPredictor:
    def __init__(self, model_path=MODEL_PATH):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}. Please run train.py first to create the model.")
        self.pipeline = joblib.load(model_path)
        
    def predict(self, input_dict):
        """
        Runs inference on a single customer dictionary.
        input_dict: dict mapping feature names (matching training) to values.
        """
        # Convert dictionary to DataFrame (matches shape for sklearn model pipeline)
        df_input = pd.DataFrame([input_dict])
        
        # Predictions using the pipeline
        prediction = self.pipeline.predict(df_input)[0]
        probability = self.pipeline.predict_proba(df_input)[0][1]
        
        risk = get_risk_level(probability)
        recomm = get_recommendation(input_dict, risk, prediction)
        
        return {
            "Churn": "Yes" if prediction == 1 else "No",
            "Probability": float(probability),
            "RiskLevel": risk,
            "Recommendation": recomm
        }

if __name__ == "__main__":
    # Test dictionary with standard sample values
    sample_customer = {
        'gender': 'Female',
        'SeniorCitizen': 'No',
        'Partner': 'Yes',
        'Dependents': 'No',
        'tenure': 1,
        'PhoneService': 'No',
        'MultipleLines': 'No phone service',
        'InternetService': 'DSL',
        'OnlineSecurity': 'No',
        'OnlineBackup': 'No',
        'DeviceProtection': 'No',
        'TechSupport': 'No',
        'StreamingTV': 'No',
        'StreamingMovies': 'No',
        'Contract': 'Month-to-month',
        'PaperlessBilling': 'Yes',
        'PaymentMethod': 'Electronic check',
        'MonthlyCharges': 29.85,
        'TotalCharges': 29.85
    }
    
    print("Testing ChurnPredictor...")
    try:
        predictor = ChurnPredictor()
        result = predictor.predict(sample_customer)
        print(f"Sample prediction success:\n{result}")
    except Exception as e:
        print(f"Prediction test skipped or failed: {e}")
