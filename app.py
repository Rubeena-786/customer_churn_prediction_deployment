import streamlit as st
import os
import sys
import pandas as pd

# Add src to path to import predict.py
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

try:
    from predict import ChurnPredictor
except ImportError:
    # If paths are slightly different under Streamlit execution
    from src.predict import ChurnPredictor

# Set page settings
st.set_page_config(
    page_title="Customer Churn Prediction System",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern glassmorphic look, Google Fonts, and metric styles
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700;800&family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    h1, h2, h3 {
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
    }
    
    .main-title {
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 50%, #60a5fa 100%);
        padding: 30px;
        border-radius: 16px;
        color: white;
        text-align: center;
        box-shadow: 0 10px 25px rgba(59, 130, 246, 0.15);
        margin-bottom: 30px;
    }
    
    .preset-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(226, 232, 240, 0.8);
        border-radius: 12px;
        padding: 15px;
        margin-bottom: 20px;
    }
    
    .result-container {
        border-radius: 16px;
        padding: 25px;
        margin-top: 10px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.05);
    }
    
    .recomm-card {
        background-color: #f8fafc;
        border-left: 5px solid #3b82f6;
        border-radius: 6px;
        padding: 15px;
        margin-top: 15px;
    }
    
    .recomm-text {
        font-size: 0.95rem;
        color: #334155;
        line-height: 1.5;
    }
    
    .stat-label {
        font-size: 0.85rem;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
</style>
""", unsafe_allow_html=True)

# Application Header
st.markdown("""
<div class="main-title">
    <h1 style="margin: 0; font-size: 2.5rem; letter-spacing: -0.5px;">🔮 Customer Churn Prediction System</h1>
    <p style="margin: 8px 0 0 0; font-size: 1.15rem; opacity: 0.9; font-weight: 300;">
        Identify high-risk accounts using demographics, subscription details, and billing patterns.
    </p>
</div>
""", unsafe_allow_html=True)

# Preset Client Profiles
presets = {
    "Select Preset Profile...": None,
    "1. High-Risk Customer (Month-to-Month, Fiber, No Security)": {
        'gender': 'Female', 'SeniorCitizen': 'Yes', 'Partner': 'No', 'Dependents': 'No',
        'tenure': 3, 'PhoneService': 'Yes', 'MultipleLines': 'Yes', 'InternetService': 'Fiber optic',
        'OnlineSecurity': 'No', 'OnlineBackup': 'No', 'DeviceProtection': 'No', 'TechSupport': 'No',
        'StreamingTV': 'Yes', 'StreamingMovies': 'Yes', 'Contract': 'Month-to-month',
        'PaperlessBilling': 'Yes', 'PaymentMethod': 'Electronic check',
        'MonthlyCharges': 95.85, 'TotalCharges': 287.55
    },
    "2. Loyal Customer (2-Year Contract, DSL, Multiple Services)": {
        'gender': 'Male', 'SeniorCitizen': 'No', 'Partner': 'Yes', 'Dependents': 'Yes',
        'tenure': 64, 'PhoneService': 'Yes', 'MultipleLines': 'Yes', 'InternetService': 'DSL',
        'OnlineSecurity': 'Yes', 'OnlineBackup': 'Yes', 'DeviceProtection': 'Yes', 'TechSupport': 'Yes',
        'StreamingTV': 'No', 'StreamingMovies': 'Yes', 'Contract': 'Two year',
        'PaperlessBilling': 'No', 'PaymentMethod': 'Bank transfer (automatic)',
        'MonthlyCharges': 75.30, 'TotalCharges': 4819.20
    },
    "3. Standard Customer (1-Year Contract, Mid Tenure)": {
        'gender': 'Female', 'SeniorCitizen': 'No', 'Partner': 'Yes', 'Dependents': 'No',
        'tenure': 24, 'PhoneService': 'Yes', 'MultipleLines': 'No', 'InternetService': 'DSL',
        'OnlineSecurity': 'Yes', 'OnlineBackup': 'No', 'DeviceProtection': 'No', 'TechSupport': 'Yes',
        'StreamingTV': 'No', 'StreamingMovies': 'No', 'Contract': 'One year',
        'PaperlessBilling': 'Yes', 'PaymentMethod': 'Credit card (automatic)',
        'MonthlyCharges': 49.95, 'TotalCharges': 1198.80
    }
}

# Helper class load
@st.cache_resource
def load_predictor():
    try:
        return ChurnPredictor()
    except Exception as e:
        return str(e)

predictor_or_error = load_predictor()

# Layout setup
col_inputs, col_results = st.columns([5, 4], gap="large")

with col_inputs:
    st.subheader("📋 Customer Details Input")
    
    # Presets selection dropdown
    selected_preset_name = st.selectbox("⚡ Load preset client data (optional):", list(presets.keys()))
    preset_data = presets[selected_preset_name]
    
    # Define default values based on selected preset or standard fallback
    def get_val(key, default):
        if preset_data is not None and key in preset_data:
            return preset_data[key]
        return default
        
    st.markdown("<div class='preset-card'>", unsafe_allow_html=True)
    
    # Group inputs into logical categories using Tabs
    tab_demog, tab_services, tab_billing = st.tabs([
        "👤 Demographics", 
        "🌐 Subscriptions & Services", 
        "💳 Billing & Contract"
    ])
    
    with tab_demog:
        col_g, col_sr = st.columns(2)
        gender = col_g.selectbox("Gender", ["Female", "Male"], index=["Female", "Male"].index(get_val('gender', 'Female')))
        senior_citizen = col_sr.selectbox("Senior Citizen", ["Yes", "No"], index=["Yes", "No"].index(get_val('SeniorCitizen', 'No')))
        
        col_pt, col_dp = st.columns(2)
        partner = col_pt.selectbox("Has Partner?", ["Yes", "No"], index=["Yes", "No"].index(get_val('Partner', 'No')))
        dependents = col_dp.selectbox("Has Dependents?", ["Yes", "No"], index=["Yes", "No"].index(get_val('Dependents', 'No')))
        
    with tab_services:
        col_tenure, col_phone = st.columns(2)
        tenure = col_tenure.slider(
            "Tenure (Months in service)", 
            min_value=0, 
            max_value=72, 
            value=int(get_val('tenure', 12)),
            help="Number of months the customer has been with the company"
        )
        phone_service = col_phone.selectbox("Phone Service", ["Yes", "No"], index=["Yes", "No"].index(get_val('PhoneService', 'Yes')))
        
        col_lines, col_internet = st.columns(2)
        multiple_lines = col_lines.selectbox(
            "Multiple Lines", 
            ["No phone service", "No", "Yes"], 
            index=["No phone service", "No", "Yes"].index(get_val('MultipleLines', 'No'))
        )
        internet_service = col_internet.selectbox(
            "Internet Service Provider", 
            ["DSL", "Fiber optic", "No"], 
            index=["DSL", "Fiber optic", "No"].index(get_val('InternetService', 'DSL'))
        )
        
        st.caption("🛡️ Add-on Services")
        col_sec, col_bak = st.columns(2)
        online_security = col_sec.selectbox(
            "Online Security Service", 
            ["No internet service", "No", "Yes"], 
            index=["No internet service", "No", "Yes"].index(get_val('OnlineSecurity', 'No'))
        )
        online_backup = col_bak.selectbox(
            "Online Backup Service", 
            ["No internet service", "No", "Yes"], 
            index=["No internet service", "No", "Yes"].index(get_val('OnlineBackup', 'No'))
        )
        
        col_prot, col_supp = st.columns(2)
        device_protection = col_prot.selectbox(
            "Device Protection Plan", 
            ["No internet service", "No", "Yes"], 
            index=["No internet service", "No", "Yes"].index(get_val('DeviceProtection', 'No'))
        )
        tech_support = col_supp.selectbox(
            "Tech Support Program", 
            ["No internet service", "No", "Yes"], 
            index=["No internet service", "No", "Yes"].index(get_val('TechSupport', 'No'))
        )
        
        col_tv, col_mov = st.columns(2)
        streaming_tv = col_tv.selectbox(
            "Streaming TV", 
            ["No internet service", "No", "Yes"], 
            index=["No internet service", "No", "Yes"].index(get_val('StreamingTV', 'No'))
        )
        streaming_movies = col_mov.selectbox(
            "Streaming Movies", 
            ["No internet service", "No", "Yes"], 
            index=["No internet service", "No", "Yes"].index(get_val('StreamingMovies', 'No'))
        )
        
    with tab_billing:
        col_ctr, col_pb = st.columns(2)
        contract = col_ctr.selectbox(
            "Contract Term", 
            ["Month-to-month", "One year", "Two year"], 
            index=["Month-to-month", "One year", "Two year"].index(get_val('Contract', 'Month-to-month'))
        )
        paperless_billing = col_pb.selectbox(
            "Paperless Billing?", 
            ["Yes", "No"], 
            index=["Yes", "No"].index(get_val('PaperlessBilling', 'Yes'))
        )
        
        payment_method = st.selectbox(
            "Payment Method", 
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            index=["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"].index(get_val('PaymentMethod', 'Electronic check'))
        )
        
        col_mc, col_tc = st.columns(2)
        monthly_charges = col_mc.number_input(
            "Monthly Charges ($)", 
            min_value=0.0, 
            value=float(get_val('MonthlyCharges', 50.0)),
            step=0.5
        )
        # Suggest total charges automatically if it doesn't align with tenure
        suggested_total = max(monthly_charges * tenure, 0.0)
        total_charges = col_tc.number_input(
            "Total Charges ($)", 
            min_value=0.0, 
            value=float(get_val('TotalCharges', suggested_total)),
            step=5.0
        )
        
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Construct dict of inputs
    customer_data = {
        'gender': gender,
        'SeniorCitizen': senior_citizen,
        'Partner': partner,
        'Dependents': dependents,
        'tenure': int(tenure),
        'PhoneService': phone_service,
        'MultipleLines': multiple_lines,
        'InternetService': internet_service,
        'OnlineSecurity': online_security,
        'OnlineBackup': online_backup,
        'DeviceProtection': device_protection,
        'TechSupport': tech_support,
        'StreamingTV': streaming_tv,
        'StreamingMovies': streaming_movies,
        'Contract': contract,
        'PaperlessBilling': paperless_billing,
        'PaymentMethod': payment_method,
        'MonthlyCharges': float(monthly_charges),
        'TotalCharges': float(total_charges)
    }

with col_results:
    st.subheader("🎯 Prediction & Analysis")
    
    if isinstance(predictor_or_error, str):
        st.error("⚠️ Model Loading Error")
        st.info(f"Details: {predictor_or_error}")
        st.warning("The model file `models/churn_model.pkl` could not be loaded. Please ensure you have run the training pipeline first to train and serialize the model.")
        
        # Display instructions for training
        st.code("""
# Run the training script in your shell first:
python src/train.py
        """, language="bash")
    else:
        predictor = predictor_or_error
        
        # Run prediction
        res = predictor.predict(customer_data)
        
        churn_status = res["Churn"]
        probability = res["Probability"]
        risk_level = res["RiskLevel"]
        recommendation = res["Recommendation"]
        
        # Style variables based on status
        if churn_status == "Yes":
            bg_color = "rgba(239, 68, 68, 0.08)"
            border_color = "#ef4444"
            status_text = "⚠️ HIGH CHURN RISK"
            status_desc = "This customer is flagged as likely to churn. Proactive intervention is recommended."
            risk_color = "#ef4444"
        else:
            bg_color = "rgba(16, 185, 129, 0.08)"
            border_color = "#10b981"
            status_text = "✅ LOYAL / LOW RISK"
            status_desc = "This customer is flagged as likely to remain with the service."
            risk_color = "#10b981"
            
        prob_percentage = int(probability * 100)
        
        # Churn Prediction Card
        st.markdown(f"""
        <div class="result-container" style="background-color: {bg_color}; border: 1px solid {border_color}; border-left: 8px solid {border_color};">
            <h3 style="color: {border_color}; margin-top: 0; font-size: 1.4rem; letter-spacing: -0.3px;">{status_text}</h3>
            <p style="margin: 5px 0 15px 0; color: #334155; font-size: 1rem;">{status_desc}</p>
            
            <div style="display: flex; gap: 30px; align-items: center; justify-content: space-around; flex-wrap: wrap;">
                <div style="text-align: center;">
                    <div class="stat-label">Risk Level</div>
                    <div style="font-size: 1.8rem; font-weight: 800; color: {risk_color}; margin-top: 4px;">{risk_level}</div>
                </div>
                
                <div style="text-align: center; min-width: 150px;">
                    <div class="stat-label">Churn Probability</div>
                    <div style="font-size: 2.2rem; font-weight: 800; color: {risk_color}; margin-top: 2px;">{prob_percentage}%</div>
                    <div style="width: 100%; background-color: #e2e8f0; border-radius: 10px; height: 6px; margin-top: 6px; overflow: hidden;">
                        <div style="width: {prob_percentage}%; background-color: {risk_color}; height: 6px; border-radius: 10px;"></div>
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Actionable Recommendations
        st.subheader("💡 Business Retention Recommendations")
        
        recomm_list = recommendation.split(" | ")
        for rec in recomm_list:
            st.markdown(f"""
            <div class="recomm-card">
                <div class="recomm-text">📌 {rec}</div>
            </div>
            """, unsafe_allow_html=True)
            
        # Feature importance overview tip
        st.info("💡 **Retain Tip**: Customers with month-to-month contracts and fiber optic internet services represent the highest overall churn demographic. Offering them annual contract discount incentives has shown to decrease churn rates by up to 40%.")
