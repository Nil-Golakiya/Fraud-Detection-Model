# Fraud Detection System

A comprehensive machine learning-based fraud detection system for e-commerce transactions with an interactive Streamlit demo.

## 📋 Project Overview

This project implements a complete fraud detection pipeline including:
- Exploratory Data Analysis (EDA)
- Feature Engineering
- Multiple ML Model Training & Comparison
- Interactive Web Demo
- Risk Categorization System

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model
Run the Jupyter notebook to train the models and save components:
```bash
jupyter notebook main.ipynb
```
Execute all cells in the notebook. This will:
- Load and analyze the dataset
- Train multiple ML models
- Save the best model and preprocessing components

### 3. Run the Streamlit Demo
```bash
streamlit run streamlit_demo.py
```

## 📊 Dataset

The synthetic dataset includes 1000 transactions with features:
- `order_id` - Unique order identifier
- `customer_email` - Customer email address
- `billing_country` - Billing address country
- `shipping_country` - Shipping address country
- `amount` - Transaction amount
- `is_first_time_buyer` - Whether customer is first-time buyer (0/1)
- `payment_avs_result` - AVS verification result (pass/fail)
- `payment_cvv_result` - CVV verification result (pass/fail)
- `num_orders_last_7_days` - Number of orders in last 7 days
- `chargeback_flag` - Target variable (0=legitimate, 1=fraud)

## 🤖 Models Implemented

1. **Logistic Regression** - Linear baseline model
2. **Decision Tree** - Rule-based classifier
3. **Random Forest** - Ensemble method
4. **XGBoost** - Gradient boosting (if available)
5. **Isolation Forest** - Anomaly detection

## 🎯 Risk Categorization

The system categorizes transactions into three risk levels:

- **🚫 Cancel** (Probability > 0.8): High-risk transactions that should be cancelled
- **⚠️ ID Verification** (Probability 0.5-0.8): Medium-risk requiring additional verification
- **✅ Approve** (Probability < 0.5): Low-risk transactions that can be approved

## 🔧 Feature Engineering

The system creates several derived features:
- `high_amount`: Transactions above 75th percentile
- `payment_issues`: Combined AVS and CVV failures
- `high_frequency_buyer`: Customers with above-median order frequency
- One-hot encoded country variables
- Scaled numerical features

## 📁 File Structure

```
├── main.ipynb                 # Main analysis notebook
├── streamlit_demo.py         # Interactive web demo
├── fraud_detection_synthetic_dataset.csv  # Training data
├── generate_dataset.py       # Dataset generation script
├── requirements.txt          # Python dependencies
├── README.md                # This file
├── models/                  # Saved model components (created after training)
│   ├── best_fraud_model.pkl
│   ├── scaler.pkl
│   ├── feature_info.pkl
│   ├── label_encoders.pkl
│   ├── categorical_values.pkl
│   └── model_metrics.pkl
```

## 🎮 Using the Demo

1. **Launch the demo**: `streamlit run streamlit_demo.py`
2. **Fill in transaction details**:
   - Select billing and shipping countries
   - Enter transaction amount
   - Choose customer type (new/returning)
   - Select payment verification results
   - Enter recent order history
3. **Click "Analyze Transaction"**
4. **View results**:
   - Fraud probability score
   - Risk category and recommendation
   - Transaction summary

## 📈 Model Performance

The system evaluates models using fraud-appropriate metrics:
- **ROC-AUC**: Area under ROC curve
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: Harmonic mean of precision and recall

## 🔍 Key Insights

Based on the analysis:
- Payment verification failures are strong fraud indicators
- Transaction amount patterns differ between fraud and legitimate orders
- Customer behavior (order frequency) provides valuable signals
- Geographic patterns may indicate fraud risk

## 🛡️ Production Considerations

For production deployment, consider:
- Real-time model serving infrastructure
- Model monitoring and drift detection
- Human review processes for medium-risk transactions
- Regular model retraining with new data
- A/B testing for model improvements
- Compliance with data privacy regulations

## 📝 Assumptions Made

1. **Data Quality**: Synthetic data represents realistic fraud patterns
2. **Feature Relevance**: Selected features are available in production
3. **Threshold Optimization**: Risk thresholds (0.5, 0.8) are business-appropriate
4. **Model Stability**: Trained model generalizes to new transactions
5. **Geographic Patterns**: Country information provides fraud signals

## 🎯 Business Impact

This system helps businesses:
- **Reduce fraud losses** by identifying high-risk transactions
- **Improve customer experience** by minimizing false positives
- **Automate decision-making** for low and high-risk transactions
- **Focus human review** on medium-risk cases
- **Scale fraud detection** as transaction volume grows

## 🔄 Future Improvements

Potential enhancements:
- **Ensemble methods** combining multiple models
- **Deep learning** for complex pattern detection
- **Real-time feature engineering** with streaming data
- **Explainable AI** for better decision transparency
- **Feedback loops** for continuous model improvement