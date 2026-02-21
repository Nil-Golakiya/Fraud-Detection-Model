import streamlit as st
import joblib
import pandas as pd
import numpy as np
import os

# Set page configuration
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_data
def load_model_components():
    """Load all model components"""
    try:
        # Load model and preprocessing components
        model = joblib.load('models/best_fraud_model.pkl')
        scaler = joblib.load('models/scaler.pkl')
        feature_info = joblib.load('models/feature_info.pkl')
        label_encoders = joblib.load('models/label_encoders.pkl')
        categorical_values = joblib.load('models/categorical_values.pkl')
        model_metrics = joblib.load('models/model_metrics.pkl')
        
        return model, scaler, feature_info, label_encoders, categorical_values, model_metrics
    except FileNotFoundError as e:
        st.error(f"Model files not found: {e}")
        st.error("Please run the Jupyter notebook first to train and save the model.")
        return None, None, None, None, None, None

def preprocess_input(input_data, scaler, feature_info, label_encoders):
    """Preprocess user input to match training data format"""
    
    # Create a copy of input data
    processed_data = input_data.copy()
    
    amount_threshold = feature_info.get('amount_threshold', 300.0)
    processed_data['high_amount'] = 1 if processed_data['amount'] > amount_threshold else 0
    
    # 2. Payment verification issues
    processed_data['avs_fail'] = 1 if processed_data['payment_avs_result'] == 'fail' else 0
    processed_data['cvv_fail'] = 1 if processed_data['payment_cvv_result'] == 'fail' else 0
    processed_data['payment_issues'] = processed_data['avs_fail'] + processed_data['cvv_fail']
    
    # 3. High frequency buyer (above median - using actual threshold from training)
    orders_threshold = feature_info.get('orders_threshold', 5.0)  # Use real threshold
    processed_data['high_frequency_buyer'] = 1 if processed_data['num_orders_last_7_days'] > orders_threshold else 0
    
    # Encode binary categorical variables
    for col, encoder in label_encoders.items():
        if col in processed_data:
            processed_data[col + '_encoded'] = encoder.transform([processed_data[col]])[0]
    
    # Create one-hot encoded features for countries
    countries = ['Australia', 'Brazil', 'France', 'Germany', 'India', 'Japan', 'UK', 'USA']
    
    # Billing country one-hot encoding
    for country in countries:
        processed_data[f'billing_country_{country}'] = 1 if processed_data['billing_country'] == country else 0
    
    # Shipping country one-hot encoding
    for country in countries:
        processed_data[f'shipping_country_{country}'] = 1 if processed_data['shipping_country'] == country else 0
    
    # Create feature vector in the same order as training
    feature_vector = []
    for col in feature_info['feature_columns']:
        if col in processed_data:
            feature_vector.append(processed_data[col])
        else:
            feature_vector.append(0)  # Default value for missing features
    
    # Convert to DataFrame
    feature_df = pd.DataFrame([feature_vector], columns=feature_info['feature_columns'])
    
    # Scale numerical features
    numerical_features = ['amount', 'num_orders_last_7_days']
    feature_df[numerical_features] = scaler.transform(feature_df[numerical_features])
    
    return feature_df

def categorize_risk(probability):
    """Categorize risk based on probability"""
    if probability > 0.8:
        return "Cancel", "🚫", "red"
    elif probability >= 0.5:
        return "ID Verification", "⚠️", "orange"
    else:
        return "Approve", "✅", "green"

def analyze_model_features(processed_input, model, feature_info, input_data):
    """Analyze which features contributed most to this prediction using model's feature importance"""
    
    if not hasattr(model, 'feature_importances_'):
        return [], []
    
    # Get feature importances and values
    feature_names = feature_info['feature_columns']
    importances = model.feature_importances_
    feature_values = processed_input.iloc[0].values
    
    # Create feature analysis
    feature_analysis = []
    for i, (name, importance, value) in enumerate(zip(feature_names, importances, feature_values)):
        if importance > 0.01:
            feature_analysis.append({
                'name': name,
                'importance': importance,
                'value': value,
                'contribution': importance * abs(value)
            })
    
    # Sort by contribution (importance * value)
    feature_analysis.sort(key=lambda x: x['contribution'], reverse=True)
    
    # Get top contributing features
    top_features = feature_analysis[:8]  # Top 8 features
    
    # Analyze what these features mean for this transaction
    insights = []
    
    for feature in top_features:
        name = feature['name']
        value = feature['value']
        importance = feature['importance']
        
        # Create human-readable insights
        insight = analyze_feature_impact(name, value, importance, input_data, feature_info)
        if insight:
            insights.append(insight)
    
    return insights, top_features

def analyze_feature_impact(feature_name, value, importance, input_data, feature_info):
    """Convert feature name and value to human-readable insight"""
    
    # Clean up feature name for display
    display_name = feature_name.replace('_', ' ').title()
    
    # Analyze specific features
    if 'payment_avs_result_encoded' in feature_name:
        if value == 1:  # Assuming 1 = fail
            return f"💳 **AVS Verification Failed** - High importance feature ({importance:.3f})"
        else:
            return f"✅ **AVS Verification Passed** - Important security check ({importance:.3f})"
    
    elif 'payment_cvv_result_encoded' in feature_name:
        if value == 1:  # Assuming 1 = fail  
            return f"💳 **CVV Verification Failed** - High importance feature ({importance:.3f})"
        else:
            return f"✅ **CVV Verification Passed** - Important security check ({importance:.3f})"
    
    elif 'high_amount' in feature_name:
        amount_threshold = feature_info.get('amount_threshold', 300)
        if value == 1:
            return f"💰 **High Transaction Amount** - Above ${amount_threshold:.0f} threshold (importance: {importance:.3f})"
        else:
            return f"💰 **Normal Transaction Amount** - Below ${amount_threshold:.0f} threshold (importance: {importance:.3f})"
    
    elif 'payment_issues' in feature_name:
        if value > 0:
            return f"⚠️ **Payment Issues Detected** - {int(value)} verification failures (importance: {importance:.3f})"
        else:
            return f"✅ **No Payment Issues** - All verifications passed (importance: {importance:.3f})"
    
    elif 'high_frequency_buyer' in feature_name:
        orders_threshold = feature_info.get('orders_threshold', 5)
        if value == 1:
            return f"📦 **High Order Frequency** - Above {orders_threshold} orders threshold (importance: {importance:.3f})"
        else:
            return f"📦 **Normal Order Frequency** - Below {orders_threshold} orders threshold (importance: {importance:.3f})"
    
    elif 'is_first_time_buyer' in feature_name:
        if value == 1:
            return f"👤 **First-Time Customer** - New customer profile (importance: {importance:.3f})"
        else:
            return f"👤 **Returning Customer** - Established customer (importance: {importance:.3f})"
    
    elif 'billing_country_' in feature_name:
        country = feature_name.replace('billing_country_', '')
        if value == 1:
            return f"🌍 **Billing Country: {country}** - Geographic risk factor (importance: {importance:.3f})"
    
    elif 'shipping_country_' in feature_name:
        country = feature_name.replace('shipping_country_', '')
        if value == 1:
            return f"🚢 **Shipping Country: {country}** - Geographic factor (importance: {importance:.3f})"
    
    elif 'amount' in feature_name:
        return f"💰 **Transaction Amount** - ${input_data['amount']:.2f} (scaled value: {value:.2f}, importance: {importance:.3f})"
    
    elif 'num_orders' in feature_name:
        return f"📦 **Order History** - {input_data['num_orders_last_7_days']} orders (scaled: {value:.2f}, importance: {importance:.3f})"
    
    # Generic feature
    if importance > 0.05:  # Only show high importance generic features
        return f"📊 **{display_name}** - Value: {value:.3f}, Importance: {importance:.3f}"
    
    return None

def main():
    # Load model components
    model, scaler, feature_info, label_encoders, categorical_values, model_metrics = load_model_components()
    
    if model is None:
        return
    
    # Main title
    st.title("🛡️ Fraud Detection System")
    st.markdown("---")
    
    # Sidebar for model information
    with st.sidebar:
        st.header("📊 Model Information")
        if model_metrics:
            st.metric("Model Type", model_metrics['Model'])
            st.metric("ROC-AUC Score", f"{model_metrics['ROC-AUC']:.4f}")
            st.metric("Precision", f"{model_metrics['Precision']:.4f}")
            st.metric("Recall", f"{model_metrics['Recall']:.4f}")
            st.metric("F1-Score", f"{model_metrics['F1-Score']:.4f}")
        
        st.markdown("---")
        st.markdown("### 🎯 Global Feature Importance")
        
        # Display top feature importances
        if hasattr(model, 'feature_importances_'):
            # Get feature importances
            feature_names = feature_info['feature_columns']
            importances = model.feature_importances_
            
            # Create importance dataframe and sort
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            # Display top 8 features
            top_features = importance_df.head(8)
            
            st.markdown("**Top fraud indicators:**")
            for idx, row in top_features.iterrows():
                # Clean up feature names for display
                feature_display = row['feature'].replace('_', ' ').title()
                if 'Country' in feature_display:
                    feature_display = feature_display.replace('Billing Country ', '🌍 ').replace('Shipping Country ', '🚢 ')
                elif 'payment' in row['feature'].lower():
                    feature_display = f"💳 {feature_display}"
                elif 'amount' in row['feature'].lower():
                    feature_display = f"💰 {feature_display}"
                elif 'orders' in row['feature'].lower():
                    feature_display = f"📦 {feature_display}"
                
                # Create progress bar for importance
                importance_pct = (row['importance'] / top_features['importance'].max()) * 100
                st.write(f"**{feature_display}**")
                st.progress(importance_pct / 100)
                st.write(f"*Importance: {row['importance']:.3f}*")
                st.write("")
        
        st.markdown("---")
        st.markdown("### Risk Categories")
        st.markdown("🚫 **Cancel** (>0.8): High-risk transactions")
        st.markdown("⚠️ **ID Verification** (0.5-0.8): Medium-risk")
        st.markdown("✅ **Approve** (<0.5): Low-risk transactions")
        
        # Show actual thresholds from training
        if feature_info:
            st.markdown("---")
            st.markdown("### 📏 Training Thresholds")
            amount_thresh = feature_info.get('amount_threshold', 'Not available')
            orders_thresh = feature_info.get('orders_threshold', 'Not available')
            st.write(f"**High Amount**: ${amount_thresh:.2f}" if isinstance(amount_thresh, (int, float)) else f"**High Amount**: {amount_thresh}")
            st.write(f"**High Orders**: {orders_thresh:.1f}" if isinstance(orders_thresh, (int, float)) else f"**High Orders**: {orders_thresh}")
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("🔍 Order Details")
        
        # Create input form
        with st.form("fraud_detection_form"):
            # Row 1: Countries
            col1_1, col1_2 = st.columns(2)
            with col1_1:
                billing_country = st.selectbox(
                    "Billing Country",
                    options=categorical_values['billing_country'],
                    index=0
                )
            with col1_2:
                shipping_country = st.selectbox(
                    "Shipping Country",
                    options=categorical_values['shipping_country'],
                    index=0
                )
            
            # Row 2: Amount and First Time Buyer
            col2_1, col2_2 = st.columns(2)
            with col2_1:
                amount = st.number_input(
                    "Transaction Amount ($)",
                    min_value=0.01,
                    max_value=10000.0,
                    value=100.0,
                    step=0.01
                )
            with col2_2:
                is_first_time_buyer = st.selectbox(
                    "First Time Buyer",
                    options=[0, 1],
                    format_func=lambda x: "No" if x == 0 else "Yes",
                    index=0
                )
            
            # Row 3: Payment Results
            col3_1, col3_2 = st.columns(2)
            with col3_1:
                payment_avs_result = st.selectbox(
                    "AVS Verification",
                    options=categorical_values['payment_avs_result'],
                    index=0
                )
            with col3_2:
                payment_cvv_result = st.selectbox(
                    "CVV Verification",
                    options=categorical_values['payment_cvv_result'],
                    index=0
                )
            
            # Row 4: Order History
            num_orders_last_7_days = st.number_input(
                "Number of Orders in Last 7 Days",
                min_value=0,
                max_value=50,
                value=1,
                step=1
            )
            
            # Submit button
            submitted = st.form_submit_button("🔍 Analyze Transaction", use_container_width=True)
    
    with col2:
        st.header("📈 Prediction Results")
        
        if submitted:
            # Prepare input data
            input_data = {
                'billing_country': billing_country,
                'shipping_country': shipping_country,
                'amount': amount,
                'is_first_time_buyer': is_first_time_buyer,
                'payment_avs_result': payment_avs_result,
                'payment_cvv_result': payment_cvv_result,
                'num_orders_last_7_days': num_orders_last_7_days
            }
            
            try:
                # Preprocess input
                processed_input = preprocess_input(input_data, scaler, feature_info, label_encoders)
                
                # Make prediction
                fraud_probability = model.predict_proba(processed_input)[0][1]
                fraud_prediction = model.predict(processed_input)[0]
                print(f'Fraud probability: {fraud_probability}')
                print(f'Fraud prediction: {fraud_prediction}')
                
                # Get risk category
                risk_category, risk_icon, risk_color = categorize_risk(fraud_probability)
                print(f'Risk category: {risk_category}')
                print(f'Risk icon: {risk_icon}')
                print(f'Risk color: {risk_color}')
                
                # Display results
                st.markdown("### 🎯 Fraud Analysis")
                
                # Fraud probability with progress bar
                st.metric("Fraud Probability", f"{fraud_probability:.3f}")
                st.progress(fraud_probability)
                
                # Risk category with colored box
                st.markdown(f"### {risk_icon} Risk Category")
                st.markdown(f"<div style='padding: 10px; background-color: {risk_color}; color: white; border-radius: 5px; text-align: center; font-weight: bold;'>{risk_category}</div>", unsafe_allow_html=True)
                
                # Prediction
                prediction_text = "🚨 FRAUD" if fraud_prediction == 1 else "✅ LEGITIMATE"
                st.markdown(f"### Prediction: {prediction_text}")
                
                # Recommendations
                st.markdown("### 💡 Recommendation")
                if risk_category == "Cancel":
                    st.error("❌ **CANCEL TRANSACTION** - High fraud risk detected")
                elif risk_category == "ID Verification":
                    st.warning("⚠️ **REQUIRE ID VERIFICATION** - Medium fraud risk")
                else:
                    st.success("✅ **APPROVE TRANSACTION** - Low fraud risk")
                
                # Model-Based Feature Analysis
                st.markdown("---")
                st.markdown("### 🔍 Key Factors Influencing This Score")
                st.markdown("*Based on the trained model's feature importance and your transaction values*")
                
                # Analyze features using the actual model
                insights, top_features = analyze_model_features(processed_input, model, feature_info, input_data)
                
                # Display top contributing features
                if insights:
                    st.markdown("#### 🎯 Top Contributing Features")
                    for i, insight in enumerate(insights[:6]):  # Show top 6 insights
                        if fraud_probability > 0.6:
                            st.warning(f"{i+1}. {insight}")
                        elif fraud_probability > 0.3:
                            st.info(f"{i+1}. {insight}")
                        else:
                            st.success(f"{i+1}. {insight}")
                
                # Show feature importance vs values
                if top_features:
                    st.markdown("#### 📊 Feature Analysis Summary")
                    
                    # Create a summary table
                    summary_data = []
                    for feature in top_features[:5]:  # Top 5 features
                        clean_name = feature['name'].replace('_', ' ').title()
                        summary_data.append({
                            'Feature': clean_name,
                            'Your Value': f"{feature['value']:.3f}",
                            'Model Importance': f"{feature['importance']:.3f}",
                            'Contribution': f"{feature['contribution']:.3f}"
                        })
                    
                    summary_df = pd.DataFrame(summary_data)
                    st.dataframe(summary_df, use_container_width=True)
                    
                    st.markdown("**How to read this:**")
                    st.markdown("- **Your Value**: The processed value for your transaction")
                    st.markdown("- **Model Importance**: How much this feature matters for fraud detection")
                    st.markdown("- **Contribution**: Rough estimate of this feature's impact on your score")
                
                # Additional insights
                st.markdown("---")
                st.markdown("### 📋 Transaction Summary")
                st.write(f"**Amount:** ${amount:,.2f}")
                st.write(f"**Countries:** {billing_country} → {shipping_country}")
                st.write(f"**Payment:** AVS: {payment_avs_result}, CVV: {payment_cvv_result}")
                st.write(f"**Customer:** {'New' if is_first_time_buyer else 'Returning'} customer")
                st.write(f"**Activity:** {num_orders_last_7_days} orders in last 7 days")
                
                # Detailed Feature Analysis (Expandable)
                with st.expander("🔬 Detailed Feature Analysis", expanded=False):
                    st.markdown("### Model Feature Contributions")
                    
                    if hasattr(model, 'feature_importances_'):
                        # Get feature importances for this model
                        feature_names = feature_info['feature_columns']
                        importances = model.feature_importances_
                        
                        # Create importance dataframe
                        importance_df = pd.DataFrame({
                            'Feature': feature_names,
                            'Global_Importance': importances,
                            'Your_Value': processed_input.iloc[0].values
                        }).sort_values('Global_Importance', ascending=True)
                        
                        # Display top 10 features as horizontal bar chart
                        top_10 = importance_df.tail(10)
                        
                        st.markdown("**Top 10 Most Important Features:**")
                        
                        # Create a simple bar chart using Streamlit
                        chart_data = pd.DataFrame({
                            'Feature': [f.replace('_', ' ').title() for f in top_10['Feature']],
                            'Importance': top_10['Global_Importance']
                        })
                        
                        st.bar_chart(chart_data.set_index('Feature'))
                        
                        # Show feature values table
                        st.markdown("**Your Transaction vs Model Features:**")
                        display_df = top_10[['Feature', 'Global_Importance', 'Your_Value']].copy()
                        display_df['Feature'] = display_df['Feature'].str.replace('_', ' ').str.title()
                        display_df['Global_Importance'] = display_df['Global_Importance'].round(4)
                        display_df['Your_Value'] = display_df['Your_Value'].round(3)
                        display_df.columns = ['Feature Name', 'Model Importance', 'Your Value']
                        
                        st.dataframe(display_df, use_container_width=True)
                    
                    st.markdown("""
                    **How to interpret:**
                    - **Model Importance**: How much this feature influences fraud detection overall
                    - **Your Value**: The processed value for your specific transaction
                    - **Risk/Protective Factors**: Specific analysis of your transaction's characteristics
                    """)
                
            except Exception as e:
                st.error(f"Error making prediction: {str(e)}")
                st.error("Please check your input values and try again.")
        
        else:
            st.info("👆 Fill out the form and click 'Analyze Transaction' to get fraud prediction")

if __name__ == "__main__":
    main()