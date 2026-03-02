from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
import pickle
import os

app = Flask(__name__)

# Global variables for model and scaler
model = None
scaler = None
imputer = None

def train_model():
    """Train the model and save it"""
    global model, scaler, imputer
    
    # Load the dataset
    df = pd.read_excel("smoking_driking_dataset_Ver01.xlsx")
    df = df.sample(n=1000, random_state=42)
    
    # Encode categorical variables
    df['sex'] = df['sex'].map({'M': 1, 'F': 0})
    df['DRK_YN'] = df['DRK_YN'].map({'Y': 1, 'N': 0})
    
    # Define features and targets
    features = ['sex', 'age', 'height', 'weight', 'waistline',
                'SBP', 'DBP', 'BLDS', 'gamma_GTP']
    targets = ['SMK_stat_type_cd', 'DRK_YN']
    
    X = df[features]
    y = df[targets]
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Impute missing values
    imputer = SimpleImputer(strategy='mean')
    X_train_imputed = imputer.fit_transform(X_train)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imputed)
    
    # Train Random Forest model
    model = MultiOutputClassifier(RandomForestClassifier(n_estimators=100, random_state=42))
    model.fit(X_train_scaled, y_train)
    
    # Save model, scaler, and imputer
    with open('model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    with open('imputer.pkl', 'wb') as f:
        pickle.dump(imputer, f)
    
    print("Model trained and saved successfully!")

def load_model():
    """Load the trained model"""
    global model, scaler, imputer
    
    if os.path.exists('model.pkl') and os.path.exists('scaler.pkl') and os.path.exists('imputer.pkl'):
        with open('model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        with open('imputer.pkl', 'rb') as f:
            imputer = pickle.load(f)
        print("Model loaded successfully!")
    else:
        print("Training new model...")
        train_model()

@app.route('/')
def index():
    """Render the main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Make prediction based on input data"""
    try:
        # Get form data
        data = request.form
        
        # Create feature array
        features = np.array([[
            1 if data['sex'] == 'M' else 0,  # sex
            float(data['age']),
            float(data['height']),
            float(data['weight']),
            float(data['waistline']),
            float(data['sbp']),
            float(data['dbp']),
            float(data['blds']),
            float(data['gamma_gtp'])
        ]])
        
        # Impute and scale features
        features_imputed = imputer.transform(features)
        features_scaled = scaler.transform(features_imputed)
        
        # Make prediction
        prediction = model.predict(features_scaled)
        prediction_proba = model.predict_proba(features_scaled)
        
        # Extract predictions
        smoking_status = int(prediction[0][0])
        drinking_status = int(prediction[0][1])
        
        # Get probabilities
        smoking_proba = prediction_proba[0][0]
        drinking_proba = prediction_proba[1][0]
        
        # Map smoking status to text
        smoking_map = {1: 'Never Smoked', 2: 'Former Smoker', 3: 'Current Smoker'}
        smoking_text = smoking_map.get(smoking_status, 'Unknown')
        
        # Map drinking status to text
        drinking_text = 'Drinker' if drinking_status == 1 else 'Non-Drinker'
        
        # Calculate confidence
        smoking_confidence = max(smoking_proba) * 100
        drinking_confidence = max(drinking_proba) * 100
        
        # Prepare results
        results = {
            'smoking_status': smoking_text,
            'smoking_confidence': round(smoking_confidence, 2),
            'drinking_status': drinking_text,
            'drinking_confidence': round(drinking_confidence, 2),
            'input_data': {
                'sex': 'Male' if data['sex'] == 'M' else 'Female',
                'age': data['age'],
                'height': data['height'],
                'weight': data['weight'],
                'waistline': data['waistline'],
                'sbp': data['sbp'],
                'dbp': data['dbp'],
                'blds': data['blds'],
                'gamma_gtp': data['gamma_gtp']
            }
        }
        
        return render_template('result.html', results=results)
    
    except Exception as e:
        return render_template('index.html', error=str(e))

if __name__ == '__main__':
    load_model()
    app.run(debug=True, port=5000)