#!/usr/bin/env python3
"""
NASA Exoplanet Detection System - Prediction API
REST API for exoplanet classification
"""

from flask import Flask, request, jsonify
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

class ExoplanetPredictor:
    def __init__(self, model_path="best_exoplanet_model.pkl"):
        self.model_path = model_path
        self.model = None
        self.label_mapping = {0: 'CANDIDATE', 1: 'CONFIRMED', 2: 'FALSE_POSITIVE'}
        self.load_model()
        
    def load_model(self):
        """Load the trained model"""
        try:
            self.model = joblib.load(self.model_path)
            print("✅ Model loaded successfully")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            
    def categorize_radius(self, radius):
        """Categorize planetary radius"""
        if radius <= 1.5:
            return 0  # Earth-like
        elif radius <= 4:
            return 1  # Super-Earth
        elif radius <= 10:
            return 2  # Neptune-like
        else:
            return 3  # Jupiter-like
            
    def categorize_period(self, period):
        """Categorize orbital period"""
        if period <= 1:
            return 0  # <1 day
        elif period <= 10:
            return 1  # 1-10 days
        elif period <= 100:
            return 2  # 10-100 days
        elif period <= 1000:
            return 3  # 100-1000 days
        else:
            return 4  # >1000 days
            
    def categorize_stellar_type(self, temperature):
        """Categorize stellar type"""
        if temperature <= 3700:
            return 0  # M
        elif temperature <= 5200:
            return 1  # K
        elif temperature <= 6000:
            return 2  # G
        elif temperature <= 7500:
            return 3  # F
        elif temperature <= 10000:
            return 4  # A
        else:
            return 5  # Hot
            
    def predict(self, data):
        """Make prediction on exoplanet data"""
        try:
            # Extract parameters
            mission = data.get('mission', 0)  # 0=Kepler, 1=K2, 2=TESS
            orbital_period = data.get('orbital_period', 10)
            planetary_radius = data.get('planetary_radius', 2)
            transit_duration = data.get('transit_duration', 3)
            transit_depth = data.get('transit_depth', 1000)
            stellar_temperature = data.get('stellar_temperature', 5800)
            stellar_radius = data.get('stellar_radius', 1)
            
            # Create feature vector
            features = np.array([[
                orbital_period, planetary_radius, transit_duration, transit_depth,
                stellar_temperature, stellar_radius, 4.5, 0.5,  # stellar_logg, impact_parameter
                300, 1000, 0.1, 0.1,  # equilibrium_temperature, insolation_flux, orbital_eccentricity, semi_major_axis
                2450000,  # transit_midpoint
                self.categorize_radius(planetary_radius),
                self.categorize_period(orbital_period),
                self.categorize_stellar_type(stellar_temperature),
                mission
            ]])
            
            # Make prediction
            prediction = self.model.predict(features)[0]
            probabilities = self.model.predict_proba(features)[0]
            
            # Format results
            result = {
                'prediction': self.label_mapping[prediction],
                'confidence': float(probabilities[prediction]),
                'probabilities': {
                    'CANDIDATE': float(probabilities[0]),
                    'CONFIRMED': float(probabilities[1]),
                    'FALSE_POSITIVE': float(probabilities[2])
                },
                'input_parameters': data
            }
            
            return result
            
        except Exception as e:
            raise Exception(f"Prediction error: {str(e)}")

# Initialize predictor
predictor = ExoplanetPredictor()

@app.route('/', methods=['GET'])
def home():
    """Home endpoint with API documentation"""
    return jsonify({
        'message': 'NASA Exoplanet Detection API',
        'version': '1.0',
        'endpoints': {
            '/predict': 'POST - Classify exoplanet data',
            '/health': 'GET - Check API health'
        },
        'example_request': {
            'mission': 0,
            'orbital_period': 10,
            'planetary_radius': 2,
            'transit_duration': 3,
            'transit_depth': 1000,
            'stellar_temperature': 5800,
            'stellar_radius': 1
        }
    })

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': predictor.model is not None
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Predict exoplanet classification"""
    try:
        # Get JSON data
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
            
        # Make prediction
        result = predictor.predict(data)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    """Predict multiple exoplanets at once"""
    try:
        data = request.get_json()
        
        if not data or 'exoplanets' not in data:
            return jsonify({'error': 'No exoplanets data provided'}), 400
            
        results = []
        for i, exoplanet_data in enumerate(data['exoplanets']):
            try:
                result = predictor.predict(exoplanet_data)
                result['index'] = i
                results.append(result)
            except Exception as e:
                results.append({
                    'index': i,
                    'error': str(e),
                    'input_parameters': exoplanet_data
                })
                
        return jsonify({
            'results': results,
            'total_processed': len(results)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("🚀 Starting NASA Exoplanet Detection API")
    print("📡 API will be available at: http://localhost:5000")
    print("📚 Documentation at: http://localhost:5000")
    
    try:
        app.run(debug=False, host='127.0.0.1', port=5000, use_reloader=False)
    except Exception as e:
        print(f"❌ Error starting API server: {e}")
        print("💡 Try using a different port or check if port 5000 is already in use")
