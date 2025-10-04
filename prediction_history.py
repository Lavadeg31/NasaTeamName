#!/usr/bin/env python3
"""
NASA Exoplanet Detection System - Prediction History & Export
Track prediction history and provide export functionality
"""

import dash
from dash import dcc, html, Input, Output, State, dash_table
import plotly.graph_objs as go
import plotly.express as px
import pandas as pd
import numpy as np
import json
import csv
import io
import base64
from datetime import datetime
import joblib
import warnings
warnings.filterwarnings('ignore')

class PredictionHistory:
    def __init__(self, model_path="best_exoplanet_model.pkl"):
        self.app = dash.Dash(__name__)
        self.model_path = model_path
        self.model = None
        self.prediction_history = []
        self.load_model()
        self.setup_app()
        
    def load_model(self):
        """Load the trained model"""
        try:
            self.model = joblib.load(self.model_path)
            print("✅ Model loaded for prediction history")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            
    def setup_app(self):
        """Setup the Dash application layout"""
        self.app.layout = html.Div([
            # Header
            html.Div([
                html.H1("📊 Prediction History & Export", 
                       style={'textAlign': 'center', 'color': '#1f77b4', 'marginBottom': '30px'}),
                html.P("Track and export your exoplanet classification predictions",
                      style={'textAlign': 'center', 'fontSize': '18px', 'color': '#666'})
            ]),
            
            # Main Content
            html.Div([
                # Left Panel - Prediction Input
                html.Div([
                    html.H3("🔬 Make New Prediction", style={'color': '#1f77b4'}),
                    
                    # Mission selection
                    html.Div([
                        html.Label("Mission:"),
                        dcc.Dropdown(
                            id='mission-input',
                            options=[
                                {'label': 'Kepler', 'value': 0},
                                {'label': 'K2', 'value': 1},
                                {'label': 'TESS', 'value': 2}
                            ],
                            value=0,
                            style={'marginBottom': '10px'}
                        )
                    ]),
                    
                    # Key parameters
                    html.Div([
                        html.Label("Orbital Period (days):"),
                        dcc.Input(id='orbital-period-input', type='number', value=10, step=0.1,
                                 style={'width': '100%', 'marginBottom': '10px'})
                    ]),
                    
                    html.Div([
                        html.Label("Planetary Radius (Earth radii):"),
                        dcc.Input(id='planetary-radius-input', type='number', value=2, step=0.1,
                                 style={'width': '100%', 'marginBottom': '10px'})
                    ]),
                    
                    html.Div([
                        html.Label("Transit Duration (hours):"),
                        dcc.Input(id='transit-duration-input', type='number', value=3, step=0.1,
                                 style={'width': '100%', 'marginBottom': '10px'})
                    ]),
                    
                    html.Div([
                        html.Label("Transit Depth (ppm):"),
                        dcc.Input(id='transit-depth-input', type='number', value=1000, step=1,
                                 style={'width': '100%', 'marginBottom': '10px'})
                    ]),
                    
                    html.Div([
                        html.Label("Stellar Temperature (K):"),
                        dcc.Input(id='stellar-temperature-input', type='number', value=5800, step=10,
                                 style={'width': '100%', 'marginBottom': '10px'})
                    ]),
                    
                    html.Div([
                        html.Label("Stellar Radius (Solar radii):"),
                        dcc.Input(id='stellar-radius-input', type='number', value=1, step=0.1,
                                 style={'width': '100%', 'marginBottom': '20px'})
                    ]),
                    
                    # Predict button
                    html.Button('🚀 Make Prediction', id='predict-button',
                               style={'width': '100%', 'height': '50px', 'fontSize': '16px',
                                     'backgroundColor': '#1f77b4', 'color': 'white', 'border': 'none',
                                     'borderRadius': '5px', 'cursor': 'pointer', 'marginBottom': '20px'}),
                    
                    # Export controls
                    html.H3("📤 Export Options", style={'color': '#1f77b4'}),
                    
                    html.Button('📊 Export to CSV', id='export-csv-button',
                               style={'width': '100%', 'height': '40px', 'fontSize': '14px',
                                     'backgroundColor': '#28a745', 'color': 'white', 'border': 'none',
                                     'borderRadius': '5px', 'cursor': 'pointer', 'marginBottom': '10px'}),
                    
                    html.Button('📋 Export to JSON', id='export-json-button',
                               style={'width': '100%', 'height': '40px', 'fontSize': '14px',
                                     'backgroundColor': '#ffc107', 'color': 'black', 'border': 'none',
                                     'borderRadius': '5px', 'cursor': 'pointer', 'marginBottom': '10px'}),
                    
                    html.Button('🗑️ Clear History', id='clear-history-button',
                               style={'width': '100%', 'height': '40px', 'fontSize': '14px',
                                     'backgroundColor': '#dc3545', 'color': 'white', 'border': 'none',
                                     'borderRadius': '5px', 'cursor': 'pointer'})
                    
                ], style={'width': '30%', 'display': 'inline-block', 'verticalAlign': 'top',
                         'padding': '20px', 'backgroundColor': '#f8f9fa', 'borderRadius': '10px',
                         'marginRight': '20px'}),
                
                # Right Panel - Results and History
                html.Div([
                    # Latest prediction result
                    html.Div(id='latest-prediction', style={'marginBottom': '20px'}),
                    
                    # Prediction history table
                    html.Div([
                        html.H3("📈 Prediction History", style={'color': '#1f77b4'}),
                        html.Div(id='history-table')
                    ], style={'marginBottom': '20px'}),
                    
                    # Statistics
                    html.Div([
                        html.H3("📊 Prediction Statistics", style={'color': '#1f77b4'}),
                        html.Div(id='prediction-stats')
                    ])
                    
                ], style={'width': '65%', 'display': 'inline-block', 'verticalAlign': 'top'})
                
            ], style={'display': 'flex', 'justifyContent': 'space-between'}),
            
            # Hidden divs for downloads
            html.Div(id='download-csv', style={'display': 'none'}),
            html.Div(id='download-json', style={'display': 'none'}),
            
            # Footer
            html.Div([
                html.Hr(),
                html.P("NASA Exoplanet Detection System - Prediction History",
                      style={'textAlign': 'center', 'color': '#666', 'fontSize': '14px'})
            ], style={'marginTop': '50px'})
            
        ], style={'padding': '20px', 'fontFamily': 'Arial, sans-serif'})
        
        # Setup callbacks
        self.setup_callbacks()
        
    def setup_callbacks(self):
        """Setup Dash callbacks"""
        
        @self.app.callback(
            [Output('latest-prediction', 'children'),
             Output('history-table', 'children'),
             Output('prediction-stats', 'children')],
            [Input('predict-button', 'n_clicks')],
            [State('mission-input', 'value'),
             State('orbital-period-input', 'value'),
             State('planetary-radius-input', 'value'),
             State('transit-duration-input', 'value'),
             State('transit-depth-input', 'value'),
             State('stellar-temperature-input', 'value'),
             State('stellar-radius-input', 'value')]
        )
        def make_prediction(n_clicks, mission, orbital_period, planetary_radius, 
                           transit_duration, transit_depth, stellar_temperature, stellar_radius):
            
            if n_clicks is None:
                return self.create_empty_prediction(), self.create_history_table(), self.create_prediction_stats()
            
            try:
                # Make prediction
                prediction_result = self.make_prediction_internal(
                    mission, orbital_period, planetary_radius, transit_duration,
                    transit_depth, stellar_temperature, stellar_radius
                )
                
                # Add to history
                self.prediction_history.append(prediction_result)
                
                # Update displays
                latest = self.create_latest_prediction_display(prediction_result)
                history = self.create_history_table()
                stats = self.create_prediction_stats()
                
                return latest, history, stats
                
            except Exception as e:
                error_msg = html.Div([
                    html.H3("❌ Error", style={'color': 'red'}),
                    html.P(f"Error making prediction: {str(e)}")
                ])
                return error_msg, self.create_history_table(), self.create_prediction_stats()
                
        @self.app.callback(
            Output('download-csv', 'children'),
            [Input('export-csv-button', 'n_clicks')]
        )
        def export_csv(n_clicks):
            if n_clicks is None or not self.prediction_history:
                return ""
            
            # Create CSV content
            csv_content = self.create_csv_content()
            
            # Create download link
            return html.A(
                "Download CSV",
                id="download-link-csv",
                download="exoplanet_predictions.csv",
                href=f"data:text/csv;base64,{base64.b64encode(csv_content.encode()).decode()}",
                style={'display': 'none'}
            )
            
        @self.app.callback(
            Output('download-json', 'children'),
            [Input('export-json-button', 'n_clicks')]
        )
        def export_json(n_clicks):
            if n_clicks is None or not self.prediction_history:
                return ""
            
            # Create JSON content
            json_content = json.dumps(self.prediction_history, indent=2)
            
            # Create download link
            return html.A(
                "Download JSON",
                id="download-link-json",
                download="exoplanet_predictions.json",
                href=f"data:application/json;base64,{base64.b64encode(json_content.encode()).decode()}",
                style={'display': 'none'}
            )
            
        @self.app.callback(
            [Output('history-table', 'children', allow_duplicate=True),
             Output('prediction-stats', 'children', allow_duplicate=True)],
            [Input('clear-history-button', 'n_clicks')],
            prevent_initial_call=True
        )
        def clear_history(n_clicks):
            if n_clicks is None:
                return self.create_history_table(), self.create_prediction_stats()
            
            self.prediction_history = []
            return self.create_history_table(), self.create_prediction_stats()
            
    def make_prediction_internal(self, mission, orbital_period, planetary_radius, 
                                transit_duration, transit_depth, stellar_temperature, stellar_radius):
        """Make prediction and return result with metadata"""
        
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
        
        # Create result
        label_mapping = {0: 'CANDIDATE', 1: 'CONFIRMED', 2: 'FALSE_POSITIVE'}
        mission_mapping = {0: 'Kepler', 1: 'K2', 2: 'TESS'}
        
        result = {
            'timestamp': datetime.now().isoformat(),
            'mission': mission_mapping.get(mission, 'Unknown'),
            'orbital_period': orbital_period,
            'planetary_radius': planetary_radius,
            'transit_duration': transit_duration,
            'transit_depth': transit_depth,
            'stellar_temperature': stellar_temperature,
            'stellar_radius': stellar_radius,
            'prediction': label_mapping[prediction],
            'confidence': float(probabilities[prediction]),
            'probabilities': {
                'CANDIDATE': float(probabilities[0]),
                'CONFIRMED': float(probabilities[1]),
                'FALSE_POSITIVE': float(probabilities[2])
            }
        }
        
        return result
        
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
            
    def create_empty_prediction(self):
        """Create empty prediction display"""
        return html.Div([
            html.H3("🎯 Latest Prediction", style={'color': '#1f77b4'}),
            html.P("Make a prediction to see results here.",
                  style={'color': '#666', 'fontStyle': 'italic'})
        ])
        
    def create_latest_prediction_display(self, result):
        """Create latest prediction display"""
        
        # Color coding
        colors = {
            'CONFIRMED': '#28a745',
            'CANDIDATE': '#ffc107', 
            'FALSE_POSITIVE': '#dc3545'
        }
        
        predicted_class = result['prediction']
        confidence = result['confidence'] * 100
        
        return html.Div([
            html.H3("🎯 Latest Prediction", style={'color': '#1f77b4'}),
            
            # Main prediction
            html.Div([
                html.H2(f"Classification: {predicted_class}", 
                       style={'color': colors[predicted_class], 'textAlign': 'center',
                             'padding': '20px', 'backgroundColor': '#f8f9fa',
                             'borderRadius': '10px', 'border': f'3px solid {colors[predicted_class]}'})
            ], style={'marginBottom': '20px'}),
            
            # Confidence
            html.Div([
                html.H4(f"Confidence: {confidence:.1f}%", style={'textAlign': 'center'})
            ], style={'marginBottom': '20px'}),
            
            # Input parameters
            html.Div([
                html.H5("Input Parameters:"),
                html.Div([
                    html.Div([
                        html.Span("Mission: "),
                        html.Span(f"{result['mission']}", style={'fontWeight': 'bold'})
                    ], style={'marginBottom': '5px'}),
                    html.Div([
                        html.Span("Orbital Period: "),
                        html.Span(f"{result['orbital_period']} days", style={'fontWeight': 'bold'})
                    ], style={'marginBottom': '5px'}),
                    html.Div([
                        html.Span("Planetary Radius: "),
                        html.Span(f"{result['planetary_radius']} Earth radii", style={'fontWeight': 'bold'})
                    ], style={'marginBottom': '5px'}),
                    html.Div([
                        html.Span("Stellar Temperature: "),
                        html.Span(f"{result['stellar_temperature']} K", style={'fontWeight': 'bold'})
                    ])
                ])
            ])
        ])
        
    def create_history_table(self):
        """Create prediction history table"""
        if not self.prediction_history:
            return html.Div([
                html.P("No predictions made yet. Make your first prediction above!",
                      style={'color': '#666', 'fontStyle': 'italic', 'textAlign': 'center'})
            ])
        
        # Prepare table data
        table_data = []
        for i, pred in enumerate(self.prediction_history):
            table_data.append({
                'ID': i + 1,
                'Timestamp': pred['timestamp'][:19],  # Remove microseconds
                'Mission': pred['mission'],
                'Period (days)': f"{pred['orbital_period']:.1f}",
                'Radius (Earth)': f"{pred['planetary_radius']:.1f}",
                'Temperature (K)': f"{pred['stellar_temperature']:.0f}",
                'Prediction': pred['prediction'],
                'Confidence': f"{pred['confidence']*100:.1f}%"
            })
        
        return dash_table.DataTable(
            data=table_data,
            columns=[{"name": col, "id": col} for col in table_data[0].keys()],
            page_size=10,
            sort_action="native",
            style_cell={'textAlign': 'left', 'padding': '10px'},
            style_header={'backgroundColor': '#1f77b4', 'color': 'white', 'fontWeight': 'bold'},
            style_data_conditional=[
                {
                    'if': {'filter_query': '{Prediction} = CONFIRMED'},
                    'backgroundColor': '#d4edda',
                },
                {
                    'if': {'filter_query': '{Prediction} = CANDIDATE'},
                    'backgroundColor': '#fff3cd',
                },
                {
                    'if': {'filter_query': '{Prediction} = FALSE_POSITIVE'},
                    'backgroundColor': '#f8d7da',
                }
            ]
        )
        
    def create_prediction_stats(self):
        """Create prediction statistics"""
        if not self.prediction_history:
            return html.Div([
                html.P("No statistics available yet.",
                      style={'color': '#666', 'fontStyle': 'italic', 'textAlign': 'center'})
            ])
        
        # Calculate statistics
        total_predictions = len(self.prediction_history)
        
        # Count by prediction type
        prediction_counts = {}
        for pred in self.prediction_history:
            pred_type = pred['prediction']
            prediction_counts[pred_type] = prediction_counts.get(pred_type, 0) + 1
        
        # Average confidence
        avg_confidence = np.mean([pred['confidence'] for pred in self.prediction_history]) * 100
        
        # Mission distribution
        mission_counts = {}
        for pred in self.prediction_history:
            mission = pred['mission']
            mission_counts[mission] = mission_counts.get(mission, 0) + 1
        
        return html.Div([
            html.Div([
                html.Div([
                    html.H4(f"{total_predictions}", style={'color': '#1f77b4', 'margin': '0'}),
                    html.P("Total Predictions", style={'margin': '0', 'color': '#666'})
                ], style={'textAlign': 'center', 'padding': '10px', 'backgroundColor': '#f8f9fa', 
                         'borderRadius': '5px', 'margin': '5px', 'display': 'inline-block', 'width': '20%'}),
                
                html.Div([
                    html.H4(f"{avg_confidence:.1f}%", style={'color': '#28a745', 'margin': '0'}),
                    html.P("Avg Confidence", style={'margin': '0', 'color': '#666'})
                ], style={'textAlign': 'center', 'padding': '10px', 'backgroundColor': '#f8f9fa', 
                         'borderRadius': '5px', 'margin': '5px', 'display': 'inline-block', 'width': '20%'}),
                
                html.Div([
                    html.H4(f"{prediction_counts.get('CONFIRMED', 0)}", style={'color': '#28a745', 'margin': '0'}),
                    html.P("Confirmed", style={'margin': '0', 'color': '#666'})
                ], style={'textAlign': 'center', 'padding': '10px', 'backgroundColor': '#f8f9fa', 
                         'borderRadius': '5px', 'margin': '5px', 'display': 'inline-block', 'width': '20%'}),
                
                html.Div([
                    html.H4(f"{prediction_counts.get('CANDIDATE', 0)}", style={'color': '#ffc107', 'margin': '0'}),
                    html.P("Candidates", style={'margin': '0', 'color': '#666'})
                ], style={'textAlign': 'center', 'padding': '10px', 'backgroundColor': '#f8f9fa', 
                         'borderRadius': '5px', 'margin': '5px', 'display': 'inline-block', 'width': '20%'}),
                
                html.Div([
                    html.H4(f"{prediction_counts.get('FALSE_POSITIVE', 0)}", style={'color': '#dc3545', 'margin': '0'}),
                    html.P("False Positives", style={'margin': '0', 'color': '#666'})
                ], style={'textAlign': 'center', 'padding': '10px', 'backgroundColor': '#f8f9fa', 
                         'borderRadius': '5px', 'margin': '5px', 'display': 'inline-block', 'width': '20%'})
            ], style={'marginBottom': '20px'}),
            
            # Charts
            html.Div([
                html.Div([
                    html.H5("Prediction Distribution"),
                    dcc.Graph(
                        figure=px.pie(
                            values=list(prediction_counts.values()),
                            names=list(prediction_counts.keys()),
                            title=""
                        ).update_layout(height=200, showlegend=True)
                    )
                ], style={'width': '48%', 'display': 'inline-block', 'marginRight': '2%'}),
                
                html.Div([
                    html.H5("Mission Distribution"),
                    dcc.Graph(
                        figure=px.pie(
                            values=list(mission_counts.values()),
                            names=list(mission_counts.keys()),
                            title=""
                        ).update_layout(height=200, showlegend=True)
                    )
                ], style={'width': '48%', 'display': 'inline-block'})
            ])
        ])
        
    def create_csv_content(self):
        """Create CSV content for export"""
        if not self.prediction_history:
            return ""
        
        # Create CSV content
        output = io.StringIO()
        writer = csv.writer(output)
        
        # Write header
        header = ['Timestamp', 'Mission', 'Orbital_Period', 'Planetary_Radius', 
                 'Transit_Duration', 'Transit_Depth', 'Stellar_Temperature', 
                 'Stellar_Radius', 'Prediction', 'Confidence', 
                 'Prob_CANDIDATE', 'Prob_CONFIRMED', 'Prob_FALSE_POSITIVE']
        writer.writerow(header)
        
        # Write data
        for pred in self.prediction_history:
            row = [
                pred['timestamp'],
                pred['mission'],
                pred['orbital_period'],
                pred['planetary_radius'],
                pred['transit_duration'],
                pred['transit_depth'],
                pred['stellar_temperature'],
                pred['stellar_radius'],
                pred['prediction'],
                pred['confidence'],
                pred['probabilities']['CANDIDATE'],
                pred['probabilities']['CONFIRMED'],
                pred['probabilities']['FALSE_POSITIVE']
            ]
            writer.writerow(row)
        
        return output.getvalue()
        
    def run(self, debug=True, port=8053):
        """Run the prediction history app"""
        print(f"📊 Starting Prediction History on port {port}")
        print(f"📱 Open your browser to: http://localhost:{port}")
        self.app.run(debug=debug, port=port, host='127.0.0.1')

def main():
    """Main function to run the prediction history app"""
    app = PredictionHistory()
    app.run()

if __name__ == "__main__":
    main()
