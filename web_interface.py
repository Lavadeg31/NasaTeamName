#!/usr/bin/env python3
"""
NASA Exoplanet Detection System - Web Interface
Interactive web application for exoplanet classification with mission-specific features
"""

import dash
from dash import dcc, html, Input, Output, State, callback_context
import plotly.graph_objs as go
import plotly.express as px
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

class ExoplanetWebApp:
    def __init__(self, model_path="best_exoplanet_model.pkl", data_path="processed_exoplanet_data.csv"):
        self.app = dash.Dash(__name__)
        self.model_path = model_path
        self.data_path = data_path
        self.model = None
        self.data = None
        self.label_mapping = {0: 'CANDIDATE', 1: 'CONFIRMED', 2: 'FALSE_POSITIVE'}
        self.mission_mapping = {0: 'KEPLER', 1: 'K2', 2: 'TESS'}
        self.feature_names = [
            'orbital_period', 'planetary_radius', 'transit_duration', 'transit_depth',
            'stellar_temperature', 'stellar_radius', 'stellar_logg', 'impact_parameter',
            'equilibrium_temperature', 'insolation_flux', 'orbital_eccentricity',
            'semi_major_axis', 'transit_midpoint', 'radius_category', 'period_category',
            'stellar_type', 'mission_encoded'
        ]
        self.setup_app()
        
    def load_model_and_data(self):
        """Load the trained model and data"""
        try:
            self.model = joblib.load(self.model_path)
            self.data = pd.read_csv(self.data_path)
            print("✅ Model and data loaded successfully")
        except Exception as e:
            print(f"❌ Error loading model/data: {e}")
            
    def setup_app(self):
        """Setup the Dash application layout"""
        self.app.layout = html.Div([
            # Header
            html.Div([
                html.H1("🌌 NASA Exoplanet Detection System", 
                       style={'textAlign': 'center', 'color': '#1f77b4', 'marginBottom': '30px'}),
                html.P("AI-Powered Exoplanet Classification using NASA's Kepler, K2, and TESS Data",
                      style={'textAlign': 'center', 'fontSize': '18px', 'color': '#666'})
            ]),
            
            # Main content
            html.Div([
                # Left panel - Input form
                html.Div([
                    html.H3("🔬 Enter Exoplanet Data", style={'color': '#1f77b4'}),
                    
                    # Mission selection
                    html.Div([
                        html.Label("Mission:", style={'fontWeight': 'bold'}),
                        dcc.Dropdown(
                            id='mission-dropdown',
                            options=[
                                {'label': '🛰️ Kepler (Long-period planets)', 'value': 0},
                                {'label': '🔭 K2 (High-precision follow-up)', 'value': 1},
                                {'label': '📡 TESS (All-sky survey)', 'value': 2}
                            ],
                            value=0,
                            style={'marginBottom': '15px'}
                        )
                    ]),
                    
                    # Common parameters
                    html.Div([
                        html.H4("🌍 Common Parameters", style={'color': '#333', 'marginBottom': '10px'}),
                        
                        html.Div([
                            html.Label("Orbital Period (days):"),
                            dcc.Input(id='orbital-period', type='number', value=10, step=0.1,
                                     style={'width': '100%', 'marginBottom': '10px'}),
                            html.Small("Time for one complete orbit around the star", 
                                     style={'color': '#666', 'fontStyle': 'italic'})
                        ], style={'marginBottom': '15px'}),
                        
                        html.Div([
                            html.Label("Planetary Radius (Earth radii):"),
                            dcc.Input(id='planetary-radius', type='number', value=2, step=0.1,
                                     style={'width': '100%', 'marginBottom': '10px'}),
                            html.Small("Size of the planet relative to Earth", 
                                     style={'color': '#666', 'fontStyle': 'italic'})
                        ], style={'marginBottom': '15px'}),
                        
                        html.Div([
                            html.Label("Stellar Temperature (K):"),
                            dcc.Input(id='stellar-temperature', type='number', value=5800, step=10,
                                     style={'width': '100%', 'marginBottom': '10px'}),
                            html.Small("Surface temperature of the host star", 
                                     style={'color': '#666', 'fontStyle': 'italic'})
                        ], style={'marginBottom': '15px'}),
                        
                        html.Div([
                            html.Label("Stellar Radius (Solar radii):"),
                            dcc.Input(id='stellar-radius', type='number', value=1, step=0.1,
                                     style={'width': '100%', 'marginBottom': '15px'}),
                            html.Small("Size of the host star relative to our Sun", 
                                     style={'color': '#666', 'fontStyle': 'italic'})
                        ])
                    ]),
                    
                    # Mission-specific parameters
                    html.Div([
                        html.H4("🛰️ Kepler-Specific Parameters", id='kepler-title', style={'color': '#333', 'marginBottom': '10px', 'display': 'block'}),
                        html.Div([
                            html.Label("Transit Duration (hours):"),
                            dcc.Input(id='transit-duration', type='number', value=3, step=0.1,
                                     style={'width': '100%', 'marginBottom': '10px'}),
                            html.Small("Duration of the planet's transit across the star", 
                                     style={'color': '#666', 'fontStyle': 'italic'})
                        ], style={'marginBottom': '15px'}),
                        
                        html.Div([
                            html.Label("Transit Depth (ppm):"),
                            dcc.Input(id='transit-depth', type='number', value=1000, step=1,
                                     style={'width': '100%', 'marginBottom': '10px'}),
                            html.Small("Fractional decrease in stellar brightness during transit", 
                                     style={'color': '#666', 'fontStyle': 'italic'})
                        ], style={'marginBottom': '15px'}),
                        
                        html.Div([
                            html.Label("Impact Parameter:"),
                            dcc.Input(id='impact-parameter', type='number', value=0.5, step=0.1,
                                     style={'width': '100%', 'marginBottom': '10px'}),
                            html.Small("Minimum distance between planet and star center (0-1)", 
                                     style={'color': '#666', 'fontStyle': 'italic'})
                        ])
                    ], id='kepler-params', style={'marginTop': '20px'}),
                    
                    html.Div([
                        html.H4("🔭 K2-Specific Parameters", id='k2-title', style={'color': '#333', 'marginBottom': '10px', 'display': 'none'}),
                        html.Div([
                            html.Label("Orbital Eccentricity:"),
                            dcc.Input(id='orbital-eccentricity', type='number', value=0.1, step=0.01,
                                     style={'width': '100%', 'marginBottom': '10px'}),
                            html.Small("Shape of the orbit (0=circular, 1=highly elliptical)", 
                                     style={'color': '#666', 'fontStyle': 'italic'})
                        ], style={'marginBottom': '15px'}),
                        
                        html.Div([
                            html.Label("Semi-Major Axis (AU):"),
                            dcc.Input(id='semi-major-axis', type='number', value=0.1, step=0.01,
                                     style={'width': '100%', 'marginBottom': '10px'}),
                            html.Small("Average distance between planet and star", 
                                     style={'color': '#666', 'fontStyle': 'italic'})
                        ])
                    ], id='k2-params', style={'marginTop': '20px', 'display': 'none'}),
                    
                    html.Div([
                        html.H4("📡 TESS-Specific Parameters", id='tess-title', style={'color': '#333', 'marginBottom': '10px', 'display': 'none'}),
                        html.Div([
                            html.Label("Transit Duration (hours):"),
                            dcc.Input(id='transit-duration-tess', type='number', value=2.5, step=0.1,
                                     style={'width': '100%', 'marginBottom': '10px'}),
                            html.Small("Duration of the planet's transit across the star", 
                                     style={'color': '#666', 'fontStyle': 'italic'})
                        ], style={'marginBottom': '15px'}),
                        
                        html.Div([
                            html.Label("Transit Depth (ppm):"),
                            dcc.Input(id='transit-depth-tess', type='number', value=800, step=1,
                                     style={'width': '100%', 'marginBottom': '10px'}),
                            html.Small("Fractional decrease in stellar brightness during transit", 
                                     style={'color': '#666', 'fontStyle': 'italic'})
                        ], style={'marginBottom': '15px'}),
                        
                        html.Div([
                            html.Label("Transit Midpoint (JD):"),
                            dcc.Input(id='transit-midpoint', type='number', value=2450000, step=1,
                                     style={'width': '100%', 'marginBottom': '10px'}),
                            html.Small("Julian Date of the transit midpoint", 
                                     style={'color': '#666', 'fontStyle': 'italic'})
                        ])
                    ], id='tess-params', style={'marginTop': '20px', 'display': 'none'}),
                    
                    # Predict button
                    html.Button('🚀 Classify Exoplanet', id='predict-button', 
                               style={'width': '100%', 'height': '50px', 'fontSize': '16px',
                                     'backgroundColor': '#1f77b4', 'color': 'white', 'border': 'none',
                                     'borderRadius': '5px', 'cursor': 'pointer', 'marginTop': '20px'})
                    
                ], style={'width': '35%', 'display': 'inline-block', 'verticalAlign': 'top',
                         'padding': '20px', 'backgroundColor': '#f8f9fa', 'borderRadius': '10px',
                         'marginRight': '20px'}),
                
                # Right panel - Results and visualizations
                html.Div([
                    # Prediction results
                    html.Div(id='prediction-results', style={'marginBottom': '30px'}),
                    
                    # Mission overview
                    html.Div([
                        html.H3("📊 Mission Overview", style={'color': '#1f77b4'}),
                        dcc.Graph(id='mission-overview-plot')
                    ], style={'marginBottom': '30px'}),
                    
                    # Data distribution plots
                    html.Div([
                        html.H3("📈 Dataset Distribution", style={'color': '#1f77b4'}),
                        dcc.Graph(id='distribution-plot')
                    ])
                    
                ], style={'width': '60%', 'display': 'inline-block', 'verticalAlign': 'top'})
                
            ], style={'display': 'flex', 'justifyContent': 'space-between'}),
            
            # Footer
            html.Div([
                html.Hr(),
                html.P("Built with NASA's open-source exoplanet data | Model Accuracy: 73.14%",
                      style={'textAlign': 'center', 'color': '#666', 'fontSize': '14px'})
            ], style={'marginTop': '50px'})
            
        ], style={'padding': '20px', 'fontFamily': 'Arial, sans-serif'})
        
        # Setup callbacks
        self.setup_callbacks()
        
    def setup_callbacks(self):
        """Setup Dash callbacks"""
        
        # Mission-specific parameters visibility callback
        @self.app.callback(
            [Output('kepler-params', 'style'),
             Output('k2-params', 'style'),
             Output('tess-params', 'style')],
            [Input('mission-dropdown', 'value')]
        )
        def update_mission_params_visibility(mission):
            kepler_style = {'marginTop': '20px', 'display': 'block'} if mission == 0 else {'marginTop': '20px', 'display': 'none'}
            k2_style = {'marginTop': '20px', 'display': 'block'} if mission == 1 else {'marginTop': '20px', 'display': 'none'}
            tess_style = {'marginTop': '20px', 'display': 'block'} if mission == 2 else {'marginTop': '20px', 'display': 'none'}
            
            return kepler_style, k2_style, tess_style
        
        # Main prediction callback
        @self.app.callback(
            [Output('prediction-results', 'children'),
             Output('mission-overview-plot', 'figure'),
             Output('distribution-plot', 'figure')],
            [Input('predict-button', 'n_clicks')],
            [State('mission-dropdown', 'value'),
             State('orbital-period', 'value'),
             State('planetary-radius', 'value'),
             State('stellar-temperature', 'value'),
             State('stellar-radius', 'value'),
             State('transit-duration', 'value'),
             State('transit-depth', 'value'),
             State('impact-parameter', 'value'),
             State('orbital-eccentricity', 'value'),
             State('semi-major-axis', 'value'),
             State('transit-duration-tess', 'value'),
             State('transit-depth-tess', 'value'),
             State('transit-midpoint', 'value')]
        )
        def update_predictions(n_clicks, mission, orbital_period, planetary_radius, 
                              stellar_temperature, stellar_radius, transit_duration,
                              transit_depth, impact_parameter, orbital_eccentricity,
                              semi_major_axis, transit_duration_tess, transit_depth_tess,
                              transit_midpoint):
            
            # Create plots
            mission_overview_fig = self.create_mission_overview_plot()
            distribution_fig = self.create_distribution_plot()
            
            if n_clicks is None:
                return html.Div([
                    html.H3("🎯 Prediction Results", style={'color': '#1f77b4'}),
                    html.P("Enter exoplanet parameters and click 'Classify Exoplanet' to get predictions.",
                          style={'color': '#666', 'fontStyle': 'italic'})
                ]), mission_overview_fig, distribution_fig
            
            # Make prediction
            try:
                # Get mission-specific parameters from inputs
                mission_params = self.get_mission_params_from_inputs(
                    mission, transit_duration, transit_depth, impact_parameter,
                    orbital_eccentricity, semi_major_axis, transit_duration_tess,
                    transit_depth_tess, transit_midpoint
                )
                
                prediction, probabilities = self.make_prediction(
                    mission, orbital_period, planetary_radius, stellar_temperature, stellar_radius,
                    mission_params
                )
                
                # Create results display
                results = self.create_results_display(prediction, probabilities, mission)
                
                return results, mission_overview_fig, distribution_fig
                
            except Exception as e:
                error_msg = html.Div([
                    html.H3("❌ Error", style={'color': 'red'}),
                    html.P(f"Error making prediction: {str(e)}")
                ])
                return error_msg, mission_overview_fig, distribution_fig
                
    def get_mission_params_from_inputs(self, mission, transit_duration, transit_depth, impact_parameter,
                                      orbital_eccentricity, semi_major_axis, transit_duration_tess,
                                      transit_depth_tess, transit_midpoint):
        """Get mission-specific parameters from actual inputs"""
        if mission == 0:  # Kepler
            return {
                'transit_duration': transit_duration or 3,
                'transit_depth': transit_depth or 1000,
                'impact_parameter': impact_parameter or 0.5,
                'orbital_eccentricity': 0.1,  # default
                'semi_major_axis': 0.1,  # default
                'transit_midpoint': 2450000  # default
            }
        elif mission == 1:  # K2
            return {
                'transit_duration': 3,  # default
                'transit_depth': 1000,  # default
                'impact_parameter': 0.5,  # default
                'orbital_eccentricity': orbital_eccentricity or 0.1,
                'semi_major_axis': semi_major_axis or 0.1,
                'transit_midpoint': 2450000  # default
            }
        elif mission == 2:  # TESS
            return {
                'transit_duration': transit_duration_tess or 2.5,
                'transit_depth': transit_depth_tess or 800,
                'impact_parameter': 0.5,  # default
                'orbital_eccentricity': 0.1,  # default
                'semi_major_axis': 0.1,  # default
                'transit_midpoint': transit_midpoint or 2450000
            }
                
    def make_prediction(self, mission, orbital_period, planetary_radius, stellar_temperature,
                       stellar_radius, mission_params):
        """Make prediction using the trained model"""
        
        # Create feature vector
        features = np.array([[
            orbital_period, planetary_radius, 
            mission_params['transit_duration'], mission_params['transit_depth'],
            stellar_temperature, stellar_radius, 4.5, mission_params['impact_parameter'],  # stellar_logg, impact_parameter
            300, 1000, mission_params['orbital_eccentricity'], mission_params['semi_major_axis'],  # equilibrium_temperature, insolation_flux
            mission_params['transit_midpoint'],  # transit_midpoint
            self.categorize_radius(planetary_radius),
            self.categorize_period(orbital_period),
            self.categorize_stellar_type(stellar_temperature),
            mission
        ]])
        
        # Make prediction
        prediction = self.model.predict(features)[0]
        probabilities = self.model.predict_proba(features)[0]
        
        return prediction, probabilities
        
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
            
    def create_results_display(self, prediction, probabilities, mission):
        """Create the results display"""
        
        predicted_class = self.label_mapping[prediction]
        mission_name = self.mission_mapping[mission]
        
        # Color coding
        colors = {
            'CONFIRMED': '#28a745',
            'CANDIDATE': '#ffc107', 
            'FALSE_POSITIVE': '#dc3545'
        }
        
        # Confidence level
        confidence = probabilities[prediction] * 100
        
        return html.Div([
            html.H3("🎯 Prediction Results", style={'color': '#1f77b4'}),
            
            # Mission info
            html.Div([
                html.H4(f"Mission: {mission_name}", style={'color': '#666', 'marginBottom': '10px'})
            ]),
            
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
            
            # Probability breakdown
            html.Div([
                html.H4("Probability Breakdown:"),
                html.Div([
                    html.Div([
                        html.Span("CONFIRMED: "),
                        html.Span(f"{probabilities[1]*100:.1f}%", 
                                style={'color': colors['CONFIRMED'], 'fontWeight': 'bold'})
                    ], style={'marginBottom': '5px'}),
                    html.Div([
                        html.Span("CANDIDATE: "),
                        html.Span(f"{probabilities[0]*100:.1f}%", 
                                style={'color': colors['CANDIDATE'], 'fontWeight': 'bold'})
                    ], style={'marginBottom': '5px'}),
                    html.Div([
                        html.Span("FALSE POSITIVE: "),
                        html.Span(f"{probabilities[2]*100:.1f}%", 
                                style={'color': colors['FALSE_POSITIVE'], 'fontWeight': 'bold'})
                    ])
                ])
            ])
            
        ])
        
    def create_mission_overview_plot(self):
        """Create mission overview visualization"""
        
        if self.data is None:
            return go.Figure()
            
        # Mission distribution
        mission_counts = self.data['mission'].value_counts()
        
        fig = go.Figure(data=[go.Bar(
            x=mission_counts.index,
            y=mission_counts.values,
            marker_color=['#1f77b4', '#ff7f0e', '#2ca02c']
        )])
        
        fig.update_layout(
            title="Exoplanet Records by Mission",
            xaxis_title="Mission",
            yaxis_title="Number of Exoplanets",
            height=300,
            showlegend=False
        )
        
        return fig
        
    def create_distribution_plot(self):
        """Create data distribution visualization"""
        
        if self.data is None:
            return go.Figure()
            
        # Create pie chart of class distribution
        disposition_counts = self.data['disposition'].value_counts()
        
        fig = go.Figure(data=[go.Pie(
            labels=disposition_counts.index,
            values=disposition_counts.values,
            hole=0.3,
            marker_colors=['#ffc107', '#28a745', '#dc3545'],
            textinfo='label+percent',
            textposition='auto'
        )])
        
        fig.update_layout(
            title="Dataset Class Distribution",
            showlegend=True,
            height=400,
            annotations=[dict(text='Total<br>21,224<br>Exoplanets', x=0.5, y=0.5, font_size=16, showarrow=False)]
        )
        
        return fig
        
    def run(self, debug=True, port=8050):
        """Run the web application"""
        self.load_model_and_data()
        print(f"🌐 Starting NASA Exoplanet Detection Web App on port {port}")
        print(f"📱 Open your browser to: http://localhost:{port}")
        self.app.run(debug=debug, port=port, host='127.0.0.1')

def main():
    """Main function to run the web app"""
    app = ExoplanetWebApp()
    app.run()

if __name__ == "__main__":
    main()