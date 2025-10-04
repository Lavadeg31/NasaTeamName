#!/usr/bin/env python3
"""
NASA Exoplanet Detection System - Model Comparison Dashboard
Interactive dashboard comparing different ML algorithms and their performance
"""

import dash
from dash import dcc, html, Input, Output, State
import plotly.graph_objs as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import cross_val_score
import warnings
warnings.filterwarnings('ignore')

class ModelComparisonDashboard:
    def __init__(self, data_path="processed_exoplanet_data.csv"):
        self.app = dash.Dash(__name__)
        self.data_path = data_path
        self.data = None
        self.models = {}
        self.model_results = {}
        self.load_data()
        self.setup_app()
        
    def load_data(self):
        """Load the processed data"""
        try:
            self.data = pd.read_csv(self.data_path)
            print("✅ Data loaded for model comparison")
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            
    def setup_app(self):
        """Setup the Dash application layout"""
        self.app.layout = html.Div([
            # Header
            html.Div([
                html.H1("🔬 Model Comparison Dashboard", 
                       style={'textAlign': 'center', 'color': '#1f77b4', 'marginBottom': '30px'}),
                html.P("Compare different machine learning algorithms for exoplanet classification",
                      style={'textAlign': 'center', 'fontSize': '18px', 'color': '#666'})
            ]),
            
            # Control Panel
            html.Div([
                html.Div([
                    html.H3("🎛️ Model Selection", style={'color': '#1f77b4'}),
                    dcc.Checklist(
                        id='model-selector',
                        options=[
                            {'label': 'Gradient Boosting (Current Best)', 'value': 'gradient_boosting'},
                            {'label': 'Random Forest', 'value': 'random_forest'},
                            {'label': 'Support Vector Machine', 'value': 'svm'},
                            {'label': 'Neural Network', 'value': 'neural_network'},
                            {'label': 'Logistic Regression', 'value': 'logistic_regression'},
                            {'label': 'Decision Tree', 'value': 'decision_tree'}
                        ],
                        value=['gradient_boosting'],
                        style={'marginBottom': '20px'}
                    ),
                    
                    html.Button('🚀 Run Comparison', id='compare-button',
                               style={'width': '100%', 'height': '40px', 'fontSize': '16px',
                                     'backgroundColor': '#1f77b4', 'color': 'white', 'border': 'none',
                                     'borderRadius': '5px', 'cursor': 'pointer'})
                    
                ], style={'width': '25%', 'display': 'inline-block', 'verticalAlign': 'top',
                         'padding': '20px', 'backgroundColor': '#f8f9fa', 'borderRadius': '10px',
                         'marginRight': '20px'}),
                
                # Results Panel
                html.Div([
                    html.Div(id='comparison-results')
                ], style={'width': '70%', 'display': 'inline-block', 'verticalAlign': 'top'})
                
            ], style={'display': 'flex', 'justifyContent': 'space-between'}),
            
            # Footer
            html.Div([
                html.Hr(),
                html.P("NASA Exoplanet Detection System - Model Comparison Dashboard",
                      style={'textAlign': 'center', 'color': '#666', 'fontSize': '14px'})
            ], style={'marginTop': '50px'})
            
        ], style={'padding': '20px', 'fontFamily': 'Arial, sans-serif'})
        
        # Setup callbacks
        self.setup_callbacks()
        
    def setup_callbacks(self):
        """Setup Dash callbacks"""
        
        @self.app.callback(
            Output('comparison-results', 'children'),
            [Input('compare-button', 'n_clicks')],
            [State('model-selector', 'value')]
        )
        def run_comparison(n_clicks, selected_models):
            if n_clicks is None or not selected_models:
                return html.Div([
                    html.H3("📊 Model Comparison Results", style={'color': '#1f77b4'}),
                    html.P("Select models and click 'Run Comparison' to see results.",
                          style={'color': '#666', 'fontStyle': 'italic'})
                ])
            
            try:
                # Run model comparison
                results = self.run_model_comparison(selected_models)
                
                # Create results display
                return self.create_comparison_display(results)
                
            except Exception as e:
                return html.Div([
                    html.H3("❌ Error", style={'color': 'red'}),
                    html.P(f"Error running comparison: {str(e)}")
                ])
                
    def run_model_comparison(self, selected_models):
        """Run comparison between selected models"""
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
        from sklearn.svm import SVC
        from sklearn.neural_network import MLPClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.tree import DecisionTreeClassifier
        
        # Prepare data
        feature_cols = [col for col in self.data.columns if col not in ['disposition', 'mission', 'disposition_encoded']]
        X = self.data[feature_cols]
        y = self.data['disposition_encoded']
        
        # Define models
        model_definitions = {
            'gradient_boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'svm': SVC(probability=True, random_state=42),
            'neural_network': MLPClassifier(hidden_layer_sizes=(100, 50), random_state=42, max_iter=500),
            'logistic_regression': LogisticRegression(random_state=42, max_iter=1000),
            'decision_tree': DecisionTreeClassifier(random_state=42)
        }
        
        results = {}
        
        for model_name in selected_models:
            if model_name in model_definitions:
                print(f"Training {model_name}...")
                
                # Train model
                model = model_definitions[model_name]
                model.fit(X, y)
                
                # Make predictions
                y_pred = model.predict(X)
                y_pred_proba = model.predict_proba(X)
                
                # Calculate metrics
                accuracy = accuracy_score(y, y_pred)
                precision = precision_score(y, y_pred, average='weighted')
                recall = recall_score(y, y_pred, average='weighted')
                f1 = f1_score(y, y_pred, average='weighted')
                
                # Cross-validation score
                cv_scores = cross_val_score(model, X, y, cv=5)
                cv_mean = cv_scores.mean()
                cv_std = cv_scores.std()
                
                # Confusion matrix
                cm = confusion_matrix(y, y_pred)
                
                results[model_name] = {
                    'model': model,
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1': f1,
                    'cv_mean': cv_mean,
                    'cv_std': cv_std,
                    'confusion_matrix': cm,
                    'predictions': y_pred,
                    'probabilities': y_pred_proba
                }
                
        return results
        
    def create_comparison_display(self, results):
        """Create the comparison results display"""
        
        # Create tabs for different views
        tabs = []
        
        # Performance Metrics Tab
        metrics_tab = self.create_metrics_comparison(results)
        tabs.append(dcc.Tab(label='Performance Metrics', value='metrics', children=[metrics_tab]))
        
        # Confusion Matrices Tab
        confusion_tab = self.create_confusion_matrices(results)
        tabs.append(dcc.Tab(label='Confusion Matrices', value='confusion', children=[confusion_tab]))
        
        # Cross-Validation Tab
        cv_tab = self.create_cv_comparison(results)
        tabs.append(dcc.Tab(label='Cross-Validation', value='cv', children=[cv_tab]))
        
        # Feature Importance Tab
        importance_tab = self.create_feature_importance_comparison(results)
        tabs.append(dcc.Tab(label='Feature Importance', value='importance', children=[importance_tab]))
        
        return html.Div([
            html.H3("📊 Model Comparison Results", style={'color': '#1f77b4', 'marginBottom': '20px'}),
            dcc.Tabs(id='comparison-tabs', value='metrics', children=tabs)
        ])
        
    def create_metrics_comparison(self, results):
        """Create performance metrics comparison"""
        
        # Prepare data for comparison
        model_names = list(results.keys())
        metrics = ['accuracy', 'precision', 'recall', 'f1']
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Accuracy', 'Precision', 'Recall', 'F1-Score'),
            specs=[[{"type": "bar"}, {"type": "bar"}],
                   [{"type": "bar"}, {"type": "bar"}]]
        )
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
        
        for i, metric in enumerate(metrics):
            values = [results[model][metric] for model in model_names]
            
            fig.add_trace(
                go.Bar(
                    x=model_names,
                    y=values,
                    name=metric.title(),
                    marker_color=colors[i % len(colors)],
                    text=[f"{val:.3f}" for val in values],
                    textposition='auto'
                ),
                row=(i//2)+1, col=(i%2)+1
            )
        
        fig.update_layout(
            title="Performance Metrics Comparison",
            height=600,
            showlegend=False
        )
        
        # Update y-axis ranges
        for i in range(1, 5):
            fig.update_yaxes(range=[0, 1], row=(i-1)//2+1, col=(i-1)%2+1)
        
        return dcc.Graph(figure=fig)
        
    def create_confusion_matrices(self, results):
        """Create confusion matrices comparison"""
        
        # Create subplots for confusion matrices
        n_models = len(results)
        cols = min(3, n_models)
        rows = (n_models + cols - 1) // cols
        
        fig = make_subplots(
            rows=rows, cols=cols,
            subplot_titles=list(results.keys()),
            specs=[[{"type": "heatmap"}] * cols] * rows
        )
        
        class_names = ['CANDIDATE', 'CONFIRMED', 'FALSE_POSITIVE']
        
        for i, (model_name, result) in enumerate(results.items()):
            cm = result['confusion_matrix']
            
            fig.add_trace(
                go.Heatmap(
                    z=cm,
                    x=class_names,
                    y=class_names,
                    colorscale='Blues',
                    text=cm,
                    texttemplate="%{text}",
                    textfont={"size": 12},
                    showscale=False
                ),
                row=(i//cols)+1, col=(i%cols)+1
            )
        
        fig.update_layout(
            title="Confusion Matrices Comparison",
            height=300 * rows
        )
        
        return dcc.Graph(figure=fig)
        
    def create_cv_comparison(self, results):
        """Create cross-validation comparison"""
        
        model_names = list(results.keys())
        cv_means = [results[model]['cv_mean'] for model in model_names]
        cv_stds = [results[model]['cv_std'] for model in model_names]
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            x=model_names,
            y=cv_means,
            error_y=dict(type='data', array=cv_stds),
            marker_color='lightblue',
            text=[f"{mean:.3f}±{std:.3f}" for mean, std in zip(cv_means, cv_stds)],
            textposition='auto'
        ))
        
        fig.update_layout(
            title="Cross-Validation Scores (5-fold CV)",
            xaxis_title="Models",
            yaxis_title="CV Score",
            height=500
        )
        
        return dcc.Graph(figure=fig)
        
    def create_feature_importance_comparison(self, results):
        """Create feature importance comparison"""
        
        # Get feature names
        feature_cols = [col for col in self.data.columns if col not in ['disposition', 'mission', 'disposition_encoded']]
        
        # Create subplots for models that support feature importance
        importance_models = {}
        for model_name, result in results.items():
            if hasattr(result['model'], 'feature_importances_'):
                importance_models[model_name] = result['model'].feature_importances_
        
        if not importance_models:
            return html.Div([
                html.P("Feature importance not available for selected models.")
            ])
        
        n_models = len(importance_models)
        cols = min(2, n_models)
        rows = (n_models + cols - 1) // cols
        
        fig = make_subplots(
            rows=rows, cols=cols,
            subplot_titles=list(importance_models.keys()),
            specs=[[{"type": "bar"}] * cols] * rows
        )
        
        for i, (model_name, importances) in enumerate(importance_models.items()):
            # Sort features by importance
            sorted_indices = np.argsort(importances)[::-1][:10]  # Top 10 features
            sorted_features = [feature_cols[idx] for idx in sorted_indices]
            sorted_importances = [importances[idx] for idx in sorted_indices]
            
            fig.add_trace(
                go.Bar(
                    x=sorted_importances,
                    y=sorted_features,
                    orientation='h',
                    marker_color='lightgreen',
                    text=[f"{imp:.3f}" for imp in sorted_importances],
                    textposition='auto'
                ),
                row=(i//cols)+1, col=(i%cols)+1
            )
        
        fig.update_layout(
            title="Feature Importance Comparison (Top 10 Features)",
            height=400 * rows
        )
        
        return dcc.Graph(figure=fig)
        
    def run(self, debug=True, port=8051):
        """Run the model comparison dashboard"""
        print(f"🔬 Starting Model Comparison Dashboard on port {port}")
        print(f"📱 Open your browser to: http://localhost:{port}")
        self.app.run(debug=debug, port=port, host='127.0.0.1')

def main():
    """Main function to run the dashboard"""
    dashboard = ModelComparisonDashboard()
    dashboard.run()

if __name__ == "__main__":
    main()
