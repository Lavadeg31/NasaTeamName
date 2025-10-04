#!/usr/bin/env python3
"""
NASA Exoplanet Detection System - Machine Learning Model
Trains and evaluates multiple ML models for exoplanet classification
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class ExoplanetMLModel:
    def __init__(self, data_path="/Users/larsini/Documents/Backups/NASAAPP/processed_exoplanet_data.csv"):
        self.data_path = data_path
        self.data = None
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.best_model = None
        self.feature_names = None
        self.label_encoder = None
        
    def load_data(self):
        """Load processed data"""
        print("🔄 Loading processed exoplanet data...")
        self.data = pd.read_csv(self.data_path)
        print(f"✅ Loaded {len(self.data)} records with {len(self.data.columns)} features")
        
    def prepare_features(self):
        """Prepare features and target for ML"""
        print("🔄 Preparing features for machine learning...")
        
        # Get feature columns (exclude target and metadata)
        exclude_cols = ['disposition', 'mission', 'disposition_encoded']
        self.feature_names = [col for col in self.data.columns if col not in exclude_cols]
        
        # Prepare features and target
        self.X = self.data[self.feature_names]
        self.y = self.data['disposition_encoded']
        
        print(f"✅ Prepared {len(self.feature_names)} features for {len(self.X)} samples")
        print(f"   Features: {self.feature_names}")
        
        # Display class distribution
        unique, counts = np.unique(self.y, return_counts=True)
        print(f"   Class distribution:")
        for label, count in zip(unique, counts):
            percentage = (count / len(self.y)) * 100
            print(f"     Class {label}: {count} ({percentage:.1f}%)")
            
    def split_data(self, test_size=0.2, random_state=42):
        """Split data into training and testing sets"""
        print(f"🔄 Splitting data (test_size={test_size})...")
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state, stratify=self.y
        )
        
        print(f"✅ Split complete:")
        print(f"   Training set: {len(self.X_train)} samples")
        print(f"   Testing set: {len(self.X_test)} samples")
        
    def train_models(self):
        """Train multiple ML models"""
        print("🔄 Training machine learning models...")
        
        # Define models to train
        models_config = {
            'Random Forest': {
                'model': RandomForestClassifier(random_state=42),
                'params': {
                    'n_estimators': [100, 200],
                    'max_depth': [10, 20, None],
                    'min_samples_split': [2, 5]
                }
            },
            'Gradient Boosting': {
                'model': GradientBoostingClassifier(random_state=42),
                'params': {
                    'n_estimators': [100, 200],
                    'learning_rate': [0.05, 0.1],
                    'max_depth': [3, 5]
                }
            },
            'Support Vector Machine': {
                'model': SVC(random_state=42),
                'params': {
                    'C': [1, 10],
                    'gamma': ['scale', 'auto'],
                    'kernel': ['rbf', 'linear']
                }
            },
            'Neural Network': {
                'model': MLPClassifier(random_state=42, max_iter=1000),
                'params': {
                    'hidden_layer_sizes': [(100,), (100, 50)],
                    'activation': ['relu', 'tanh'],
                    'alpha': [0.0001, 0.001]
                }
            }
        }
        
        # Train each model with hyperparameter tuning
        for name, config in models_config.items():
            print(f"   Training {name}...")
            
            # Use GridSearchCV for hyperparameter tuning
            grid_search = GridSearchCV(
                config['model'], 
                config['params'], 
                cv=3, 
                scoring='accuracy',
                n_jobs=-1,
                verbose=0
            )
            
            grid_search.fit(self.X_train, self.y_train)
            
            # Store the best model
            self.models[name] = {
                'model': grid_search.best_estimator_,
                'best_params': grid_search.best_params_,
                'best_score': grid_search.best_score_
            }
            
            print(f"     Best CV score: {grid_search.best_score_:.4f}")
            print(f"     Best params: {grid_search.best_params_}")
            
        print("✅ Model training complete")
        
    def evaluate_models(self):
        """Evaluate all trained models"""
        print("🔄 Evaluating models...")
        
        results = {}
        
        for name, model_info in self.models.items():
            print(f"\n📊 Evaluating {name}:")
            
            # Make predictions
            y_pred = model_info['model'].predict(self.X_test)
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            results[name] = {
                'accuracy': accuracy,
                'predictions': y_pred,
                'model': model_info['model']
            }
            
            print(f"   Test Accuracy: {accuracy:.4f}")
            
            # Classification report
            print("   Classification Report:")
            report = classification_report(self.y_test, y_pred, output_dict=True)
            for class_label in report:
                if class_label.isdigit():
                    precision = report[class_label]['precision']
                    recall = report[class_label]['recall']
                    f1 = report[class_label]['f1-score']
                    print(f"     Class {class_label}: Precision={precision:.3f}, Recall={recall:.3f}, F1={f1:.3f}")
                    
        # Find best model
        best_model_name = max(results.keys(), key=lambda x: results[x]['accuracy'])
        self.best_model = results[best_model_name]['model']
        
        print(f"\n🏆 Best Model: {best_model_name} (Accuracy: {results[best_model_name]['accuracy']:.4f})")
        
        return results
        
    def get_feature_importance(self):
        """Get feature importance from the best model"""
        if self.best_model is None:
            print("❌ No model trained yet")
            return None
            
        print("🔄 Analyzing feature importance...")
        
        # Check if model has feature_importances_ attribute
        if hasattr(self.best_model, 'feature_importances_'):
            importance = self.best_model.feature_importances_
            
            # Create feature importance dataframe
            feature_importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': importance
            }).sort_values('importance', ascending=False)
            
            print("📊 Top 10 Most Important Features:")
            for i, (_, row) in enumerate(feature_importance_df.head(10).iterrows()):
                print(f"   {i+1:2d}. {row['feature']}: {row['importance']:.4f}")
                
            return feature_importance_df
        else:
            print("❌ Model doesn't support feature importance")
            return None
            
    def save_model(self, model_path="best_exoplanet_model.pkl"):
        """Save the best model"""
        if self.best_model is None:
            print("❌ No model to save")
            return
            
        print(f"💾 Saving best model to {model_path}...")
        joblib.dump(self.best_model, model_path)
        print("✅ Model saved")
        
    def predict(self, X_new):
        """Make predictions on new data"""
        if self.best_model is None:
            print("❌ No model trained yet")
            return None
            
        predictions = self.best_model.predict(X_new)
        probabilities = self.best_model.predict_proba(X_new) if hasattr(self.best_model, 'predict_proba') else None
        
        return predictions, probabilities
        
    def create_visualizations(self):
        """Create visualizations for model evaluation"""
        print("🔄 Creating visualizations...")
        
        # Set up the plotting style
        plt.style.use('default')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('NASA Exoplanet Detection Model Evaluation', fontsize=16, fontweight='bold')
        
        # 1. Model Accuracy Comparison
        model_names = list(self.models.keys())
        accuracies = [self.models[name]['best_score'] for name in model_names]
        
        axes[0, 0].bar(model_names, accuracies, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
        axes[0, 0].set_title('Model Cross-Validation Accuracy')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 2. Feature Importance (if available)
        if hasattr(self.best_model, 'feature_importances_'):
            importance = self.best_model.feature_importances_
            top_features = np.argsort(importance)[-10:]
            
            axes[0, 1].barh(range(len(top_features)), importance[top_features])
            axes[0, 1].set_yticks(range(len(top_features)))
            axes[0, 1].set_yticklabels([self.feature_names[i] for i in top_features])
            axes[0, 1].set_title('Top 10 Feature Importance')
            axes[0, 1].set_xlabel('Importance')
        else:
            axes[0, 1].text(0.5, 0.5, 'Feature importance\nnot available', 
                           ha='center', va='center', transform=axes[0, 1].transAxes)
            axes[0, 1].set_title('Feature Importance')
            
        # 3. Confusion Matrix
        y_pred = self.best_model.predict(self.X_test)
        cm = confusion_matrix(self.y_test, y_pred)
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 0])
        axes[1, 0].set_title('Confusion Matrix')
        axes[1, 0].set_xlabel('Predicted')
        axes[1, 0].set_ylabel('Actual')
        
        # 4. Class Distribution
        unique, counts = np.unique(self.y, return_counts=True)
        axes[1, 1].pie(counts, labels=[f'Class {i}' for i in unique], autopct='%1.1f%%')
        axes[1, 1].set_title('Class Distribution')
        
        plt.tight_layout()
        plt.savefig('exoplanet_model_evaluation.png', dpi=300, bbox_inches='tight')
        print("✅ Visualizations saved to exoplanet_model_evaluation.png")
        
    def run_complete_pipeline(self):
        """Run the complete ML pipeline"""
        print("🚀 Starting NASA Exoplanet ML Pipeline")
        print("=" * 50)
        
        # Load and prepare data
        self.load_data()
        self.prepare_features()
        self.split_data()
        
        # Train models
        self.train_models()
        
        # Evaluate models
        results = self.evaluate_models()
        
        # Analyze feature importance
        feature_importance = self.get_feature_importance()
        
        # Create visualizations
        self.create_visualizations()
        
        # Save best model
        self.save_model()
        
        print("\n✅ ML Pipeline Complete!")
        print(f"🏆 Best model ready for deployment")
        
        return results, feature_importance

def main():
    """Main function"""
    ml_model = ExoplanetMLModel()
    results, feature_importance = ml_model.run_complete_pipeline()
    
    return ml_model, results, feature_importance

if __name__ == "__main__":
    ml_model, results, feature_importance = main()
