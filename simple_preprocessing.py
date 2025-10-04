#!/usr/bin/env python3
"""
NASA Exoplanet Detection System - Simplified Data Preprocessing
A streamlined version that focuses on the essential preprocessing steps
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')

class SimpleExoplanetPreprocessor:
    def __init__(self, data_dir="/Users/larsini/Documents/Backups/NASAAPP"):
        self.data_dir = data_dir
        self.datasets = {}
        self.combined_data = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
    def load_and_preprocess(self):
        """Load and preprocess all datasets in one go"""
        print("🚀 Starting Simplified NASA Exoplanet Data Preprocessing")
        print("=" * 60)
        
        # Load datasets
        print("🔄 Loading datasets...")
        kepler_df = pd.read_csv(f"{self.data_dir}/cumulative_2025.09.25_07.52.50.csv", comment='#')
        k2_df = pd.read_csv(f"{self.data_dir}/k2pandc_2025.09.25_08.02.51.csv", comment='#')
        tess_df = pd.read_csv(f"{self.data_dir}/TOI_2025.09.25_08.02.39.csv", comment='#')
        
        print(f"✅ Loaded {len(kepler_df)} Kepler, {len(k2_df)} K2, {len(tess_df)} TESS records")
        
        # Process each dataset
        kepler_processed = self._process_kepler(kepler_df)
        k2_processed = self._process_k2(k2_df)
        tess_processed = self._process_tess(tess_df)
        
        # Combine datasets
        print("🔄 Combining datasets...")
        self.combined_data = pd.concat([kepler_processed, k2_processed, tess_processed], ignore_index=True)
        
        # Final preprocessing
        self._final_preprocessing()
        
        print(f"✅ Preprocessing complete: {len(self.combined_data)} records, {len(self.combined_data.columns)} features")
        return self.combined_data
        
    def _process_kepler(self, df):
        """Process Kepler dataset"""
        print("   Processing Kepler data...")
        
        # Standardize disposition
        disposition_map = {
            'CONFIRMED': 'CONFIRMED',
            'CANDIDATE': 'CANDIDATE',
            'FALSE POSITIVE': 'FALSE_POSITIVE'
        }
        df['disposition'] = df['koi_disposition'].map(disposition_map)
        
        # Select and rename key features
        features = {
            'orbital_period': 'koi_period',
            'planetary_radius': 'koi_prad',
            'transit_duration': 'koi_duration',
            'transit_depth': 'koi_depth',
            'stellar_temperature': 'koi_steff',
            'stellar_radius': 'koi_srad',
            'stellar_logg': 'koi_slogg',
            'impact_parameter': 'koi_impact',
            'equilibrium_temperature': 'koi_teq',
            'insolation_flux': 'koi_insol'
        }
        
        processed_df = pd.DataFrame()
        for new_name, old_name in features.items():
            if old_name in df.columns:
                processed_df[new_name] = df[old_name]
            else:
                processed_df[new_name] = np.nan
                
        processed_df['disposition'] = df['disposition']
        processed_df['mission'] = 'KEPLER'
        
        return processed_df
        
    def _process_k2(self, df):
        """Process K2 dataset"""
        print("   Processing K2 data...")
        
        # Standardize disposition
        disposition_map = {
            'CONFIRMED': 'CONFIRMED',
            'CANDIDATE': 'CANDIDATE',
            'FALSE POSITIVE': 'FALSE_POSITIVE',
            'REFUTED': 'FALSE_POSITIVE'
        }
        df['disposition'] = df['disposition'].map(disposition_map)
        
        # Select and rename key features
        features = {
            'orbital_period': 'pl_orbper',
            'planetary_radius': 'pl_rade',
            'stellar_temperature': 'st_teff',
            'stellar_radius': 'st_rad',
            'stellar_logg': 'st_logg',
            'equilibrium_temperature': 'pl_eqt',
            'insolation_flux': 'pl_insol',
            'orbital_eccentricity': 'pl_orbeccen',
            'semi_major_axis': 'pl_orbsmax'
        }
        
        processed_df = pd.DataFrame()
        for new_name, old_name in features.items():
            if old_name in df.columns:
                processed_df[new_name] = df[old_name]
            else:
                processed_df[new_name] = np.nan
                
        processed_df['disposition'] = df['disposition']
        processed_df['mission'] = 'K2'
        
        return processed_df
        
    def _process_tess(self, df):
        """Process TESS dataset"""
        print("   Processing TESS data...")
        
        # Standardize disposition
        disposition_map = {
            'CP': 'CONFIRMED',
            'KP': 'CONFIRMED',
            'PC': 'CANDIDATE',
            'APC': 'CANDIDATE',
            'FP': 'FALSE_POSITIVE',
            'FA': 'FALSE_POSITIVE'
        }
        df['disposition'] = df['tfopwg_disp'].map(disposition_map)
        
        # Select and rename key features
        features = {
            'orbital_period': 'pl_orbper',
            'planetary_radius': 'pl_rade',
            'transit_duration': 'pl_trandurh',
            'transit_depth': 'pl_trandep',
            'stellar_temperature': 'st_teff',
            'stellar_radius': 'st_rad',
            'stellar_logg': 'st_logg',
            'equilibrium_temperature': 'pl_eqt',
            'insolation_flux': 'pl_insol',
            'transit_midpoint': 'pl_tranmid'
        }
        
        processed_df = pd.DataFrame()
        for new_name, old_name in features.items():
            if old_name in df.columns:
                processed_df[new_name] = df[old_name]
            else:
                processed_df[new_name] = np.nan
                
        processed_df['disposition'] = df['disposition']
        processed_df['mission'] = 'TESS'
        
        return processed_df
        
    def _final_preprocessing(self):
        """Final preprocessing steps"""
        print("🔄 Final preprocessing...")
        
        # Handle missing values
        print("   Handling missing values...")
        for col in self.combined_data.columns:
            if col not in ['disposition', 'mission']:
                if self.combined_data[col].dtype in ['float64', 'int64']:
                    median_val = self.combined_data[col].median()
                    self.combined_data[col] = self.combined_data[col].fillna(median_val)
                    
        # Handle missing dispositions
        self.combined_data['disposition'] = self.combined_data['disposition'].fillna('CANDIDATE')
        
        # Create derived features
        print("   Creating derived features...")
        
        # Radius categories
        self.combined_data['radius_category'] = pd.cut(
            self.combined_data['planetary_radius'],
            bins=[0, 1.5, 4, 10, np.inf],
            labels=[0, 1, 2, 3]  # Earth-like, Super-Earth, Neptune-like, Jupiter-like
        ).astype(float)
        
        # Period categories
        self.combined_data['period_category'] = pd.cut(
            self.combined_data['orbital_period'],
            bins=[0, 1, 10, 100, 1000, np.inf],
            labels=[0, 1, 2, 3, 4]  # <1 day, 1-10 days, 10-100 days, 100-1000 days, >1000 days
        ).astype(float)
        
        # Stellar type categories
        self.combined_data['stellar_type'] = pd.cut(
            self.combined_data['stellar_temperature'],
            bins=[0, 3700, 5200, 6000, 7500, 10000, np.inf],
            labels=[0, 1, 2, 3, 4, 5]  # M, K, G, F, A, Hot
        ).astype(float)
        
        # Mission encoding
        mission_map = {'KEPLER': 0, 'K2': 1, 'TESS': 2}
        self.combined_data['mission_encoded'] = self.combined_data['mission'].map(mission_map)
        
        # Encode disposition
        print("   Encoding labels...")
        # Ensure we have proper categorical labels
        self.combined_data['disposition'] = self.combined_data['disposition'].astype('category')
        self.combined_data['disposition_encoded'] = self.label_encoder.fit_transform(self.combined_data['disposition'])
        
        # Verify encoding
        print(f"   Label mapping: {dict(zip(self.label_encoder.classes_, range(len(self.label_encoder.classes_))))}")
        
        # Scale numerical features
        print("   Scaling features...")
        numerical_cols = [col for col in self.combined_data.columns 
                         if col not in ['disposition', 'mission', 'disposition_encoded']]
        
        self.combined_data[numerical_cols] = self.scaler.fit_transform(
            self.combined_data[numerical_cols].fillna(0)
        )
        
        print("✅ Final preprocessing complete")
        
    def get_feature_columns(self):
        """Get list of feature columns for ML"""
        return [col for col in self.combined_data.columns 
                if col not in ['disposition', 'mission', 'disposition_encoded']]
        
    def get_target_column(self):
        """Get target column for ML"""
        return 'disposition_encoded'
        
    def save_processed_data(self, filename="processed_exoplanet_data.csv"):
        """Save processed data"""
        output_path = f"{self.data_dir}/{filename}"
        self.combined_data.to_csv(output_path, index=False)
        print(f"💾 Saved processed data to {output_path}")
        
    def get_disposition_mapping(self):
        """Get mapping of encoded dispositions"""
        return dict(zip(self.label_encoder.classes_, range(len(self.label_encoder.classes_))))

def main():
    """Main function"""
    preprocessor = SimpleExoplanetPreprocessor()
    processed_data = preprocessor.load_and_preprocess()
    
    # Display summary
    print(f"\n📊 Final Dataset Summary:")
    print(f"   Total records: {len(processed_data)}")
    print(f"   Features: {len(preprocessor.get_feature_columns())}")
    print(f"   Disposition distribution:")
    
    disposition_counts = processed_data['disposition'].value_counts()
    for disposition, count in disposition_counts.items():
        percentage = (count / len(processed_data)) * 100
        print(f"     {disposition}: {count} ({percentage:.1f}%)")
        
    # Save processed data
    preprocessor.save_processed_data()
    
    return processed_data, preprocessor

if __name__ == "__main__":
    processed_data, preprocessor = main()
