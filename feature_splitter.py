"""
Feature Splitter for RL ER Simulation
Splits master dataset into:
1. Essential features (observable at patient arrival)
2. Outcome features (results for reward calculation)
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict
import json


class ERFeatureSplitter:
    """Split master ER dataset into essential features and outcomes"""
    
    # Features observable at patient arrival (state space)
    ESSENTIAL_FEATURES = [
        # Patient identifier
        'stay_id',
        
        # Timing information
        'intime',
        'arrival_hour',
        'arrival_day_of_week', 
        'arrival_is_weekend',
        
        # Demographics
        'anchor_age',
        'gender',  # Use this instead of gender_patient
        'race',
        
        # Arrival mode (observable immediately)
        'arrived_by_ambulance',
        'arrived_by_helicopter',
        'walked_in',
        
        # Triage assessment (first assessment at arrival)
        'temperature',      # Triage vital
        'heartrate',        # Triage vital
        'resprate',         # Triage vital
        'o2sat',            # Triage vital
        'sbp',              # Triage vital
        'dbp',              # Triage vital
        'pain',             # Triage pain score
        'acuity',           # Triage acuity (1=critical, 5=low)
        'chiefcomplaint',   # Chief complaint text
        
        # Clinical information (from diagnosis)
        'num_diagnoses',
        'primary_dx_code',
        'primary_dx_version',
        'primary_dx_title',
        
        # Pre-existing conditions indicators
        'num_home_medications',
        'home_med_classifications',
        
        # Insurance (may affect resource allocation)
        'insurance',
    ]
    
    # Outcome features (for reward calculation)
    OUTCOME_FEATURES = [
        # Patient identifier (for linking)
        'stay_id',
        
        # Time outcomes
        'outtime',
        'stay_duration_hours',
        
        # Final disposition (primary outcome)
        'disposition',
        'was_admitted_to_hospital',
        'discharged_home',
        'expired_in_ed',
        'left_without_being_seen',
        'left_against_medical_advice',
        'transferred',
        
        # Hospital outcomes (if admitted)
        'hospital_expire_flag',
        'num_hospital_procedures',
        
        # Treatment complexity indicators
        'num_ed_medications',
        'num_vital_measurements',
    ]
    
    def __init__(self, master_df: pd.DataFrame):
        """
        Initialize splitter with master dataframe
        
        Args:
            master_df: Complete master dataframe from ERDatasetLoader
        """
        self.master_df = master_df
        self.essential_df = None
        self.outcome_df = None
        
    def split_features(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split master dataframe into essential and outcome dataframes
        
        Returns:
            Tuple of (essential_df, outcome_df)
        """
        print("\n" + "=" * 80)
        print("SPLITTING FEATURES")
        print("=" * 80)
        
        # Get available columns
        available_cols = set(self.master_df.columns)
        
        # Filter essential features to only those available
        essential_cols = [col for col in self.ESSENTIAL_FEATURES if col in available_cols]
        missing_essential = [col for col in self.ESSENTIAL_FEATURES if col not in available_cols]
        
        # Filter outcome features to only those available
        outcome_cols = [col for col in self.OUTCOME_FEATURES if col in available_cols]
        missing_outcome = [col for col in self.OUTCOME_FEATURES if col not in available_cols]
        
        # Create dataframes
        self.essential_df = self.master_df[essential_cols].copy()
        self.outcome_df = self.master_df[outcome_cols].copy()
        
        # Report
        print(f"\n📊 Essential Features (State Space):")
        print(f"   Included: {len(essential_cols)} features")
        print(f"   Shape: {self.essential_df.shape}")
        if missing_essential:
            print(f"   ⚠️  Missing: {', '.join(missing_essential)}")
        
        print(f"\n🎯 Outcome Features (Reward Calculation):")
        print(f"   Included: {len(outcome_cols)} features")
        print(f"   Shape: {self.outcome_df.shape}")
        if missing_outcome:
            print(f"   ⚠️  Missing: {', '.join(missing_outcome)}")
        
        # Validate
        self._validate_split()
        
        return self.essential_df, self.outcome_df
    
    def _validate_split(self):
        """Validate the split makes sense"""
        print(f"\n✅ Validation:")
        
        # Check stay_id is in both
        assert 'stay_id' in self.essential_df.columns, "stay_id missing from essential features"
        assert 'stay_id' in self.outcome_df.columns, "stay_id missing from outcome features"
        print(f"   ✓ stay_id present in both dataframes")
        
        # Check row counts match
        assert len(self.essential_df) == len(self.outcome_df), "Row count mismatch"
        print(f"   ✓ Row counts match: {len(self.essential_df):,}")
        
        # Check for temporal leakage (no future info in essential)
        temporal_leakage = [
            'outtime', 'stay_duration_hours', 'last_', 'mean_', 'first_med_time',
            'num_ed_medications', 'num_vital_measurements', 'disposition'
        ]
        leaking_cols = [col for col in self.essential_df.columns 
                       if any(leak in col for leak in temporal_leakage)]
        
        if leaking_cols:
            print(f"   ⚠️  WARNING: Potential temporal leakage: {leaking_cols}")
        else:
            print(f"   ✓ No temporal leakage detected")
        
        # Check missing values
        essential_nulls = self.essential_df.isnull().sum().sum()
        outcome_nulls = self.outcome_df.isnull().sum().sum()
        print(f"   • Essential features: {essential_nulls:,} null values")
        print(f"   • Outcome features: {outcome_nulls:,} null values")
    
    def get_feature_summary(self) -> Dict:
        """Get summary statistics for both dataframes"""
        summary = {
            'essential': {
                'num_features': len(self.essential_df.columns),
                'num_rows': len(self.essential_df),
                'features': list(self.essential_df.columns),
                'missing_per_feature': self.essential_df.isnull().sum().to_dict(),
                'dtypes': self.essential_df.dtypes.astype(str).to_dict(),
            },
            'outcome': {
                'num_features': len(self.outcome_df.columns),
                'num_rows': len(self.outcome_df),
                'features': list(self.outcome_df.columns),
                'missing_per_feature': self.outcome_df.isnull().sum().to_dict(),
                'dtypes': self.outcome_df.dtypes.astype(str).to_dict(),
            }
        }
        
        return summary
    
    def save_split_datasets(self, essential_path: str = "essential_features.csv",
                           outcome_path: str = "outcome_features.csv"):
        """Save both dataframes to CSV"""
        if self.essential_df is None or self.outcome_df is None:
            raise ValueError("Must call split_features() first")
        
        self.essential_df.to_csv(essential_path, index=False)
        self.outcome_df.to_csv(outcome_path, index=False)
        
        print(f"\n💾 Saved datasets:")
        print(f"   Essential features: {essential_path}")
        print(f"   Outcome features: {outcome_path}")
    
    def print_feature_categories(self):
        """Print features organized by category"""
        print("\n" + "=" * 80)
        print("FEATURE CATEGORIES")
        print("=" * 80)
        
        categories = {
            'Identifiers & Timing': [
                'stay_id', 'intime', 'arrival_hour', 'arrival_day_of_week', 'arrival_is_weekend'
            ],
            'Demographics': [
                'anchor_age', 'gender', 'race', 'insurance'
            ],
            'Arrival Mode': [
                'arrived_by_ambulance', 'arrived_by_helicopter', 'walked_in'
            ],
            'Triage Vitals (Immediate)': [
                'temperature', 'heartrate', 'resprate', 'o2sat', 'sbp', 'dbp', 'pain', 'acuity'
            ],
            'Clinical Assessment': [
                'chiefcomplaint', 'num_diagnoses', 'primary_dx_code', 
                'primary_dx_version', 'primary_dx_title'
            ],
            'Pre-existing Conditions': [
                'num_home_medications', 'home_med_classifications'
            ],
        }
        
        essential_cols = set(self.essential_df.columns)
        
        for category, features in categories.items():
            available = [f for f in features if f in essential_cols]
            missing = [f for f in features if f not in essential_cols]
            
            print(f"\n{category}:")
            for feat in available:
                print(f"   ✓ {feat}")
            for feat in missing:
                print(f"   ✗ {feat} (missing)")
    
    def analyze_outcomes(self):
        """Analyze outcome distribution"""
        if self.outcome_df is None:
            raise ValueError("Must call split_features() first")
        
        print("\n" + "=" * 80)
        print("OUTCOME ANALYSIS")
        print("=" * 80)
        
        # Disposition distribution
        if 'disposition' in self.outcome_df.columns:
            print("\nDisposition Distribution:")
            disp_counts = self.outcome_df['disposition'].value_counts()
            for disp, count in disp_counts.items():
                pct = count / len(self.outcome_df) * 100
                print(f"   {disp:30s}: {count:6,} ({pct:5.1f}%)")
        
        # Stay duration statistics
        if 'stay_duration_hours' in self.outcome_df.columns:
            print("\nStay Duration (hours):")
            print(f"   Mean:   {self.outcome_df['stay_duration_hours'].mean():.2f}")
            print(f"   Median: {self.outcome_df['stay_duration_hours'].median():.2f}")
            print(f"   Std:    {self.outcome_df['stay_duration_hours'].std():.2f}")
            print(f"   Min:    {self.outcome_df['stay_duration_hours'].min():.2f}")
            print(f"   Max:    {self.outcome_df['stay_duration_hours'].max():.2f}")
        
        # Mortality
        if 'expired_in_ed' in self.outcome_df.columns:
            expired = self.outcome_df['expired_in_ed'].sum()
            print(f"\nExpired in ED: {expired:,} ({expired/len(self.outcome_df)*100:.2f}%)")
        
        # Left without being seen
        if 'left_without_being_seen' in self.outcome_df.columns:
            lwbs = self.outcome_df['left_without_being_seen'].sum()
            print(f"Left Without Being Seen: {lwbs:,} ({lwbs/len(self.outcome_df)*100:.2f}%)")
        
        # Hospital admission
        if 'was_admitted_to_hospital' in self.outcome_df.columns:
            admitted = self.outcome_df['was_admitted_to_hospital'].sum()
            print(f"Admitted to Hospital: {admitted:,} ({admitted/len(self.outcome_df)*100:.2f}%)")


def main():
    """Example usage"""
    print("=" * 80)
    print("ER FEATURE SPLITTER")
    print("=" * 80)
    
    # Load master dataset (assumes it exists)
    print("\n📥 Loading master dataset...")
    master_df = pd.read_csv("er_master_dataset.csv")
    print(f"   Loaded: {master_df.shape[0]:,} rows × {master_df.shape[1]} columns")
    
    # Initialize splitter
    splitter = ERFeatureSplitter(master_df)
    
    # Split features
    essential_df, outcome_df = splitter.split_features()
    
    # Print feature categories
    splitter.print_feature_categories()
    
    # Analyze outcomes
    splitter.analyze_outcomes()
    
    # Save split datasets
    splitter.save_split_datasets(
        essential_path="essential_features.csv",
        outcome_path="outcome_features.csv"
    )
    
    # Save feature summary
    summary = splitter.get_feature_summary()
    with open("feature_summary.json", 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"   Feature summary: feature_summary.json")
    
    print("\n" + "=" * 80)
    print("✅ FEATURE SPLITTING COMPLETE")
    print("=" * 80)
    print("\nNext steps:")
    print("1. Use essential_features.csv for RL agent state space")
    print("2. Use outcome_features.csv for reward calculation")
    print("3. Join on stay_id to link states with outcomes")
    
    return essential_df, outcome_df


if __name__ == "__main__":
    essential_df, outcome_df = main()