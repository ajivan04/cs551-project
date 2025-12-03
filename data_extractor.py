"""
Unified MIMIC-IV-ED Dataset Loader
Purpose: Combine all relevant columns from MIMIC-IV-ED and MIMIC-IV into one dataset
No predictions or scoring - just raw data for RL agent to learn from
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import json
import warnings
warnings.filterwarnings('ignore')


class ERDatasetLoader:
    """
    Simple loader that combines all MIMIC-IV-ED and MIMIC-IV tables
    into one centralized dataset. No predictions or derived features.
    """
    
    def __init__(self, mimic_ed_path: str, mimic_iv_path: Optional[str] = None):
        """
        Initialize loader
        
        Args:
            mimic_ed_path: Path to MIMIC-IV-ED directory
            mimic_iv_path: Path to MIMIC-IV hosp directory (optional)
        """
        self.ed_path = mimic_ed_path
        self.iv_path = mimic_iv_path
        self.master_df = None
        
        print("=" * 80)
        print("ER Dataset Loader - Combining All Relevant Tables")
        print("=" * 80)
        
    def load_all_data(self) -> pd.DataFrame:
        """
        Load and merge all data into one master dataset
        
        Returns:
            Complete DataFrame with all columns from all tables
        """
        print("\n📥 Loading MIMIC-IV-ED tables...")
        self._load_ed_tables()
        
        if self.iv_path:
            print("\n📥 Loading MIMIC-IV supplement tables...")
            self._load_mimic_iv_tables()
        
        print("\n🔨 Merging all tables...")
        self._merge_all_tables()
        
        print("\n✅ Dataset ready!")
        self._print_summary()
        
        return self.master_df
    
    def _load_ed_tables(self):
        """Load all MIMIC-IV-ED tables"""
        try:
            # Core ED tables
            self.edstays = pd.read_csv(f'{self.ed_path}/edstays.csv')
            self.diagnosis = pd.read_csv(f'{self.ed_path}/diagnosis.csv')
            self.triage = pd.read_csv(f'{self.ed_path}/triage.csv')
            self.vitalsign = pd.read_csv(f'{self.ed_path}/vitalsign.csv')
            self.pyxis = pd.read_csv(f'{self.ed_path}/pyxis.csv')
            self.medrecon = pd.read_csv(f'{self.ed_path}/medrecon.csv')
            
            # Convert datetime columns
            self.edstays['intime'] = pd.to_datetime(self.edstays['intime'])
            self.edstays['outtime'] = pd.to_datetime(self.edstays['outtime'])
            self.vitalsign['charttime'] = pd.to_datetime(self.vitalsign['charttime'])
            self.pyxis['charttime'] = pd.to_datetime(self.pyxis['charttime'])
            self.medrecon['charttime'] = pd.to_datetime(self.medrecon['charttime'])
            
            # Convert vital sign numeric columns to numeric (handles string values like '000')
            vital_numeric_cols = ['temperature', 'heartrate', 'resprate', 'o2sat', 'sbp', 'dbp', 'pain']
            for col in vital_numeric_cols:
                if col in self.vitalsign.columns:
                    self.vitalsign[col] = pd.to_numeric(self.vitalsign[col], errors='coerce')
                if col in self.triage.columns:
                    self.triage[col] = pd.to_numeric(self.triage[col], errors='coerce')
            
            # Convert triage acuity to numeric
            if 'acuity' in self.triage.columns:
                self.triage['acuity'] = pd.to_numeric(self.triage['acuity'], errors='coerce')
            
            print(f"  ✓ edstays:    {len(self.edstays):>8,} rows (unique stays: {self.edstays['stay_id'].nunique():,})")
            print(f"  ✓ diagnosis:  {len(self.diagnosis):>8,} rows (max 9 diagnoses per stay)")
            print(f"  ✓ triage:     {len(self.triage):>8,} rows")
            print(f"  ✓ vitalsign:  {len(self.vitalsign):>8,} rows (aperiodic measurements)")
            print(f"  ✓ pyxis:      {len(self.pyxis):>8,} rows (automated dispensing)")
            print(f"  ✓ medrecon:   {len(self.medrecon):>8,} rows (home medications)")
            
        except Exception as e:
            print(f"  ❌ Error loading ED tables: {e}")
            raise
    
    def _load_mimic_iv_tables(self):
        """Load MIMIC-IV tables (patients, admissions, procedures)"""
        try:
            self.patients = pd.read_csv(f'{self.iv_path}/patients.csv')
            self.admissions = pd.read_csv(f'{self.iv_path}/admissions.csv')
            self.procedures = pd.read_csv(f'{self.iv_path}/procedures_icd.csv')
            
            # Convert datetime
            self.admissions['admittime'] = pd.to_datetime(self.admissions['admittime'])
            self.admissions['dischtime'] = pd.to_datetime(self.admissions['dischtime'])
            
            print(f"  ✓ patients:    {len(self.patients):>8,} rows")
            print(f"  ✓ admissions:  {len(self.admissions):>8,} rows")
            print(f"  ✓ procedures:  {len(self.procedures):>8,} rows")
            
        except Exception as e:
            print(f"  ⚠️  Could not load MIMIC-IV tables: {e}")
            self.patients = None
            self.admissions = None
            self.procedures = None
    
    def _merge_all_tables(self):
        """Merge all tables into one master dataset"""
        # Start with edstays as base (one row per ED visit)
        df = self.edstays.copy()
        
        print(f"\n  Starting with edstays: {len(df):,} ED visits")
        
        # Add triage information (usually 1:1 with edstays)
        # Triage = immediate assessment upon ED arrival
        # Contains: vitals, pain, acuity (1-5 severity), chiefcomplaint
        df = df.merge(
            self.triage,
            on=['subject_id', 'stay_id'],
            how='left',
            suffixes=('', '_triage')
        )
        print(f"  + triage data (immediate assessment upon arrival)")
        
        # Add diagnosis information (max 9 ICD codes per stay, seq_num 1 = most relevant)
        # Note: These are ED diagnoses only, not hospital diagnoses
        dx_agg = self._aggregate_diagnoses()
        df = df.merge(dx_agg, on='stay_id', how='left')
        print(f"  + diagnosis data (ED diagnoses only, max 9 per stay)")
        
        # Add vital signs (aperiodic measurements during ED stay)
        # Note: Different from triage vitals - these are during the stay
        vitals_agg = self._aggregate_vitals()
        df = df.merge(vitals_agg, on='stay_id', how='left')
        print(f"  + vital signs (aperiodic measurements during stay)")
        
        # Add medications given in ED (via Pyxis automated dispensing)
        # Note: Not all meds included (e.g., large fluid volumes)
        meds_agg = self._aggregate_medications()
        df = df.merge(meds_agg, on='stay_id', how='left')
        print(f"  + medications given (Pyxis automated dispensing)")
        
        # Add home medications (what patient was taking before ED)
        medrecon_agg = self._aggregate_medrecon()
        df = df.merge(medrecon_agg, on='stay_id', how='left')
        print(f"  + home medications (prior to ED stay)")
        
        # Add patient demographics (if available)
        if self.patients is not None:
            df = df.merge(
                self.patients[['subject_id', 'gender', 'anchor_age', 'anchor_year', 'dod']],
                on='subject_id',
                how='left',
                suffixes=('', '_patient')
            )
            print(f"  + patient demographics")
        
        # Add admission information (if available)
        if self.admissions is not None:
            df = df.merge(
                self.admissions[[
                    'subject_id', 'hadm_id', 'admittime', 'dischtime', 
                    'deathtime', 'admission_type', 'admission_location',
                    'discharge_location', 'insurance', 'language', 'marital_status',
                    'race', 'hospital_expire_flag'
                ]],
                on=['subject_id', 'hadm_id'],
                how='left',
                suffixes=('', '_admit')
            )
            print(f"  + hospital admission data")
        
        # Add procedures (if available and patient was admitted)
        if self.procedures is not None:
            proc_agg = self._aggregate_procedures()
            df = df.merge(
                proc_agg,
                on=['subject_id', 'hadm_id'],
                how='left'
            )
            print(f"  + hospital procedures (aggregated)")
        
        # Calculate simple time-based features
        df['stay_duration_hours'] = (df['outtime'] - df['intime']).dt.total_seconds() / 3600
        df['arrival_hour'] = df['intime'].dt.hour
        df['arrival_day_of_week'] = df['intime'].dt.dayofweek
        df['arrival_is_weekend'] = df['arrival_day_of_week'].isin([5, 6])
        
        # Simple boolean flags from disposition
        # disposition values: ADMITTED, ELOPED, EXPIRED, HOME, LEFT AGAINST MEDICAL ADVICE, 
        #                     LEFT WITHOUT BEING SEEN, TRANSFER, OTHER
        df['was_admitted_to_hospital'] = df['disposition'] == 'ADMITTED'
        df['left_without_being_seen'] = df['disposition'] == 'LEFT WITHOUT BEING SEEN'
        df['left_against_medical_advice'] = df['disposition'] == 'LEFT AGAINST MEDICAL ADVICE'
        df['expired_in_ed'] = df['disposition'] == 'EXPIRED'
        df['transferred'] = df['disposition'] == 'TRANSFER'
        df['discharged_home'] = df['disposition'] == 'HOME'
        
        # Arrival transport flags
        # arrival_transport values: AMBULANCE, HELICOPTER, WALK IN, UNKNOWN, OTHER
        df['arrived_by_ambulance'] = df['arrival_transport'] == 'AMBULANCE'
        df['arrived_by_helicopter'] = df['arrival_transport'] == 'HELICOPTER'
        df['walked_in'] = df['arrival_transport'] == 'WALK IN'
        
        self.master_df = df
        
        print(f"\n  Final dataset: {len(df):,} rows × {len(df.columns)} columns")
    
    def _aggregate_diagnoses(self) -> pd.DataFrame:
        """
        Aggregate diagnosis data per stay
        Note: Maximum 9 ICD codes per stay, seq_num indicates relevance (1=most relevant)
        """
        # Count total diagnoses
        dx_counts = self.diagnosis.groupby('stay_id').size().reset_index(name='num_diagnoses')
        
        # Get primary diagnosis (seq_num = 1 - highest relevance)
        primary = self.diagnosis[self.diagnosis['seq_num'] == 1][[
            'stay_id', 'icd_code', 'icd_version', 'icd_title'
        ]].rename(columns={
            'icd_code': 'primary_dx_code',
            'icd_version': 'primary_dx_version',
            'icd_title': 'primary_dx_title'
        })
        
        # Get all diagnosis codes and titles as pipe-separated lists (ordered by seq_num)
        all_dx = self.diagnosis.sort_values('seq_num').groupby('stay_id').agg({
            'icd_code': lambda x: '|'.join(x.astype(str)),
            'icd_title': lambda x: '|'.join(x.astype(str)),
            'seq_num': lambda x: '|'.join(x.astype(str))
        }).reset_index().rename(columns={
            'icd_code': 'all_dx_codes',
            'icd_title': 'all_dx_titles',
            'seq_num': 'dx_seq_nums'
        })
        
        # Merge all diagnosis info
        result = dx_counts.merge(primary, on='stay_id', how='left')
        result = result.merge(all_dx, on='stay_id', how='left')
        
        return result
    
    def _aggregate_vitals(self) -> pd.DataFrame:
        """
        Aggregate vital signs per stay
        Note: Vitalsign table contains aperiodic measurements during ED stay
        Includes rhythm column (heart rhythm) not in triage
        """
        # Count measurements
        counts = self.vitalsign.groupby('stay_id').size().reset_index(name='num_vital_measurements')
        
        # Get first (earliest) vital signs
        first_vitals = self.vitalsign.sort_values('charttime').groupby('stay_id').first()[[
            'temperature', 'heartrate', 'resprate', 'o2sat', 'sbp', 'dbp', 'rhythm', 'pain'
        ]].add_prefix('first_').reset_index()
        
        # Get last (most recent) vital signs
        last_vitals = self.vitalsign.sort_values('charttime').groupby('stay_id').last()[[
            'temperature', 'heartrate', 'resprate', 'o2sat', 'sbp', 'dbp', 'rhythm', 'pain'
        ]].add_prefix('last_').reset_index()
        
        # Get mean vital signs
        mean_vitals = self.vitalsign.groupby('stay_id').agg({
            'temperature': 'mean',
            'heartrate': 'mean',
            'resprate': 'mean',
            'o2sat': 'mean',
            'sbp': 'mean',
            'dbp': 'mean',
            'pain': 'mean'
        }).add_prefix('mean_').reset_index()
        
        # Get min/max for critical vitals
        min_vitals = self.vitalsign.groupby('stay_id')[['heartrate', 'sbp', 'o2sat']].min().add_prefix('min_').reset_index()
        max_vitals = self.vitalsign.groupby('stay_id')[['heartrate', 'sbp', 'resprate', 'temperature']].max().add_prefix('max_').reset_index()
        
        # Count distinct rhythm types observed
        rhythm_data = self.vitalsign.groupby('stay_id')['rhythm'].apply(
            lambda x: '|'.join(x.dropna().astype(str).unique())
        ).reset_index(name='observed_rhythms')
        
        # Merge all vital stats
        result = counts
        for vitals_df in [first_vitals, last_vitals, mean_vitals, min_vitals, max_vitals, rhythm_data]:
            result = result.merge(vitals_df, on='stay_id', how='left')
        
        return result
    
    def _aggregate_medications(self) -> pd.DataFrame:
        """
        Aggregate medications given in ED via Pyxis automated dispensing
        Note: Not all medications are in pyxis (e.g., large fluid volumes for resuscitation)
        GSN = Generic Sequence Number, gsn=0 means missing
        """
        # Count medications dispensed
        counts = self.pyxis.groupby('stay_id').size().reset_index(name='num_ed_medications')
        
        # Get unique medication names (ordered by time)
        unique_meds = self.pyxis.sort_values('charttime').groupby('stay_id')['name'].apply(
            lambda x: '|'.join(x.astype(str))
        ).reset_index(name='ed_medications_list')
        
        # Get unique GSN codes (excluding 0 which means missing)
        gsn_codes = self.pyxis[self.pyxis['gsn'] != 0].groupby('stay_id')['gsn'].apply(
            lambda x: '|'.join(x.astype(str).unique())
        ).reset_index(name='ed_medication_gsn_codes')
        
        # Get first and last medication times
        med_times = self.pyxis.groupby('stay_id')['charttime'].agg(['min', 'max']).reset_index()
        med_times.columns = ['stay_id', 'first_med_time', 'last_med_time']
        
        result = counts.merge(unique_meds, on='stay_id', how='left')
        result = result.merge(gsn_codes, on='stay_id', how='left')
        result = result.merge(med_times, on='stay_id', how='left')
        
        return result
    
    def _aggregate_medrecon(self) -> pd.DataFrame:
        """
        Aggregate home medications (medication reconciliation)
        Note: Medications patient was taking PRIOR to ED stay
        GSN/NDC = 0 means missing
        Multiple rows per medication possible due to ETC ontology groupings
        """
        # Count unique home medications (by name, not by ETC groups)
        unique_home = self.medrecon.groupby('stay_id')['name'].nunique().reset_index(name='num_home_medications')
        
        # Get home medication names (unique)
        home_meds = self.medrecon.groupby('stay_id')['name'].apply(
            lambda x: '|'.join(sorted(set(x.dropna().astype(str))))
        ).reset_index(name='home_medications_list')
        
        # Get GSN codes for home meds (excluding 0 = missing)
        home_gsn = self.medrecon[self.medrecon['gsn'] != 0].groupby('stay_id')['gsn'].apply(
            lambda x: '|'.join(sorted(set(x.astype(str))))
        ).reset_index(name='home_medication_gsn_codes')
        
        # Get ETC descriptions (drug classification groups)
        etc_groups = self.medrecon.groupby('stay_id')['etcdescription'].apply(
            lambda x: '|'.join(sorted(set(x.dropna().astype(str))))
        ).reset_index(name='home_med_classifications')
        
        result = unique_home.merge(home_meds, on='stay_id', how='left')
        result = result.merge(home_gsn, on='stay_id', how='left')
        result = result.merge(etc_groups, on='stay_id', how='left')
        
        return result
    
    def _aggregate_procedures(self) -> pd.DataFrame:
        """Aggregate hospital procedures (for admitted patients)"""
        # Count procedures
        counts = self.procedures.groupby(['subject_id', 'hadm_id']).size().reset_index(
            name='num_hospital_procedures'
        )
        
        # Get procedure codes
        proc_codes = self.procedures.groupby(['subject_id', 'hadm_id']).agg({
            'icd_code': lambda x: '|'.join(x.astype(str)),
            'icd_version': 'first'
        }).reset_index().rename(columns={
            'icd_code': 'hospital_procedure_codes',
            'icd_version': 'procedure_icd_version'
        })
        
        result = counts.merge(proc_codes, on=['subject_id', 'hadm_id'], how='left')
        
        return result
    
    def filter_date_range(self, start_date: str, end_date: str) -> pd.DataFrame:
        """
        Filter dataset to specific date range
        
        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
        
        Returns:
            Filtered DataFrame
        """
        if self.master_df is None:
            raise ValueError("Must call load_all_data() first")
        
        start = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)
        
        filtered = self.master_df[
            (self.master_df['intime'] >= start) & 
            (self.master_df['intime'] < end)
        ].copy()
        
        print(f"\n📅 Filtered to {len(filtered):,} stays between {start_date} and {end_date}")
        return filtered
    
    
    def save_dataset(self, filename: str, df: Optional[pd.DataFrame] = None):
        """Save dataset to CSV"""
        if df is None:
            df = self.master_df
        
        if df is None:
            raise ValueError("No data to save. Call load_all_data() first.")
        
        df.to_csv(filename, index=False)
        print(f"\n💾 Saved dataset to: {filename}")
        print(f"   Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    
    def get_column_info(self) -> pd.DataFrame:
        """Get information about all columns in the dataset"""
        if self.master_df is None:
            raise ValueError("Must call load_all_data() first")
        
        info = []
        for col in self.master_df.columns:
            info.append({
                'column': col,
                'dtype': str(self.master_df[col].dtype),
                'non_null_count': self.master_df[col].notna().sum(),
                'null_count': self.master_df[col].isna().sum(),
                'null_pct': self.master_df[col].isna().sum() / len(self.master_df) * 100,
                'unique_values': self.master_df[col].nunique()
            })
        
        return pd.DataFrame(info)
    
    def _print_summary(self):
        """Print summary statistics"""
        df = self.master_df
        
        print("\n" + "=" * 80)
        print("DATASET SUMMARY")
        print("=" * 80)
        print(f"Total ED Stays:           {len(df):,}")
        print(f"Total Columns:            {len(df.columns)}")
        print(f"Unique Patients:          {df['subject_id'].nunique():,}")
        print(f"Date Range:               {df['intime'].min().date()} to {df['intime'].max().date()}")
        print(f"Avg Stay Duration:        {df['stay_duration_hours'].mean():.1f} hours")
        print(f"Median Stay Duration:     {df['stay_duration_hours'].median():.1f} hours")
        print(f"Hospital Admission Rate:  {df['was_admitted_to_hospital'].sum() / len(df) * 100:.1f}%")
        print(f"Ambulance Arrival Rate:   {df['arrived_by_ambulance'].sum() / len(df) * 100:.1f}%")
        
        if 'hospital_expire_flag' in df.columns:
            mortality = df['hospital_expire_flag'].fillna(0).sum()
            print(f"Hospital Mortality Count: {mortality:,} ({mortality/len(df)*100:.2f}%)")
        
        print("=" * 80)


def main():
    """Example usage"""
    
    # Initialize loader
    loader = ERDatasetLoader(
        mimic_ed_path="./data/mimic-iv-ed",  # Path to MIMIC-IV-ED
        mimic_iv_path="./data/mimic-iv"  # Optional
    )
    
    # Load all data - this combines everything
    df_master = loader.load_all_data()
    
    # Save complete master dataset
    loader.save_dataset("er_master_dataset.csv")
    
    # Show column information
    col_info = loader.get_column_info()
    print("\nColumn Information:")
    print(col_info.to_string())
    
    print("\n✅ Done! Dataset ready for RL environment.")
    
    return df_master


if __name__ == "__main__":
    master_df = main()
