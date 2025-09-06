"""
Data Loader Module for Lung Transplant Analysis

Handles loading, preprocessing, and validation of Excel data files
for the lung transplantation analysis pipeline.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
from typing import Dict, List, Optional, Tuple
import logging

class DataLoader:
    """
    Handles data loading and preprocessing for lung transplant analysis.
    
    Features:
    - Excel file loading with flexible sheet selection
    - Missing data imputation (median/mode)
    - Data validation and type conversion
    - Baseline variable identification
    """
    
    def __init__(self, input_file: str, ecmo_column: str, outcome_column: str,
                 survival_time: str, event_column: str, sheet_name: Optional[str] = None,
                 random_state: int = 42):
        """
        Initialize DataLoader.
        
        Args:
            input_file: Path to Excel file
            ecmo_column: Column name for ECMO BBT status
            outcome_column: Column name for primary outcome (BLAD)
            survival_time: Column name for survival time
            event_column: Column name for event indicator
            sheet_name: Excel sheet name (optional)
            random_state: Random state for reproducibility
        """
        self.input_file = Path(input_file)
        self.ecmo_column = ecmo_column
        self.outcome_column = outcome_column
        self.survival_time = survival_time
        self.event_column = event_column
        self.sheet_name = sheet_name
        self.random_state = random_state
        
        # Set random seed
        np.random.seed(random_state)
        
        # Configure logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # Expected baseline variables (as mentioned in the methodology)
        self.expected_baseline_vars = [
            'age_at_transplant', 'sex', 'underlying_disease', 'las_at_transplant',
            'cas_at_transplant', 'blood_type', 'body_size', 'diabetes',
            'hypertension', 'renal_dysfunction', 'obstructive_vs_restrictive'
        ]
    
    def load_excel_file(self) -> pd.DataFrame:
        """Load Excel file and return DataFrame."""
        try:
            if self.sheet_name:
                df = pd.read_excel(self.input_file, sheet_name=self.sheet_name)
            else:
                df = pd.read_excel(self.input_file)
            
            self.logger.info(f"Loaded {len(df)} rows and {len(df.columns)} columns")
            return df.set_index("Record ID", inplace=False)
            
        except Exception as e:
            raise ValueError(f"Error loading Excel file: {str(e)}")
    
    def validate_required_columns(self, df: pd.DataFrame) -> None:
        """Validate that required columns exist in the dataset."""
        required_cols = [self.ecmo_column, self.outcome_column, 
                        self.survival_time, self.event_column]
        
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        self.logger.info("All required columns found")
    
    def identify_baseline_variables(self, df: pd.DataFrame) -> List[str]:
        """Identify baseline variables for propensity score modeling."""
        available_vars = []
        
        # Check for expected baseline variables
        for var in self.expected_baseline_vars:
            if var in df.columns:
                available_vars.append(var)
        
        # Look for additional potential baseline variables
        # (excluding treatment, outcome, and survival variables)
        exclude_cols = [self.ecmo_column, self.outcome_column, 
                       self.survival_time, self.event_column]
        
        for col in df.columns:
            if col not in exclude_cols and col not in available_vars:
                # Check if it's a potential baseline variable
                if self._is_potential_baseline_var(df[col]):
                    available_vars.append(col)
        
        self.logger.info(f"Identified {len(available_vars)} baseline variables")
        return available_vars
    
    def _is_potential_baseline_var(self, series: pd.Series) -> bool:
        """Determine if a variable could be a baseline variable."""
        # Skip if mostly missing
        if series.isnull().sum() / len(series) > 0.5:
            return False
        
        # Skip if it's an ID or date column
        if any(keyword in series.name.lower() for keyword in 
               ['id', 'date', 'time', 'timestamp']):
            return False
        
        return True
    
    def handle_missing_data(self, df: pd.DataFrame, baseline_vars: List[str]) -> pd.DataFrame:
        """
        Handle missing data using median/mode imputation as specified in methodology.
        """
        df_clean = df.copy()
        
        for col in baseline_vars + [self.outcome_column, self.survival_time, self.event_column]:
            if col in df_clean.columns:
                if df_clean[col].dtype in ['object', 'category']:
                    # Mode imputation for categorical variables
                    mode_val = df_clean[col].mode()
                    if len(mode_val) > 0:
                        df_clean[col] = df_clean[col].fillna(mode_val[0])
                    else:
                        # If no mode, use first non-null value
                        df_clean[col] = df_clean[col].fillna(df_clean[col].dropna().iloc[0])
                else:
                    # Median imputation for continuous variables
                    df_clean[col] = df_clean[col].fillna(df_clean[col].median())
        
        # Handle ECMO column specifically (should be binary)
        if self.ecmo_column in df_clean.columns:
            # Convert to binary if not already
            if df_clean[self.ecmo_column].dtype == 'object':
                # Assume any non-zero/non-false value is ECMO
                df_clean[self.ecmo_column] = df_clean[self.ecmo_column].astype(str).str.lower()
                df_clean[self.ecmo_column] = ~df_clean[self.ecmo_column].isin(['0', 'false', 'no', ''])
            else:
                df_clean[self.ecmo_column] = df_clean[self.ecmo_column].astype(bool)
        
        self.logger.info("Completed missing data imputation")
        return df_clean
    
    def convert_data_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert data types for analysis."""
        df_converted = df.copy()
        
        # Ensure binary variables are boolean
        binary_cols = [self.ecmo_column, self.outcome_column, self.event_column]
        for col in binary_cols:
            if col in df_converted.columns:
                df_converted[col] = df_converted[col].astype(bool)
        
        # Ensure survival time is numeric
        if self.survival_time in df_converted.columns:
            df_converted[self.survival_time] = pd.to_numeric(
                df_converted[self.survival_time], errors='coerce'
            )
        
        # Convert categorical variables
        categorical_cols = ['sex', 'blood_type', 'underlying_disease', 'obstructive_vs_restrictive']
        for col in categorical_cols:
            if col in df_converted.columns:
                df_converted[col] = df_converted[col].astype('category')
        
        self.logger.info("Completed data type conversion")
        return df_converted
    
    def create_derived_variables(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create derived variables for analysis."""
        df_derived = df.copy()
        
        # Create age categories if age is available
        if 'age_at_transplant' in df_derived.columns:
            df_derived['age_category'] = pd.cut(
                df_derived['age_at_transplant'],
                bins=[0, 50, 65, 100],
                labels=['<50', '50-65', '>65']
            )
        
        # Create LAS/CAS quintiles if available
        for score_col in ['las_at_transplant', 'cas_at_transplant']:
            if score_col in df_derived.columns:
                quintile_col = f"{score_col}_quintile"
                df_derived[quintile_col] = pd.qcut(
                    df_derived[score_col], 
                    q=5, 
                    labels=['Q1', 'Q2', 'Q3', 'Q4', 'Q5'],
                    duplicates='drop'
                )
        
        # Create obstructive vs restrictive phenotype if underlying disease is available
        if 'underlying_disease' in df_derived.columns:
            obstructive_diseases = ['copd', 'emphysema', 'alpha1', 'cystic_fibrosis']
            restrictive_diseases = ['ipf', 'pulmonary_fibrosis', 'sarcoidosis', 'pulmonary_hypertension']
            
            def categorize_disease(disease):
                if pd.isna(disease):
                    return 'unknown'
                disease_lower = str(disease).lower()
                if any(obs in disease_lower for obs in obstructive_diseases):
                    return 'obstructive'
                elif any(res in disease_lower for res in restrictive_diseases):
                    return 'restrictive'
                else:
                    return 'other'
            
            df_derived['obstructive_vs_restrictive'] = df_derived['underlying_disease'].apply(categorize_disease)
        
        self.logger.info("Created derived variables")
        return df_derived
    
    def load_and_preprocess(self) -> pd.DataFrame:
        """
        Main method to load and preprocess the data.
        
        Returns:
            Preprocessed DataFrame ready for analysis
        """
        # Load Excel file
        df = self.load_excel_file()
        
        # Validate required columns
        self.validate_required_columns(df)
        
        # Identify baseline variables
        baseline_vars = self.identify_baseline_variables(df)
        
        # Handle missing data
        df = self.handle_missing_data(df, baseline_vars)
        
        # Convert data types
        df = self.convert_data_types(df)
        
        # Create derived variables
        df = self.create_derived_variables(df)
        
        # Final validation
        self._final_validation(df)
        
        self.logger.info(f"Data preprocessing completed. Final dataset: {len(df)} patients")
        return df
    
    def _final_validation(self, df: pd.DataFrame) -> None:
        """Perform final validation of the preprocessed data."""
        # Check for any remaining missing values in critical columns
        critical_cols = [self.ecmo_column, self.outcome_column, 
                        self.survival_time, self.event_column]
        
        for col in critical_cols:
            if col in df.columns and df[col].isnull().any():
                self.logger.warning(f"Warning: {col} still has missing values")
        
        # Check ECMO distribution
        if self.ecmo_column in df.columns:
            ecmo_count = df[self.ecmo_column].sum()
            total_count = len(df)
            self.logger.info(f"ECMO BBT: {ecmo_count}/{total_count} ({ecmo_count/total_count:.1%})")
        
        # Check outcome distribution
        if self.outcome_column in df.columns:
            outcome_count = df[self.outcome_column].sum()
            total_count = len(df)
            self.logger.info(f"BLAD outcome: {outcome_count}/{total_count} ({outcome_count/total_count:.1%})")
