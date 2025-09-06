#!/usr/bin/env python3
"""
Diagnostic script to identify propensity score modeling issues.
Run this to understand why you're getting binary propensity scores.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import click
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

@click.command()
@click.option('--excel-file', required=True, help='Path to Excel file')
@click.option('--ecmo-column', default='ecmo_bbt', help='ECMO BBT column name')
@click.option('--outcome-column', default='blad_outcome', help='Outcome column name')
@click.option('--propensity-config', help='Path to propensity config file')
def diagnose_propensity_issues(excel_file, ecmo_column, outcome_column, propensity_config):
    """Diagnose propensity score modeling issues."""
    
    # Load data
    logger.info(f"Loading data from {excel_file}")
    df = pd.read_excel(excel_file)
    logger.info(f"Data shape: {df.shape}")
    
    # Check treatment distribution
    if ecmo_column in df.columns:
        treatment_dist = df[ecmo_column].value_counts()
        logger.info(f"Treatment distribution:\n{treatment_dist}")
    else:
        logger.error(f"ECMO column '{ecmo_column}' not found in data")
        return
    
    # Load propensity variables
    if propensity_config and Path(propensity_config).exists():
        with open(propensity_config, 'r') as f:
            propensity_vars = [line.strip() for line in f if line.strip()]
        logger.info(f"Using propensity variables from config: {propensity_vars}")
    else:
        # Auto-detect baseline variables
        exclude_cols = [ecmo_column, outcome_column, 'survival_time', 'event']
        propensity_vars = [col for col in df.columns if col not in exclude_cols]
        logger.info(f"Auto-detected propensity variables: {propensity_vars}")
    
    # Check each propensity variable
    logger.info("\n=== PROPENSITY VARIABLE ANALYSIS ===")
    for var in propensity_vars:
        if var not in df.columns:
            logger.warning(f"Variable '{var}' not found in data")
            continue
            
        series = df[var]
        unique_vals = series.nunique()
        missing_pct = (series.isnull().sum() / len(series)) * 100
        
        logger.info(f"\n{var}:")
        logger.info(f"  - Data type: {series.dtype}")
        logger.info(f"  - Unique values: {unique_vals}")
        logger.info(f"  - Missing values: {missing_pct:.1f}%")
        
        if unique_vals <= 5:
            logger.warning(f"  - ⚠️  Only {unique_vals} unique values - may cause perfect separation")
            logger.info(f"  - Values: {sorted(series.dropna().unique())}")
        
        if missing_pct > 30:
            logger.warning(f"  - ⚠️  High missing rate ({missing_pct:.1f}%)")
        
        # Check for perfect separation
        if unique_vals <= 2:
            for val in series.dropna().unique():
                treatment_for_val = df[df[var] == val][ecmo_column].value_counts()
                if len(treatment_for_val) == 1:
                    logger.error(f"  - 🚨 PERFECT SEPARATION: {var}={val} predicts treatment perfectly!")
    
    # Check for date columns
    logger.info("\n=== DATE COLUMN DETECTION ===")
    date_keywords = ['date', 'time', 'timestamp', 'birth', 'transplant', 'surgery']
    for col in df.columns:
        if any(keyword in col.lower() for keyword in date_keywords):
            logger.info(f"Potential date column: {col} (type: {df[col].dtype})")
    
    # Summary recommendations
    logger.info("\n=== RECOMMENDATIONS ===")
    logger.info("1. Check for variables with only 1-2 unique values - these cause perfect separation")
    logger.info("2. Consider removing or combining categories for variables with very few unique values")
    logger.info("3. Check if date columns are being processed correctly")
    logger.info("4. Ensure you have sufficient variation in your predictor variables")

if __name__ == '__main__':
    diagnose_propensity_issues()
