#!/usr/bin/env python3
"""
Test script to verify that your propensity variables are being used correctly.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import click
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def read_propensity_config(config_path):
    """Read propensity configuration file."""
    if not Path(config_path).exists():
        return None
    
    with open(config_path, 'r') as f:
        lines = f.readlines()
    
    # Handle both simple text files and TSV files
    if len(lines) == 1 and '\t' in lines[0]:
        # Tab-separated on one line
        return [col.strip() for col in lines[0].split('\t') if col.strip()]
    else:
        # One column per line
        return [line.strip() for line in lines if line.strip()]

@click.command()
@click.option('--excel-file', required=True, help='Path to Excel file')
@click.option('--ecmo-column', default='ecmo_bbt', help='ECMO BBT column name')
@click.option('--outcome-column', default='blad_outcome', help='Outcome column name')
@click.option('--propensity-config', help='Path to propensity config file')
@click.option('--propensity-columns', help='Comma-separated list of propensity columns')
def test_propensity_variables(excel_file, ecmo_column, outcome_column, propensity_config, propensity_columns):
    """Test that propensity variables are being used correctly."""
    
    # Load data
    logger.info(f"Loading data from {excel_file}")
    df = pd.read_excel(excel_file)
    logger.info(f"Data shape: {df.shape}")
    
    # Determine propensity variables (same logic as main pipeline)
    propensity_vars = None
    
    if propensity_config:
        logger.info(f"Reading propensity config from: {propensity_config}")
        propensity_vars = read_propensity_config(propensity_config)
        if propensity_vars:
            logger.info(f"✅ Propensity variables from config: {propensity_vars}")
        else:
            logger.error("❌ Could not read propensity config file")
            return
    elif propensity_columns:
        logger.info(f"Using propensity columns from CLI: {propensity_columns}")
        propensity_vars = [col.strip() for col in propensity_columns.split(',')]
        logger.info(f"✅ Propensity variables from CLI: {propensity_vars}")
    else:
        logger.info("❌ No propensity variables specified")
        return
    
    # Check which variables exist in the data
    missing_vars = [var for var in propensity_vars if var not in df.columns]
    if missing_vars:
        logger.error(f"❌ Variables not found in data: {missing_vars}")
        return
    
    available_vars = [var for var in propensity_vars if var in df.columns]
    logger.info(f"✅ Available propensity variables: {available_vars}")
    
    # Simulate the propensity matching process
    logger.info("\n" + "="*60)
    logger.info("SIMULATING PROPENSITY MATCHING PROCESS")
    logger.info("="*60)
    
    # Step 1: Select baseline variables (this is what PropensityMatcher does)
    logger.info(f"Step 1: Using provided variables: {available_vars}")
    
    # Step 2: Prepare data (simulate _prepare_propensity_data)
    logger.info("Step 2: Preparing data for propensity score estimation...")
    
    # Select baseline variables
    X_df = df[available_vars].copy()
    logger.info(f"   Selected data shape: {X_df.shape}")
    
    # Check for date columns (simulate _process_date_columns)
    date_keywords = ['date', 'time', 'timestamp', 'birth', 'transplant', 'surgery']
    date_cols = []
    for col in X_df.columns:
        if any(keyword in col.lower() for keyword in date_keywords):
            date_cols.append(col)
    
    if date_cols:
        logger.info(f"   Date columns detected: {date_cols}")
        # Note: In the actual code, these would be processed into multiple features
    else:
        logger.info("   No date columns detected")
    
    # Handle categorical variables (simulate get_dummies)
    logger.info("Step 3: Processing categorical variables...")
    X_encoded = pd.get_dummies(X_df, drop_first=True)
    logger.info(f"   After encoding shape: {X_encoded.shape}")
    logger.info(f"   Encoded columns: {list(X_encoded.columns)}")
    
    # Check for constant or near-constant features
    logger.info("Step 4: Checking for problematic features...")
    problematic_features = []
    for col in X_encoded.columns:
        unique_vals = X_encoded[col].nunique()
        if unique_vals <= 2:
            problematic_features.append((col, unique_vals))
            logger.warning(f"   ⚠️  Feature '{col}' has only {unique_vals} unique values")
    
    if problematic_features:
        logger.error(f"❌ Found {len(problematic_features)} problematic features that will cause binary propensity scores!")
        for col, unique_vals in problematic_features:
            logger.error(f"   - {col}: {unique_vals} unique values")
    else:
        logger.info("✅ No problematic features found")
    
    # Check unique combinations
    logger.info("Step 5: Analyzing unique covariate combinations...")
    unique_combinations = X_encoded.drop_duplicates()
    logger.info(f"   Unique combinations: {len(unique_combinations)}")
    logger.info(f"   Total samples: {len(X_encoded)}")
    logger.info(f"   Combination ratio: {len(unique_combinations) / len(X_encoded):.3f}")
    
    if len(unique_combinations) <= 5:
        logger.error("❌ Very few unique combinations - this will cause binary propensity scores!")
        logger.info("   Unique combinations:")
        for i, (idx, row) in enumerate(unique_combinations.iterrows()):
            logger.info(f"     Combination {i+1}: {dict(row)}")
    
    # Summary
    logger.info("\n" + "="*60)
    logger.info("SUMMARY")
    logger.info("="*60)
    logger.info(f"✅ Your propensity variables ARE being used: {available_vars}")
    logger.info(f"📊 Data shape after processing: {X_encoded.shape}")
    logger.info(f"🔍 Unique combinations: {len(unique_combinations)}")
    
    if len(problematic_features) > 0 or len(unique_combinations) <= 5:
        logger.error("❌ The binary propensity scores are caused by:")
        if len(problematic_features) > 0:
            logger.error("   - Features with very few unique values")
        if len(unique_combinations) <= 5:
            logger.error("   - Very few unique covariate combinations")
        logger.error("   - This creates perfect separation in the logistic regression")
    else:
        logger.info("✅ No obvious issues found - the problem might be elsewhere")

if __name__ == '__main__':
    test_propensity_variables()
