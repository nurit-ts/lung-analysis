#!/usr/bin/env python3
"""
Detailed investigation of covariate combinations for propensity score modeling.
This script will show you exactly how your propensity variables are being processed.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import click
import logging
from itertools import combinations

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
def investigate_covariates(excel_file, ecmo_column, outcome_column, propensity_config, propensity_columns):
    """Investigate covariate combinations for propensity score modeling."""
    
    # Load data
    logger.info(f"Loading data from {excel_file}")
    df = pd.read_excel(excel_file)
    logger.info(f"Data shape: {df.shape}")
    logger.info(f"Columns in data: {list(df.columns)}")
    
    # Determine propensity variables
    propensity_vars = None
    
    if propensity_config:
        logger.info(f"Reading propensity config from: {propensity_config}")
        propensity_vars = read_propensity_config(propensity_config)
        if propensity_vars:
            logger.info(f"Propensity variables from config: {propensity_vars}")
        else:
            logger.error("Could not read propensity config file")
            return
    elif propensity_columns:
        logger.info(f"Using propensity columns from CLI: {propensity_columns}")
        propensity_vars = [col.strip() for col in propensity_columns.split(',')]
    else:
        logger.info("No propensity variables specified - will show auto-detection")
        # Show what auto-detection would do
        exclude_cols = [ecmo_column, outcome_column, 'survival_time', 'event']
        auto_detected = [col for col in df.columns if col not in exclude_cols]
        logger.info(f"Auto-detected variables: {auto_detected}")
        propensity_vars = auto_detected
    
    # Check which variables exist in the data
    missing_vars = [var for var in propensity_vars if var not in df.columns]
    if missing_vars:
        logger.error(f"Variables not found in data: {missing_vars}")
        return
    
    available_vars = [var for var in propensity_vars if var in df.columns]
    logger.info(f"Available propensity variables: {available_vars}")
    
    # Analyze each variable
    logger.info("\n" + "="*60)
    logger.info("DETAILED VARIABLE ANALYSIS")
    logger.info("="*60)
    
    for var in available_vars:
        series = df[var]
        logger.info(f"\n📊 Variable: {var}")
        logger.info(f"   Data type: {series.dtype}")
        logger.info(f"   Total values: {len(series)}")
        logger.info(f"   Non-null values: {series.count()}")
        logger.info(f"   Unique values: {series.nunique()}")
        logger.info(f"   Missing rate: {(series.isnull().sum() / len(series) * 100):.1f}%")
        
        if series.nunique() <= 10:
            value_counts = series.value_counts()
            logger.info(f"   Value distribution:")
            for val, count in value_counts.items():
                logger.info(f"     {val}: {count} ({count/len(series)*100:.1f}%)")
        
        # Check for perfect separation
        if series.nunique() <= 2:
            logger.warning(f"   ⚠️  BINARY VARIABLE - may cause perfect separation")
            for val in series.dropna().unique():
                treatment_dist = df[df[var] == val][ecmo_column].value_counts()
                logger.info(f"   Treatment distribution for {var}={val}:")
                for treatment, count in treatment_dist.items():
                    logger.info(f"     Treatment {treatment}: {count}")
    
    # Analyze unique combinations
    logger.info("\n" + "="*60)
    logger.info("UNIQUE COVARIATE COMBINATIONS ANALYSIS")
    logger.info("="*60)
    
    # Create a subset with only propensity variables
    subset_df = df[available_vars].copy()
    
    # Handle missing values for combination analysis
    subset_df_clean = subset_df.dropna()
    logger.info(f"Rows with complete data: {len(subset_df_clean)} / {len(subset_df)}")
    
    if len(subset_df_clean) == 0:
        logger.error("No complete cases found - all rows have missing values")
        return
    
    # Count unique combinations
    unique_combinations = subset_df_clean.drop_duplicates()
    logger.info(f"Number of unique covariate combinations: {len(unique_combinations)}")
    logger.info(f"Total sample size: {len(subset_df_clean)}")
    logger.info(f"Combination ratio: {len(unique_combinations) / len(subset_df_clean):.3f}")
    
    if len(unique_combinations) <= 10:
        logger.warning("⚠️  Very few unique combinations - this explains binary propensity scores!")
        logger.info("\nUnique combinations:")
        for i, (idx, row) in enumerate(unique_combinations.iterrows()):
            logger.info(f"  Combination {i+1}:")
            for var, val in row.items():
                logger.info(f"    {var}: {val}")
    
    # Check treatment distribution within each combination
    logger.info("\n" + "="*60)
    logger.info("TREATMENT DISTRIBUTION BY COVARIATE COMBINATION")
    logger.info("="*60)
    
    # Add treatment variable to the clean subset
    subset_with_treatment = subset_df_clean.copy()
    subset_with_treatment[ecmo_column] = df.loc[subset_df_clean.index, ecmo_column]
    
    # Group by unique combinations and check treatment distribution
    combination_groups = subset_with_treatment.groupby(available_vars)[ecmo_column]
    
    perfect_separation_count = 0
    for name, group in combination_groups:
        treatment_dist = group.value_counts()
        if len(treatment_dist) == 1:
            perfect_separation_count += 1
            logger.warning(f"🚨 PERFECT SEPARATION in combination:")
            for var, val in zip(available_vars, name):
                logger.warning(f"   {var}: {val}")
            logger.warning(f"   All {len(group)} cases have treatment = {treatment_dist.index[0]}")
    
    logger.info(f"\nPerfect separation found in {perfect_separation_count} / {len(combination_groups)} combinations")
    
    if perfect_separation_count > 0:
        logger.error("🚨 PERFECT SEPARATION DETECTED!")
        logger.error("This is why you're getting binary propensity scores.")
        logger.error("The logistic regression model cannot estimate probabilities when")
        logger.error("covariate combinations perfectly predict treatment assignment.")
    
    # Show the actual combinations that exist
    logger.info("\n" + "="*60)
    logger.info("ACTUAL COVARIATE COMBINATIONS IN YOUR DATA")
    logger.info("="*60)
    
    for i, (idx, row) in enumerate(unique_combinations.head(20).iterrows()):
        # Get treatment distribution for this combination
        mask = True
        for var, val in row.items():
            mask = mask & (subset_with_treatment[var] == val)
        
        treatment_dist = subset_with_treatment[mask][ecmo_column].value_counts()
        
        logger.info(f"\nCombination {i+1} (n={mask.sum()}):")
        for var, val in row.items():
            logger.info(f"  {var}: {val}")
        logger.info(f"  Treatment distribution: {dict(treatment_dist)}")

if __name__ == '__main__':
    investigate_covariates()
