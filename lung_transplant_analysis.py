#!/usr/bin/env python3
"""
Lung Transplant Analysis Pipeline
A comprehensive CLI tool for analyzing lung transplantation outcomes
with ECMO bridge to transplantation (BBT) vs non-ECMO recipients.

This pipeline implements the statistical methodology described in the research paper,
including propensity score matching, survival analysis, and comprehensive reporting.
"""

import click
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from scipy import stats
from scipy.optimize import linear_sum_assignment
import lifelines
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test

from data_loader import DataLoader
from propensity_matching import PropensityMatcher
from propensity_optimizer import PropensityOptimizer
from survival_analysis import SurvivalAnalyzer
from statistical_tests import StatisticalTester
from reporting import ReportGenerator
from typing import List

def read_propensity_config(config_file: str) -> List[str]:
    """
    Read propensity score variable configuration from file.
    
    Supports two formats:
    1. Simple text file with column names (one per line or tab-separated)
    2. TSV file with headers (variable_name, include, category, description)
    
    Args:
        config_file: Path to configuration file
        
    Returns:
        List of column names to use for propensity score modeling
    """
    try:
        # First, try to read as a simple text file with column names
        with open(config_file, 'r') as f:
            content = f.read().strip()
        
        # Check if it looks like a simple list (no headers)
        lines = content.split('\n')
        first_line = lines[0].strip()
        
        # If first line doesn't contain typical TSV headers, treat as simple list
        if not any(header in first_line.lower() for header in ['variable_name', 'include', 'category', 'description']):
            # Simple format: just column names
            column_names = []
            for line in lines:
                line = line.strip()
                if line and not line.startswith('#'):  # Skip empty lines and comments
                    # Handle tab-separated or newline-separated
                    if '\t' in line:
                        column_names.extend([col.strip() for col in line.split('\t') if col.strip()])
                    else:
                        column_names.append(line)
            
            return column_names
        
        # Otherwise, treat as TSV with headers
        config_df = pd.read_csv(config_file, sep='\t')
        
        # Expected columns: variable_name, include, category (optional)
        if 'variable_name' not in config_df.columns:
            raise ValueError("TSV file must contain 'variable_name' column")
        
        if 'include' not in config_df.columns:
            raise ValueError("TSV file must contain 'include' column")
        
        # Filter to only include variables marked as True/1/yes
        include_mask = config_df['include'].astype(str).str.lower().isin(['true', '1', 'yes', 'y'])
        included_vars = config_df[include_mask]['variable_name'].tolist()
        
        return included_vars
        
    except Exception as e:
        raise ValueError(f"Error reading propensity config file: {str(e)}")

@click.command()
@click.option('--input-file', '-i', required=True, 
              help='Path to Excel file containing lung transplant data')
@click.option('--output-dir', '-o', default='./results', 
              help='Output directory for results (default: ./results)')
@click.option('--ecmo-column', default='ecmo_btt', 
              help='Column name indicating ECMO BBT status (default: ecmo_btt)')
@click.option('--outcome-column', default='blad', 
              help='Column name for primary outcome BLAD (default: blad)')
@click.option('--survival-time', default='survival_time', 
              help='Column name for survival time (default: survival_time)')
@click.option('--event-column', default='event', 
              help='Column name for event indicator (default: event)')
@click.option('--sheet-name', default=None, 
              help='Excel sheet name (if not specified, uses first sheet)')
@click.option('--random-state', default=42, 
              help='Random state for reproducibility (default: 42)')
@click.option('--verbose', '-v', is_flag=True, 
              help='Enable verbose output')
@click.option('--propensity-columns', default=None, 
              help='Comma-separated list of columns to use for propensity score model (default: auto-detect)')
@click.option('--propensity-config', default=None, 
              help='Text file with column names (one per line or tab-separated) or TSV config file (overrides --propensity-columns)')
@click.option('--optimize-propensity', is_flag=True, 
              help='Automatically optimize propensity score variable selection')
@click.option('--optimization-method', default='auto', 
              type=click.Choice(['forward', 'backward', 'balance', 'auto']),
              help='Optimization method for propensity score variables')
def main(input_file, output_dir, ecmo_column, outcome_column, 
         survival_time, event_column, sheet_name, random_state, verbose, propensity_columns, propensity_config,
         optimize_propensity, optimization_method):
    """
    Lung Transplant Analysis Pipeline
    
    Performs comprehensive statistical analysis of lung transplantation outcomes
    comparing ECMO bridge-to-transplantation (BBT) vs non-ECMO recipients.
    
    Features:
    - Propensity score matching (IPW, Nearest Neighbor, Optimal, CEM)
    - Survival analysis with Kaplan-Meier and Cox regression
    - Comprehensive statistical testing
    - Detailed reporting and visualizations
    """
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    if verbose:
        click.echo(f"Starting Lung Transplant Analysis Pipeline")
        click.echo(f"Input file: {input_file}")
        click.echo(f"Output directory: {output_path}")
    
    try:
        # Step 1: Load and preprocess data
        if verbose:
            click.echo("\n1. Loading and preprocessing data...")
        
        data_loader = DataLoader(
            input_file=input_file,
            ecmo_column=ecmo_column,
            outcome_column=outcome_column,
            survival_time=survival_time,
            event_column=event_column,
            sheet_name=sheet_name,
            random_state=random_state
        )
        
        df = data_loader.load_and_preprocess()
        
        if verbose:
            click.echo(f"   Loaded {len(df)} patients")
            click.echo(f"   ECMO BBT: {df[ecmo_column].sum()} patients")
            click.echo(f"   Non-ECMO: {(~df[ecmo_column]).sum()} patients")
        
        # Step 2: Propensity Score Analysis
        if verbose:
            click.echo("\n2. Performing propensity score analysis...")
        
        # Parse propensity columns if provided
        propensity_vars = None
        if optimize_propensity:
            # Optimize propensity score variables
            if verbose:
                click.echo(f"   Optimizing propensity score variables using {optimization_method} method...")
            
            optimizer = PropensityOptimizer(
                df=df,
                treatment_col=ecmo_column,
                outcome_col=outcome_column,
                random_state=random_state
            )
            
            optimization_results = optimizer.optimize_propensity_variables(method=optimization_method)
            propensity_vars = optimization_results['selected_variables']
            
            # Save optimization results
            optimizer.save_optimization_results(str(output_path / 'propensity_optimization_results.tsv'))
            
            if verbose:
                summary = optimizer.get_optimization_summary()
                click.echo(f"   Optimization completed:")
                click.echo(f"     - Selected {summary['n_variables']} variables")
                click.echo(f"     - AUC: {summary['auc']:.3f}")
                click.echo(f"     - Mean SMD: {summary['mean_smd']:.3f}")
                click.echo(f"     - Balanced variables: {summary['balanced_variables']}")
                click.echo(f"   Selected variables: {propensity_vars}")
                
        elif propensity_config:
            # Read from TSV config file (takes precedence)
            propensity_vars = read_propensity_config(propensity_config)
            if verbose:
                click.echo(f"   Using propensity variables from config file: {propensity_vars}")
        elif propensity_columns:
            # Use comma-separated list
            propensity_vars = [col.strip() for col in propensity_columns.split(',')]
            if verbose:
                click.echo(f"   Using specified propensity columns: {propensity_vars}")
        
        propensity_matcher = PropensityMatcher(
            df=df,
            treatment_col=ecmo_column,
            outcome_col=outcome_column,
            random_state=random_state,
            propensity_vars=propensity_vars
        )
        
        # Estimate propensity scores
        propensity_scores = propensity_matcher.estimate_propensity_scores()
        
        # Perform different matching strategies
        matching_results = propensity_matcher.perform_all_matching_strategies()
        
        if verbose:
            click.echo("   Completed propensity score matching")
            for strategy, result in matching_results.items():
                if result is not None:
                    click.echo(f"   {strategy}: {len(result)} matched pairs")
        
        # Step 3: Survival Analysis
        if verbose:
            click.echo("\n3. Performing survival analysis...")
        
        survival_analyzer = SurvivalAnalyzer(
            df=df,
            survival_time=survival_time,
            event_column=event_column,
            treatment_col=ecmo_column
        )
        
        survival_results = survival_analyzer.perform_survival_analysis()
        
        if verbose:
            click.echo("   Completed survival analysis")
        
        # Step 4: Statistical Testing
        if verbose:
            click.echo("\n4. Performing statistical tests...")
        
        statistical_tester = StatisticalTester(
            df=df,
            treatment_col=ecmo_column,
            outcome_col=outcome_column
        )
        
        test_results = statistical_tester.perform_all_tests()
        
        if verbose:
            click.echo("   Completed statistical testing")
        
        # Step 5: Generate Reports
        if verbose:
            click.echo("\n5. Generating comprehensive reports...")
        
        report_generator = ReportGenerator(
            output_dir=output_path,
            df=df,
            propensity_results=matching_results,
            survival_results=survival_results,
            statistical_results=test_results,
            ecmo_column=ecmo_column,
            outcome_column=outcome_column,
            survival_time=survival_time,
            event_column=event_column
        )
        
        report_generator.generate_all_reports()
        
        if verbose:
            click.echo("   Reports generated successfully")
        
        # Summary
        click.echo(f"\n✅ Analysis completed successfully!")
        click.echo(f"📊 Results saved to: {output_path}")
        click.echo(f"📈 Key findings:")
        
        # Display key results
        if 'unmatched' in test_results:
            unmatched_results = test_results['unmatched']
            if 'outcome_comparison' in unmatched_results:
                outcome_comp = unmatched_results['outcome_comparison']
                click.echo(f"   - BLAD rate (ECMO): {outcome_comp.get('ecmo_rate', 'N/A'):.1%}")
                click.echo(f"   - BLAD rate (Non-ECMO): {outcome_comp.get('non_ecmo_rate', 'N/A'):.1%}")
                click.echo(f"   - Risk difference: {outcome_comp.get('risk_difference', 'N/A'):.3f}")
        
        if 'survival' in survival_results:
            survival_comp = survival_results['survival']
            if 'hazard_ratio' in survival_comp:
                hr = survival_comp['hazard_ratio']
                click.echo(f"   - Hazard ratio (ECMO vs Non-ECMO): {hr:.2f}")
        
    except Exception as e:
        click.echo(f"❌ Error during analysis: {str(e)}", err=True)
        if verbose:
            import traceback
            click.echo(traceback.format_exc(), err=True)
        raise click.Abort()

if __name__ == '__main__':
    main()
