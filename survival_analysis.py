"""
Survival Analysis Module for Lung Transplant Analysis

Implements Kaplan-Meier survival analysis and Cox proportional hazards regression
as described in the methodology for analyzing post-transplant survival outcomes.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
import warnings
from typing import Dict, List, Optional, Tuple, Any
import logging

class SurvivalAnalyzer:
    """
    Performs survival analysis for lung transplant outcomes.
    
    Features:
    - Kaplan-Meier survival curves
    - Log-rank tests for survival comparison
    - Cox proportional hazards regression
    - Survival analysis for matched cohorts
    - Hazard ratio calculations with confidence intervals
    """
    
    def __init__(self, df: pd.DataFrame, survival_time: str, event_column: str,
                 treatment_col: str):
        """
        Initialize SurvivalAnalyzer.
        
        Args:
            df: DataFrame with survival data
            survival_time: Column name for survival time
            event_column: Column name for event indicator
            treatment_col: Column name for treatment (ECMO BBT)
        """
        self.df = df.copy()
        self.survival_time = survival_time
        self.event_column = event_column
        self.treatment_col = treatment_col
        
        # Configure logging
        self.logger = logging.getLogger(__name__)
        
        # Validate survival data
        self._validate_survival_data()
    
    def _validate_survival_data(self) -> None:
        """Validate survival data format and completeness."""
        # Check for required columns
        required_cols = [self.survival_time, self.event_column, self.treatment_col]
        missing_cols = [col for col in required_cols if col not in self.df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns for survival analysis: {missing_cols}")
        
        # Check for missing values in critical columns
        for col in required_cols:
            if self.df[col].isnull().any():
                self.logger.warning(f"Warning: {col} has missing values")
        
        # Check survival time is numeric and positive
        if not pd.api.types.is_numeric_dtype(self.df[self.survival_time]):
            self.df[self.survival_time] = pd.to_numeric(self.df[self.survival_time], errors='coerce')
        
        if (self.df[self.survival_time] <= 0).any():
            self.logger.warning("Warning: Some survival times are <= 0")
        
        # Check event column is binary
        unique_events = self.df[self.event_column].unique()
        if not all(event in [0, 1, True, False] for event in unique_events):
            self.logger.warning(f"Event column should be binary, found: {unique_events}")
        
        self.logger.info("Survival data validation completed")
    
    def kaplan_meier_analysis(self, group_col: str = None) -> Dict[str, Any]:
        """
        Perform Kaplan-Meier survival analysis.
        
        Args:
            group_col: Column to group by (default: treatment_col)
            
        Returns:
            Dictionary with Kaplan-Meier results
        """
        if group_col is None:
            group_col = self.treatment_col
        
        # Prepare survival data
        survival_data = self.df[[self.survival_time, self.event_column, group_col]].dropna()
        
        # Get unique groups
        groups = survival_data[group_col].unique()
        
        # Fit Kaplan-Meier for each group
        km_results = {}
        km_fitters = {}
        
        for group in groups:
            group_data = survival_data[survival_data[group_col] == group]
            
            kmf = KaplanMeierFitter()
            kmf.fit(
                durations=group_data[self.survival_time],
                event_observed=group_data[self.event_column],
                label=f"Group {group}"
            )
            
            km_fitters[group] = kmf
            km_results[group] = {
                'median_survival': kmf.median_survival_time_,
                'survival_at_1_year': kmf.survival_function_.iloc[0, 0] if len(kmf.survival_function_) > 0 else None,
                'survival_at_3_years': None,
                'survival_at_5_years': None
            }
            
            # Calculate survival at specific time points
            for years in [1, 3, 5]:
                time_point = years * 365  # Convert to days if needed
                if time_point <= survival_data[self.survival_time].max():
                    survival_prob = kmf.survival_function_at_times(time_point)
                    if len(survival_prob) > 0:
                        km_results[group][f'survival_at_{years}_years'] = survival_prob.iloc[0]
        
        # Perform log-rank test
        if len(groups) == 2:
            group1_data = survival_data[survival_data[group_col] == groups[0]]
            group2_data = survival_data[survival_data[group_col] == groups[1]]
            
            logrank_result = logrank_test(
                group1_data[self.survival_time],
                group2_data[self.survival_time],
                group1_data[self.event_column],
                group2_data[self.event_column]
            )
            
            km_results['logrank_test'] = {
                'test_statistic': logrank_result.test_statistic,
                'p_value': logrank_result.p_value,
                'significant': logrank_result.p_value < 0.05
            }
        
        self.logger.info("Kaplan-Meier analysis completed")
        return km_results, km_fitters, survival_data
    
    def cox_regression_analysis(self, covariates: List[str] = None) -> Dict[str, Any]:
        """
        Perform Cox proportional hazards regression.
        
        Args:
            covariates: List of additional covariates to include
            
        Returns:
            Dictionary with Cox regression results
        """
        # Prepare data for Cox regression
        cox_data = self.df.copy()
        
        # Select variables for Cox regression
        cox_vars = [self.survival_time, self.event_column, self.treatment_col]
        if covariates:
            cox_vars.extend(covariates)
        
        # Filter to available variables
        cox_vars = [var for var in cox_vars if var in cox_data.columns]
        cox_data = cox_data[cox_vars].dropna()
        
        # Handle categorical variables
        for col in cox_vars:
            if col not in [self.survival_time, self.event_column] and cox_data[col].dtype == 'object':
                cox_data[col] = pd.Categorical(cox_data[col]).codes
        
        # Fit Cox model
        cph = CoxPHFitter()
        
        # Prepare formula
        if covariates:
            formula = f"{self.survival_time} ~ {self.treatment_col} + " + " + ".join(covariates)
        else:
            formula = f"{self.survival_time} ~ {self.treatment_col}"
        
        try:
            cph.fit(cox_data, duration_col=self.survival_time, event_col=self.event_column)
            
            # Get results
            cox_results = {
                'hazard_ratios': cph.hazard_ratios_.to_dict(),
                'confidence_intervals': cph.confidence_intervals_.to_dict(),
                'p_values': cph.summary['p'].to_dict(),
                'concordance_index': cph.concordance_index_,
                'model_summary': cph.summary
            }
            
            # Check proportional hazards assumption
            ph_test = cph.check_assumptions(cox_data, p_value_threshold=0.05)
            cox_results['proportional_hazards_test'] = ph_test
            
            self.logger.info("Cox regression analysis completed")
            
        except Exception as e:
            self.logger.error(f"Error in Cox regression: {str(e)}")
            cox_results = {'error': str(e)}
        
        return cox_results
    
    def analyze_matched_cohorts(self, matched_dfs: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        """
        Perform survival analysis on matched cohorts.
        
        Args:
            matched_dfs: Dictionary of matched DataFrames from different strategies
            
        Returns:
            Dictionary with survival analysis results for each matching strategy
        """
        matched_survival_results = {}
        
        for strategy, matched_df in matched_dfs.items():
            if matched_df is None:
                continue
            
            self.logger.info(f"Analyzing survival for {strategy} matched cohort...")
            
            # Create temporary analyzer for matched data
            temp_analyzer = SurvivalAnalyzer(
                df=matched_df,
                survival_time=self.survival_time,
                event_column=self.event_column,
                treatment_col=self.treatment_col
            )
            
            # Perform Kaplan-Meier analysis
            km_results, km_fitters = temp_analyzer.kaplan_meier_analysis()
            
            # Perform Cox regression
            cox_results = temp_analyzer.cox_regression_analysis()
            
            matched_survival_results[strategy] = {
                'kaplan_meier': km_results,
                'cox_regression': cox_results,
                'sample_size': len(matched_df),
                'ecmo_count': matched_df[self.treatment_col].sum(),
                'non_ecmo_count': (~matched_df[self.treatment_col]).sum()
            }
        
        return matched_survival_results
    
    def create_survival_plots(self, km_fitters: Dict, output_dir: str) -> None:
        """
        Create survival curve plots.
        
        Args:
            km_fitters: Dictionary of fitted Kaplan-Meier objects
            output_dir: Directory to save plots
        """
        plt.style.use('default')
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot 1: Survival curves
        ax1 = axes[0]
        colors = ['red', 'blue', 'green', 'orange']
        
        for i, (group, kmf) in enumerate(km_fitters.items()):
            kmf.plot_survival_function(ax=ax1, color=colors[i % len(colors)])
        
        ax1.set_title('Kaplan-Meier Survival Curves')
        ax1.set_xlabel('Time (days)')
        ax1.set_ylabel('Survival Probability')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Cumulative hazard
        ax2 = axes[1]
        for i, (group, kmf) in enumerate(km_fitters.items()):
            kmf.plot_cumulative_hazard(ax=ax2, color=colors[i % len(colors)])
        
        ax2.set_title('Cumulative Hazard Curves')
        ax2.set_xlabel('Time (days)')
        ax2.set_ylabel('Cumulative Hazard')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/survival_curves.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info("Survival plots saved")
    
    def perform_survival_analysis(self) -> Dict[str, Any]:
        """
        Perform comprehensive survival analysis.
        
        Returns:
            Dictionary with all survival analysis results
        """
        results = {}
        
        # Overall survival analysis
        self.logger.info("Performing overall survival analysis...")
        km_results, km_fitters, survival_data = self.kaplan_meier_analysis()
        cox_results = self.cox_regression_analysis()
        
        results['overall'] = {
            'kaplan_meier': km_results,
            'cox_regression': cox_results,
            'sample_size': len(self.df),
            'ecmo_count': self.df[self.treatment_col].sum(),
            'non_ecmo_count': (~self.df[self.treatment_col]).sum()
        }
        
        # Additional analyses with key covariates
        key_covariates = ['age_at_transplant', 'sex', 'las_at_transplant']
        available_covariates = [cov for cov in key_covariates if cov in self.df.columns]
        
        if available_covariates:
            self.logger.info(f"Performing adjusted Cox regression with covariates: {available_covariates}")
            adjusted_cox = self.cox_regression_analysis(covariates=available_covariates)
            results['adjusted'] = {
                'cox_regression': adjusted_cox,
                'covariates': available_covariates
            }
        
        # Store results for plotting
        results['_km_fitters'] = km_fitters
        results['survival_data'] = survival_data
        
        self.logger.info("Comprehensive survival analysis completed")
        return results
    
    def get_survival_summary(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate summary of survival analysis results.
        
        Args:
            results: Results from survival analysis
            
        Returns:
            Dictionary with summary statistics
        """
        summary = {}
        
        if 'overall' in results:
            overall = results['overall']
            
            # Kaplan-Meier summary
            if 'kaplan_meier' in overall:
                km = overall['kaplan_meier']
                summary['survival'] = {
                    'logrank_p_value': km.get('logrank_test', {}).get('p_value'),
                    'significant_difference': km.get('logrank_test', {}).get('significant', False)
                }
                
                # Add survival probabilities for each group
                for group in [0, 1]:  # Non-ECMO and ECMO
                    if group in km:
                        group_summary = km[group]
                        summary['survival'][f'group_{group}'] = {
                            'median_survival': group_summary.get('median_survival'),
                            'survival_1_year': group_summary.get('survival_at_1_year'),
                            'survival_3_years': group_summary.get('survival_at_3_years'),
                            'survival_5_years': group_summary.get('survival_at_5_years')
                        }
            
            # Cox regression summary
            if 'cox_regression' in overall:
                cox = overall['cox_regression']
                if 'hazard_ratios' in cox and self.treatment_col in cox['hazard_ratios']:
                    summary['survival']['hazard_ratio'] = cox['hazard_ratios'][self.treatment_col]
                    if 'confidence_intervals' in cox and self.treatment_col in cox['confidence_intervals']:
                        ci = cox['confidence_intervals'][self.treatment_col]
                        summary['survival']['hazard_ratio_ci'] = (ci[0], ci[1])
        
        return summary
