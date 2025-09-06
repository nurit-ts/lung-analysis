"""
Statistical Tests Module for Lung Transplant Analysis

Implements comprehensive statistical testing as described in the methodology:
- Continuous variable comparisons (t-test, Mann-Whitney U)
- Categorical variable comparisons (Chi-square, Fisher's exact)
- Effect size calculations (risk differences, odds ratios)
- McNemar's test for matched cohorts
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import chi2_contingency, fisher_exact
import warnings
from typing import Dict, List, Optional, Tuple, Any
import logging

class StatisticalTester:
    """
    Performs comprehensive statistical testing for lung transplant analysis.
    
    Features:
    - Continuous variable comparisons
    - Categorical variable comparisons
    - Effect size calculations
    - Matched cohort analysis
    - Comprehensive reporting
    """
    
    def __init__(self, df: pd.DataFrame, treatment_col: str, outcome_col: str):
        """
        Initialize StatisticalTester.
        
        Args:
            df: DataFrame with analysis data
            treatment_col: Column name for treatment (ECMO BBT)
            outcome_col: Column name for outcome (BLAD)
        """
        self.df = df.copy()
        self.treatment_col = treatment_col
        self.outcome_col = outcome_col
        
        # Configure logging
        self.logger = logging.getLogger(__name__)
        
        # Identify variable types
        self.continuous_vars = self._identify_continuous_variables()
        self.categorical_vars = self._identify_categorical_variables()
    
    def _identify_continuous_variables(self) -> List[str]:
        """Identify continuous variables in the dataset."""
        continuous_vars = []
        
        for col in self.df.columns:
            if col in [self.treatment_col, self.outcome_col]:
                continue
            
            if pd.api.types.is_numeric_dtype(self.df[col]):
                # Check if it's truly continuous (not just coded categorical)
                if self.df[col].nunique() > 10:
                    continuous_vars.append(col)
        
        self.logger.info(f"Identified {len(continuous_vars)} continuous variables")
        return continuous_vars
    
    def _identify_categorical_variables(self) -> List[str]:
        """Identify categorical variables in the dataset."""
        categorical_vars = []
        
        for col in self.df.columns:
            if col in [self.treatment_col, self.outcome_col]:
                continue
            
            # Skip date-derived features that should be treated as continuous
            if any(keyword in col.lower() for keyword in ['_year', '_month', '_day', '_weekday', '_years_from_reference', '_age_at_date', '_years_to_transplant']):
                continue
            
            if (self.df[col].dtype == 'object' or 
                self.df[col].dtype.name == 'category' or
                (self.df[col].nunique() <= 10 and self.df[col].nunique() > 1)):
                categorical_vars.append(col)
        
        self.logger.info(f"Identified {len(categorical_vars)} categorical variables")
        return categorical_vars
    
    def test_continuous_variable(self, var: str, group1_data: pd.Series, 
                                group2_data: pd.Series) -> Dict[str, Any]:
        """
        Test continuous variable between two groups.
        
        Args:
            var: Variable name
            group1_data: Data for group 1 (ECMO)
            group2_data: Data for group 2 (Non-ECMO)
            
        Returns:
            Dictionary with test results
        """
        # Remove missing values
        group1_clean = group1_data.dropna()
        group2_clean = group2_data.dropna()
        
        if len(group1_clean) == 0 or len(group2_clean) == 0:
            return {'error': 'Insufficient data for testing'}
        
        # Test normality
        _, p_norm1 = stats.shapiro(group1_clean) if len(group1_clean) <= 5000 else (None, 0.05)
        _, p_norm2 = stats.shapiro(group2_clean) if len(group2_clean) <= 5000 else (None, 0.05)
        
        # Choose appropriate test
        if p_norm1 > 0.05 and p_norm2 > 0.05:
            # Use t-test
            test_stat, p_value = stats.ttest_ind(group1_clean, group2_clean)
            test_name = "Student's t-test"
        else:
            # Use Mann-Whitney U test
            test_stat, p_value = stats.mannwhitneyu(group1_clean, group2_clean, 
                                                   alternative='two-sided')
            test_name = "Mann-Whitney U test"
        
        # Calculate effect size (Cohen's d)
        pooled_std = np.sqrt(((len(group1_clean) - 1) * group1_clean.var() + 
                             (len(group2_clean) - 1) * group2_clean.var()) / 
                            (len(group1_clean) + len(group2_clean) - 2))
        cohens_d = (group1_clean.mean() - group2_clean.mean()) / pooled_std
        
        return {
            'variable': var,
            'test_name': test_name,
            'test_statistic': test_stat,
            'p_value': p_value,
            'significant': p_value < 0.05,
            'group1_mean': group1_clean.mean(),
            'group1_std': group1_clean.std(),
            'group1_median': group1_clean.median(),
            'group1_q1': group1_clean.quantile(0.25),
            'group1_q3': group1_clean.quantile(0.75),
            'group2_mean': group2_clean.mean(),
            'group2_std': group2_clean.std(),
            'group2_median': group2_clean.median(),
            'group2_q1': group2_clean.quantile(0.25),
            'group2_q3': group2_clean.quantile(0.75),
            'cohens_d': cohens_d,
            'effect_size_interpretation': self._interpret_cohens_d(cohens_d)
        }
    
    def test_categorical_variable(self, var: str, group1_data: pd.Series, 
                                 group2_data: pd.Series) -> Dict[str, Any]:
        """
        Test categorical variable between two groups.
        
        Args:
            var: Variable name
            group1_data: Data for group 1 (ECMO)
            group2_data: Data for group 2 (Non-ECMO)
            
        Returns:
            Dictionary with test results
        """
        # Remove missing values and ensure clean data
        group1_clean = group1_data.dropna()
        group2_clean = group2_data.dropna()
        
        if len(group1_clean) == 0 or len(group2_clean) == 0:
            return {'error': 'Insufficient data for testing'}
        
        # Convert to string to handle any mixed data types (including date-derived features)
        try:
            group1_clean = group1_clean.astype(str)
            group2_clean = group2_clean.astype(str)
        except Exception as e:
            return {'error': f'Error processing categorical data: {str(e)}'}
        
        # Create contingency table using a simpler approach
        try:
            # Create treatment indicators
            group1_treatment = pd.Series([1] * len(group1_clean))
            group2_treatment = pd.Series([0] * len(group2_clean))
            
            # Combine data with fresh indices
            combined_data = pd.concat([group1_clean, group2_clean], ignore_index=True)
            combined_treatment = pd.concat([group1_treatment, group2_treatment], ignore_index=True)
            
            contingency_table = pd.crosstab(combined_data, combined_treatment)
        except Exception as e:
            return {'error': f'Error creating contingency table: {str(e)}'}
        
        # Check if we have enough data
        if contingency_table.shape[0] < 2 or contingency_table.shape[1] < 2:
            return {'error': 'Insufficient categories for testing'}
        
        # Check expected frequencies for Chi-square test
        chi2_stat, chi2_p, dof, expected = chi2_contingency(contingency_table)
        
        # Use Fisher's exact test if expected frequencies are too low
        if (expected < 5).any():
            if contingency_table.shape == (2, 2):
                odds_ratio, fisher_p = fisher_exact(contingency_table)
                test_name = "Fisher's exact test"
                test_stat = odds_ratio
                p_value = fisher_p
            else:
                # For larger tables, use Chi-square with warning
                test_name = "Chi-square test (low expected frequencies)"
                test_stat = chi2_stat
                p_value = chi2_p
        else:
            test_name = "Chi-square test"
            test_stat = chi2_stat
            p_value = chi2_p
        
        # Calculate proportions
        group1_props = group1_data.value_counts(normalize=True).to_dict()
        group2_props = group2_data.value_counts(normalize=True).to_dict()
        
        return {
            'variable': var,
            'test_name': test_name,
            'test_statistic': test_stat,
            'p_value': p_value,
            'significant': p_value < 0.05,
            'contingency_table': contingency_table.to_dict(),
            'group1_proportions': group1_props,
            'group2_proportions': group2_props,
            'degrees_of_freedom': dof if 'dof' in locals() else None
        }
    
    def calculate_outcome_effect_sizes(self, group1_data: pd.Series, 
                                     group2_data: pd.Series) -> Dict[str, Any]:
        """
        Calculate effect sizes for binary outcome (BLAD).
        
        Args:
            group1_data: Outcome data for group 1 (ECMO)
            group2_data: Outcome data for group 2 (Non-ECMO)
            
        Returns:
            Dictionary with effect size calculations
        """
        # Calculate rates
        group1_rate = group1_data.mean()
        group2_rate = group2_data.mean()
        
        # Risk difference
        risk_difference = group1_rate - group2_rate
        
        # Odds ratio
        group1_events = group1_data.sum()
        group1_nonevents = len(group1_data) - group1_events
        group2_events = group2_data.sum()
        group2_nonevents = len(group2_data) - group2_events
        
        if group1_nonevents > 0 and group2_nonevents > 0 and group2_events > 0:
            odds_ratio = (group1_events * group2_nonevents) / (group1_nonevents * group2_events)
            
            # Calculate 95% CI for odds ratio using log transformation
            log_or = np.log(odds_ratio)
            se_log_or = np.sqrt(1/group1_events + 1/group1_nonevents + 
                               1/group2_events + 1/group2_nonevents)
            ci_lower = np.exp(log_or - 1.96 * se_log_or)
            ci_upper = np.exp(log_or + 1.96 * se_log_or)
        else:
            odds_ratio = np.nan
            ci_lower = np.nan
            ci_upper = np.nan
        
        # Number needed to treat (NNT)
        if risk_difference != 0:
            nnt = 1 / abs(risk_difference)
        else:
            nnt = np.nan
        
        return {
            'ecmo_rate': group1_rate,
            'non_ecmo_rate': group2_rate,
            'risk_difference': risk_difference,
            'odds_ratio': odds_ratio,
            'odds_ratio_ci_lower': ci_lower,
            'odds_ratio_ci_upper': ci_upper,
            'number_needed_to_treat': nnt,
            'ecmo_events': group1_events,
            'ecmo_total': len(group1_data),
            'non_ecmo_events': group2_events,
            'non_ecmo_total': len(group2_data)
        }
    
    def mcnemar_test(self, matched_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Perform McNemar's test for matched binary data.
        
        Args:
            matched_df: DataFrame with matched pairs
            
        Returns:
            Dictionary with McNemar test results
        """
        # Create matched pairs
        treated_data = matched_df[matched_df[self.treatment_col] == 1]
        control_data = matched_df[matched_df[self.treatment_col] == 0]
        
        # For simplicity, assume 1:1 matching and create pairs
        # In practice, you'd need to track which patients are matched
        if len(treated_data) != len(control_data):
            return {'error': 'Unequal group sizes for McNemar test'}
        
        # Create contingency table for McNemar's test
        # This is a simplified version - in practice you'd need proper pair matching
        treated_outcomes = treated_data[self.outcome_col].values
        control_outcomes = control_data[self.outcome_col].values
        
        # Create 2x2 table: (control_negative, treated_negative), (control_negative, treated_positive)
        #                   (control_positive, treated_negative), (control_positive, treated_positive)
        table = np.zeros((2, 2))
        for i in range(len(treated_outcomes)):
            control_outcome = int(control_outcomes[i])
            treated_outcome = int(treated_outcomes[i])
            table[control_outcome, treated_outcome] += 1
        
        # Perform McNemar's test
        if table[0, 1] + table[1, 0] > 0:  # Check if there are discordant pairs
            mcnemar_stat = (table[0, 1] - table[1, 0])**2 / (table[0, 1] + table[1, 0])
            mcnemar_p = 1 - stats.chi2.cdf(mcnemar_stat, 1)
        else:
            mcnemar_stat = 0
            mcnemar_p = 1.0
        
        return {
            'test_name': "McNemar's test",
            'test_statistic': mcnemar_stat,
            'p_value': mcnemar_p,
            'significant': mcnemar_p < 0.05,
            'contingency_table': table.tolist(),
            'discordant_pairs': table[0, 1] + table[1, 0]
        }
    
    def _interpret_cohens_d(self, d: float) -> str:
        """Interpret Cohen's d effect size."""
        abs_d = abs(d)
        if abs_d < 0.2:
            return "negligible"
        elif abs_d < 0.5:
            return "small"
        elif abs_d < 0.8:
            return "medium"
        else:
            return "large"
    
    def perform_baseline_comparisons(self) -> Dict[str, Any]:
        """
        Perform baseline characteristic comparisons between ECMO and non-ECMO groups.
        
        Returns:
            Dictionary with all baseline comparison results
        """
        results = {}
        
        # Get treatment groups
        ecmo_data = self.df[self.df[self.treatment_col] == 1]
        non_ecmo_data = self.df[self.df[self.treatment_col] == 0]
        
        self.logger.info(f"Comparing baseline characteristics: ECMO n={len(ecmo_data)}, Non-ECMO n={len(non_ecmo_data)}")
        
        # Test continuous variables
        continuous_results = {}
        for var in self.continuous_vars:
            if var in self.df.columns:
                result = self.test_continuous_variable(
                    var, ecmo_data[var], non_ecmo_data[var]
                )
                continuous_results[var] = result
        
        # Test categorical variables
        categorical_results = {}
        for var in self.categorical_vars:
            if var in self.df.columns:
                result = self.test_categorical_variable(
                    var, ecmo_data[var], non_ecmo_data[var]
                )
                categorical_results[var] = result
        
        # Calculate outcome effect sizes
        outcome_effects = self.calculate_outcome_effect_sizes(
            ecmo_data[self.outcome_col], non_ecmo_data[self.outcome_col]
        )
        
        results = {
            'continuous_variables': continuous_results,
            'categorical_variables': categorical_results,
            'outcome_comparison': outcome_effects,
            'sample_sizes': {
                'ecmo': len(ecmo_data),
                'non_ecmo': len(non_ecmo_data),
                'total': len(self.df)
            }
        }
        
        self.logger.info("Baseline comparisons completed")
        return results
    
    def analyze_matched_cohorts(self, matched_dfs: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        """
        Perform statistical analysis on matched cohorts.
        
        Args:
            matched_dfs: Dictionary of matched DataFrames
            
        Returns:
            Dictionary with analysis results for each matching strategy
        """
        matched_results = {}
        
        for strategy, matched_df in matched_dfs.items():
            if matched_df is None:
                continue
            
            self.logger.info(f"Analyzing {strategy} matched cohort...")
            
            # Create temporary tester for matched data
            temp_tester = StatisticalTester(
                df=matched_df,
                treatment_col=self.treatment_col,
                outcome_col=self.outcome_col
            )
            
            # Perform baseline comparisons
            baseline_results = temp_tester.perform_baseline_comparisons()
            
            # Perform McNemar test for outcome
            mcnemar_result = temp_tester.mcnemar_test(matched_df)
            
            matched_results[strategy] = {
                'baseline_comparisons': baseline_results,
                'mcnemar_test': mcnemar_result,
                'sample_size': len(matched_df),
                'ecmo_count': matched_df[self.treatment_col].sum(),
                'non_ecmo_count': (~matched_df[self.treatment_col]).sum()
            }
        
        return matched_results
    
    def perform_all_tests(self) -> Dict[str, Any]:
        """
        Perform all statistical tests.
        
        Returns:
            Dictionary with all test results
        """
        results = {}
        
        # Unmatched cohort analysis
        self.logger.info("Performing unmatched cohort analysis...")
        results['unmatched'] = self.perform_baseline_comparisons()
        
        return results
    
    def generate_summary_statistics(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate summary statistics from test results.
        
        Args:
            results: Results from statistical testing
            
        Returns:
            Dictionary with summary statistics
        """
        summary = {}
        
        if 'unmatched' in results:
            unmatched = results['unmatched']
            
            # Count significant differences
            significant_continuous = sum(1 for result in unmatched.get('continuous_variables', {}).values() 
                                       if result.get('significant', False))
            significant_categorical = sum(1 for result in unmatched.get('categorical_variables', {}).values() 
                                        if result.get('significant', False))
            
            summary['unmatched'] = {
                'significant_continuous_vars': significant_continuous,
                'total_continuous_vars': len(unmatched.get('continuous_variables', {})),
                'significant_categorical_vars': significant_categorical,
                'total_categorical_vars': len(unmatched.get('categorical_variables', {})),
                'outcome_comparison': unmatched.get('outcome_comparison', {})
            }
        
        return summary
