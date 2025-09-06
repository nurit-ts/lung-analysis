"""
Propensity Score Optimization Module

Automatically optimizes the selection of variables for propensity score modeling
using various optimization strategies including stepwise selection, cross-validation,
and balance optimization.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from scipy import stats
import itertools
from typing import Dict, List, Optional, Tuple, Any
import logging
from pathlib import Path

class PropensityOptimizer:
    """
    Optimizes variable selection for propensity score modeling.
    
    Features:
    - Forward/backward stepwise selection
    - Cross-validation based optimization
    - Balance optimization (minimize SMDs)
    - Collinearity detection and removal
    - Clinical relevance scoring
    """
    
    def __init__(self, df: pd.DataFrame, treatment_col: str, outcome_col: str,
                 random_state: int = 42):
        """
        Initialize PropensityOptimizer.
        
        Args:
            df: DataFrame with analysis data
            treatment_col: Column name for treatment (ECMO BBT)
            outcome_col: Column name for outcome (BLAD)
            random_state: Random state for reproducibility
        """
        self.df = df.copy()
        self.treatment_col = treatment_col
        self.outcome_col = outcome_col
        self.random_state = random_state
        
        # Set random seed
        np.random.seed(random_state)
        
        # Configure logging
        self.logger = logging.getLogger(__name__)
        
        # Identify candidate variables
        self.candidate_vars = self._identify_candidate_variables()
        
        # Prepare data
        self.X, self.y = self._prepare_optimization_data()
        
        # Store optimization results
        self.optimization_results = {}
    
    def _identify_candidate_variables(self) -> List[str]:
        """Identify candidate variables for propensity score modeling."""
        exclude_cols = [self.treatment_col, self.outcome_col, 'survival_time', 'event']
        
        candidate_vars = []
        for col in self.df.columns:
            if col not in exclude_cols and self._is_suitable_for_propensity(col):
                candidate_vars.append(col)
        
        self.logger.info(f"Identified {len(candidate_vars)} candidate variables for optimization")
        return candidate_vars
    
    def _is_suitable_for_propensity(self, col: str) -> bool:
        """Check if a variable is suitable for propensity score modeling."""
        # Skip if mostly missing
        if self.df[col].isnull().sum() / len(self.df) > 0.3:
            return False
        
        # Skip ID columns
        if any(keyword in col.lower() for keyword in ['id', 'patient_id', 'record_id']):
            return False
        
        # Skip if constant
        if self.df[col].nunique() <= 1:
            return False
        
        return True
    
    def _process_date_columns(self, X_df: pd.DataFrame) -> pd.DataFrame:
        """
        Process date columns to extract meaningful numeric features.
        (Same implementation as in PropensityMatcher)
        """
        processed_df = X_df.copy()
        
        for col in X_df.columns:
            # Check if column contains dates
            if self._is_date_column(processed_df[col]):
                self.logger.info(f"Processing date column: {col}")
                
                # Convert to datetime
                try:
                    # Try different timestamp formats
                    date_series = self._convert_to_datetime(processed_df[col])
                    
                    # Extract meaningful date features
                    if not date_series.isnull().all():
                        # Calculate years from date to reference
                        reference_date = pd.Timestamp('2020-01-01')
                        years_from_reference = (reference_date - date_series).dt.days / 365.25
                        processed_df[f'{col}_years_from_reference'] = years_from_reference
                        
                        # Extract additional date features
                        processed_df[f'{col}_year'] = date_series.dt.year
                        processed_df[f'{col}_month'] = date_series.dt.month
                        processed_df[f'{col}_day_of_year'] = date_series.dt.dayofyear
                        processed_df[f'{col}_weekday'] = date_series.dt.weekday
                        
                        # Ensure all date-derived features are numeric
                        date_feature_cols = [f'{col}_years_from_reference', f'{col}_year', 
                                           f'{col}_month', f'{col}_day_of_year', f'{col}_weekday']
                        
                        for feature_col in date_feature_cols:
                            if feature_col in processed_df.columns:
                                # Convert to numeric, handling any remaining datetime objects
                                processed_df[feature_col] = pd.to_numeric(processed_df[feature_col], errors='coerce')
                        
                        # Remove original date column
                        processed_df = processed_df.drop(columns=[col])
                        
                except Exception as e:
                    self.logger.warning(f"Error processing date column {col}: {str(e)}")
                    # If date processing fails, try to convert to numeric
                    try:
                        processed_df[col] = pd.to_numeric(processed_df[col], errors='coerce')
                    except:
                        self.logger.warning(f"Could not convert {col} to numeric, keeping as is")
        
        return processed_df
    
    def _is_date_column(self, series: pd.Series) -> bool:
        """
        Check if a column contains date-like data.
        (Same implementation as in PropensityMatcher)
        """
        # Skip if mostly missing
        if series.isnull().sum() / len(series) > 0.5:
            return False
        
        # Check if already datetime
        if pd.api.types.is_datetime64_any_dtype(series):
            return True
        
        # Check if column name suggests it's a date or timestamp
        date_keywords = ['date', 'time', 'timestamp', 'day', 'month', 'year', 'birth', 'transplant', 'surgery', 'admission', 'discharge', 'created', 'updated', 'modified', 'recorded']
        if any(keyword in series.name.lower() for keyword in date_keywords):
            # Try to convert a sample to see if it's date-like
            sample = series.dropna().head(10)
            if len(sample) > 0:
                try:
                    pd.to_datetime(sample, errors='raise')
                    return True
                except:
                    pass
        
        # Check if values look like dates (basic heuristics)
        non_null_values = series.dropna().astype(str)
        if len(non_null_values) > 0:
            # Check if values contain date-like patterns
            date_patterns = ['/', '-', ':', 'T', 'Z']
            if any(pattern in str(non_null_values.iloc[0]) for pattern in date_patterns):
                try:
                    pd.to_datetime(non_null_values.head(5), errors='raise')
                    return True
                except:
                    pass
        
        return False
    
    def _convert_to_datetime(self, series: pd.Series) -> pd.Series:
        """
        Convert a series to datetime, trying multiple formats.
        (Same implementation as in PropensityMatcher)
        """
        # If already datetime, return as is
        if pd.api.types.is_datetime64_any_dtype(series):
            return series
        
        # Try standard pandas datetime conversion first
        try:
            return pd.to_datetime(series, errors='coerce')
        except:
            pass
        
        # Try Unix timestamp conversion (if numeric)
        try:
            numeric_series = pd.to_numeric(series, errors='coerce')
            if not numeric_series.isnull().all():
                # Check if values look like Unix timestamps
                sample_values = numeric_series.dropna().head(10)
                if len(sample_values) > 0:
                    # Unix timestamps are typically 10 digits (seconds) or 13 digits (milliseconds)
                    first_val = sample_values.iloc[0]
                    if 1000000000 <= first_val <= 4102444800:  # 2001 to 2100 in seconds
                        return pd.to_datetime(numeric_series, unit='s', errors='coerce')
                    elif 1000000000000 <= first_val <= 4102444800000:  # 2001 to 2100 in milliseconds
                        return pd.to_datetime(numeric_series, unit='ms', errors='coerce')
        except:
            pass
        
        # Try Excel timestamp conversion (days since 1900-01-01)
        try:
            numeric_series = pd.to_numeric(series, errors='coerce')
            if not numeric_series.isnull().all():
                sample_values = numeric_series.dropna().head(10)
                if len(sample_values) > 0:
                    first_val = sample_values.iloc[0]
                    # Excel timestamps are typically between 1 and 73050 (1900 to 2100)
                    if 1 <= first_val <= 73050:
                        # Excel epoch is 1900-01-01, but Excel incorrectly treats 1900 as a leap year
                        excel_epoch = pd.Timestamp('1899-12-30')
                        return excel_epoch + pd.to_timedelta(numeric_series, unit='D')
        except:
            pass
        
        # Try string-based conversion with common formats
        try:
            string_series = series.astype(str)
            # Common timestamp formats
            formats = [
                '%Y-%m-%d %H:%M:%S',
                '%Y-%m-%d %H:%M:%S.%f',
                '%Y-%m-%dT%H:%M:%S',
                '%Y-%m-%dT%H:%M:%S.%f',
                '%Y-%m-%dT%H:%M:%SZ',
                '%Y-%m-%dT%H:%M:%S.%fZ',
                '%Y-%m-%dT%H:%M:%S%z',
                '%Y-%m-%dT%H:%M:%S.%f%z',
                '%Y-%m-%d',
                '%m/%d/%Y',
                '%d/%m/%Y',
                '%Y/%m/%d'
            ]
            
            for fmt in formats:
                try:
                    return pd.to_datetime(string_series, format=fmt, errors='coerce')
                except:
                    continue
        except:
            pass
        
        # If all else fails, return a series of NaT
        self.logger.warning(f"Could not convert {series.name} to datetime")
        return pd.Series([pd.NaT] * len(series), index=series.index)
    
    def _prepare_optimization_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare data for optimization."""
        # Select candidate variables
        X_df = self.df[self.candidate_vars].copy()
        
        # Handle date columns
        X_df = self._process_date_columns(X_df)
        
        # Handle categorical variables
        X_encoded = pd.get_dummies(X_df, drop_first=True)
        
        # Ensure all data is numeric (safety check)
        for col in X_encoded.columns:
            if not pd.api.types.is_numeric_dtype(X_encoded[col]):
                try:
                    X_encoded[col] = pd.to_numeric(X_encoded[col], errors='coerce')
                except:
                    self.logger.warning(f"Could not convert column {col} to numeric, dropping it")
                    X_encoded = X_encoded.drop(columns=[col])
        
        # Handle missing values
        X_encoded = X_encoded.fillna(X_encoded.median())
        
        # Get treatment variable
        y = self.df[self.treatment_col].astype(int)
        
        self.logger.info(f"Prepared optimization data: {X_encoded.shape[1]} features, {len(y)} samples")
        return X_encoded.values, y.values
    
    def _calculate_auc(self, X: np.ndarray, y: np.ndarray) -> float:
        """Calculate cross-validated AUC for propensity score model."""
        try:
            # Use stratified k-fold cross-validation
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
            model = LogisticRegression(random_state=self.random_state, max_iter=1000)
            
            scores = cross_val_score(model, X, y, cv=cv, scoring='roc_auc')
            return scores.mean()
        except Exception as e:
            self.logger.warning(f"Error calculating AUC: {str(e)}")
            return 0.5
    
    def _calculate_balance_metrics(self, selected_vars: List[str]) -> Dict[str, float]:
        """Calculate balance metrics for selected variables."""
        if not selected_vars:
            return {'mean_smd': 1.0, 'max_smd': 1.0, 'balanced_vars': 0}
        
        # Get treatment groups
        treated = self.df[self.df[self.treatment_col] == 1]
        control = self.df[self.df[self.treatment_col] == 0]
        
        smds = []
        for var in selected_vars:
            if var in self.df.columns:
                treated_var = treated[var].dropna()
                control_var = control[var].dropna()
                
                if len(treated_var) > 0 and len(control_var) > 0:
                    # Handle categorical variables
                    if self.df[var].dtype == 'object' or self.df[var].dtype.name == 'category':
                        # For categorical, calculate SMD for each category
                        for category in self.df[var].unique():
                            if pd.notna(category):
                                treated_cat = (treated_var == category).astype(int)
                                control_cat = (control_var == category).astype(int)
                                
                                if treated_cat.std() > 0 and control_cat.std() > 0:
                                    smd = abs((treated_cat.mean() - control_cat.mean()) / 
                                            np.sqrt((treated_cat.var() + control_cat.var()) / 2))
                                    smds.append(smd)
                    else:
                        # For continuous variables
                        if treated_var.std() > 0 and control_var.std() > 0:
                            smd = abs((treated_var.mean() - control_var.mean()) / 
                                    np.sqrt((treated_var.var() + control_var.var()) / 2))
                            smds.append(smd)
        
        if not smds:
            return {'mean_smd': 1.0, 'max_smd': 1.0, 'balanced_vars': 0}
        
        return {
            'mean_smd': np.mean(smds),
            'max_smd': np.max(smds),
            'balanced_vars': sum(1 for smd in smds if smd < 0.1)
        }
    
    def _detect_collinearity(self, selected_vars: List[str], threshold: float = 0.8) -> List[str]:
        """Detect and remove collinear variables."""
        if len(selected_vars) < 2:
            return selected_vars
        
        # Get data for selected variables
        data = self.df[selected_vars].select_dtypes(include=[np.number])
        
        if data.empty:
            return selected_vars
        
        # Calculate correlation matrix
        corr_matrix = data.corr().abs()
        
        # Find highly correlated pairs
        high_corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                if corr_matrix.iloc[i, j] > threshold:
                    high_corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j]))
        
        # Remove one variable from each highly correlated pair
        vars_to_remove = set()
        for var1, var2 in high_corr_pairs:
            # Keep the variable with higher variance (more informative)
            if data[var1].var() > data[var2].var():
                vars_to_remove.add(var2)
            else:
                vars_to_remove.add(var1)
        
        # Return variables without collinear ones
        return [var for var in selected_vars if var not in vars_to_remove]
    
    def _score_variable_importance(self, var: str) -> float:
        """Score variable importance based on clinical relevance and data quality."""
        score = 0.0
        
        # Clinical relevance scoring
        clinical_keywords = {
            'age': 3.0, 'sex': 2.0, 'disease': 3.0, 'las': 3.0, 'cas': 3.0,
            'blood': 2.0, 'diabetes': 2.0, 'hypertension': 2.0, 'renal': 2.0,
            'bmi': 2.0, 'body': 2.0, 'weight': 1.5, 'height': 1.5
        }
        
        var_lower = var.lower()
        for keyword, points in clinical_keywords.items():
            if keyword in var_lower:
                score += points
                break
        
        # Data quality scoring
        if self.df[var].isnull().sum() / len(self.df) < 0.05:
            score += 1.0  # Low missing data
        elif self.df[var].isnull().sum() / len(self.df) < 0.1:
            score += 0.5  # Moderate missing data
        
        # Variability scoring
        if self.df[var].nunique() > 5:
            score += 1.0  # Good variability
        
        return score
    
    def forward_stepwise_selection(self, max_vars: int = 10, min_auc_improvement: float = 0.01) -> List[str]:
        """
        Perform forward stepwise selection for propensity score variables.
        
        Args:
            max_vars: Maximum number of variables to select
            min_auc_improvement: Minimum AUC improvement to add a variable
            
        Returns:
            List of selected variable names
        """
        self.logger.info("Starting forward stepwise selection...")
        
        selected_vars = []
        remaining_vars = self.candidate_vars.copy()
        best_auc = 0.5
        
        while len(selected_vars) < max_vars and remaining_vars:
            best_var = None
            best_new_auc = best_auc
            
            for var in remaining_vars:
                # Test adding this variable
                test_vars = selected_vars + [var]
                
                # Get data for test variables
                test_data = self.df[test_vars].copy()
                test_encoded = pd.get_dummies(test_data, drop_first=True)
                test_encoded = test_encoded.fillna(test_encoded.median())
                
                # Calculate AUC
                test_auc = self._calculate_auc(test_encoded.values, self.y)
                
                if test_auc > best_new_auc + min_auc_improvement:
                    best_new_auc = test_auc
                    best_var = var
            
            if best_var is None:
                break  # No improvement found
            
            selected_vars.append(best_var)
            remaining_vars.remove(best_var)
            best_auc = best_new_auc
            
            self.logger.info(f"Added {best_var}, AUC: {best_auc:.3f}")
        
        # Remove collinear variables
        selected_vars = self._detect_collinearity(selected_vars)
        
        self.logger.info(f"Forward selection completed: {len(selected_vars)} variables selected")
        return selected_vars
    
    def backward_stepwise_selection(self, min_auc_drop: float = 0.01) -> List[str]:
        """
        Perform backward stepwise selection for propensity score variables.
        
        Args:
            min_auc_drop: Maximum AUC drop allowed when removing a variable
            
        Returns:
            List of selected variable names
        """
        self.logger.info("Starting backward stepwise selection...")
        
        # Start with all candidate variables
        selected_vars = self.candidate_vars.copy()
        
        # Calculate baseline AUC
        baseline_data = self.df[selected_vars].copy()
        baseline_encoded = pd.get_dummies(baseline_data, drop_first=True)
        baseline_encoded = baseline_encoded.fillna(baseline_encoded.median())
        baseline_auc = self._calculate_auc(baseline_encoded.values, self.y)
        
        improved = True
        while improved and len(selected_vars) > 1:
            improved = False
            best_auc = baseline_auc
            var_to_remove = None
            
            for var in selected_vars:
                # Test removing this variable
                test_vars = [v for v in selected_vars if v != var]
                
                if not test_vars:
                    continue
                
                test_data = self.df[test_vars].copy()
                test_encoded = pd.get_dummies(test_data, drop_first=True)
                test_encoded = test_encoded.fillna(test_encoded.median())
                
                test_auc = self._calculate_auc(test_encoded.values, self.y)
                
                if test_auc >= baseline_auc - min_auc_drop and test_auc > best_auc:
                    best_auc = test_auc
                    var_to_remove = var
                    improved = True
            
            if var_to_remove:
                selected_vars.remove(var_to_remove)
                baseline_auc = best_auc
                self.logger.info(f"Removed {var_to_remove}, AUC: {baseline_auc:.3f}")
        
        # Remove collinear variables
        selected_vars = self._detect_collinearity(selected_vars)
        
        self.logger.info(f"Backward selection completed: {len(selected_vars)} variables selected")
        return selected_vars
    
    def balance_optimized_selection(self, max_vars: int = 10, balance_weight: float = 0.5) -> List[str]:
        """
        Optimize variable selection based on both AUC and balance.
        
        Args:
            max_vars: Maximum number of variables to select
            balance_weight: Weight for balance vs AUC (0.5 = equal weight)
            
        Returns:
            List of selected variable names
        """
        self.logger.info("Starting balance-optimized selection...")
        
        # Score all variables
        var_scores = {}
        for var in self.candidate_vars:
            # Calculate individual AUC contribution
            test_data = self.df[[var]].copy()
            test_encoded = pd.get_dummies(test_data, drop_first=True)
            test_encoded = test_encoded.fillna(test_encoded.median())
            
            auc_score = self._calculate_auc(test_encoded.values, self.y)
            
            # Calculate balance score
            balance_metrics = self._calculate_balance_metrics([var])
            balance_score = 1.0 - balance_metrics['mean_smd']  # Higher is better
            
            # Calculate clinical relevance score
            clinical_score = self._score_variable_importance(var)
            
            # Combined score
            combined_score = (balance_weight * balance_score + 
                            (1 - balance_weight) * auc_score + 
                            0.1 * clinical_score / 5.0)  # Normalize clinical score
            
            var_scores[var] = {
                'combined_score': combined_score,
                'auc_score': auc_score,
                'balance_score': balance_score,
                'clinical_score': clinical_score
            }
        
        # Sort by combined score
        sorted_vars = sorted(var_scores.items(), key=lambda x: x[1]['combined_score'], reverse=True)
        
        # Select top variables
        selected_vars = [var for var, _ in sorted_vars[:max_vars]]
        
        # Remove collinear variables
        selected_vars = self._detect_collinearity(selected_vars)
        
        self.logger.info(f"Balance-optimized selection completed: {len(selected_vars)} variables selected")
        return selected_vars
    
    def optimize_propensity_variables(self, method: str = 'auto', **kwargs) -> Dict[str, Any]:
        """
        Optimize propensity score variable selection using specified method.
        
        Args:
            method: Optimization method ('forward', 'backward', 'balance', 'auto')
            **kwargs: Additional arguments for specific methods
            
        Returns:
            Dictionary with optimization results
        """
        self.logger.info(f"Starting propensity variable optimization using method: {method}")
        
        if method == 'forward':
            selected_vars = self.forward_stepwise_selection(**kwargs)
        elif method == 'backward':
            selected_vars = self.backward_stepwise_selection(**kwargs)
        elif method == 'balance':
            selected_vars = self.balance_optimized_selection(**kwargs)
        elif method == 'auto':
            # Try all methods and pick the best
            forward_vars = self.forward_stepwise_selection(**kwargs)
            backward_vars = self.backward_stepwise_selection(**kwargs)
            balance_vars = self.balance_optimized_selection(**kwargs)
            
            # Evaluate each method
            methods_results = []
            for method_name, vars_list in [('forward', forward_vars), ('backward', backward_vars), ('balance', balance_vars)]:
                if vars_list:
                    # Calculate final metrics
                    test_data = self.df[vars_list].copy()
                    test_encoded = pd.get_dummies(test_data, drop_first=True)
                    test_encoded = test_encoded.fillna(test_encoded.median())
                    
                    auc = self._calculate_auc(test_encoded.values, self.y)
                    balance_metrics = self._calculate_balance_metrics(vars_list)
                    
                    methods_results.append({
                        'method': method_name,
                        'variables': vars_list,
                        'auc': auc,
                        'balance_metrics': balance_metrics,
                        'score': auc * 0.7 + (1 - balance_metrics['mean_smd']) * 0.3
                    })
            
            # Select best method
            best_method = max(methods_results, key=lambda x: x['score'])
            selected_vars = best_method['variables']
            self.logger.info(f"Auto-selection chose {best_method['method']} method")
        else:
            raise ValueError(f"Unknown optimization method: {method}")
        
        # Calculate final metrics
        if selected_vars:
            final_data = self.df[selected_vars].copy()
            final_encoded = pd.get_dummies(final_data, drop_first=True)
            final_encoded = final_encoded.fillna(final_encoded.median())
            
            final_auc = self._calculate_auc(final_encoded.values, self.y)
            final_balance = self._calculate_balance_metrics(selected_vars)
        else:
            final_auc = 0.5
            final_balance = {'mean_smd': 1.0, 'max_smd': 1.0, 'balanced_vars': 0}
        
        # Store results
        self.optimization_results = {
            'selected_variables': selected_vars,
            'method_used': method,
            'final_auc': final_auc,
            'balance_metrics': final_balance,
            'n_variables': len(selected_vars),
            'candidate_variables': self.candidate_vars
        }
        
        self.logger.info(f"Optimization completed: {len(selected_vars)} variables selected, AUC: {final_auc:.3f}")
        return self.optimization_results
    
    def save_optimization_results(self, output_file: str) -> None:
        """Save optimization results to TSV file."""
        if not self.optimization_results:
            self.logger.warning("No optimization results to save")
            return
        
        # Create results DataFrame
        results_data = []
        selected_vars = set(self.optimization_results['selected_variables'])
        
        for var in self.candidate_vars:
            results_data.append({
                'variable_name': var,
                'include': 'True' if var in selected_vars else 'False',
                'category': 'Optimized' if var in selected_vars else 'Excluded',
                'description': f"Optimized variable selection result for {var}",
                'clinical_relevance_score': self._score_variable_importance(var)
            })
        
        results_df = pd.DataFrame(results_data)
        results_df.to_csv(output_file, sep='\t', index=False)
        
        self.logger.info(f"Optimization results saved to: {output_file}")
    
    def get_optimization_summary(self) -> Dict[str, Any]:
        """Get summary of optimization results."""
        if not self.optimization_results:
            return {}
        
        return {
            'method': self.optimization_results['method_used'],
            'selected_variables': self.optimization_results['selected_variables'],
            'n_variables': self.optimization_results['n_variables'],
            'auc': self.optimization_results['final_auc'],
            'mean_smd': self.optimization_results['balance_metrics']['mean_smd'],
            'max_smd': self.optimization_results['balance_metrics']['max_smd'],
            'balanced_variables': self.optimization_results['balance_metrics']['balanced_vars']
        }
