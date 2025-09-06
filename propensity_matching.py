"""
Propensity Score Matching Module for Lung Transplant Analysis

Implements the four propensity score matching strategies described in the methodology:
1. Inverse Probability of Treatment Weighting (IPW)
2. Nearest-Neighbor Matching (1:1 and 1:2)
3. Optimal 1:1 Matching (Hungarian algorithm)
4. Coarsened Exact Matching (CEM)
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import NearestNeighbors
from scipy.optimize import linear_sum_assignment
from scipy import stats
import warnings
from typing import Dict, List, Optional, Tuple, Any
import logging

class PropensityMatcher:
    """
    Implements propensity score matching strategies for lung transplant analysis.
    
    Features:
    - Propensity score estimation using logistic regression
    - Multiple matching strategies (IPW, NN, Optimal, CEM)
    - Covariate balance assessment using standardized mean differences
    - Model validation with AUC
    """
    
    def __init__(self, df: pd.DataFrame, treatment_col: str, outcome_col: str,
                 random_state: int = 42, propensity_vars: Optional[List[str]] = None):
        """
        Initialize PropensityMatcher.
        
        Args:
            df: Preprocessed DataFrame
            treatment_col: Column name for treatment (ECMO BBT)
            outcome_col: Column name for outcome (BLAD)
            random_state: Random state for reproducibility
            propensity_vars: List of specific columns to use for propensity score model (optional)
        """
        self.df = df.copy()
        self.treatment_col = treatment_col
        self.outcome_col = outcome_col
        self.random_state = random_state
        
        # Set random seed
        np.random.seed(random_state)
        
        # Configure logging
        self.logger = logging.getLogger(__name__)
        
        # Identify baseline variables for propensity score model
        if propensity_vars is not None:
            # Use provided variables, but validate they exist in the dataset
            self.baseline_vars = [var for var in propensity_vars if var in self.df.columns]
            missing_vars = [var for var in propensity_vars if var not in self.df.columns]
            if missing_vars:
                self.logger.warning(f"Warning: The following propensity variables were not found in the dataset: {missing_vars}")
        else:
            # Auto-detect baseline variables
            self.baseline_vars = self._identify_baseline_variables()
        
        # Prepare data for propensity score estimation
        self.X, self.y = self._prepare_propensity_data()
        
        # Store propensity scores
        self.propensity_scores = None
        self.propensity_model = None
        
    def _identify_baseline_variables(self) -> List[str]:
        """Identify baseline variables for propensity score modeling."""
        exclude_cols = [self.treatment_col, self.outcome_col, 'survival_time', 'event']
        
        baseline_vars = []
        for col in self.df.columns:
            if col not in exclude_cols and self._is_suitable_for_propensity(col):
                baseline_vars.append(col)
        
        self.logger.info(f"Identified {len(baseline_vars)} baseline variables for propensity score")
        return baseline_vars
    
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
        
        # Skip if it's a date-derived feature with too many unique values (might cause indexing issues)
        if any(keyword in col.lower() for keyword in ['_year', '_month', '_day', '_weekday']):
            if self.df[col].nunique() > 50:  # Too many categories for categorical analysis
                return False
        
        return True
    
    def _process_date_columns(self, X_df: pd.DataFrame) -> pd.DataFrame:
        """
        Process date columns to extract meaningful numeric features.
        
        Args:
            X_df: DataFrame with baseline variables
            
        Returns:
            DataFrame with date columns converted to numeric features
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
                        # Age at date (years from date to a reference point)
                        # Use transplant date as reference if available, otherwise use current date
                        if 'transplant' in col.lower() or 'surgery' in col.lower():
                            # For transplant-related dates, calculate age at transplant
                            if 'age_at_transplant' in processed_df.columns:
                                # Use age at transplant to estimate birth year
                                reference_date = pd.Timestamp('2020-01-01')  # Reference year
                                birth_year = reference_date.year - processed_df['age_at_transplant']
                                birth_date = pd.to_datetime(birth_year, format='%Y')
                                age_at_date = (date_series - birth_date).dt.days / 365.25
                                processed_df[f'{col}_age_at_date'] = age_at_date
                            else:
                                # Calculate years from date to reference
                                reference_date = pd.Timestamp('2020-01-01')
                                years_from_reference = (reference_date - date_series).dt.days / 365.25
                                processed_df[f'{col}_years_from_reference'] = years_from_reference
                        else:
                            # For other dates, calculate years from date to reference
                            reference_date = pd.Timestamp('2020-01-01')
                            years_from_reference = (reference_date - date_series).dt.days / 365.25
                            processed_df[f'{col}_years_from_reference'] = years_from_reference
                        
                        # Extract additional date features
                        processed_df[f'{col}_year'] = date_series.dt.year
                        processed_df[f'{col}_month'] = date_series.dt.month
                        processed_df[f'{col}_day_of_year'] = date_series.dt.dayofyear
                        processed_df[f'{col}_weekday'] = date_series.dt.weekday
                        
                        # For transplant-related dates, calculate time intervals
                        if 'transplant' in col.lower() or 'surgery' in col.lower():
                            # Calculate time from this date to transplant (if transplant date exists)
                            transplant_date_cols = [c for c in processed_df.columns 
                                                  if 'transplant' in c.lower() and c != col]
                            if transplant_date_cols:
                                transplant_date = pd.to_datetime(processed_df[transplant_date_cols[0]], errors='coerce')
                                if not transplant_date.isnull().all():
                                    time_to_transplant = (transplant_date - date_series).dt.days / 365.25
                                    processed_df[f'{col}_years_to_transplant'] = time_to_transplant
                        
                        # Ensure all date-derived features are numeric
                        date_feature_cols = [f'{col}_age_at_date', f'{col}_years_from_reference', 
                                           f'{col}_year', f'{col}_month', f'{col}_day_of_year', 
                                           f'{col}_weekday', f'{col}_years_to_transplant']
                        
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
        
        Args:
            series: Pandas Series to check
            
        Returns:
            True if the series appears to contain dates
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
        
        # Check if values look like dates or timestamps (basic heuristics)
        non_null_values = series.dropna().astype(str)
        if len(non_null_values) > 0:
            # Check if values contain date/timestamp-like patterns
            date_patterns = ['/', '-', ':', 'T', 'Z', '+', ' ']
            first_value = str(non_null_values.iloc[0])
            if any(pattern in first_value for pattern in date_patterns):
                try:
                    pd.to_datetime(non_null_values.head(5), errors='raise')
                    return True
                except:
                    pass
            
            # Check for Unix timestamp patterns (numeric strings that could be timestamps)
            if first_value.replace('.', '').replace('-', '').isdigit():
                try:
                    # Try to convert as Unix timestamp (seconds since epoch)
                    test_values = non_null_values.head(3)
                    for val in test_values:
                        # Check if it's a reasonable timestamp (between 1970 and 2100)
                        timestamp = float(val)
                        if 0 <= timestamp <= 4102444800:  # 1970 to 2100
                            pd.to_datetime(timestamp, unit='s')
                            return True
                except:
                    pass
        
        return False
    
    def _convert_to_datetime(self, series: pd.Series) -> pd.Series:
        """
        Convert a series to datetime, trying multiple formats.
        
        Args:
            series: Pandas Series to convert
            
        Returns:
            Pandas Series with datetime values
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
    
    def _prepare_propensity_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare data for propensity score estimation."""
        # Select baseline variables
        X_df = self.df[self.baseline_vars].copy()
        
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
        
        # Handle missing values (should be minimal after preprocessing)
        X_encoded = X_encoded.fillna(X_encoded.median())
        
        # Get treatment variable
        y = self.df[self.treatment_col].astype(int)
        
        # Diagnostic information
        self.logger.info(f"Prepared propensity data: {X_encoded.shape[1]} features, {len(y)} samples")
        self.logger.info(f"Baseline variables used: {self.baseline_vars}")
        
        # Check for constant or near-constant features
        for col in X_encoded.columns:
            unique_vals = X_encoded[col].nunique()
            if unique_vals <= 2:
                self.logger.warning(f"Feature '{col}' has only {unique_vals} unique values")
        
        return X_encoded.values, y.values
    
    def estimate_propensity_scores(self) -> np.ndarray:
        """
        Estimate propensity scores using logistic regression.
        
        Returns:
            Array of propensity scores
        """
        # Diagnostic information
        self.logger.info(f"Propensity model input shape: {self.X.shape}")
        self.logger.info(f"Treatment distribution: {np.bincount(self.y)}")
        
        # Check for perfect separation
        unique_scores = set()
        for i in range(self.X.shape[1]):
            unique_vals = len(np.unique(self.X[:, i]))
            self.logger.info(f"Feature {i}: {unique_vals} unique values")
            if unique_vals <= 2:
                self.logger.warning(f"Feature {i} has only {unique_vals} unique values - may cause perfect separation")
        
        # Fit logistic regression model
        self.propensity_model = LogisticRegression(
            random_state=self.random_state,
            max_iter=1000
        )
        
        self.propensity_model.fit(self.X, self.y)
        
        # Calculate propensity scores
        self.propensity_scores = self.propensity_model.predict_proba(self.X)[:, 1]
        
        # Diagnostic information about propensity scores
        unique_ps = len(np.unique(self.propensity_scores))
        self.logger.info(f"Number of unique propensity scores: {unique_ps}")
        self.logger.info(f"Propensity score range: {self.propensity_scores.min():.3f} - {self.propensity_scores.max():.3f}")
        
        # Calculate AUC for model validation
        auc = roc_auc_score(self.y, self.propensity_scores)
        self.logger.info(f"Propensity score model AUC: {auc:.3f}")
        
        if unique_ps <= 5:
            self.logger.warning(f"Only {unique_ps} unique propensity scores detected - this suggests perfect separation or limited covariate variation")
        
        # Add propensity scores to dataframe
        self.df['propensity_score'] = self.propensity_scores
        
        return self.propensity_scores
    
    def calculate_standardized_mean_differences(self, matched_df: pd.DataFrame) -> Dict[str, float]:
        """
        Calculate standardized mean differences for covariate balance assessment.
        
        Args:
            matched_df: DataFrame with matched samples
            
        Returns:
            Dictionary of SMDs for each variable
        """
        smds = {}
        
        for var in self.baseline_vars:
            if var in matched_df.columns:
                # Get treatment and control groups
                treated = matched_df[matched_df[self.treatment_col] == 1][var]
                control = matched_df[matched_df[self.treatment_col] == 0][var]
                
                # Skip if either group is empty
                if len(treated) == 0 or len(control) == 0:
                    continue
                
                # Handle categorical variables
                if matched_df[var].dtype == 'object' or matched_df[var].dtype.name == 'category':
                    # For categorical variables, calculate SMD for each category
                    try:
                        for category in matched_df[var].unique():
                            if pd.notna(category):
                                treated_cat = (treated == category).astype(int)
                                control_cat = (control == category).astype(int)
                                
                                # Ensure we're working with numeric data
                                treated_cat_numeric = pd.to_numeric(treated_cat, errors='coerce')
                                control_cat_numeric = pd.to_numeric(control_cat, errors='coerce')
                                
                                if (treated_cat_numeric.std() > 0 and control_cat_numeric.std() > 0 and
                                    not treated_cat_numeric.isnull().all() and not control_cat_numeric.isnull().all()):
                                    smd = (treated_cat_numeric.mean() - control_cat_numeric.mean()) / np.sqrt(
                                        (treated_cat_numeric.var() + control_cat_numeric.var()) / 2
                                    )
                                    smds[f"{var}_{category}"] = abs(smd)
                    except Exception as e:
                        self.logger.warning(f"Could not calculate SMD for categorical variable {var}: {str(e)}")
                        continue
                else:
                    # For continuous variables
                    # Ensure we're working with numeric data
                    try:
                        treated_numeric = pd.to_numeric(treated, errors='coerce')
                        control_numeric = pd.to_numeric(control, errors='coerce')
                        
                        if (treated_numeric.std() > 0 and control_numeric.std() > 0 and 
                            not treated_numeric.isnull().all() and not control_numeric.isnull().all()):
                            smd = (treated_numeric.mean() - control_numeric.mean()) / np.sqrt(
                                (treated_numeric.var() + control_numeric.var()) / 2
                            )
                            smds[var] = abs(smd)
                    except Exception as e:
                        self.logger.warning(f"Could not calculate SMD for {var}: {str(e)}")
                        continue
        
        return smds
    
    def inverse_probability_weighting(self) -> pd.DataFrame:
        """
        Perform Inverse Probability of Treatment Weighting (IPW).
        
        Returns:
            DataFrame with IPW weights
        """
        if self.propensity_scores is None:
            self.estimate_propensity_scores()
        
        # Calculate stabilized weights
        # P(T=1) is the overall probability of treatment
        p_treated = self.df[self.treatment_col].mean()
        
        # Calculate weights
        weights = np.where(
            self.df[self.treatment_col] == 1,
            p_treated / self.propensity_scores,
            (1 - p_treated) / (1 - self.propensity_scores)
        )
        
        # Add weights to dataframe
        df_weighted = self.df.copy()
        df_weighted['ipw_weight'] = weights
        
        # Calculate effective sample size
        effective_n = (weights.sum())**2 / (weights**2).sum()
        self.logger.info(f"IPW effective sample size: {effective_n:.1f}")
        
        return df_weighted
    
    def nearest_neighbor_matching(self, ratio: int = 1, caliper: float = 0.2) -> Optional[pd.DataFrame]:
        """
        Perform nearest neighbor matching.
        
        Args:
            ratio: Matching ratio (1:1 or 1:2)
            caliper: Caliper width as fraction of propensity score std
            
        Returns:
            Matched DataFrame or None if no matches found
        """
        if self.propensity_scores is None:
            self.estimate_propensity_scores()
        
        # Calculate caliper
        ps_std = np.std(self.propensity_scores)
        caliper_width = caliper * ps_std
        
        # Get treatment and control groups
        treated_mask = self.df[self.treatment_col] == 1
        control_mask = self.df[self.treatment_col] == 0
        
        treated_ps = self.propensity_scores[treated_mask]
        control_ps = self.propensity_scores[control_mask]
        
        # Get the actual DataFrame indices for later use
        treated_idx = self.df[treated_mask].index
        control_idx = self.df[control_mask].index
        
        # Perform matching
        matched_pairs = []
        used_controls = set()
        
        for i, treated_ps_val in enumerate(treated_ps):
            # Find controls within caliper
            distances = np.abs(control_ps - treated_ps_val)
            within_caliper = distances <= caliper_width
            
            # Get available controls
            available_controls = [j for j, within in enumerate(within_caliper) 
                                if within and control_idx[j] not in used_controls]
            
            if len(available_controls) >= ratio:
                # Select closest controls
                control_distances = distances[available_controls]
                selected_controls = np.argsort(control_distances)[:ratio]
                
                # Add matched pair
                matched_pairs.append({
                    'treated': treated_idx[i],
                    'controls': [control_idx[available_controls[j]] for j in selected_controls]
                })
                
                # Mark controls as used
                for j in selected_controls:
                    used_controls.add(control_idx[available_controls[j]])
        
        if not matched_pairs:
            self.logger.warning(f"No matches found for {ratio}:1 matching with caliper {caliper}")
            return None
        
        # Create matched dataset
        matched_indices = []
        for pair in matched_pairs:
            matched_indices.append(pair['treated'])
            matched_indices.extend(pair['controls'])
        
        matched_df = self.df.loc[matched_indices].copy()
        
        self.logger.info(f"Nearest neighbor {ratio}:1 matching: {len(matched_pairs)} pairs")
        
        return matched_df
    
    def optimal_matching(self) -> Optional[pd.DataFrame]:
        """
        Perform optimal 1:1 matching using Hungarian algorithm.
        
        Returns:
            Matched DataFrame or None if no matches found
        """
        if self.propensity_scores is None:
            self.estimate_propensity_scores()
        
        # Get treatment and control groups
        treated_mask = self.df[self.treatment_col] == 1
        control_mask = self.df[self.treatment_col] == 0
        
        treated_ps = self.propensity_scores[treated_mask]
        control_ps = self.propensity_scores[control_mask]
        
        # Get the actual DataFrame indices for later use
        treated_idx = self.df[treated_mask].index
        control_idx = self.df[control_mask].index
        
        # Create distance matrix
        distance_matrix = np.abs(treated_ps[:, np.newaxis] - control_ps[np.newaxis, :])
        
        # Apply Hungarian algorithm
        treated_indices, control_indices = linear_sum_assignment(distance_matrix)
        
        # Create matched dataset
        matched_indices = []
        for t_idx, c_idx in zip(treated_indices, control_indices):
            matched_indices.append(treated_idx[t_idx])
            matched_indices.append(control_idx[c_idx])
        
        matched_df = self.df.loc[matched_indices].copy()
        
        self.logger.info(f"Optimal matching: {len(treated_indices)} pairs")
        
        return matched_df
    
    def coarsened_exact_matching(self) -> Optional[pd.DataFrame]:
        """
        Perform Coarsened Exact Matching (CEM) on clinically relevant strata.
        
        Returns:
            Matched DataFrame or None if no matches found
        """
        # Define coarsening rules for key variables
        coarsening_rules = {}
        
        # Age categories
        if 'age_at_transplant' in self.df.columns:
            coarsening_rules['age_category'] = pd.cut(
                self.df['age_at_transplant'],
                bins=[0, 50, 65, 100],
                labels=['<50', '50-65', '>65']
            )
        
        # LAS/CAS quintiles
        for score_col in ['las_at_transplant', 'cas_at_transplant']:
            if score_col in self.df.columns:
                quintile_col = f"{score_col}_quintile"
                coarsening_rules[quintile_col] = pd.qcut(
                    self.df[score_col], 
                    q=5, 
                    labels=['Q1', 'Q2', 'Q3', 'Q4', 'Q5'],
                    duplicates='drop'
                )
        
        # Sex (already categorical)
        if 'sex' in self.df.columns:
            coarsening_rules['sex'] = self.df['sex']
        
        if not coarsening_rules:
            self.logger.warning("No suitable variables for CEM coarsening")
            return None
        
        # Create strata
        strata_df = pd.DataFrame(coarsening_rules)
        strata_df['treatment'] = self.df[self.treatment_col]
        
        # Find exact matches
        matched_indices = []
        for stratum, group in strata_df.groupby(list(coarsening_rules.keys())):
            treated_in_stratum = group[group['treatment'] == 1].index
            control_in_stratum = group[group['treatment'] == 0].index
            
            # Match all available pairs in this stratum
            min_count = min(len(treated_in_stratum), len(control_in_stratum))
            if min_count > 0:
                matched_indices.extend(treated_in_stratum[:min_count])
                matched_indices.extend(control_in_stratum[:min_count])
        
        if not matched_indices:
            self.logger.warning("No exact matches found in CEM")
            return None
        
        matched_df = self.df.loc[matched_indices].copy()
        
        self.logger.info(f"CEM matching: {len(matched_indices)//2} pairs")
        
        return matched_df
    
    def perform_all_matching_strategies(self) -> Dict[str, Optional[pd.DataFrame]]:
        """
        Perform all four matching strategies.
        
        Returns:
            Dictionary with results from each matching strategy
        """
        results = {}
        
        # IPW
        self.logger.info("Performing IPW...")
        results['ipw'] = self.inverse_probability_weighting()
        
        # Nearest Neighbor 1:1
        self.logger.info("Performing 1:1 nearest neighbor matching...")
        results['nn_1_1'] = self.nearest_neighbor_matching(ratio=1, caliper=0.1)
        
        # Nearest Neighbor 1:2
        self.logger.info("Performing 1:2 nearest neighbor matching...")
        results['nn_1_2'] = self.nearest_neighbor_matching(ratio=2, caliper=0.2)
        
        # Optimal matching
        self.logger.info("Performing optimal matching...")
        results['optimal'] = self.optimal_matching()
        
        # CEM
        self.logger.info("Performing CEM...")
        results['cem'] = self.coarsened_exact_matching()
        
        # Calculate balance metrics for each strategy
        for strategy, matched_df in results.items():
            if matched_df is not None and strategy != 'ipw':
                smds = self.calculate_standardized_mean_differences(matched_df)
                balanced_vars = sum(1 for smd in smds.values() if smd < 0.1)
                total_vars = len(smds)
                self.logger.info(f"{strategy}: {balanced_vars}/{total_vars} variables balanced (SMD<0.1)")
        
        return results
    
    def get_propensity_model_summary(self) -> Dict[str, Any]:
        """
        Get summary of propensity score model.
        
        Returns:
            Dictionary with model summary information
        """
        if self.propensity_model is None:
            self.estimate_propensity_scores()
        
        # Get feature names
        feature_names = [f"feature_{i}" for i in range(self.X.shape[1])]
        
        # Get coefficients
        coefficients = self.propensity_model.coef_[0]
        
        # Calculate AUC
        auc = roc_auc_score(self.y, self.propensity_scores)
        
        # Get propensity score distribution
        ps_stats = {
            'mean': np.mean(self.propensity_scores),
            'std': np.std(self.propensity_scores),
            'min': np.min(self.propensity_scores),
            'max': np.max(self.propensity_scores),
            'median': np.median(self.propensity_scores)
        }
        
        return {
            'auc': auc,
            'n_features': len(feature_names),
            'coefficients': dict(zip(feature_names, coefficients)),
            'propensity_score_stats': ps_stats,
            'baseline_variables': self.baseline_vars
        }
