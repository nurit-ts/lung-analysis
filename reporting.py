"""
Reporting Module for Lung Transplant Analysis

Generates comprehensive reports, visualizations, and summary tables
for the lung transplantation analysis pipeline.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
from typing import Dict, List, Optional, Any
import logging
from datetime import datetime
from lifelines import NelsonAalenFitter

# Set plotting style
plt.style.use('default')
sns.set_palette("husl")

class ReportGenerator:
    """
    Generates comprehensive reports and visualizations for lung transplant analysis.
    
    Features:
    - Summary tables and statistics
    - Propensity score visualizations
    - Survival curve plots
    - Statistical test results
    - Comprehensive HTML/PDF reports
    """
    
    def __init__(self, output_dir: Path, df: pd.DataFrame, propensity_results: Dict,
                 survival_results: Dict, statistical_results: Dict, 
                 ecmo_column: str, outcome_column: str, 
                 survival_time: str = 'survival_time', event_column: str = 'event'):
        """
        Initialize ReportGenerator.
        
        Args:
            output_dir: Directory to save reports
            df: Original DataFrame
            propensity_results: Results from propensity matching
            survival_results: Results from survival analysis
            statistical_results: Results from statistical testing
            ecmo_column: Column name for ECMO BBT
            outcome_column: Column name for outcome
            survival_time: Column name for survival time
            event_column: Column name for event indicator
        """
        self.output_dir = Path(output_dir)
        self.df = df
        self.propensity_results = propensity_results
        self.survival_results = survival_results
        self.statistical_results = statistical_results
        self.ecmo_column = ecmo_column
        self.outcome_column = outcome_column
        self.treatment_col = ecmo_column
        self.survival_time = survival_time
        self.event_column = event_column
        
        # Create output directories
        self.output_dir.mkdir(exist_ok=True)
        (self.output_dir / 'plots').mkdir(exist_ok=True)
        (self.output_dir / 'tables').mkdir(exist_ok=True)
        
        # Configure logging
        self.logger = logging.getLogger(__name__)
        
        # Set up plotting parameters
        plt.rcParams['figure.figsize'] = (12, 8)
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.titlesize'] = 12
        plt.rcParams['axes.labelsize'] = 10
        plt.rcParams['xtick.labelsize'] = 9
        plt.rcParams['ytick.labelsize'] = 9
        plt.rcParams['legend.fontsize'] = 9
    
    def create_baseline_characteristics_table(self) -> pd.DataFrame:
        """Create baseline characteristics table."""
        # Get treatment groups
        ecmo_data = self.df[self.df[self.ecmo_column] == 1]
        non_ecmo_data = self.df[self.df[self.ecmo_column] == 0]
        
        # Initialize results
        results = []
        
        # Sample sizes
        results.append({
            'Variable': 'Sample Size',
            'ECMO BBT (n={})'.format(len(ecmo_data)): len(ecmo_data),
            'Non-ECMO (n={})'.format(len(non_ecmo_data)): len(non_ecmo_data),
            'P-value': '',
            'Test': ''
        })
        
        # Continuous variables
        continuous_vars = self.statistical_results.get('unmatched', {}).get('continuous_variables', {})
        for var, result in continuous_vars.items():
            if 'error' not in result:
                results.append({
                    'Variable': var.replace('_', ' ').title(),
                    'ECMO BBT (n={})'.format(len(ecmo_data)): f"{result['group1_mean']:.2f} ± {result['group1_std']:.2f}",
                    'Non-ECMO (n={})'.format(len(non_ecmo_data)): f"{result['group2_mean']:.2f} ± {result['group2_std']:.2f}",
                    'P-value': f"{result['p_value']:.3f}" if result['p_value'] < 0.001 else f"{result['p_value']:.3f}",
                    'Test': result['test_name']
                })
        
        # Categorical variables
        categorical_vars = self.statistical_results.get('unmatched', {}).get('categorical_variables', {})
        for var, result in categorical_vars.items():
            if 'error' not in result:
                # Get proportions for each category
                ecmo_props = result.get('group1_proportions', {})
                non_ecmo_props = result.get('group2_proportions', {})
                
                for category in set(list(ecmo_props.keys()) + list(non_ecmo_props.keys())):
                    ecmo_prop = ecmo_props.get(category, 0)
                    non_ecmo_prop = non_ecmo_props.get(category, 0)
                    
                    results.append({
                        'Variable': f"{var.replace('_', ' ').title()} - {category}",
                        'ECMO BBT (n={})'.format(len(ecmo_data)): f"{ecmo_prop:.1%}",
                        'Non-ECMO (n={})'.format(len(non_ecmo_data)): f"{non_ecmo_prop:.1%}",
                        'P-value': f"{result['p_value']:.3f}" if result['p_value'] < 0.001 else f"{result['p_value']:.3f}",
                        'Test': result['test_name']
                    })
        
        # Outcome comparison
        outcome_comp = self.statistical_results.get('unmatched', {}).get('outcome_comparison', {})
        if outcome_comp:
            results.append({
                'Variable': 'BLAD (Primary Outcome)',
                'ECMO BBT (n={})'.format(len(ecmo_data)): f"{outcome_comp.get('ecmo_rate', 0):.1%}",
                'Non-ECMO (n={})'.format(len(non_ecmo_data)): f"{outcome_comp.get('non_ecmo_rate', 0):.1%}",
                'P-value': '',
                'Test': ''
            })
            
            results.append({
                'Variable': 'Risk Difference',
                'ECMO BBT (n={})'.format(len(ecmo_data)): f"{outcome_comp.get('risk_difference', 0):.3f}",
                'Non-ECMO (n={})'.format(len(non_ecmo_data)): '',
                'P-value': '',
                'Test': ''
            })
            
            results.append({
                'Variable': 'Odds Ratio (95% CI)',
                'ECMO BBT (n={})'.format(len(ecmo_data)): f"{outcome_comp.get('odds_ratio', 0):.2f}",
                'Non-ECMO (n={})'.format(len(non_ecmo_data)): f"({outcome_comp.get('odds_ratio_ci_lower', 0):.2f}-{outcome_comp.get('odds_ratio_ci_upper', 0):.2f})",
                'P-value': '',
                'Test': ''
            })
        
        return pd.DataFrame(results)
    
    def create_propensity_score_plots(self) -> None:
        """Create propensity score distribution plots."""
        if 'ipw' not in self.propensity_results:
            return
        
        ipw_data = self.propensity_results['ipw']
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Plot 1: Propensity score distribution
        ax1 = axes[0, 0]
        ecmo_ps = ipw_data[ipw_data[self.ecmo_column] == 1]['propensity_score']
        non_ecmo_ps = ipw_data[ipw_data[self.ecmo_column] == 0]['propensity_score']
        
        ax1.hist(non_ecmo_ps, bins=30, alpha=0.7, label='Non-ECMO', color='blue')
        ax1.hist(ecmo_ps, bins=30, alpha=0.7, label='ECMO BBT', color='red')
        ax1.set_xlabel('Propensity Score')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Propensity Score Distribution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Propensity score boxplot
        ax2 = axes[0, 1]
        ps_data = [non_ecmo_ps, ecmo_ps]
        ax2.boxplot(ps_data, labels=['Non-ECMO', 'ECMO BBT'])
        ax2.set_ylabel('Propensity Score')
        ax2.set_title('Propensity Score Distribution by Group')
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: IPW weights distribution
        ax3 = axes[1, 0]
        ecmo_weights = ipw_data[ipw_data[self.ecmo_column] == 1]['ipw_weight']
        non_ecmo_weights = ipw_data[ipw_data[self.ecmo_column] == 0]['ipw_weight']
        
        ax3.hist(non_ecmo_weights, bins=30, alpha=0.7, label='Non-ECMO', color='blue')
        ax3.hist(ecmo_weights, bins=30, alpha=0.7, label='ECMO BBT', color='red')
        ax3.set_xlabel('IPW Weight')
        ax3.set_ylabel('Frequency')
        ax3.set_title('IPW Weight Distribution')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Propensity score vs outcome
        ax4 = axes[1, 1]
        for treatment in [0, 1]:
            subset = ipw_data[ipw_data[self.ecmo_column] == treatment]
            ax4.scatter(subset['propensity_score'], subset[self.outcome_column], 
                       alpha=0.6, label='ECMO BBT' if treatment else 'Non-ECMO')
        ax4.set_xlabel('Propensity Score')
        ax4.set_ylabel('BLAD Outcome')
        ax4.set_title('Propensity Score vs Outcome')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'plots' / 'propensity_scores.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info("Propensity score plots saved")
    
    def create_survival_plots(self) -> None:
        """Create survival analysis plots."""
        if '_km_fitters' not in self.survival_results:
            return
        
        km_fitters = self.survival_results['_km_fitters']
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot 1: Survival curves
        ax1 = axes[0]
        colors = ['blue', 'red']
        for i, (group, kmf) in enumerate(km_fitters.items()):
            label = 'ECMO BBT' if group == 1 else 'Non-ECMO'
            kmf.plot_survival_function(ax=ax1, color=colors[i], label=label)
        ax1.set_title('Kaplan-Meier Survival Curves')
        ax1.set_xlabel('Time (days)')
        ax1.set_ylabel('Survival Probability')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Cumulative hazard (using Nelson-Aalen estimator)
        ax2 = axes[1]
        for i, (group, kmf) in enumerate(km_fitters.items()):
            label = 'ECMO BBT' if group == 1 else 'Non-ECMO'
            
            # Get the original data from the survival results
            if 'survival_data' in self.survival_results:
                survival_data = self.survival_results['survival_data']
                group_data = survival_data[survival_data[self.treatment_col] == group]
                
                # Create Nelson-Aalen fitter for cumulative hazard
                naf = NelsonAalenFitter()
                naf.fit(
                    durations=group_data[self.survival_time],
                    event_observed=group_data[self.event_column],
                    label=label
                )
                naf.plot_cumulative_hazard(ax=ax2, color=colors[i])
            else:
                # Fallback: just plot a simple cumulative hazard from survival function
                times = kmf.timeline_
                survival = kmf.survival_function_.iloc[:, 0]
                cumulative_hazard = -np.log(survival)
                ax2.plot(times, cumulative_hazard, color=colors[i], label=label, linewidth=2)
        
        ax2.set_title('Cumulative Hazard Curves')
        ax2.set_xlabel('Time (days)')
        ax2.set_ylabel('Cumulative Hazard')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'plots' / 'survival_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info("Survival plots saved")
    
    def create_balance_plots(self) -> None:
        """Create covariate balance plots for matched cohorts."""
        if not any(result is not None for result in self.propensity_results.values() if isinstance(result, pd.DataFrame)):
            return
        
        # Create balance plot for each matching strategy
        strategies = ['nn_1_1', 'nn_1_2', 'optimal', 'cem']
        available_strategies = [s for s in strategies if s in self.propensity_results and self.propensity_results[s] is not None]
        
        if not available_strategies:
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.flatten()
        
        for i, strategy in enumerate(available_strategies[:4]):
            if i >= len(axes):
                break
                
            matched_df = self.propensity_results[strategy]
            
            # Calculate standardized mean differences for available variables
            # Exclude treatment, outcome, and propensity score columns
            exclude_cols = [self.ecmo_column, self.outcome_column, 'propensity_score', 'survival_time', 'event']
            available_vars = [col for col in matched_df.columns 
                            if col not in exclude_cols 
                            and pd.api.types.is_numeric_dtype(matched_df[col])
                            and matched_df[col].nunique() > 1]
            
            # Limit to first 10 variables to avoid overcrowding
            available_vars = available_vars[:10]
            
            if not available_vars:
                self.logger.warning(f"No suitable variables found for covariate balance plot in {strategy}")
                continue
            
            smds = []
            var_names = []
            
            for var in available_vars:
                treated = matched_df[matched_df[self.ecmo_column] == 1][var]
                control = matched_df[matched_df[self.ecmo_column] == 0][var]
                
                if treated.std() > 0 and control.std() > 0:
                    smd = abs((treated.mean() - control.mean()) / np.sqrt((treated.var() + control.var()) / 2))
                    smds.append(smd)
                    var_names.append(var.replace('_', ' ').title())
            
            # Create balance plot
            ax = axes[i]
            y_pos = np.arange(len(var_names))
            colors = ['red' if smd > 0.1 else 'green' for smd in smds]
            
            ax.barh(y_pos, smds, color=colors, alpha=0.7)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(var_names)
            ax.set_xlabel('Standardized Mean Difference')
            ax.set_title(f'Covariate Balance - {strategy.upper()}')
            ax.axvline(x=0.1, color='red', linestyle='--', alpha=0.7, label='Balance Threshold')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for i in range(len(available_strategies), len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'plots' / 'covariate_balance.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info("Balance plots saved")
    
    def create_summary_plots(self) -> None:
        """Create summary visualization plots."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Plot 1: Sample size comparison
        ax1 = axes[0, 0]
        ecmo_count = self.df[self.ecmo_column].sum()
        non_ecmo_count = len(self.df) - ecmo_count
        
        ax1.bar(['Non-ECMO', 'ECMO BBT'], [non_ecmo_count, ecmo_count], 
                color=['blue', 'red'], alpha=0.7)
        ax1.set_ylabel('Number of Patients')
        ax1.set_title('Sample Size by Treatment Group')
        ax1.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for i, v in enumerate([non_ecmo_count, ecmo_count]):
            ax1.text(i, v + max([non_ecmo_count, ecmo_count]) * 0.01, str(v), 
                    ha='center', va='bottom')
        
        # Plot 2: Outcome rates
        ax2 = axes[0, 1]
        outcome_comp = self.statistical_results.get('unmatched', {}).get('outcome_comparison', {})
        if outcome_comp:
            ecmo_rate = outcome_comp.get('ecmo_rate', 0)
            non_ecmo_rate = outcome_comp.get('non_ecmo_rate', 0)
            
            ax2.bar(['Non-ECMO', 'ECMO BBT'], [non_ecmo_rate, ecmo_rate], 
                    color=['blue', 'red'], alpha=0.7)
            ax2.set_ylabel('BLAD Rate')
            ax2.set_title('Primary Outcome Rates')
            ax2.set_ylim(0, max([ecmo_rate, non_ecmo_rate]) * 1.2)
            ax2.grid(True, alpha=0.3)
            
            # Add value labels
            for i, v in enumerate([non_ecmo_rate, ecmo_rate]):
                ax2.text(i, v + max([ecmo_rate, non_ecmo_rate]) * 0.01, f'{v:.1%}', 
                        ha='center', va='bottom')
        
        # Plot 3: Survival summary
        ax3 = axes[1, 0]
        if 'overall' in self.survival_results:
            survival_data = self.survival_results['overall']['kaplan_meier']
            if 'logrank_test' in survival_data:
                p_value = survival_data['logrank_test']['p_value']
                ax3.text(0.5, 0.5, f'Log-rank Test\nP-value: {p_value:.3f}', 
                        ha='center', va='center', transform=ax3.transAxes,
                        fontsize=12, bbox=dict(boxstyle='round', facecolor='lightblue'))
                ax3.set_title('Survival Analysis Summary')
                ax3.axis('off')
        
        # Plot 4: Effect sizes
        ax4 = axes[1, 1]
        if outcome_comp:
            risk_diff = outcome_comp.get('risk_difference', 0)
            odds_ratio = outcome_comp.get('odds_ratio', 1)
            
            # Create forest plot style
            effects = ['Risk Difference', 'Odds Ratio']
            values = [risk_diff, odds_ratio]
            colors = ['blue', 'green']
            
            bars = ax4.barh(effects, values, color=colors, alpha=0.7)
            ax4.set_xlabel('Effect Size')
            ax4.set_title('Effect Size Summary')
            ax4.grid(True, alpha=0.3)
            
            # Add value labels
            for i, (bar, value) in enumerate(zip(bars, values)):
                ax4.text(value + (max(values) - min(values)) * 0.01, bar.get_y() + bar.get_height()/2, 
                        f'{value:.3f}', ha='left', va='center')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'plots' / 'summary_plots.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info("Summary plots saved")
    
    def generate_html_report(self) -> None:
        """Generate comprehensive HTML report."""
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Lung Transplant Analysis Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; }}
                h1 {{ color: #2c3e50; }}
                h2 {{ color: #34495e; border-bottom: 2px solid #3498db; }}
                h3 {{ color: #7f8c8d; }}
                table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
                .summary-box {{ background-color: #ecf0f1; padding: 15px; border-radius: 5px; margin: 20px 0; }}
                .significant {{ color: #e74c3c; font-weight: bold; }}
                .not-significant {{ color: #27ae60; }}
                img {{ max-width: 100%; height: auto; margin: 20px 0; }}
            </style>
        </head>
        <body>
            <h1>Lung Transplant Analysis Report</h1>
            <p><strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            
            <div class="summary-box">
                <h2>Executive Summary</h2>
                <p>This report presents a comprehensive analysis of lung transplantation outcomes comparing ECMO bridge-to-transplantation (BBT) vs non-ECMO recipients.</p>
            </div>
            
            <h2>Study Population</h2>
            <p>Total patients: {len(self.df)}</p>
            <p>ECMO BBT: {self.df[self.ecmo_column].sum()} ({self.df[self.ecmo_column].mean():.1%})</p>
            <p>Non-ECMO: {(~self.df[self.ecmo_column]).sum()} ({(~self.df[self.ecmo_column]).mean():.1%})</p>
            
            <h2>Primary Outcome Analysis</h2>
        """
        
        # Add outcome results
        outcome_comp = self.statistical_results.get('unmatched', {}).get('outcome_comparison', {})
        if outcome_comp:
            html_content += f"""
            <table>
                <tr><th>Group</th><th>BLAD Rate</th><th>Events/Total</th></tr>
                <tr><td>ECMO BBT</td><td>{outcome_comp.get('ecmo_rate', 0):.1%}</td><td>{outcome_comp.get('ecmo_events', 0)}/{outcome_comp.get('ecmo_total', 0)}</td></tr>
                <tr><td>Non-ECMO</td><td>{outcome_comp.get('non_ecmo_rate', 0):.1%}</td><td>{outcome_comp.get('non_ecmo_events', 0)}/{outcome_comp.get('non_ecmo_total', 0)}</td></tr>
            </table>
            <p><strong>Risk Difference:</strong> {outcome_comp.get('risk_difference', 0):.3f}</p>
            <p><strong>Odds Ratio:</strong> {outcome_comp.get('odds_ratio', 1):.2f} (95% CI: {outcome_comp.get('odds_ratio_ci_lower', 0):.2f}-{outcome_comp.get('odds_ratio_ci_upper', 0):.2f})</p>
            """
        
        # Add survival analysis results
        if 'overall' in self.survival_results:
            survival_data = self.survival_results['overall']['kaplan_meier']
            if 'logrank_test' in survival_data:
                p_value = survival_data['logrank_test']['p_value']
                html_content += f"""
                <h2>Survival Analysis</h2>
                <p><strong>Log-rank Test P-value:</strong> {p_value:.3f}</p>
                <p><strong>Significant difference:</strong> {'Yes' if survival_data['logrank_test']['significant'] else 'No'}</p>
                """
        
        # Add plots
        html_content += """
            <h2>Visualizations</h2>
            <h3>Summary Plots</h3>
            <img src="plots/summary_plots.png" alt="Summary Plots">
            
            <h3>Survival Analysis</h3>
            <img src="plots/survival_analysis.png" alt="Survival Analysis">
            
            <h3>Propensity Score Analysis</h3>
            <img src="plots/propensity_scores.png" alt="Propensity Scores">
            
            <h3>Covariate Balance</h3>
            <img src="plots/covariate_balance.png" alt="Covariate Balance">
        """
        
        html_content += """
            <h2>Methodology</h2>
            <p>This analysis follows the statistical methodology described in the research protocol, including:</p>
            <ul>
                <li>Propensity score matching using multiple strategies (IPW, Nearest Neighbor, Optimal, CEM)</li>
                <li>Kaplan-Meier survival analysis with log-rank testing</li>
                <li>Cox proportional hazards regression</li>
                <li>Comprehensive statistical testing for baseline characteristics</li>
                <li>Effect size calculations with confidence intervals</li>
            </ul>
            
            <h2>Statistical Software</h2>
            <p>Analysis performed using Python with scikit-learn, lifelines, and custom statistical routines.</p>
        </body>
        </html>
        """
        
        # Save HTML report
        with open(self.output_dir / 'analysis_report.html', 'w') as f:
            f.write(html_content)
        
        self.logger.info("HTML report generated")
    
    def save_tables(self) -> None:
        """Save summary tables to Excel files."""
        # Baseline characteristics table
        baseline_table = self.create_baseline_characteristics_table()
        baseline_table.to_excel(self.output_dir / 'tables' / 'baseline_characteristics.xlsx', index=False)
        
        # Propensity score results
        if 'ipw' in self.propensity_results:
            ipw_data = self.propensity_results['ipw']
            ipw_data.to_excel(self.output_dir / 'tables' / 'ipw_results.xlsx', index=False)
        
        # Save matched cohort results
        for strategy, matched_df in self.propensity_results.items():
            if isinstance(matched_df, pd.DataFrame) and strategy != 'ipw':
                matched_df.to_excel(self.output_dir / 'tables' / f'{strategy}_matched_cohort.xlsx', index=False)
        
        self.logger.info("Tables saved to Excel files")
    
    def generate_all_reports(self) -> None:
        """Generate all reports and visualizations."""
        self.logger.info("Generating comprehensive reports...")
        
        # Create visualizations
        self.create_summary_plots()
        self.create_survival_plots()
        self.create_propensity_score_plots()
        self.create_balance_plots()
        
        # Save tables
        self.save_tables()
        
        # Generate HTML report
        self.generate_html_report()
        
        self.logger.info("All reports generated successfully")
        
        # Print summary
        print(f"\n📊 Analysis Complete!")
        print(f"📁 Results saved to: {self.output_dir}")
        print(f"📈 Key files generated:")
        print(f"   - analysis_report.html (comprehensive report)")
        print(f"   - plots/ (all visualizations)")
        print(f"   - tables/ (Excel files with results)")
        
        # Print key findings
        outcome_comp = self.statistical_results.get('unmatched', {}).get('outcome_comparison', {})
        if outcome_comp:
            print(f"\n🔍 Key Findings:")
            print(f"   - BLAD rate (ECMO): {outcome_comp.get('ecmo_rate', 0):.1%}")
            print(f"   - BLAD rate (Non-ECMO): {outcome_comp.get('non_ecmo_rate', 0):.1%}")
            print(f"   - Risk difference: {outcome_comp.get('risk_difference', 0):.3f}")
            print(f"   - Odds ratio: {outcome_comp.get('odds_ratio', 1):.2f}")
        
        if 'overall' in self.survival_results:
            survival_data = self.survival_results['overall']['kaplan_meier']
            if 'logrank_test' in survival_data:
                p_value = survival_data['logrank_test']['p_value']
                print(f"   - Survival difference (log-rank p): {p_value:.3f}")
