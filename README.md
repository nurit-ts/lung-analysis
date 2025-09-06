# Lung Transplant Analysis Pipeline

A comprehensive CLI tool for analyzing lung transplantation outcomes comparing ECMO bridge-to-transplantation (BBT) vs non-ECMO recipients. This pipeline implements the statistical methodology described in research papers, including propensity score matching, survival analysis, and comprehensive reporting.

## Features

- **Propensity Score Matching**: Four complementary strategies (IPW, Nearest Neighbor, Optimal, CEM)
- **Survival Analysis**: Kaplan-Meier curves, log-rank tests, Cox regression
- **Statistical Testing**: Comprehensive baseline comparisons and effect size calculations
- **Visualization**: Publication-ready plots and comprehensive reports
- **Flexible Data Input**: Excel file support with automatic preprocessing

## Installation

1. Clone or download this repository
2. Install required dependencies:

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Generate Sample Data (Optional)

To test the pipeline with sample data:

```bash
python sample_data_generator.py --output-file sample_data.xlsx --n-patients 1000
```

### 2. Run Analysis

```bash
python lung_transplant_analysis.py --input-file your_data.xlsx --output-dir results
```

### 3. View Results

The analysis generates:
- `analysis_report.html` - Comprehensive HTML report
- `plots/` - All visualizations (PNG format)
- `tables/` - Excel files with detailed results

## Data Format

Your Excel file should contain the following columns:

### Required Columns
- **Treatment indicator**: Binary column indicating ECMO BBT status (0/1 or True/False)
- **Primary outcome**: Binary column for BLAD (Bronchiolitis Obliterans or Chronic Allograft Dysfunction)
- **Survival time**: Numeric column for time to event (in days)
- **Event indicator**: Binary column for death/censoring (0/1 or True/False)

### Optional Baseline Variables
- `age_at_transplant` - Patient age at transplantation
- `sex` - Patient sex (Male/Female)
- `underlying_disease` - Primary lung disease diagnosis
- `las_at_transplant` - Lung Allocation Score
- `cas_at_transplant` - Composite Allocation Score
- `blood_type` - Blood type (A, B, AB, O)
- `body_size` - Body size/BMI
- `diabetes` - Diabetes comorbidity (0/1)
- `hypertension` - Hypertension comorbidity (0/1)
- `renal_dysfunction` - Renal dysfunction (0/1)

### Propensity Score Variables

By default, the pipeline automatically identifies suitable variables for the propensity score model. However, you can specify exactly which columns to include using the `--propensity-columns` option. This is useful when you want to:

- Include only clinically relevant variables
- Exclude variables that might be collinear
- Use a specific set of variables as described in your research protocol

**Method 1: Comma-separated list**
```bash
python lung_transplant_analysis.py -i data.xlsx --propensity-columns "age_at_transplant,sex,las_at_transplant,diabetes,hypertension,blood_type"
```

**Method 2: Text file with column names (simple format)**
```bash
# Create a simple text file with column names (one per line)
echo -e "age_at_transplant\nsex\nlas_at_transplant\ndiabetes\nhypertension" > my_columns.txt

# Use the file
python lung_transplant_analysis.py -i data.xlsx --propensity-config my_columns.txt
```

**Method 3: TSV configuration file (advanced format)**
```bash
# Create configuration file
python create_propensity_config.py --sample -o my_config.tsv

# Use configuration file
python lung_transplant_analysis.py -i data.xlsx --propensity-config my_config.tsv
```

**Simple Text File Format (recommended for most users):**
Just list the column names you want to include, one per line or tab-separated:

```
age_at_transplant
sex
underlying_disease
las_at_transplant
blood_type
diabetes
hypertension
```

Or tab-separated on one line:
```
age_at_transplant	sex	underlying_disease	las_at_transplant	blood_type	diabetes	hypertension
```

**Advanced TSV Configuration File Format:**
The TSV file should contain columns: `variable_name`, `include`, `category`, `description`

Example:
```
variable_name	include	category	description
age_at_transplant	True	Demographics	Patient age at transplantation
sex	True	Demographics	Patient sex (Male/Female)
las_at_transplant	True	Allocation	Lung Allocation Score
diabetes	True	Comorbidities	Diabetes mellitus
```

**Recommended variables for propensity score modeling:**
- Age at transplant
- Sex
- Underlying lung disease type
- LAS/CAS scores
- Blood type
- Body size/BMI
- Key comorbidities (diabetes, hypertension, renal dysfunction)

### Date Column Handling

The pipeline automatically detects and processes date columns in your propensity score variables. Date columns are converted to meaningful numeric features:

**Automatic Date/Timestamp Detection:**
- Columns with names containing: `date`, `time`, `timestamp`, `day`, `month`, `year`, `birth`, `transplant`, `surgery`, `admission`, `discharge`, `created`, `updated`, `modified`, `recorded`
- Columns with datetime data types
- Columns with date/timestamp-like patterns (containing `/`, `-`, `:`, `T`, `Z`, `+`, ` `)
- Unix timestamps (numeric values representing seconds or milliseconds since epoch)
- Excel timestamps (numeric values representing days since 1900-01-01)

**Date Feature Extraction:**
For each date column, the pipeline creates:
- `{column}_years_from_reference` - Years from date to reference point (2020-01-01)
- `{column}_year` - Year component
- `{column}_month` - Month component  
- `{column}_day_of_year` - Day of year (1-365)
- `{column}_weekday` - Day of week (0-6)

**Special Handling for Transplant Dates:**
- If age_at_transplant is available, calculates age at the date
- Calculates time intervals between dates
- Creates `{column}_years_to_transplant` for transplant-related dates

**Supported Timestamp Formats:**
- Standard formats: `2020-06-15 14:30:25`, `2020-06-15T14:30:25`
- ISO formats: `2020-06-15T14:30:25Z`, `2020-06-15T14:30:25.123Z`
- Unix timestamps: `1592238625` (seconds), `1592238625123` (milliseconds)
- Excel timestamps: `44000.5` (days since 1900-01-01)
- Date formats: `2020-06-15`, `06/15/2020`, `15/06/2020`

**Examples:**
If you have a column `birth_date`, the pipeline will create:
- `birth_date_years_from_reference`
- `birth_date_year`
- `birth_date_month`
- `birth_date_day_of_year`
- `birth_date_weekday`

If you have a column `created_timestamp` with Unix timestamps, the pipeline will create:
- `created_timestamp_years_from_reference`
- `created_timestamp_year`
- `created_timestamp_month`
- `created_timestamp_day_of_year`
- `created_timestamp_weekday`

## Command Line Options

```bash
python lung_transplant_analysis.py [OPTIONS]

Options:
  -i, --input-file PATH          Path to Excel file containing lung transplant data [required]
  -o, --output-dir PATH          Output directory for results [default: ./results]
  --ecmo-column TEXT             Column name indicating ECMO BBT status [default: ecmo_btt]
  --outcome-column TEXT          Column name for primary outcome BLAD [default: blad]
  --survival-time TEXT           Column name for survival time [default: survival_time]
  --event-column TEXT            Column name for event indicator [default: event]
  --sheet-name TEXT              Excel sheet name (if not specified, uses first sheet)
  --random-state INTEGER         Random state for reproducibility [default: 42]
  --propensity-columns TEXT      Comma-separated list of columns for propensity score model
  --propensity-config PATH       TSV file containing propensity score variable configuration
  -v, --verbose                  Enable verbose output
  --help                         Show this message and exit
```

## Analysis Components

### 1. Data Preprocessing
- Missing data imputation (median/mode)
- Data type conversion and validation
- **Date column processing** (automatic conversion to meaningful numeric features)
- Derived variable creation (age categories, LAS quintiles)
- Baseline variable identification

### 2. Propensity Score Analysis
- **Logistic regression** for propensity score estimation
- **Inverse Probability Weighting (IPW)** with stabilized weights
- **Nearest Neighbor Matching** (1:1 and 1:2 ratios)
- **Optimal Matching** using Hungarian algorithm
- **Coarsened Exact Matching (CEM)** on clinical strata
- **Covariate balance assessment** using standardized mean differences

### 3. Survival Analysis
- **Kaplan-Meier survival curves** with log-rank testing
- **Cox proportional hazards regression**
- **Proportional hazards assumption testing**
- **Hazard ratio calculations** with confidence intervals
- **Matched cohort survival analysis**

### 4. Statistical Testing
- **Continuous variables**: Student's t-test or Mann-Whitney U test
- **Categorical variables**: Chi-square or Fisher's exact test
- **Effect sizes**: Risk differences, odds ratios, Cohen's d
- **Matched cohorts**: McNemar's test for paired binary data

### 5. Reporting
- **Baseline characteristics table** with statistical comparisons
- **Survival curve plots** and hazard function visualizations
- **Propensity score distributions** and balance plots
- **Effect size summaries** and forest plots
- **Comprehensive HTML report** with all results

## Output Files

### Plots (`plots/` directory)
- `summary_plots.png` - Overview of key findings
- `survival_analysis.png` - Survival curves and hazard functions
- `propensity_scores.png` - Propensity score distributions
- `covariate_balance.png` - Balance assessment across matching strategies

### Tables (`tables/` directory)
- `baseline_characteristics.xlsx` - Detailed baseline comparisons
- `ipw_results.xlsx` - IPW weighted dataset
- `*_matched_cohort.xlsx` - Matched datasets for each strategy

### Reports
- `analysis_report.html` - Comprehensive HTML report with all results

## Statistical Methodology

This pipeline follows the methodology described in lung transplantation research:

1. **Propensity Score Framework**: Addresses baseline imbalances between ECMO and non-ECMO recipients
2. **Multiple Matching Strategies**: Four complementary approaches for robust results
3. **Survival Analysis**: Kaplan-Meier methods with Cox regression for hazard estimation
4. **Effect Size Reporting**: Risk differences and odds ratios with 95% confidence intervals
5. **Comprehensive Testing**: Appropriate statistical tests for continuous and categorical variables

## Software Requirements

- Python 3.8+
- pandas, numpy, scikit-learn
- lifelines (survival analysis)
- matplotlib, seaborn (visualization)
- openpyxl (Excel file handling)
- click (CLI interface)

## Example Usage

```bash
# Basic analysis
python lung_transplant_analysis.py -i data.xlsx

# Custom column names
python lung_transplant_analysis.py -i data.xlsx --ecmo-column emco_status --outcome-column bronchiolitis

# Specify propensity score variables
python lung_transplant_analysis.py -i data.xlsx --propensity-columns "age_at_transplant,sex,las_at_transplant,diabetes,hypertension"

# Verbose output with custom output directory
python lung_transplant_analysis.py -i data.xlsx -o my_results -v

# Generate sample data first
python sample_data_generator.py -o test_data.xlsx -n 500
python lung_transplant_analysis.py -i test_data.xlsx -o test_results -v
```

## Troubleshooting

### Common Issues

1. **Missing required columns**: Ensure your Excel file contains the required columns with correct names
2. **Data type errors**: The pipeline automatically handles data type conversion, but check for non-numeric values in numeric columns
3. **Memory issues**: For very large datasets (>10,000 patients), consider using a machine with more RAM
4. **Missing values**: The pipeline handles missing data automatically using median/mode imputation

### Getting Help

Run with `--help` to see all available options:
```bash
python lung_transplant_analysis.py --help
```

## Citation

If you use this pipeline in your research, please cite the original methodology and acknowledge this implementation.

## License

This project is provided as-is for research and educational purposes.
