#!/usr/bin/env python3
"""
Utility script to create propensity score variable configuration files.

This script helps you create TSV configuration files for specifying
which variables to include in the propensity score model.
"""

import pandas as pd
import click
from pathlib import Path

def create_sample_config(output_file: str = "propensity_config.tsv"):
    """Create a sample propensity score configuration file."""
    
    # Define common variables with their categories and recommendations
    config_data = [
        # Demographics
        {"variable_name": "age_at_transplant", "include": "True", "category": "Demographics", "description": "Patient age at transplantation"},
        {"variable_name": "sex", "include": "True", "category": "Demographics", "description": "Patient sex (Male/Female)"},
        
        # Disease characteristics
        {"variable_name": "underlying_disease", "include": "True", "category": "Disease", "description": "Primary lung disease diagnosis"},
        {"variable_name": "obstructive_vs_restrictive", "include": "True", "category": "Disease", "description": "Disease phenotype classification"},
        
        # Allocation scores
        {"variable_name": "las_at_transplant", "include": "True", "category": "Allocation", "description": "Lung Allocation Score at transplant"},
        {"variable_name": "cas_at_transplant", "include": "False", "category": "Allocation", "description": "Composite Allocation Score (may be collinear with LAS)"},
        
        # Physical characteristics
        {"variable_name": "blood_type", "include": "True", "category": "Physical", "description": "Blood type (A, B, AB, O)"},
        {"variable_name": "body_size", "include": "True", "category": "Physical", "description": "Body size/BMI"},
        
        # Comorbidities
        {"variable_name": "diabetes", "include": "True", "category": "Comorbidities", "description": "Diabetes mellitus"},
        {"variable_name": "hypertension", "include": "True", "category": "Comorbidities", "description": "Hypertension"},
        {"variable_name": "renal_dysfunction", "include": "True", "category": "Comorbidities", "description": "Renal dysfunction"},
        
        # Additional variables (commonly available)
        {"variable_name": "race", "include": "False", "category": "Demographics", "description": "Patient race/ethnicity"},
        {"variable_name": "insurance_type", "include": "False", "category": "Socioeconomic", "description": "Insurance type"},
        {"variable_name": "transplant_center", "include": "False", "category": "Institutional", "description": "Transplant center identifier"},
        {"variable_name": "waitlist_time", "include": "False", "category": "Process", "description": "Time on waitlist"},
        {"variable_name": "previous_transplant", "include": "False", "category": "History", "description": "Previous solid organ transplant"},
    ]
    
    # Create DataFrame
    config_df = pd.DataFrame(config_data)
    
    # Save to TSV
    config_df.to_csv(output_file, sep='\t', index=False)
    
    print(f"✅ Sample propensity configuration created: {output_file}")
    print(f"📊 Configuration includes {len(config_data)} variables")
    print(f"🎯 {config_df['include'].eq('True').sum()} variables marked for inclusion")
    print(f"❌ {config_df['include'].eq('False').sum()} variables marked for exclusion")
    
    print(f"\n📝 To use this configuration:")
    print(f"   python lung_transplant_analysis.py -i your_data.xlsx --propensity-config {output_file}")
    
    print(f"\n✏️  To modify the configuration:")
    print(f"   - Edit {output_file} in Excel or a text editor")
    print(f"   - Set 'include' column to 'True' for variables you want to include")
    print(f"   - Set 'include' column to 'False' for variables you want to exclude")

def create_config_from_excel(excel_file: str, output_file: str = "propensity_config.tsv"):
    """Create configuration file based on columns in an Excel file."""
    
    try:
        # Read Excel file to get column names
        df = pd.read_excel(excel_file)
        columns = df.columns.tolist()
        
        # Create configuration data
        config_data = []
        
        # Common variables that should typically be included
        recommended_vars = {
            'age_at_transplant': 'Demographics',
            'sex': 'Demographics', 
            'underlying_disease': 'Disease',
            'obstructive_vs_restrictive': 'Disease',
            'las_at_transplant': 'Allocation',
            'cas_at_transplant': 'Allocation',
            'blood_type': 'Physical',
            'body_size': 'Physical',
            'diabetes': 'Comorbidities',
            'hypertension': 'Comorbidities',
            'renal_dysfunction': 'Comorbidities'
        }
        
        for col in columns:
            # Skip treatment and outcome variables
            if col.lower() in ['ecmo_btt', 'blad', 'survival_time', 'event', 'patient_id']:
                continue
                
            # Determine if this variable should be included by default
            include = "True" if col in recommended_vars else "False"
            category = recommended_vars.get(col, "Other")
            
            config_data.append({
                "variable_name": col,
                "include": include,
                "category": category,
                "description": f"Variable: {col}"
            })
        
        # Create DataFrame and save
        config_df = pd.DataFrame(config_data)
        config_df.to_csv(output_file, sep='\t', index=False)
        
        print(f"✅ Configuration created from {excel_file}: {output_file}")
        print(f"📊 Found {len(config_data)} variables in your dataset")
        print(f"🎯 {config_df['include'].eq('True').sum()} variables marked for inclusion by default")
        print(f"❌ {config_df['include'].eq('False').sum()} variables marked for exclusion by default")
        
        print(f"\n📝 Next steps:")
        print(f"   1. Review and edit {output_file}")
        print(f"   2. Set 'include' to 'True' for variables you want in the propensity model")
        print(f"   3. Run: python lung_transplant_analysis.py -i {excel_file} --propensity-config {output_file}")
        
    except Exception as e:
        print(f"❌ Error reading Excel file: {str(e)}")

@click.command()
@click.option('--output-file', '-o', default='propensity_config.tsv',
              help='Output TSV configuration file path')
@click.option('--excel-file', '-e', default=None,
              help='Excel file to create configuration from (optional)')
@click.option('--sample', is_flag=True,
              help='Create sample configuration with common variables')
def main(output_file, excel_file, sample):
    """
    Create propensity score variable configuration files.
    
    This tool helps you create TSV configuration files for specifying
    which variables to include in the propensity score model.
    """
    
    if excel_file:
        if not Path(excel_file).exists():
            print(f"❌ Excel file not found: {excel_file}")
            return
        create_config_from_excel(excel_file, output_file)
    elif sample:
        create_sample_config(output_file)
    else:
        print("Please specify either --excel-file or --sample")
        print("Use --help for more information")

if __name__ == '__main__':
    main()
