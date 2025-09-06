#!/usr/bin/env python3
"""
Utility script to list columns from an Excel file for propensity score configuration.

This script helps you see what columns are available in your Excel file
so you can easily create a column list for propensity score modeling.
"""

import pandas as pd
import click
from pathlib import Path

@click.command()
@click.option('--excel-file', '-i', required=True,
              help='Path to Excel file')
@click.option('--sheet-name', default=None,
              help='Excel sheet name (if not specified, uses first sheet)')
@click.option('--output-file', '-o', default=None,
              help='Output file to save column list (optional)')
@click.option('--format', 'output_format', default='list',
              type=click.Choice(['list', 'tab', 'csv']),
              help='Output format: list (one per line), tab (tab-separated), csv (comma-separated)')
def main(excel_file, sheet_name, output_file, output_format):
    """
    List columns from an Excel file for propensity score configuration.
    
    This tool helps you see what columns are available in your Excel file
    so you can easily create a column list for propensity score modeling.
    """
    
    try:
        # Read Excel file
        if sheet_name:
            df = pd.read_excel(excel_file, sheet_name=sheet_name)
        else:
            df = pd.read_excel(excel_file)
        
        columns = df.columns.tolist()
        
        print(f"📊 Found {len(columns)} columns in {excel_file}")
        if sheet_name:
            print(f"📋 Sheet: {sheet_name}")
        
        print(f"\n📝 Available columns:")
        print("=" * 50)
        
        # Categorize columns
        recommended_vars = {
            'age': 'Demographics',
            'sex': 'Demographics',
            'disease': 'Disease',
            'las': 'Allocation',
            'cas': 'Allocation',
            'blood': 'Physical',
            'diabetes': 'Comorbidities',
            'hypertension': 'Comorbidities',
            'renal': 'Comorbidities',
            'bmi': 'Physical',
            'body': 'Physical'
        }
        
        categorized = {'Recommended': [], 'Other': []}
        
        for col in columns:
            col_lower = col.lower()
            category = None
            for keyword, cat in recommended_vars.items():
                if keyword in col_lower:
                    category = cat
                    break
            
            if category:
                categorized['Recommended'].append((col, category))
            else:
                categorized['Other'].append(col)
        
        # Print recommended columns
        if categorized['Recommended']:
            print("\n🎯 Recommended for propensity score modeling:")
            for col, category in categorized['Recommended']:
                print(f"   {col} ({category})")
        
        # Print other columns
        if categorized['Other']:
            print(f"\n📋 Other available columns:")
            for col in categorized['Other']:
                print(f"   {col}")
        
        # Generate output in requested format
        if output_file:
            if output_format == 'list':
                # One column per line
                with open(output_file, 'w') as f:
                    for col in columns:
                        f.write(f"{col}\n")
            elif output_format == 'tab':
                # Tab-separated
                with open(output_file, 'w') as f:
                    f.write('\t'.join(columns))
            elif output_format == 'csv':
                # Comma-separated
                with open(output_file, 'w') as f:
                    f.write(','.join(columns))
            
            print(f"\n💾 Column list saved to: {output_file}")
            print(f"📝 Format: {output_format}")
            print(f"🔧 Use with: python lung_transplant_analysis.py -i {excel_file} --propensity-config {output_file}")
        
        # Show example usage
        print(f"\n💡 Example usage:")
        print(f"   # Create a simple column list file")
        print(f"   python list_excel_columns.py -i {excel_file} -o my_columns.txt")
        print(f"   ")
        print(f"   # Then use it in your analysis")
        print(f"   python lung_transplant_analysis.py -i {excel_file} --propensity-config my_columns.txt")
        
        # Show recommended columns for quick copy-paste
        if categorized['Recommended']:
            print(f"\n📋 Quick copy-paste for recommended columns:")
            if output_format == 'list':
                for col, _ in categorized['Recommended']:
                    print(col)
            elif output_format == 'tab':
                print('\t'.join([col for col, _ in categorized['Recommended']]))
            elif output_format == 'csv':
                print(','.join([col for col, _ in categorized['Recommended']]))
        
    except Exception as e:
        print(f"❌ Error reading Excel file: {str(e)}")
        return 1
    
    return 0

if __name__ == '__main__':
    exit(main())
