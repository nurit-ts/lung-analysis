#!/usr/bin/env python3
"""
Example script demonstrating how to specify propensity score variables
for the Lung Transplant Analysis Pipeline.
"""

import subprocess
import sys
from pathlib import Path

def run_example():
    """Run example with custom propensity score variables."""
    
    print("🔬 Example: Specifying Propensity Score Variables")
    print("=" * 60)
    
    # First, generate sample data
    print("\n1. Generating sample data...")
    subprocess.run([
        sys.executable, "sample_data_generator.py", 
        "--output-file", "example_data.xlsx", 
        "--n-patients", "500"
    ])
    
    print("\n2. Running analysis with auto-detected propensity variables...")
    print("   (This is the default behavior)")
    subprocess.run([
        sys.executable, "lung_transplant_analysis.py",
        "--input-file", "example_data.xlsx",
        "--output-dir", "results_auto",
        "--verbose"
    ])
    
    print("\n3. Running analysis with specified propensity variables...")
    print("   Using: age_at_transplant, sex, las_at_transplant, diabetes, hypertension")
    
    # Specify exactly which variables to use for propensity score modeling
    propensity_vars = "age_at_transplant,sex,las_at_transplant,diabetes,hypertension"
    
    subprocess.run([
        sys.executable, "lung_transplant_analysis.py",
        "--input-file", "example_data.xlsx",
        "--output-dir", "results_manual",
        "--propensity-columns", propensity_vars,
        "--verbose"
    ])
    
    print("\n4. Comparing results...")
    print("   - results_auto/ : Uses auto-detected variables")
    print("   - results_manual/ : Uses specified variables only")
    print("\n   You can compare the propensity score models and matching results")
    print("   between the two approaches to see how variable selection affects outcomes.")
    
    print("\n✅ Example completed!")
    print("\n💡 Key points about propensity score variable selection:")
    print("   - Include variables that predict treatment assignment")
    print("   - Include variables that predict the outcome")
    print("   - Avoid variables that are consequences of treatment")
    print("   - Consider clinical relevance and research protocol requirements")

def show_help():
    """Show help for the propensity columns option."""
    print("\n📖 Help: Using --propensity-columns option")
    print("=" * 50)
    
    print("\nBasic syntax:")
    print("python lung_transplant_analysis.py -i data.xlsx --propensity-columns \"col1,col2,col3\"")
    
    print("\nExample with common variables:")
    print("python lung_transplant_analysis.py -i data.xlsx \\")
    print("  --propensity-columns \"age_at_transplant,sex,las_at_transplant,diabetes,hypertension,blood_type\"")
    
    print("\nExample with custom column names:")
    print("python lung_transplant_analysis.py -i data.xlsx \\")
    print("  --ecmo-column emco_status \\")
    print("  --propensity-columns \"patient_age,gender,allocation_score,diabetes_mellitus\"")
    
    print("\nTips:")
    print("- Use quotes around the column list")
    print("- Separate column names with commas (no spaces)")
    print("- Column names must match exactly what's in your Excel file")
    print("- The pipeline will warn you if any specified columns are missing")
    print("- If you don't specify columns, the pipeline will auto-detect suitable variables")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Example of using propensity score variables")
    parser.add_argument("--help-propensity", action="store_true", 
                       help="Show help for propensity columns option")
    args = parser.parse_args()
    
    if args.help_propensity:
        show_help()
    else:
        run_example()
