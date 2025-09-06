#!/usr/bin/env python3
"""
Test script for the Lung Transplant Analysis Pipeline

This script demonstrates how to use the pipeline with sample data.
"""

import subprocess
import sys
from pathlib import Path

def test_pipeline():
    """Test the complete pipeline with sample data."""
    print("🧪 Testing Lung Transplant Analysis Pipeline")
    print("=" * 50)
    
    # Step 1: Generate sample data
    print("\n1. Generating sample data...")
    try:
        result = subprocess.run([
            sys.executable, "sample_data_generator.py", 
            "--output-file", "test_data.xlsx", 
            "--n-patients", "200"
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ Sample data generated successfully")
        else:
            print(f"❌ Error generating sample data: {result.stderr}")
            return False
    except Exception as e:
        print(f"❌ Error running sample data generator: {e}")
        return False
    
    # Step 2: Run analysis
    print("\n2. Running analysis pipeline...")
    try:
        result = subprocess.run([
            sys.executable, "lung_transplant_analysis.py",
            "--input-file", "test_data.xlsx",
            "--output-dir", "test_results",
            "--verbose"
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ Analysis completed successfully")
            print("📊 Analysis output:")
            print(result.stdout)
        else:
            print(f"❌ Error running analysis: {result.stderr}")
            return False
    except Exception as e:
        print(f"❌ Error running analysis pipeline: {e}")
        return False
    
    # Step 3: Check output files
    print("\n3. Checking output files...")
    output_dir = Path("test_results")
    expected_files = [
        "analysis_report.html",
        "plots/summary_plots.png",
        "plots/survival_analysis.png", 
        "plots/propensity_scores.png",
        "plots/covariate_balance.png",
        "tables/baseline_characteristics.xlsx",
        "tables/ipw_results.xlsx"
    ]
    
    all_files_exist = True
    for file_path in expected_files:
        full_path = output_dir / file_path
        if full_path.exists():
            print(f"✅ {file_path}")
        else:
            print(f"❌ Missing: {file_path}")
            all_files_exist = False
    
    if all_files_exist:
        print("\n🎉 Pipeline test completed successfully!")
        print(f"📁 Results available in: {output_dir.absolute()}")
        print("📄 Open 'analysis_report.html' in your browser to view the full report")
        return True
    else:
        print("\n⚠️  Some output files are missing")
        return False

def cleanup():
    """Clean up test files."""
    import shutil
    test_files = ["test_data.xlsx", "test_results"]
    for file_path in test_files:
        path = Path(file_path)
        if path.exists():
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
    print("🧹 Cleaned up test files")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test the Lung Transplant Analysis Pipeline")
    parser.add_argument("--cleanup", action="store_true", help="Clean up test files")
    args = parser.parse_args()
    
    if args.cleanup:
        cleanup()
    else:
        success = test_pipeline()
        if success:
            print("\n💡 To clean up test files, run: python test_pipeline.py --cleanup")
        sys.exit(0 if success else 1)
