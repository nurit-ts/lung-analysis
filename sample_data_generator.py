"""
Sample Data Generator for Lung Transplant Analysis

Generates synthetic data that matches the expected structure for the
lung transplantation analysis pipeline.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import click

def generate_sample_data(output_file: str = "sample_lung_transplant_data.xlsx", 
                        n_patients: int = 1000, random_state: int = 42):
    """
    Generate sample lung transplant data for testing the analysis pipeline.
    
    Args:
        output_file: Output Excel file path
        n_patients: Number of patients to generate
        random_state: Random seed for reproducibility
    """
    np.random.seed(random_state)
    
    # Generate patient data
    data = {}
    
    # Basic demographics
    data['patient_id'] = range(1, n_patients + 1)
    data['age_at_transplant'] = np.random.normal(55, 15, n_patients).astype(int)
    data['age_at_transplant'] = np.clip(data['age_at_transplant'], 18, 80)
    
    data['sex'] = np.random.choice(['Male', 'Female'], n_patients, p=[0.6, 0.4])
    
    # Underlying lung diseases
    diseases = ['COPD', 'IPF', 'Cystic Fibrosis', 'Pulmonary Hypertension', 
                'Alpha-1 Antitrypsin', 'Sarcoidosis', 'Other']
    data['underlying_disease'] = np.random.choice(diseases, n_patients, 
                                                 p=[0.3, 0.25, 0.15, 0.1, 0.05, 0.05, 0.1])
    
    # Lung Allocation Score (LAS) - higher scores indicate higher priority
    data['las_at_transplant'] = np.random.gamma(2, 15, n_patients)
    data['las_at_transplant'] = np.clip(data['las_at_transplant'], 20, 100)
    
    # Composite Allocation Score (CAS) - similar to LAS
    data['cas_at_transplant'] = data['las_at_transplant'] + np.random.normal(0, 5, n_patients)
    data['cas_at_transplant'] = np.clip(data['cas_at_transplant'], 20, 100)
    
    # Blood type
    blood_types = ['A', 'B', 'AB', 'O']
    data['blood_type'] = np.random.choice(blood_types, n_patients, p=[0.3, 0.2, 0.1, 0.4])
    
    # Body size (BMI proxy)
    data['body_size'] = np.random.normal(25, 5, n_patients)
    data['body_size'] = np.clip(data['body_size'], 15, 45)
    
    # Comorbidities
    data['diabetes'] = np.random.choice([0, 1], n_patients, p=[0.8, 0.2])
    data['hypertension'] = np.random.choice([0, 1], n_patients, p=[0.6, 0.4])
    data['renal_dysfunction'] = np.random.choice([0, 1], n_patients, p=[0.9, 0.1])
    
    # ECMO BBT status - correlated with severity
    # Higher LAS/CAS and certain diseases increase ECMO probability
    ecmo_prob = 0.1 + 0.3 * (data['las_at_transplant'] - 20) / 80
    ecmo_prob += 0.2 * (data['underlying_disease'] == 'Pulmonary Hypertension').astype(int)
    ecmo_prob += 0.15 * (data['underlying_disease'] == 'Cystic Fibrosis').astype(int)
    ecmo_prob = np.clip(ecmo_prob, 0, 0.8)
    
    data['ecmo_btt'] = np.random.binomial(1, ecmo_prob, n_patients)
    
    # Primary outcome: BLAD (Bronchiolitis Obliterans or Chronic Allograft Dysfunction)
    # Higher risk with ECMO, older age, certain diseases
    blad_prob = 0.15 + 0.1 * data['ecmo_btt']
    blad_prob += 0.05 * (data['age_at_transplant'] - 50) / 30
    blad_prob += 0.1 * (data['underlying_disease'] == 'Cystic Fibrosis').astype(int)
    blad_prob += 0.05 * data['diabetes']
    blad_prob = np.clip(blad_prob, 0, 0.6)
    
    data['blad'] = np.random.binomial(1, blad_prob, n_patients)
    
    # Survival time (in days) - affected by ECMO, age, BLAD
    base_survival = 2000  # ~5.5 years
    survival_reduction = 500 * data['ecmo_btt']  # ECMO reduces survival
    survival_reduction += 20 * (data['age_at_transplant'] - 50)  # Age effect
    survival_reduction += 800 * data['blad']  # BLAD significantly reduces survival
    
    data['survival_time'] = np.maximum(1, base_survival - survival_reduction + 
                                     np.random.exponential(500, n_patients))
    
    # Event indicator (death)
    # Higher event rate with ECMO, BLAD, older age
    event_prob = 0.3 + 0.2 * data['ecmo_btt']
    event_prob += 0.1 * data['blad']
    event_prob += 0.05 * (data['age_at_transplant'] - 50) / 30
    event_prob = np.clip(event_prob, 0, 0.8)
    
    data['event'] = np.random.binomial(1, event_prob, n_patients)
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Add some missing values (5-10% missing for some variables)
    missing_vars = ['las_at_transplant', 'cas_at_transplant', 'diabetes', 'hypertension']
    for var in missing_vars:
        missing_indices = np.random.choice(df.index, size=int(0.05 * len(df)), replace=False)
        df.loc[missing_indices, var] = np.nan
    
    # Save to Excel
    df.to_excel(output_file, index=False)
    
    print(f"✅ Sample data generated: {output_file}")
    print(f"📊 Dataset summary:")
    print(f"   - Total patients: {len(df)}")
    print(f"   - ECMO BBT: {df['ecmo_btt'].sum()} ({df['ecmo_btt'].mean():.1%})")
    print(f"   - BLAD outcome: {df['blad'].sum()} ({df['blad'].mean():.1%})")
    print(f"   - Death events: {df['event'].sum()} ({df['event'].mean():.1%})")
    print(f"   - Mean survival time: {df['survival_time'].mean():.0f} days")
    print(f"   - Missing values: {df.isnull().sum().sum()} total")

@click.command()
@click.option('--output-file', '-o', default='sample_lung_transplant_data.xlsx',
              help='Output Excel file path')
@click.option('--n-patients', '-n', default=1000, type=int,
              help='Number of patients to generate')
@click.option('--random-state', default=42, type=int,
              help='Random seed for reproducibility')
def main(output_file, n_patients, random_state):
    """Generate sample lung transplant data for testing the analysis pipeline."""
    generate_sample_data(output_file, n_patients, random_state)

if __name__ == '__main__':
    main()
