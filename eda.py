"""
Filename: eda.py
Author: Thomas Medina
Date: 2024-12-4
Description: Exploratory Data Analysis for Cardiovascular Disease Dataset
"""

import pandas as pd
import numpy as np

# Loading data from CSV file
df = pd.read_csv('csv/cardio.csv')

"""
Cardiovascular Disease - Comprehensive Exploratory Data Analysis
=================================================================
Focus: Lifestyle vs Medical Factors Analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

def load_and_prepare_data(filepath):
    """Load data and create derived features."""
    
    df = pd.read_csv(filepath)
    
    print("DATASET OVERVIEW")
    print(f"Shape: {df.shape}")
    print(f"Samples: {len(df):,}")
    print(f"Features: {df.shape[1]}")
    
    # Basic info
    print("\nColumn Types:")
    print(df.dtypes)
    
    print("\nBasic Statistics:")
    print(df.describe())
    
    return df

def analyze_target_distribution(df):
    """Analyze cardiovascular disease prevalence."""
    
    print("TARGET VARIABLE: CARDIOVASCULAR DISEASE")
    
    disease_counts = df['cardio'].value_counts()
    disease_pct = df['cardio'].value_counts(normalize=True) * 100
    
    print(f"\nDisease Distribution:")
    print(f"  No Disease (0): {disease_counts[0]:,} ({disease_pct[0]:.1f}%)")
    print(f"  Disease (1):    {disease_counts[1]:,} ({disease_pct[1]:.1f}%)")
    
    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Bar plot
    ax1 = axes[0]
    colors = ['#2ecc71', '#e74c3c']
    disease_counts.plot(kind='bar', ax=ax1, color=colors, alpha=0.8)
    ax1.set_title('Cardiovascular Disease Distribution', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Disease Status')
    ax1.set_ylabel('Count')
    ax1.set_xticklabels(['No Disease', 'Disease'], rotation=0)
    ax1.grid(alpha=0.3)
    
    # Add percentages on bars
    for i, (count, pct) in enumerate(zip(disease_counts, disease_pct)):
        ax1.text(i, count, f'{count:,}\n({pct:.1f}%)', 
                ha='center', va='bottom', fontweight='bold')
    
    # Pie chart
    ax2 = axes[1]
    ax2.pie(disease_counts, labels=['No Disease', 'Disease'], 
           autopct='%1.1f%%', colors=colors, startangle=90,
           textprops={'fontsize': 12, 'fontweight': 'bold'})
    ax2.set_title('Disease Prevalence', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('01_target_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()

def analyze_demographics(df):
    """Analyze age and gender patterns."""
    
    print("DEMOGRAPHIC ANALYSIS")
    
    # Age analysis
    print("\nAge Distribution:")
    print(df['age_years'].describe())
    
    # Gender analysis
    print("\nGender Distribution:")
    gender_counts = df['gender'].value_counts()
    print(f"  Female (1): {gender_counts.get(1, 0):,} ({gender_counts.get(1, 0)/len(df):.1%})")
    print(f"  Male (2):   {gender_counts.get(2, 0):,} ({gender_counts.get(2, 0)/len(df):.1%})")
    
    # Disease by demographics
    print("\nDisease Rate by Gender:")
    for gender in df['gender'].unique():
        gender_label = 'Female' if gender == 1 else 'Male'
        disease_rate = df[df['gender'] == gender]['cardio'].mean()
        print(f"  {gender_label}: {disease_rate:.1%}")
    
    print("\nDisease Rate by Age Group:")
    age_bins = [0, 50, 60, 100]
    age_labels = ['<50', '50-60', '60+']
    df['age_group'] = pd.cut(df['age_years'], bins=age_bins, labels=age_labels)
    
    for group in age_labels:
        disease_rate = df[df['age_group'] == group]['cardio'].mean()
        count = len(df[df['age_group'] == group])
        print(f"  {group}: {disease_rate:.1%} (n={count:,})")
    
    # Visualizations
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Age distribution by disease status
    ax1 = axes[0, 0]
    df[df['cardio'] == 0]['age_years'].hist(bins=30, alpha=0.6, label='No Disease', 
                                              color='#2ecc71', ax=ax1)
    df[df['cardio'] == 1]['age_years'].hist(bins=30, alpha=0.6, label='Disease', 
                                              color='#e74c3c', ax=ax1)
    ax1.set_xlabel('Age (years)')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Age Distribution by Disease Status', fontweight='bold')
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    # 2. Box plot - Age by disease
    ax2 = axes[0, 1]
    df.boxplot(column='age_years', by='cardio', ax=ax2, 
              patch_artist=True, 
              boxprops=dict(facecolor='lightblue', alpha=0.6))
    ax2.set_xlabel('Disease (0=No, 1=Yes)')
    ax2.set_ylabel('Age (years)')
    ax2.set_title('Age Distribution by Disease Status', fontweight='bold')
    plt.suptitle('')  # Remove default title
    
    # 3. Disease rate by gender
    ax3 = axes[1, 0]
    gender_disease = df.groupby('gender')['cardio'].mean() * 100
    gender_labels = ['Female', 'Male']
    colors_gender = ['#e91e63', '#2196f3']
    ax3.bar(gender_labels, gender_disease.values, color=colors_gender, alpha=0.8)
    ax3.set_ylabel('Disease Rate (%)')
    ax3.set_title('Cardiovascular Disease Rate by Gender', fontweight='bold')
    ax3.grid(alpha=0.3, axis='y')
    
    # Add values on bars
    for i, v in enumerate(gender_disease.values):
        ax3.text(i, v, f'{v:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    # 4. Disease rate by age group
    ax4 = axes[1, 1]
    age_disease = df.groupby('age_group')['cardio'].mean() * 100
    age_disease.plot(kind='bar', ax=ax4, color='coral', alpha=0.8)
    ax4.set_xlabel('Age Group')
    ax4.set_ylabel('Disease Rate (%)')
    ax4.set_title('Disease Rate by Age Group', fontweight='bold')
    ax4.set_xticklabels(age_disease.index, rotation=45)
    ax4.grid(alpha=0.3, axis='y')
    
    # Add values on bars
    for i, v in enumerate(age_disease.values):
        ax4.text(i, v, f'{v:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('02_demographics.png', dpi=300, bbox_inches='tight')
    plt.show()


def analyze_medical_factors(df):
    """Analyze BP, cholesterol, glucose, BMI."""
    
    print("MEDICAL FACTORS ANALYSIS")
    
    # Blood Pressure
    print("\nBlood Pressure:")
    print(f"  Systolic - Mean: {df['ap_hi'].mean():.1f}, Std: {df['ap_hi'].std():.1f}")
    print(f"  Diastolic - Mean: {df['ap_lo'].mean():.1f}, Std: {df['ap_lo'].std():.1f}")
    
    # By disease status
    print("\n  With Disease:")
    print(f"    Systolic: {df[df['cardio']==1]['ap_hi'].mean():.1f}")
    print(f"    Diastolic: {df[df['cardio']==1]['ap_lo'].mean():.1f}")
    
    print("  Without Disease:")
    print(f"    Systolic: {df[df['cardio']==0]['ap_hi'].mean():.1f}")
    print(f"    Diastolic: {df[df['cardio']==0]['ap_lo'].mean():.1f}")
    
    # BP Category
    if 'bp_category' in df.columns:
        print("\nBlood Pressure Categories:")
        bp_counts = df['bp_category'].value_counts()
        for category, count in bp_counts.items():
            disease_rate = df[df['bp_category']==category]['cardio'].mean()
            print(f"  {category}: {count:,} ({disease_rate:.1%} disease rate)")
    
    # Cholesterol
    print("\nCholesterol Levels:")
    chol_labels = {1: 'Normal', 2: 'Above Normal', 3: 'Well Above Normal'}
    for level in sorted(df['cholesterol'].unique()):
        count = (df['cholesterol'] == level).sum()
        disease_rate = df[df['cholesterol'] == level]['cardio'].mean()
        print(f"  {chol_labels[level]}: {count:,} ({disease_rate:.1%} disease rate)")
    
    # Glucose
    print("\nGlucose Levels:")
    gluc_labels = {1: 'Normal', 2: 'Above Normal', 3: 'Well Above Normal'}
    for level in sorted(df['gluc'].unique()):
        count = (df['gluc'] == level).sum()
        disease_rate = df[df['gluc'] == level]['cardio'].mean()
        print(f"  {gluc_labels[level]}: {count:,} ({disease_rate:.1%} disease rate)")
    
    # BMI
    print("\nBMI Analysis:")
    print(df['bmi'].describe())
    
    # BMI categories
    df['bmi_category'] = pd.cut(df['bmi'], 
                                 bins=[0, 18.5, 25, 30, 100],
                                 labels=['Underweight', 'Normal', 'Overweight', 'Obese'])
    
    print("\nBMI Categories:")
    for category in ['Underweight', 'Normal', 'Overweight', 'Obese']:
        count = (df['bmi_category'] == category).sum()
        disease_rate = df[df['bmi_category'] == category]['cardio'].mean()
        print(f"  {category}: {count:,} ({disease_rate:.1%} disease rate)")
    
    # Visualizations
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. BP comparison
    ax1 = axes[0, 0]
    bp_data = [
        df[df['cardio']==0]['ap_hi'],
        df[df['cardio']==1]['ap_hi'],
        df[df['cardio']==0]['ap_lo'],
        df[df['cardio']==1]['ap_lo']
    ]
    positions = [1, 2, 4, 5]
    bp = ax1.boxplot(bp_data, positions=positions, widths=0.6, patch_artist=True)
    for patch, color in zip(bp['boxes'], ['#2ecc71', '#e74c3c', '#2ecc71', '#e74c3c']):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax1.set_xticks([1.5, 4.5])
    ax1.set_xticklabels(['Systolic', 'Diastolic'])
    ax1.set_ylabel('Blood Pressure (mmHg)')
    ax1.set_title('Blood Pressure by Disease Status', fontweight='bold')
    ax1.legend([bp['boxes'][0], bp['boxes'][1]], ['No Disease', 'Disease'])
    ax1.grid(alpha=0.3)
    
    # 2. Cholesterol
    ax2 = axes[0, 1]
    chol_disease = df.groupby('cholesterol')['cardio'].mean() * 100
    ax2.bar([1, 2, 3], chol_disease.values, color=['#2ecc71', '#f39c12', '#e74c3c'], alpha=0.8)
    ax2.set_xlabel('Cholesterol Level')
    ax2.set_ylabel('Disease Rate (%)')
    ax2.set_title('Disease Rate by Cholesterol Level', fontweight='bold')
    ax2.set_xticks([1, 2, 3])
    ax2.set_xticklabels(['Normal', 'Above\nNormal', 'Well Above\nNormal'])
    ax2.grid(alpha=0.3, axis='y')
    for i, v in enumerate(chol_disease.values):
        ax2.text(i+1, v, f'{v:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    # 3. Glucose
    ax3 = axes[0, 2]
    gluc_disease = df.groupby('gluc')['cardio'].mean() * 100
    ax3.bar([1, 2, 3], gluc_disease.values, color=['#2ecc71', '#f39c12', '#e74c3c'], alpha=0.8)
    ax3.set_xlabel('Glucose Level')
    ax3.set_ylabel('Disease Rate (%)')
    ax3.set_title('Disease Rate by Glucose Level', fontweight='bold')
    ax3.set_xticks([1, 2, 3])
    ax3.set_xticklabels(['Normal', 'Above\nNormal', 'Well Above\nNormal'])
    ax3.grid(alpha=0.3, axis='y')
    for i, v in enumerate(gluc_disease.values):
        ax3.text(i+1, v, f'{v:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    # 4. BMI distribution
    ax4 = axes[1, 0]
    df[df['cardio']==0]['bmi'].hist(bins=30, alpha=0.6, label='No Disease', 
                                     color='#2ecc71', ax=ax4)
    df[df['cardio']==1]['bmi'].hist(bins=30, alpha=0.6, label='Disease', 
                                     color='#e74c3c', ax=ax4)
    ax4.set_xlabel('BMI')
    ax4.set_ylabel('Frequency')
    ax4.set_title('BMI Distribution by Disease Status', fontweight='bold')
    ax4.legend()
    ax4.grid(alpha=0.3)
    
    # 5. BMI categories
    ax5 = axes[1, 1]
    bmi_disease = df.groupby('bmi_category')['cardio'].mean() * 100
    bmi_disease.plot(kind='bar', ax=ax5, color='steelblue', alpha=0.8)
    ax5.set_xlabel('BMI Category')
    ax5.set_ylabel('Disease Rate (%)')
    ax5.set_title('Disease Rate by BMI Category', fontweight='bold')
    ax5.set_xticklabels(bmi_disease.index, rotation=45)
    ax5.grid(alpha=0.3, axis='y')
    for i, v in enumerate(bmi_disease.values):
        ax5.text(i, v, f'{v:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    # 6. BP Category (if exists)
    if 'bp_category' in df.columns:
        ax6 = axes[1, 2]
        bp_cat_disease = df.groupby('bp_category')['cardio'].mean() * 100
        bp_cat_disease = bp_cat_disease.sort_values()
        bp_cat_disease.plot(kind='barh', ax=ax6, color='coral', alpha=0.8)
        ax6.set_xlabel('Disease Rate (%)')
        ax6.set_ylabel('BP Category')
        ax6.set_title('Disease Rate by BP Category', fontweight='bold')
        ax6.grid(alpha=0.3, axis='x')
        for i, v in enumerate(bp_cat_disease.values):
            ax6.text(v, i, f' {v:.1f}%', va='center', fontweight='bold')
    else:
        fig.delaxes(axes[1, 2])
    
    plt.tight_layout()
    plt.savefig('03_medical_factors.png', dpi=300, bbox_inches='tight')
    plt.show()


def analyze_lifestyle_factors(df):
    """Analyze smoking, alcohol, physical activity."""
    
    print("LIFESTYLE FACTORS ANALYSIS")
    
    lifestyle_vars = {
        'smoke': {0: 'Non-smoker', 1: 'Smoker'},
        'alco': {0: 'No Alcohol', 1: 'Alcohol'},
        'active': {0: 'Inactive', 1: 'Active'}
    }
    
    for var, labels in lifestyle_vars.items():
        print(f"\n{var.upper()}:")
        for value, label in labels.items():
            count = (df[var] == value).sum()
            pct = count / len(df) * 100
            disease_rate = df[df[var] == value]['cardio'].mean() * 100
            print(f"  {label}: {count:,} ({pct:.1f}%) - Disease rate: {disease_rate:.1f}%")
    
    # Combined lifestyle risk
    print("\nCombined Lifestyle Risk Profile:")
    df['lifestyle_risk_count'] = df['smoke'] + df['alco'] + (1 - df['active'])
    
    for risk_count in sorted(df['lifestyle_risk_count'].unique()):
        count = (df['lifestyle_risk_count'] == risk_count).sum()
        disease_rate = df[df['lifestyle_risk_count'] == risk_count]['cardio'].mean() * 100
        print(f"  {int(risk_count)} risk factors: {count:,} - Disease rate: {disease_rate:.1f}%")
    
    # Visualizations
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # 1. Smoking
    ax1 = axes[0, 0]
    smoke_disease = df.groupby('smoke')['cardio'].mean() * 100
    colors_smoke = ['#2ecc71', '#e74c3c']
    ax1.bar(['Non-smoker', 'Smoker'], smoke_disease.values, color=colors_smoke, alpha=0.8)
    ax1.set_ylabel('Disease Rate (%)')
    ax1.set_title('Disease Rate by Smoking Status', fontweight='bold')
    ax1.grid(alpha=0.3, axis='y')
    for i, v in enumerate(smoke_disease.values):
        ax1.text(i, v, f'{v:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    # 2. Alcohol
    ax2 = axes[0, 1]
    alco_disease = df.groupby('alco')['cardio'].mean() * 100
    colors_alco = ['#2ecc71', '#e74c3c']
    ax2.bar(['No Alcohol', 'Alcohol'], alco_disease.values, color=colors_alco, alpha=0.8)
    ax2.set_ylabel('Disease Rate (%)')
    ax2.set_title('Disease Rate by Alcohol Consumption', fontweight='bold')
    ax2.grid(alpha=0.3, axis='y')
    for i, v in enumerate(alco_disease.values):
        ax2.text(i, v, f'{v:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    # 3. Physical Activity
    ax3 = axes[1, 0]
    active_disease = df.groupby('active')['cardio'].mean() * 100
    colors_active = ['#e74c3c', '#2ecc71']
    ax3.bar(['Inactive', 'Active'], active_disease.values, color=colors_active, alpha=0.8)
    ax3.set_ylabel('Disease Rate (%)')
    ax3.set_title('Disease Rate by Physical Activity', fontweight='bold')
    ax3.grid(alpha=0.3, axis='y')
    for i, v in enumerate(active_disease.values):
        ax3.text(i, v, f'{v:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    # 4. Combined lifestyle risk
    ax4 = axes[1, 1]
    risk_disease = df.groupby('lifestyle_risk_count')['cardio'].mean() * 100
    ax4.plot(risk_disease.index, risk_disease.values, marker='o', linewidth=2, 
            markersize=10, color='#e74c3c')
    ax4.set_xlabel('Number of Lifestyle Risk Factors')
    ax4.set_ylabel('Disease Rate (%)')
    ax4.set_title('Disease Rate vs. Lifestyle Risk Accumulation', fontweight='bold')
    ax4.set_xticks([0, 1, 2, 3])
    ax4.grid(alpha=0.3)
    for x, y in zip(risk_disease.index, risk_disease.values):
        ax4.text(x, y+1, f'{y:.1f}%', ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('04_lifestyle_factors.png', dpi=300, bbox_inches='tight')
    plt.show()


df = load_and_prepare_data('csv/cardio.csv')
analyze_target_distribution(df)
analyze_demographics(df)
analyze_medical_factors(df)
analyze_lifestyle_factors(df)