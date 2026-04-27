"""
Generate synthetic hospital visit data for Afya Pap
Creates realistic MTRH-style patient queue data
"""

import pandas as pd
import numpy as np
from faker import Faker
from datetime import datetime, timedelta
import os
import warnings
warnings.filterwarnings('ignore')

fake = Faker()
np.random.seed(42)

def generate_hospital_data(num_visits=2000):
    """
    Generate realistic hospital visit data
    Simulates MTRH OPD patient flow patterns
    """
    
    # Hospital configuration
    departments = ['OPD', 'Maternity', 'Pediatrics', 'Surgery', 'Dental', 'Pharmacy']
    triage_levels = ['Emergency', 'Urgent', 'Semi-Urgent', 'Non-Urgent']
    doctors = ['Dr. Kamau', 'Dr. Achieng', 'Dr. Otieno', 'Dr. Njeri', 'Dr. Kiprotich']
    
    # Department probabilities (OPD is busiest)
    dept_probs = [0.4, 0.2, 0.15, 0.1, 0.1, 0.05]
    
    # Triage probabilities (most patients are non-urgent)
    triage_probs = [0.05, 0.15, 0.3, 0.5]
    
    visits = []
    start_date = datetime(2025, 1, 1, 7, 0)  # Hospital opens at 7 AM
    
    print(f"🏥 Generating {num_visits} patient visits for Afya Pap...")
    
    # Track patients per day for realistic scheduling
    patients_per_day = 100  # ~100 patients per day for 20 days
    current_patient_day = 0
    
    for i in range(num_visits):
        # Which day is this patient on?
        day_number = int(i // patients_per_day)
        
        # Patient demographics
        gender = str(np.random.choice(['M', 'F'], p=[0.45, 0.55]))
        age = int(np.random.randint(1, 85))
        
        # Assign department and triage
        dept = str(np.random.choice(departments, p=dept_probs))
        triage = str(np.random.choice(triage_levels, p=triage_probs))
        
        # Generate arrival time - hospital hours 7 AM to 5 PM
        # Peak hours distribution
        hour_weights = [
            (7, 0.03), (8, 0.08), (9, 0.15), (10, 0.18), 
            (11, 0.15), (12, 0.12), (13, 0.08), (14, 0.07),
            (15, 0.06), (16, 0.05), (17, 0.03)
        ]
        
        hours = [h for h, _ in hour_weights]
        probs = [p for _, p in hour_weights]
        
        arrival_hour = int(np.random.choice(hours, p=probs))
        arrival_minute = int(np.random.randint(0, 60))
        
        # Calculate arrival datetime
        arrival = start_date + timedelta(days=day_number, hours=arrival_hour, minutes=arrival_minute)
        
        # Calculate realistic wait time
        # Base wait by triage
        if triage == 'Emergency':
            base_wait = int(np.random.randint(3, 20))  # 3-20 mins
        elif triage == 'Urgent':
            base_wait = int(np.random.randint(15, 60))  # 15-60 mins
        elif triage == 'Semi-Urgent':
            base_wait = int(np.random.randint(45, 150))  # 45-150 mins
        else:  # Non-Urgent
            base_wait = int(np.random.randint(60, 300))  # 60-300 mins
        
        # Department multiplier
        dept_multiplier = {
            'OPD': 1.3,
            'Maternity': 0.8,
            'Pediatrics': 0.9,
            'Surgery': 1.5,
            'Dental': 0.7,
            'Pharmacy': 0.5
        }[dept]
        
        # Peak hour multiplier (9-11 AM)
        if 9 <= arrival_hour <= 11:
            hour_multiplier = 1.4
        elif 11 <= arrival_hour <= 14:
            hour_multiplier = 1.2
        else:
            hour_multiplier = 0.9
        
        # Weekend wait is usually longer
        is_weekend = bool(arrival.weekday() >= 5)
        weekend_multiplier = 1.3 if is_weekend else 1.0
        
        # Calculate final wait time
        wait_mins = int(base_wait * dept_multiplier * hour_multiplier * weekend_multiplier)
        wait_mins = max(3, min(wait_mins, 480))  # Between 3 mins and 8 hours
        
        # Calculate seen time
        seen_time = arrival + timedelta(minutes=wait_mins)
        
        # Assign doctor (weighted by department workload)
        if dept in ['OPD', 'Pediatrics']:
            doctor = str(np.random.choice(doctors[:3]))  # Top 3 doctors for busy depts
        else:
            doctor = str(np.random.choice(doctors))
        
        # Calculate satisfaction (inverse to wait time)
        if wait_mins <= 30:
            satisfaction = int(np.random.randint(4, 6))  # 4-5
        elif wait_mins <= 120:
            satisfaction = int(np.random.randint(2, 5))  # 2-4
        elif wait_mins <= 240:
            satisfaction = int(np.random.randint(1, 4))  # 1-3
        else:
            satisfaction = int(np.random.randint(1, 3))  # 1-2
        
        # Create visit record
        visit = {
            'Patient_ID': f"P{i+1:05d}",
            'Name': fake.name(),
            'Age': age,
            'Gender': gender,
            'Phone': f"+254{int(np.random.randint(700000000, 799999999))}",
            'Department': dept,
            'Triage_Level': triage,
            'Arrival_Time': arrival.strftime('%Y-%m-%d %H:%M:%S'),
            'Wait_Mins': wait_mins,
            'Seen_Time': seen_time.strftime('%Y-%m-%d %H:%M:%S'),
            'Doctor': doctor,
            'DayOfWeek': arrival.strftime('%A'),
            'IsWeekend': is_weekend,
            'Satisfaction_Score': satisfaction
        }
        
        visits.append(visit)
        
        # Progress indicator
        if (i + 1) % 500 == 0:
            print(f"   Generated {i+1}/{num_visits} records...")
    
    # Create DataFrame
    df = pd.DataFrame(visits)
    
    # Sort by arrival time for realism
    df = df.sort_values('Arrival_Time').reset_index(drop=True)
    
    # Save to CSV
    os.makedirs('data/sample', exist_ok=True)
    filepath = 'data/sample/hospital_visits.csv'
    df.to_csv(filepath, index=False)
    
    # Print statistics
    print(f"\n✅ Generated {len(df)} patient visits")
    print(f"📅 Date Range: {df['Arrival_Time'].min()} to {df['Arrival_Time'].max()}")
    print(f"\n📊 Wait Time Statistics:")
    print(f"   Overall Average: {df['Wait_Mins'].mean():.0f} mins ({df['Wait_Mins'].mean()/60:.1f} hrs)")
    print(f"   Emergency: {df[df['Triage_Level']=='Emergency']['Wait_Mins'].mean():.0f} mins")
    print(f"   Urgent: {df[df['Triage_Level']=='Urgent']['Wait_Mins'].mean():.0f} mins")
    print(f"   Semi-Urgent: {df[df['Triage_Level']=='Semi-Urgent']['Wait_Mins'].mean():.0f} mins")
    print(f"   Non-Urgent: {df[df['Triage_Level']=='Non-Urgent']['Wait_Mins'].mean():.0f} mins")
    
    print(f"\n📈 Department Averages:")
    for dept in departments:
        dept_avg = df[df['Department']==dept]['Wait_Mins'].mean()
        print(f"   {dept}: {dept_avg:.0f} mins")
    
    overcrowded = len(df[df['Wait_Mins'] > 240])
    print(f"\n⚠️  Overcrowding:")
    print(f"   Patients >4hrs: {overcrowded} ({overcrowded/len(df)*100:.1f}%)")
    print(f"   Patients >6hrs: {len(df[df['Wait_Mins'] > 360])}")
    
    print(f"\n💾 Data saved to: {filepath}")
    print(f"   File size: {os.path.getsize(filepath)/1024:.1f} KB")
    
    return df

if __name__ == "__main__":
    df = generate_hospital_data(2000)
    
    # Display sample
    print("\n" + "="*80)
    print("📋 SAMPLE RECORDS (First 10):")
    print("="*80)
    print(df[['Patient_ID', 'Department', 'Triage_Level', 'Arrival_Time', 'Wait_Mins', 'Satisfaction_Score']].head(10))
    
    # Department breakdown
    print("\n" + "="*80)
    print("📊 DEPARTMENT BREAKDOWN:")
    print("="*80)
    dept_stats = df.groupby('Department').agg({
        'Patient_ID': 'count',
        'Wait_Mins': ['mean', 'median', 'min', 'max'],
        'Satisfaction_Score': 'mean'
    }).round(1)
    dept_stats.columns = ['Count', 'Avg Wait', 'Median Wait', 'Min Wait', 'Max Wait', 'Avg Satisfaction']
    print(dept_stats)
    
    # Hourly breakdown
    print("\n" + "="*80)
    print("⏰ HOURLY PATIENT DISTRIBUTION:")
    print("="*80)
    df['Hour'] = pd.to_datetime(df['Arrival_Time']).dt.hour
    hourly = df.groupby('Hour').agg({
        'Patient_ID': 'count',
        'Wait_Mins': 'mean'
    }).round(0)
    hourly.columns = ['Patients', 'Avg Wait']
    
    max_patients = hourly['Patients'].max()
    for hour, row in hourly.iterrows():
        bar_length = int((row['Patients'] / max_patients) * 30)
        bar = '█' * bar_length
        print(f"   {int(hour):2d}:00 | {bar} {int(row['Patients']):3d} patients (Avg wait: {int(row['Avg Wait'])} mins)")
    
    print("\n✅ Data generation complete! Run 'streamlit run app.py' to launch the dashboard.")