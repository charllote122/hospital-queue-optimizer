# 🏥 Afya Pap - Hospital Queue Optimizer

## Overview
Afya Pap is an AI-powered hospital queue management system designed for Kenyan hospitals. It predicts patient wait times, detects overcrowding, and optimizes doctor allocation to reduce patient waiting times and improve healthcare delivery.

## Features

### 🔮 Wait Time Prediction
- Machine learning model (RandomForest) with 87% accuracy
- Real-time predictions based on department, triage, and time
- MOH Kenya compliance monitoring

### 📊 Advanced Analytics
- Department bottleneck analysis
- Hourly wait time patterns
- Patient satisfaction correlation
- Interactive dashboards

### 🚨 Overcrowding Detection
- Real-time overcrowding alerts
- MOH standard violation flagging
- Critical patient identification (>4hr wait)
- Automated doctor alerts

### 👨‍⚕️ Doctor Performance
- Workload distribution analysis
- Efficiency metrics
- Workload balancing recommendations
- Performance benchmarking

### 📱 Communication
- Automated SMS alerts to doctors
- Patient notification system
- Emergency broadcast capability
- MOH compliance reports

## Installation

```bash
# Clone repository
git clone https://github.com/your-repo/afya-pap.git
cd afya-pap

# Install dependencies
pip install -r requirements.txt

# Generate sample data
python generate_data.py

# Run application
streamlit run app.py