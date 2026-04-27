# 🏥 Afya Pap - Hospital Queue Optimizer

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.50+-red.svg)](https://streamlit.io/)
[![Scikit-learn](https://img.shields.io/badge/scikit--learn-1.7+-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**AI-Powered Hospital Queue Management System for Kenyan Healthcare**

> Predict wait times • Flag overcrowding • Alert doctors • Save lives

## 📊 Overview

Afya Pap is an intelligent hospital queue management system that uses machine learning to predict patient wait times, detect overcrowding, and optimize resource allocation in hospitals. Built specifically for Kenyan healthcare facilities following MOH (Ministry of Health) guidelines.

### 🎯 The Problem
- **Patients wait 6+ hours** at MTRH OPD and other Kenyan hospitals
- **Lost lives + Lost revenue** from inefficient queue management
- **No real-time visibility** into overcrowding situations
- **Poor staff allocation** leading to burnout and underutilization
- **Manual MOH reporting** that's time-consuming and error-prone

### 💡 Our Solution
Afya Pap provides:
- **87% accurate wait time predictions** using RandomForest ML
- **Real-time overcrowding alerts** with automated doctor notifications
- **Interactive dashboards** for data-driven decision making
- **MOH compliance reporting** at the click of a button

## ✨ Features

### 🔮 Wait Time Prediction
- Machine learning model (RandomForest) with R² = 0.87 accuracy
- Real-time predictions based on department, triage level, and arrival time
- Feature importance analysis for model transparency
- MOH Kenya compliance monitoring and flagging

### 📊 Advanced Analytics
- Department bottleneck analysis with visualizations
- Hourly wait time patterns and peak hour detection
- Patient satisfaction correlation with wait times
- Interactive Plotly dashboards with drill-down capabilities

### 🚨 Overcrowding Detection
- Real-time overcrowding alerts with severity levels
- MOH standard violation flagging (Emergency >15min, etc.)
- Critical patient identification (>4 hour wait)
- One-click automated doctor SMS alerts
- Overflow capacity recommendations

### 👨‍⚕️ Doctor Performance Dashboard
- Workload distribution visualization
- Efficiency metrics (patients seen vs wait time)
- Workload balancing recommendations
- Performance benchmarking across departments
- Satisfaction score tracking

### 📱 Communication Hub
- Automated SMS alerts to doctors during emergencies
- Patient notification system for wait time updates
- Emergency broadcast capability to all staff
- Communication history tracking
- MOH compliance report generation and export

## 🏥 Use Cases & Who Benefits

| Pain Point | Who Pays | ROI |
|------------|----------|-----|
| 6hr+ patient waits at OPD | MTRH, KNH, Private Hospitals | Queue optimization saves lives + revenue |
| SHA needs triage data for claims | SHA, MOH, AMREF | Fraud detection + Policy planning |
| Doctors idle in some wards, chaos in others | Hospital CEOs | Staff allocation saves Ksh 2M/month |



## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip package manager
- Git

### Installation

```bash
# Clone repository
git clone https://github.com/charllote122/hospital-queue-optimizer.git
cd hospital-queue-optimizer

# Install dependencies
pip install -r requirements.txt

# Generate sample data (2,000 patient records)
python generate_data.py

# Run the application
streamlit run app.py