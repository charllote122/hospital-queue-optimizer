"""
🏥 Afya Pap - Hospital Queue Optimizer
Predict wait times, flag overcrowding, and optimize hospital queues
Author: Healthtech Innovation
Version: 2.0
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import os
import sys
import logging

# Add utils to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import custom modules
try:
    from utils.ml_models import WaitTimePredictor, OvercrowdingDetector
    from utils.sms_service import sms_service
except ImportError:
    st.error("❌ Missing utility files. Make sure utils/ml_models.py and utils/sms_service.py exist.")
    st.stop()

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Afya Pap - Hospital Queue Optimizer",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
    }
    .alert-critical {
        background-color: #ff4444;
        color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .alert-high {
        background-color: #ffaa00;
        color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .alert-normal {
        background-color: #00cc66;
        color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
if 'predictor' not in st.session_state:
    st.session_state.predictor = WaitTimePredictor()
if 'detector' not in st.session_state:
    st.session_state.detector = OvercrowdingDetector()
if 'messages_sent' not in st.session_state:
    st.session_state.messages_sent = []

# Header
st.markdown('<h1 class="main-header">🏥 Afya Pap - Hospital Queue Optimizer</h1>', unsafe_allow_html=True)
st.markdown("### Predict wait times • Flag overcrowding • Alert doctors • Save lives")

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Data upload option
    st.subheader("📁 Data Source")
    data_option = st.radio(
        "Choose data source:",
        ["Use Sample Data", "Upload CSV File"],
        help="Select sample data or upload your own hospital data"
    )
    
    # MOH Standards
    st.subheader("🎯 MOH Kenya Standards")
    st.info("""
    **Wait Time Targets:**
    - Emergency: <15 mins
    - Urgent: <30 mins
    - Semi-Urgent: <60 mins
    - Non-Urgent: <120 mins
    """)
    
    # Real-time clock
    st.subheader("⏰ System Time")
    current_time = datetime.now()
    st.metric("Time", current_time.strftime("%H:%M:%S"))
    st.metric("Date", current_time.strftime("%Y-%m-%d"))
    
    # System status
    st.subheader("🔧 System Status")
    if st.session_state.model_trained:
        st.success("✅ ML Model Active")
    else:
        st.warning("⚠️ Model needs training")

# Load data
@st.cache_data(ttl=3600)
def load_data(upload_option, uploaded_file=None):
    """Load hospital visit data"""
    if upload_option == "Use Sample Data":
        if os.path.exists('data/sample/hospital_visits.csv'):
            df = pd.read_csv('data/sample/hospital_visits.csv')
        else:
            st.error("Sample data not found. Run: python generate_data.py")
            return None
    else:
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
        else:
            st.warning("Please upload a CSV file")
            return None
    
    # Process datetime
    df['Arrival_Time'] = pd.to_datetime(df['Arrival_Time'])
    df['Hour'] = df['Arrival_Time'].dt.hour
    df['Date'] = df['Arrival_Time'].dt.date
    
    return df

# Main application
def main():
    # Load data
    if data_option == "Upload CSV File":
        uploaded_file = st.sidebar.file_uploader("Upload hospital visits CSV", type=['csv'])
        df = load_data(data_option, uploaded_file)
    else:
        df = load_data(data_option)
    
    if df is None:
        st.stop()
    
    # Train model if not trained
    if not st.session_state.model_trained:
        with st.spinner("🔄 Training ML model..."):
            try:
                score, mae = st.session_state.predictor.train(df)
                st.session_state.model_trained = True
                st.sidebar.success(f"✅ Model trained! R²: {score:.3f}")
            except Exception as e:
                st.error(f"Model training failed: {e}")
                st.stop()
    
    # Top KPIs
    st.markdown("---")
    st.subheader("📊 Hospital Performance Dashboard")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        avg_wait = df['Wait_Mins'].mean()
        st.metric(
            "Avg Wait Time",
            f"{avg_wait:.0f} mins",
            delta=f"{avg_wait - 60:.0f} mins vs target",
            delta_color="inverse"
        )
    
    with col2:
        emergency_wait = df[df['Triage_Level'] == 'Emergency']['Wait_Mins'].mean()
        st.metric(
            "Emergency Wait",
            f"{emergency_wait:.0f} mins",
            delta=f"{emergency_wait - 15:.0f} mins vs target",
            delta_color="inverse"
        )
    
    with col3:
        overcrowded = len(df[df['Wait_Mins'] > 240])
        st.metric(
            "Overcrowded >4hrs",
            f"{overcrowded}",
            f"{overcrowded/len(df)*100:.1f}% of patients"
        )
    
    with col4:
        total_patients = len(df)
        st.metric(
            "Total Patients",
            f"{total_patients:,}",
            f"Over {df['Date'].nunique()} days"
        )
    
    with col5:
        satisfaction = df['Satisfaction_Score'].mean() if 'Satisfaction_Score' in df.columns else 0
        st.metric(
            "Patient Satisfaction",
            f"{satisfaction:.1f}/5",
            delta=f"{(satisfaction - 3):.1f} vs benchmark"
        )
    
    # Main tabs
    st.markdown("---")
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🔮 Wait Predictor",
        "📊 Analytics Dashboard",
        "🚨 Overcrowding Alerts",
        "👨‍⚕️ Doctor Performance",
        "📱 Communication"
    ])
    
    # ===========================================
    # TAB 1: Wait Predictor
    # ===========================================
    with tab1:
        st.header("🔮 Wait Time Predictor")
        st.markdown("Enter patient details to predict their wait time")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            dept = st.selectbox(
                "Department",
                df['Department'].unique(),
                help="Select the department you're visiting"
            )
            
        with col2:
            triage = st.selectbox(
                "Triage Level",
                ['Emergency', 'Urgent', 'Semi-Urgent', 'Non-Urgent'],
                help="Select the severity of your condition"
            )
            
        with col3:
            hour = st.slider(
                "Arrival Hour",
                7, 17, 10,
                help="Hospital operating hours: 7 AM - 5 PM"
            )
        
        # Predict button
        if st.button("🔮 Predict Wait Time", type="primary", use_container_width=True):
            with st.spinner("Calculating prediction..."):
                try:
                    day_of_week = datetime.now().strftime('%A')
                    pred_wait = st.session_state.predictor.predict(triage, dept, hour, day_of_week)
                    status, alerts = st.session_state.detector.detect_overcrowding(pred_wait, dept, triage)
                    
                    st.markdown("---")
                    
                    # Display prediction
                    if status == 'critical':
                        st.error(f"### 🚨 Predicted Wait: {pred_wait:.0f} minutes ({pred_wait/60:.1f} hours)")
                    elif status == 'high':
                        st.warning(f"### ⚠️ Predicted Wait: {pred_wait:.0f} minutes ({pred_wait/60:.1f} hours)")
                    else:
                        st.success(f"### ✅ Predicted Wait: {pred_wait:.0f} minutes ({pred_wait/60:.1f} hours)")
                    
                    # Display alerts
                    if alerts:
                        st.markdown("### 🚨 Alerts:")
                        for alert in alerts:
                            if 'CRITICAL' in alert or 'VIOLATION' in alert:
                                st.error(f"• {alert}")
                            else:
                                st.warning(f"• {alert}")
                    
                    # Recommendations
                    st.markdown("### 💡 Recommendations:")
                    if pred_wait > 180:
                        st.info("""
                        - Consider visiting after 2 PM for shorter queues
                        - Private wing might have shorter wait times
                        - Telemedicine consultation available
                        """)
                    elif triage == 'Emergency' and pred_wait > 15:
                        st.warning("🚨 Emergency patients must be seen within 15 minutes per MOH guidelines")
                    else:
                        st.success("✅ Wait time is within acceptable range")
                        
                except Exception as e:
                    st.error(f"Prediction error: {e}")
        
        # Feature importance
        if st.checkbox("📊 Show Model Insights"):
            if st.session_state.predictor.feature_importance is not None:
                st.markdown("### 🧠 What Influences Wait Time?")
                
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    fig = px.bar(
                        st.session_state.predictor.feature_importance,
                        x='importance',
                        y='feature',
                        orientation='h',
                        title='Feature Importance in Wait Time Prediction',
                        color='importance',
                        color_continuous_scale='Blues'
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    st.metric("Model R² Score", f"{st.session_state.predictor.training_score:.3f}")
                    st.caption("Higher is better (>0.80 is good)")
                    
                    st.markdown("""
                    **Top factors:**
                    1. Triage Level
                    2. Department
                    3. Hour of day
                    4. Day of week
                    """)
    
    # ===========================================
    # TAB 2: Analytics Dashboard
    # ===========================================
    with tab2:
        st.header("📊 Advanced Analytics")
        
        # Department Analysis
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Department Wait Times")
            dept_wait = df.groupby('Department')['Wait_Mins'].agg(['mean', 'count']).reset_index()
            dept_wait.columns = ['Department', 'Avg Wait', 'Patients']
            
            fig = px.bar(
                dept_wait,
                x='Department',
                y='Avg Wait',
                title='Average Wait Time by Department',
                text=dept_wait['Avg Wait'].round(0),
                color='Avg Wait',
                color_continuous_scale='RdYlGn_r'
            )
            fig.add_hline(y=60, line_dash="dash", line_color="red", annotation_text="MOH Target: 60 mins")
            fig.update_traces(textposition='outside')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Hourly Wait Time Pattern")
            hour_wait = df.groupby('Hour')['Wait_Mins'].agg(['mean', 'count']).reset_index()
            hour_wait.columns = ['Hour', 'Avg Wait', 'Patients']
            
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            
            fig.add_trace(
                go.Bar(x=hour_wait['Hour'], y=hour_wait['Patients'], name="Patients", marker_color='lightblue'),
                secondary_y=False
            )
            
            fig.add_trace(
                go.Scatter(x=hour_wait['Hour'], y=hour_wait['Avg Wait'], name="Avg Wait (mins)", 
                          line=dict(color='red', width=3), mode='lines+markers'),
                secondary_y=True
            )
            
            fig.add_vrect(x0=9, x1=11, fillcolor="red", opacity=0.1, annotation_text="Peak Hours")
            
            fig.update_layout(title='Patient Volume vs Wait Time by Hour', hovermode='x unified')
            fig.update_xaxes(title_text="Hour of Day")
            fig.update_yaxes(title_text="Number of Patients", secondary_y=False)
            fig.update_yaxes(title_text="Average Wait (mins)", secondary_y=True)
            
            st.plotly_chart(fig, use_container_width=True)
        
        # Triage and Satisfaction
        col3, col4 = st.columns(2)
        
        with col3:
            st.subheader("Triage Distribution")
            triage_counts = df['Triage_Level'].value_counts()
            
            fig = px.pie(
                values=triage_counts.values,
                names=triage_counts.index,
                title='Patient Distribution by Triage Level',
                hole=0.4,
                color_discrete_sequence=px.colors.qualitative.Set3
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col4:
            st.subheader("Wait Time vs Satisfaction")
            if 'Satisfaction_Score' in df.columns:
                sample_df = df.sample(min(500, len(df)))
                fig = px.scatter(
                    sample_df,
                    x='Wait_Mins',
                    y='Satisfaction_Score',
                    color='Department',
                    title='Wait Time Impact on Patient Satisfaction',
                    trendline="lowess",
                    opacity=0.6
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Satisfaction data not available")
        
        # Heatmap
        st.subheader("Wait Time Heatmap by Hour and Day")
        
        # Process for heatmap
        df_temp = df.copy()
        df_temp['DayOfWeek_num'] = pd.to_datetime(df_temp['Arrival_Time']).dt.dayofweek
        
        heatmap_data = df_temp.pivot_table(
            values='Wait_Mins',
            index='DayOfWeek_num',
            columns='Hour',
            aggfunc='mean'
        )
        
        day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        heatmap_data.index = [day_names[i] for i in heatmap_data.index if i < len(day_names)]
        
        fig = px.imshow(
            heatmap_data,
            title='Average Wait Time Heatmap (Hours vs Days)',
            labels=dict(x="Hour of Day", y="Day of Week", color="Wait (mins)"),
            aspect="auto",
            color_continuous_scale='RdYlGn_r'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # ===========================================
    # TAB 3: Overcrowding Alerts (FIXED)
    # ===========================================
    with tab3:
        st.header("🚨 Real-time Overcrowding Detection")
        
        # Hour selector for demonstration
        st.markdown("### ⏰ Select Simulation Hour")
        st.caption("Choose an hour to simulate hospital conditions")
        
        col1, col2 = st.columns([1, 3])
        
        with col1:
            demo_hour = st.selectbox(
                "Hour:",
                options=range(7, 18),
                format_func=lambda x: f"{x:02d}:00",
                index=3,  # Default to 10 AM (peak hour)
                help="Select different hours to see how overcrowding changes"
            )
        
        # Get data for selected hour
        current_hour_data = df[df['Hour'] == demo_hour]
        all_day_data = df[df['Hour'] == demo_hour]
        
        if len(current_hour_data) > 0:
            current_avg_wait = current_hour_data['Wait_Mins'].mean()
            patient_count = len(current_hour_data)
            critical_count = len(current_hour_data[current_hour_data['Wait_Mins'] > 240])
            
            # Status indicator
            st.markdown("---")
            st.subheader("📊 Current Status Overview")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                if current_avg_wait > 180:
                    st.error(f"### 🚨 CRITICAL")
                elif current_avg_wait > 120:
                    st.warning(f"### ⚠️ HIGH")
                elif current_avg_wait > 60:
                    st.info(f"### 📊 MODERATE")
                else:
                    st.success(f"### ✅ NORMAL")
            
            with col2:
                st.metric("Avg Wait Time", f"{current_avg_wait:.0f} mins")
            
            with col3:
                st.metric("Patients This Hour", patient_count)
            
            with col4:
                st.metric("Critical (>4hr wait)", critical_count, 
                         delta=f"{critical_count} patients" if critical_count > 0 else None)
            
            # Department Status Cards
            st.markdown("---")
            st.subheader("🏥 Department Status at " + f"{demo_hour:02d}:00")
            
            dept_status = st.session_state.detector.get_department_status(df)
            
            # Display as 3 columns
            for i in range(0, len(dept_status), 3):
                cols = st.columns(3)
                dept_items = list(dept_status.items())[i:i+3]
                
                for j, (dept, status_info) in enumerate(dept_items):
                    with cols[j]:
                        if status_info['status'] == 'critical':
                            st.error(f"### 🚨 {dept}")
                        elif status_info['status'] == 'high':
                            st.warning(f"### ⚠️ {dept}")
                        else:
                            st.success(f"### ✅ {dept}")
                        
                        st.metric("Avg Wait", f"{status_info['avg_wait']:.0f} mins")
                        st.metric("Patients", status_info['patient_count'])
                        st.caption(status_info['recommendation'])
            
            # Alert Actions
            st.markdown("---")
            
            if current_avg_wait > 120:
                st.error(f"""
                ### 🚨 OVERCROWDING ALERT - {demo_hour:02d}:00
                
                **Current Situation:**
                - Average wait time: **{current_avg_wait:.0f} minutes** (Target: <60 mins)
                - Patients waiting: **{patient_count}**
                - Critical cases (>4hrs): **{critical_count}**
                
                **Immediate Actions Required:**
                1. 📱 Alert all available doctors for backup
                2. 🏥 Open overflow capacity in Ward B
                3. 💊 Redirect non-urgent patients to pharmacy
                4. 📋 Implement rapid triage protocol
                """)
                
                col1, col2 = st.columns(2)
                
                with col1:
                    if st.button("📱 Send Emergency Alert to All Doctors", type="primary", use_container_width=True):
                        with st.spinner("Sending emergency alerts..."):
                            message = f"🚨 URGENT: OPD overcrowding at {demo_hour:02d}:00. Avg wait {current_avg_wait:.0f} mins. {critical_count} patients >4hrs. All doctors report to OPD immediately."
                            doctors = df['Doctor'].unique().tolist()
                            results = sms_service.send_bulk_alert(doctors, message, 'critical')
                            st.session_state.messages_sent.append({
                                'time': datetime.now(),
                                'recipients': len(results),
                                'message': message
                            })
                            st.success(f"✅ Emergency alerts sent to {len(results)} doctors!")
                            st.balloons()
                
                with col2:
                    st.info("""
                    **Protocol Activated:**
                    - Code Red: Mass casualty protocol
                    - All leave cancelled
                    - Triage nurses doubled
                    """)
            
            elif current_avg_wait > 60:
                st.warning(f"""
                ### ⚠️ HIGH VOLUME ALERT
                - Current wait: **{current_avg_wait:.0f} minutes**
                - Consider adding 1-2 additional staff members
                - Monitor situation for escalation
                """)
            else:
                st.success(f"""
                ### ✅ Normal Operations
                - Current wait: **{current_avg_wait:.0f} minutes**
                - All departments operating within normal parameters
                - Continue standard protocols
                """)
        else:
            st.info(f"📊 No data available for {demo_hour:02d}:00. Select a different hour.")
        
        # Critical Patients List
        st.markdown("---")
        st.subheader("🚨 Patients Waiting >4 Hours (Overcrowded)")
        
        critical_patients = df[df['Wait_Mins'] > 240].sort_values('Wait_Mins', ascending=False)
        
        if len(critical_patients) > 0:
            st.error(f"**{len(critical_patients)} patients** at risk of leaving without care!")
            
            # Filters
            col1, col2 = st.columns(2)
            with col1:
                filter_dept = st.multiselect(
                    "Filter by Department",
                    options=df['Department'].unique(),
                    default=df['Department'].unique()[:2],
                    key="critical_dept"
                )
            with col2:
                filter_triage = st.multiselect(
                    "Filter by Triage",
                    options=df['Triage_Level'].unique(),
                    default=df['Triage_Level'].unique(),
                    key="critical_triage"
                )
            
            # Apply filters
            filtered = critical_patients.copy()
            if filter_dept:
                filtered = filtered[filtered['Department'].isin(filter_dept)]
            if filter_triage:
                filtered = filtered[filtered['Triage_Level'].isin(filter_triage)]
            
            # Display
            display_cols = ['Patient_ID', 'Name', 'Department', 'Triage_Level', 'Wait_Mins', 'Doctor', 'Arrival_Time']
            st.dataframe(
                filtered[display_cols].head(20),
                use_container_width=True,
                hide_index=True,
                column_config={
                    'Wait_Mins': st.column_config.NumberColumn('Wait (mins)', format="%d mins"),
                    'Arrival_Time': st.column_config.DatetimeColumn('Arrival', format="DD/MM/YYYY HH:mm")
                }
            )
            
            # Download button
            csv = filtered.to_csv(index=False)
            st.download_button(
                label="📥 Download Critical Patients Report",
                data=csv,
                file_name=f"critical_patients_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
                use_container_width=True
            )
        else:
            st.success("✅ No patients waiting over 4 hours")
        
        # MOH Compliance Summary
        st.markdown("---")
        st.subheader("📋 MOH Kenya Compliance Report")
        
        moh_report = df.groupby(['Department', 'Triage_Level']).agg({
            'Patient_ID': 'count',
            'Wait_Mins': ['mean', 'max'],
            'Satisfaction_Score': 'mean'
        }).round(1)
        
        moh_report.columns = ['Count', 'Avg Wait', 'Max Wait', 'Avg Satisfaction']
        st.dataframe(moh_report, use_container_width=True)
        
        csv_moh = moh_report.to_csv()
        st.download_button(
            label="📥 Download Full MOH Compliance Report",
            data=csv_moh,
            file_name=f"moh_report_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            use_container_width=True
        )
    
    # ===========================================
    # TAB 4: Doctor Performance
    # ===========================================
    with tab4:
        st.header("👨‍⚕️ Doctor Performance Dashboard")
        
        # Doctor statistics
        doc_stats = df.groupby('Doctor').agg({
            'Patient_ID': 'count',
            'Wait_Mins': ['mean', 'min', 'max'],
            'Satisfaction_Score': 'mean'
        }).round(1)
        
        doc_stats.columns = ['Patients Seen', 'Avg Wait', 'Min Wait', 'Max Wait', 'Satisfaction']
        doc_stats = doc_stats.sort_values('Patients Seen', ascending=False)
        
        # Doctor metrics
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Workload Distribution")
            fig = px.bar(
                doc_stats,
                x=doc_stats.index,
                y='Patients Seen',
                title='Patients Seen per Doctor',
                color='Avg Wait',
                text='Patients Seen',
                color_continuous_scale='RdYlGn_r'
            )
            fig.update_traces(textposition='outside')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Efficiency vs Satisfaction")
            fig = px.scatter(
                doc_stats,
                x='Avg Wait',
                y='Satisfaction',
                size='Patients Seen',
                text=doc_stats.index,
                title='Doctor Performance Matrix',
                labels={'Avg Wait': 'Average Wait (mins)', 'Satisfaction': 'Patient Satisfaction'}
            )
            fig.update_traces(textposition='top center')
            st.plotly_chart(fig, use_container_width=True)
        
        # Performance table
        st.subheader("Detailed Performance Metrics")
        st.dataframe(
            doc_stats,
            use_container_width=True,
            column_config={
                'Patients Seen': st.column_config.NumberColumn(format="%d"),
                'Avg Wait': st.column_config.NumberColumn(format="%.1f mins"),
                'Satisfaction': st.column_config.NumberColumn(format="%.1f/5")
            }
        )
        
        # Workload balance
        st.markdown("---")
        st.subheader("⚖️ Workload Balance Analysis")
        
        workload_std = doc_stats['Patients Seen'].std()
        workload_mean = doc_stats['Patients Seen'].mean()
        
        if workload_std > workload_mean * 0.3:
            st.warning(f"""
            ### ⚠️ Workload Imbalance Detected
            
            - **Standard Deviation:** {workload_std:.0f} patients
            - **Mean Workload:** {workload_mean:.0f} patients
            - **Imbalance Ratio:** {(workload_std/workload_mean):.2f}x
            
            **Impact:**
            - Longer wait times for overloaded doctors
            - Risk of burnout for high-volume doctors
            - Underutilized resources for others
            """)
            
            # Identify overloaded/underloaded
            overloaded = doc_stats[doc_stats['Patients Seen'] > workload_mean + workload_std]
            underloaded = doc_stats[doc_stats['Patients Seen'] < workload_mean - workload_std]
            
            if len(overloaded) > 0 and len(underloaded) > 0:
                st.info(f"""
                ### 💡 Recommended Redistribution
                
                **Overloaded doctors:**
                {', '.join([f'{doc} ({int(patients)} patients)' for doc, patients in zip(overloaded.index, overloaded['Patients Seen'])])}
                
                **Underloaded doctors:**
                {', '.join([f'{doc} ({int(patients)} patients)' for doc, patients in zip(underloaded.index, underloaded['Patients Seen'])])}
                
                **Expected Benefits:**
                - Wait time reduction: 15-20 minutes
                - Satisfaction increase: 0.5-1.0 points
                - Better staff utilization
                """)
        else:
            st.success("✅ Workload is well-balanced across all doctors")
    
    # ===========================================
    # TAB 5: Communication
    # ===========================================
    with tab5:
        st.header("📱 Patient and Doctor Communication")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📤 Send Patient Notification")
            
            # Patient selection
            patient_list = df[['Patient_ID', 'Name', 'Department']].drop_duplicates()
            patient_options = [f"{row['Patient_ID']} - {row['Name']} ({row['Department']})" 
                             for _, row in patient_list.head(50).iterrows()]
            
            selected = st.selectbox("Select Patient", patient_options, key="msg_patient")
            
            if selected:
                patient_id = selected.split(' - ')[0]
                patient_info = df[df['Patient_ID'] == patient_id].iloc[0]
                
                st.info(f"""
                **Patient Details:**
                - Name: **{patient_info['Name']}**
                - Department: **{patient_info['Department']}**
                - Triage: **{patient_info['Triage_Level']}**
                - Current Wait: **{patient_info['Wait_Mins']} mins**
                - Phone: **{patient_info.get('Phone', 'N/A')}**
                """)
                
                message_type = st.selectbox(
                    "Message Type",
                    ["Wait Time Update", "Doctor Ready", "Reschedule", "Custom Message"]
                )
                
                if message_type == "Wait Time Update":
                    try:
                        pred_wait = st.session_state.predictor.predict(
                            patient_info['Triage_Level'],
                            patient_info['Department'],
                            datetime.now().hour,
                            datetime.now().strftime('%A')
                        )
                        message = f"Dear {patient_info['Name']}, your estimated wait time is {pred_wait:.0f} minutes. Thank you for your patience. - Afya Pap"
                    except:
                        message = f"Dear {patient_info['Name']}, your estimated wait time is {patient_info['Wait_Mins']} minutes. - Afya Pap"
                
                elif message_type == "Doctor Ready":
                    message = f"Dear {patient_info['Name']}, the doctor is ready to see you now. Please proceed to {patient_info['Department']}. - Afya Pap"
                
                elif message_type == "Reschedule":
                    message = f"Dear {patient_info['Name']}, your appointment has been rescheduled to tomorrow at 10 AM. We apologize for the inconvenience. - Afya Pap"
                
                else:
                    message = st.text_area("Custom Message", "Enter your message here...")
                
                st.text_area("Preview Message", message, height=100, disabled=True)
                
                if st.button("📱 Send SMS to Patient", type="primary", use_container_width=True):
                    if 'Phone' in patient_info and pd.notna(patient_info['Phone']):
                        success, msg = sms_service.send_patient_notification(
                            patient_info['Phone'],
                            patient_info['Name'],
                            message
                        )
                        if success:
                            st.session_state.messages_sent.append({
                                'time': datetime.now(),
                                'recipient': patient_info['Name'],
                                'type': 'patient',
                                'message': message
                            })
                            st.success(f"✅ SMS sent to {patient_info['Name']}!")
                            st.balloons()
                    else:
                        st.error("Phone number not available")
        
        with col2:
            st.subheader("📋 Communication History")
            
            # Get SMS history
            sms_history = sms_service.get_sms_history()
            all_messages = sms_history + st.session_state.messages_sent
            
            if all_messages:
                history_df = pd.DataFrame(all_messages[-10:])
                if 'timestamp' in history_df.columns:
                    history_df = history_df.rename(columns={'timestamp': 'Time'})
                
                st.dataframe(
                    history_df,
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info("📭 No messages sent yet. Use the panel on the left to send your first notification.")
            
            # Emergency contacts
            st.markdown("---")
            st.subheader("📞 Emergency Quick Dial")
            st.markdown("""
            | Contact | Extension |
            |---------|-----------|
            | 🚨 Ambulance | 999 |
            | 👨‍⚕️ Chief Medical Officer | Ext. 101 |
            | 🏥 ER Department | Ext. 911 |
            | 📊 Hospital Admin | Ext. 201 |
            | 💊 Pharmacy | Ext. 301 |
            """)
            
            # Quick broadcast
            st.markdown("---")
            st.subheader("📢 Quick Broadcast")
            
            broadcast_msg = st.text_area("Broadcast Message", "Attention all staff: Please check the queue management system for updates.")
            
            if st.button("📢 Send to All Doctors", use_container_width=True):
                doctors = df['Doctor'].unique().tolist()
                results = sms_service.send_bulk_alert(doctors, broadcast_msg, 'normal')
                st.success(f"✅ Broadcast sent to {len(results)} doctors!")
    
    # Footer
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Records", f"{len(df):,}")
    with col2:
        st.metric("Date Range", f"{df['Date'].min()} to {df['Date'].max()}")
    with col3:
        st.metric("Model Accuracy", f"R² = {st.session_state.predictor.training_score:.3f}")
    
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 2rem;'>
        <p>🏥 <strong>Afya Pap v2.0</strong> | Hospital Queue Optimizer</p>
        <p>ML Model: RandomForest Regressor | MOH Kenya Compliant</p>
        <p>Built for Kenyan Hospitals 🇰🇪</p>
    </div>
    """, unsafe_allow_html=True)

# Run the app
if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        st.error(f"❌ Application Error: {str(e)}")
        st.info("Please check that all required files exist and data is generated correctly.")
        st.code("""
        Troubleshooting:
        1. Run: python generate_data.py
        2. Check: ls -la data/sample/
        3. Verify utils files exist
        4. Restart: streamlit run app.py
        """)