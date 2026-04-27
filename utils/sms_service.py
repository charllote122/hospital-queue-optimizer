"""
SMS Service Module for Afya Pap
Simulates SMS sending to doctors and patients
In production, integrate with Africa's Talking or Twilio
"""

import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SMSService:
    def __init__(self):
        self.sms_history = []
    
    def send_doctor_alert(self, doctor_name, message, urgency='normal'):
        """
        Send SMS alert to doctor
        In production: Use Africa's Talking API
        """
        sms_record = {
            'timestamp': datetime.now(),
            'recipient': doctor_name,
            'type': 'doctor_alert',
            'message': message,
            'urgency': urgency,
            'status': 'sent'
        }
        
        # Simulate SMS sending
        logger.info(f"SMS sent to {doctor_name}: {message}")
        self.sms_history.append(sms_record)
        return True, f"SMS sent to {doctor_name}"
    
    def send_patient_notification(self, phone_number, patient_name, message):
        """
        Send notification to patient
        In production: Use Africa's Talking SMS API
        """
        sms_record = {
            'timestamp': datetime.now(),
            'recipient': patient_name,
            'phone': phone_number,
            'type': 'patient_notification',
            'message': message,
            'status': 'sent'
        }
        
        logger.info(f"SMS sent to {patient_name} ({phone_number}): {message}")
        self.sms_history.append(sms_record)
        return True, f"Notification sent to {patient_name}"
    
    def send_bulk_alert(self, doctors_list, message, urgency='critical'):
        """
        Send bulk SMS to multiple doctors
        """
        results = []
        for doctor in doctors_list:
            success, msg = self.send_doctor_alert(doctor, message, urgency)
            results.append({'doctor': doctor, 'success': success})
        return results
    
    def get_sms_history(self):
        """Get all SMS history"""
        return self.sms_history

# Initialize SMS service
sms_service = SMSService()