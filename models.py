"""
Database models for MedCore AI Platform
Uses MongoEngine for MongoDB database management
"""
from datetime import datetime
from mongoengine import (Document, StringField, IntField, FloatField, 
                         DateTimeField, BooleanField, ListField, DictField, ReferenceField)
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash

class User(UserMixin, Document):
    """User table for authentication"""
    meta = {'collection': 'users'}
    
    username = StringField(max_length=100, unique=True, required=True)
    email = StringField(max_length=120, sparse=True)
    password_hash = StringField(max_length=200)
    role = StringField(max_length=20, required=True, default='patient') # patient, doctor, pharmacy
    reference_id = StringField(max_length=50) # Optional link to Patient/Doctor ID
    location = StringField(max_length=200) # For pharmacies (or patients/doctors)
    specialty = StringField(max_length=100) # For doctors
    created_at = DateTimeField(default=datetime.utcnow)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

    def __repr__(self):
        return f'<User {self.username} - {self.role}>'

class Vitals(Document):
    """Patient vital signs"""
    meta = {'collection': 'vitals'}
    
    patient_db_id = ReferenceField('Patient', required=True)
    bp = StringField(max_length=20)  # e.g., "120/80"
    hr = IntField()  # heart rate
    spo2 = IntField()  # oxygen saturation
    temperature = FloatField()
    respiratory_rate = IntField()
    timestamp = DateTimeField(default=datetime.utcnow, required=True)
    
    def to_dict(self):
        return {
            'bp': self.bp,
            'hr': self.hr,
            'spo2': self.spo2,
            'temperature': self.temperature,
            'respiratory_rate': self.respiratory_rate,
            'timestamp': self.timestamp.isoformat() if self.timestamp else None
        }

class LabResult(Document):
    """Patient laboratory results"""
    meta = {'collection': 'lab_results'}
    
    patient_db_id = ReferenceField('Patient', required=True)
    ecg = StringField(max_length=200)
    troponin = StringField(max_length=50)
    cholesterol = StringField(max_length=50)
    blood_sugar = StringField(max_length=50)
    hba1c = StringField(max_length=50)
    hemoglobin = StringField(max_length=50)
    wbc_count = StringField(max_length=50)
    platelet_count = StringField(max_length=50)
    creatinine = StringField(max_length=50)
    timestamp = DateTimeField(default=datetime.utcnow, required=True)
    
    def to_dict(self):
        result = {}
        if self.ecg: result['ecg'] = self.ecg
        if self.troponin: result['troponin'] = self.troponin
        if self.cholesterol: result['cholesterol'] = self.cholesterol
        if self.blood_sugar: result['blood_sugar'] = self.blood_sugar
        if self.hba1c: result['hba1c'] = self.hba1c
        if self.hemoglobin: result['hemoglobin'] = self.hemoglobin
        if self.wbc_count: result['wbc_count'] = self.wbc_count
        if self.platelet_count: result['platelet_count'] = self.platelet_count
        if self.creatinine: result['creatinine'] = self.creatinine
        result['timestamp'] = self.timestamp.isoformat() if self.timestamp else None
        return result

class PatientHistory(Document):
    """Patient historical records"""
    meta = {'collection': 'patient_history'}
    
    patient_db_id = ReferenceField('Patient', required=True)
    symptoms = StringField()
    vitals = DictField()  # Store directly as dict
    lab_results = DictField()
    medications = ListField(DictField())
    history = ListField(DictField())
    notes = StringField()
    timestamp = DateTimeField(default=datetime.utcnow, required=True)
    
    def to_dict(self):
        return {
            'symptoms': self.symptoms,
            'vitals': self.vitals,
            'lab_results': self.lab_results,
            'medications': self.medications,
            'history': self.history,
            'notes': self.notes,
            'timestamp': self.timestamp.isoformat() if self.timestamp else None
        }

class ChatSession(Document):
    """Chat session table for RAG AI conversations"""
    meta = {'collection': 'chat_sessions'}
    
    session_id = StringField(max_length=100, unique=True, required=True)
    patient_db_id = ReferenceField('Patient')
    patient_id = StringField(max_length=50)  # External patient ID
    created_at = DateTimeField(default=datetime.utcnow, required=True)
    updated_at = DateTimeField(default=datetime.utcnow, required=True)
    
    def to_dict(self, include_messages=True):
        result = {
            'session_id': self.session_id,
            'patient_id': self.patient_id,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None,
        }
        if include_messages:
            messages = ChatMessage.objects(session_db_id=self).order_by('timestamp')
            result['messages'] = [msg.to_dict() for msg in messages]
        return result

class ChatMessage(Document):
    """Individual chat messages within a session"""
    meta = {'collection': 'chat_messages'}
    
    session_db_id = ReferenceField('ChatSession', required=True)
    role = StringField(max_length=20, required=True)  # 'user' or 'assistant'
    content = StringField(required=True)
    timestamp = DateTimeField(default=datetime.utcnow, required=True)
    
    def to_dict(self):
        return {
            'role': self.role,
            'content': self.content,
            'timestamp': self.timestamp.isoformat() if self.timestamp else None
        }

class Patient(Document):
    """Patient records table"""
    meta = {'collection': 'patients'}
    
    patient_id = StringField(max_length=50, unique=True, required=True)
    name = StringField(max_length=100)
    age = IntField()
    gender = StringField(max_length=20)
    symptoms = StringField()
    timestamp = DateTimeField(default=datetime.utcnow, required=True)
    created_at = DateTimeField(default=datetime.utcnow, required=True)
    updated_at = DateTimeField(default=datetime.utcnow, required=True)
    
    def to_dict(self):
        latest_vitals = Vitals.objects(patient_db_id=self).order_by('-timestamp').first()
        latest_labs = LabResult.objects(patient_db_id=self).order_by('-timestamp').first()
        
        return {
            'patient_id': self.patient_id,
            'name': self.name,
            'age': self.age,
            'gender': self.gender,
            'symptoms': self.symptoms,
            'vitals': latest_vitals.to_dict() if latest_vitals else {},
            'lab_results': latest_labs.to_dict() if latest_labs else {},
            'timestamp': self.timestamp.isoformat() if self.timestamp else None
        }

class RAGDocument(Document):
    """Store documents for RAG (Retrieval-Augmented Generation)"""
    meta = {'collection': 'rag_documents'}
    
    doc_type = StringField(max_length=50, required=True)  # 'patient_data', 'medical_knowledge', etc.
    patient_db_id = ReferenceField('Patient')
    content = StringField(required=True)
    metadata = DictField()
    embedding = ListField(FloatField())  # Store embeddings
    created_at = DateTimeField(default=datetime.utcnow, required=True)
    updated_at = DateTimeField(default=datetime.utcnow, required=True)
    
    def to_dict(self):
        return {
            'id': str(self.id),
            'doc_type': self.doc_type,
            'patient_db_id': str(self.patient_db_id.id) if self.patient_db_id else None,
            'content': self.content,
            'metadata': self.metadata,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None
        }

class Appointment(Document):
    """Appointment records"""
    meta = {'collection': 'appointments'}
    
    appointment_id = StringField(max_length=50, unique=True, required=True) # e.g. APT0001
    patient_db_id = ReferenceField('Patient', required=True)
    doctor_name = StringField(max_length=100, default="Dr. Smith")
    date = StringField(max_length=20) # YYYY-MM-DD
    time = StringField(max_length=20) # HH:MM
    duration = StringField(max_length=20)
    reason = StringField()
    notes = StringField()
    status = StringField(max_length=20, default="scheduled") # scheduled, completed, cancelled
    created_at = DateTimeField(default=datetime.utcnow)
    
    def to_dict(self):
        patient_ref = self.patient_db_id
        return {
            'id': self.appointment_id,
            'patient_id': patient_ref.patient_id if patient_ref else "Unknown",
            'patient_name': patient_ref.name if patient_ref else "Unknown",
            'doctor_name': self.doctor_name,
            'appointment_date': self.date,
            'appointment_time': self.time,
            'duration': self.duration,
            'notes': self.notes,
            'status': self.status,
            'created_at': self.created_at.isoformat()
        }

class Prescription(Document):
    """Prescription records"""
    meta = {'collection': 'prescriptions'}
    
    prescription_id = StringField(max_length=50, unique=True, required=True) # e.g. RX0001
    patient_db_id = ReferenceField('Patient', required=True)
    doctor_name = StringField(max_length=100, default="Dr. Smith")
    medicines = ListField(DictField()) # Array of medicines
    notes = StringField()
    priority = StringField(max_length=20, default="normal")
    status = StringField(max_length=20, default="pending") # pending, preparing, ready, delivered
    pharmacist_name = StringField(max_length=100)
    created_at = DateTimeField(default=datetime.utcnow)
    prepared_at = DateTimeField()
    delivered_at = DateTimeField()
    
    def to_dict(self):
        patient_ref = self.patient_db_id
        return {
            'id': self.prescription_id,
            'patient_id': patient_ref.patient_id if patient_ref else "Unknown",
            'patient_name': patient_ref.name if patient_ref else "Unknown",
            'doctor_name': self.doctor_name,
            'medicines': self.medicines,
            'notes': self.notes,
            'priority': self.priority,
            'status': self.status,
            'pharmacist_name': self.pharmacist_name,
            'created_at': self.created_at.isoformat(),
            'prepared_at': self.prepared_at.isoformat() if self.prepared_at else None,
            'delivered_at': self.delivered_at.isoformat() if self.delivered_at else None
        }

class VideoCallRequest(Document):
    """Video consultation requests"""
    meta = {'collection': 'video_call_requests'}
    
    request_id = StringField(max_length=50, unique=True, required=True) # e.g. VC0001
    patient_db_id = ReferenceField('Patient', required=True)
    doctor_name = StringField(max_length=100)
    reason = StringField()
    status = StringField(max_length=20, default="pending")
    meeting_link = StringField(max_length=500)  # Jitsi Meet URL
    read = BooleanField(default=False)
    requested_at = DateTimeField(default=datetime.utcnow)
    
    def to_dict(self):
        patient_ref = self.patient_db_id
        return {
            'id': self.request_id,
            'patient_id': patient_ref.patient_id if patient_ref else "Unknown",
            'patient_name': patient_ref.name if patient_ref else "Unknown",
            'doctor_name': self.doctor_name,
            'reason': self.reason,
            'status': self.status,
            'meeting_link': self.meeting_link,
            'read': self.read,
            'requested_at': self.requested_at.isoformat()
        }

class PharmacyMessage(Document):
    """Messages between Pharmacy and Doctors"""
    meta = {'collection': 'pharmacy_messages'}
    
    message_id = StringField(max_length=50, unique=True, required=True)
    from_name = StringField(max_length=100)
    to_role = StringField(max_length=50) # 'pharmacy', 'doctor'
    message = StringField()
    related_prescription_id = StringField(max_length=50)
    read = BooleanField(default=False)
    created_at = DateTimeField(default=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.message_id,
            'from_name': self.from_name,
            'message': self.message,
            'prescription_id': self.related_prescription_id,
            'read': self.read,
            'created_at': self.created_at.isoformat()
        }

class LabTest(Document):
    """Available lab tests and packages"""
    meta = {'collection': 'lab_tests'}
    
    test_id = StringField(max_length=50, unique=True, required=True)
    name = StringField(max_length=200, required=True)
    category = StringField(max_length=100)  # blood, urine, imaging, package
    description = StringField()
    price = FloatField(default=0)
    duration = StringField(max_length=50)  # e.g. "2-4 hours"
    preparation = StringField()  # e.g. "Fasting required"
    tests_included = ListField(StringField())  # For packages: list of individual tests
    home_collection = BooleanField(default=True)  # Whether home sample collection is available
    active = BooleanField(default=True)
    created_at = DateTimeField(default=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.test_id,
            'name': self.name,
            'category': self.category,
            'description': self.description,
            'price': self.price,
            'duration': self.duration,
            'preparation': self.preparation,
            'tests_included': self.tests_included,
            'home_collection': self.home_collection,
            'active': self.active
        }

class LabCenter(Document):
    """Registered diagnostic centers and clinics"""
    meta = {'collection': 'lab_centers'}
    
    center_id = StringField(max_length=50, unique=True, required=True)
    name = StringField(max_length=200, required=True)
    address = StringField()
    phone = StringField(max_length=20)
    email = StringField(max_length=120)
    timing = StringField(max_length=100)  # e.g. "8:00 AM - 8:00 PM"
    services = ListField(StringField())  # e.g. ["blood", "urine", "imaging"]
    home_collection = BooleanField(default=True)
    rating = FloatField(default=4.0)
    active = BooleanField(default=True)
    created_at = DateTimeField(default=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.center_id,
            'name': self.name,
            'address': self.address,
            'phone': self.phone,
            'email': self.email,
            'timing': self.timing,
            'services': self.services,
            'home_collection': self.home_collection,
            'rating': self.rating,
            'active': self.active
        }

class LabBooking(Document):
    """Lab test bookings"""
    meta = {'collection': 'lab_bookings'}
    
    booking_id = StringField(max_length=50, unique=True, required=True)
    patient_db_id = ReferenceField('Patient')
    patient_name = StringField(max_length=100)
    test_name = StringField(max_length=200, required=True)
    test_id = StringField(max_length=50)
    center_name = StringField(max_length=200)
    center_id = StringField(max_length=50)
    booking_date = StringField(max_length=20)  # YYYY-MM-DD
    booking_time = StringField(max_length=20)  # HH:MM
    collection_type = StringField(max_length=20, default='center')  # 'center' or 'home'
    home_address = StringField()  # If home collection
    status = StringField(max_length=20, default='booked')  # booked, sample_collected, processing, completed, cancelled
    result_summary = StringField()
    price = FloatField(default=0)
    created_at = DateTimeField(default=datetime.utcnow)
    completed_at = DateTimeField()
    
    def to_dict(self):
        return {
            'id': self.booking_id,
            'patient_name': self.patient_name,
            'test_name': self.test_name,
            'test_id': self.test_id,
            'center_name': self.center_name,
            'center_id': self.center_id,
            'booking_date': self.booking_date,
            'booking_time': self.booking_time,
            'collection_type': self.collection_type,
            'home_address': self.home_address,
            'status': self.status,
            'result_summary': self.result_summary,
            'price': self.price,
            'created_at': self.created_at.isoformat(),
            'completed_at': self.completed_at.isoformat() if self.completed_at else None
        }
