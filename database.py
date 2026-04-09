"""
Database configuration and helper functions for MedCore AI Platform
Uses MongoEngine
"""
import os
import requests
from models import Patient, Vitals, LabResult, PatientHistory, ChatSession, ChatMessage, RAGDocument
from models import Appointment, Prescription, VideoCallRequest, PharmacyMessage
from datetime import datetime
import json
from mongoengine import connect

def send_telegram_notification(message):
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    
    if not token or not chat_id:
        print("Telegram credentials not configured.")
        return False
        
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": message,
        "parse_mode": "Markdown"
    }
    
    try:
        response = requests.post(url, data=payload)
        return response.ok
    except Exception as e:
        print(f"Error sending Telegram message: {e}")
        return False

def init_db(app):
    """Initialize database connection"""
    mongo_uri = os.getenv('MONGO_URI')
    if not mongo_uri:
        print("Warning: MONGO_URI not found in environment variables. Falling back to localhost.")
        mongo_uri = "mongodb://localhost:27017/medcore"
    
    connect(host=mongo_uri)
    print(f"Connected to MongoDB")

def get_or_create_patient(patient_id, name=None, **kwargs):
    """Get existing patient or create new one"""
    patient = Patient.objects(patient_id=patient_id).first()
    
    if not patient:
        patient = Patient(patient_id=patient_id, name=name, **kwargs)
        patient.save()
    elif name and patient.name != name:
        patient.name = name
        patient.save()
    
    return patient

def save_patient_data(patient_data):
    """
    Save patient data from JSON format to MongoDB
    """
    patient_id = patient_data.get('patient_id')
    if not patient_id:
        raise ValueError("patient_id is required")
    
    patient = Patient.objects(patient_id=patient_id).first()
    
    if patient:
        patient.name = patient_data.get('name', patient.name)
        patient.age = patient_data.get('age', patient.age)
        patient.gender = patient_data.get('gender', patient.gender)
        patient.symptoms = patient_data.get('symptoms', patient.symptoms)
        patient.updated_at = datetime.utcnow()
        patient.save()
    else:
        patient = Patient(
            patient_id=patient_id,
            name=patient_data.get('name'),
            age=patient_data.get('age'),
            gender=patient_data.get('gender'),
            symptoms=patient_data.get('symptoms'),
            timestamp=datetime.fromisoformat(patient_data['timestamp']) if patient_data.get('timestamp') else datetime.utcnow()
        )
        patient.save()
    
    # Save vitals if present
    vitals_data = patient_data.get('vitals')
    if vitals_data:
        vitals = Vitals(
            patient_db_id=patient,
            bp=vitals_data.get('bp'),
            hr=vitals_data.get('hr'),
            spo2=vitals_data.get('spo2'),
            temperature=vitals_data.get('temperature'),
            respiratory_rate=vitals_data.get('respiratory_rate'),
            timestamp=datetime.utcnow()
        )
        vitals.save()
    
    # Save lab results if present
    labs_data = patient_data.get('lab_results')
    if labs_data:
        lab_result = LabResult(
            patient_db_id=patient,
            ecg=labs_data.get('ecg'),
            troponin=labs_data.get('troponin'),
            cholesterol=labs_data.get('cholesterol'),
            blood_sugar=labs_data.get('blood_sugar'),
            hba1c=labs_data.get('hba1c'),
            hemoglobin=labs_data.get('hemoglobin'),
            wbc_count=labs_data.get('wbc_count'),
            platelet_count=labs_data.get('platelet_count'),
            creatinine=labs_data.get('creatinine'),
            timestamp=datetime.utcnow()
        )
        lab_result.save()
    
    return patient

def get_patient_by_id(patient_id):
    """Get patient data by patient_id"""
    patient = Patient.objects(patient_id=patient_id.strip().upper()).first()
    return patient.to_dict() if patient else None

def get_all_patients():
    """Get all patients"""
    patients = Patient.objects()
    return [patient.to_dict() for patient in patients]

def get_patient_history(patient_id):
    """Get patient historical records"""
    patient = Patient.objects(patient_id=patient_id.strip().upper()).first()
    if not patient:
        return []
    
    history_records = PatientHistory.objects(patient_db_id=patient).order_by('-timestamp')
    return [record.to_dict() for record in history_records]

def save_patient_history(patient_id, history_data):
    """Save patient history record"""
    patient = get_or_create_patient(patient_id)
    
    history = PatientHistory(
        patient_db_id=patient,
        symptoms=history_data.get('symptoms'),
        vitals=history_data.get('vitals', {}),
        lab_results=history_data.get('lab_results', {}),
        medications=history_data.get('medications', []),
        history=history_data.get('history', []),
        notes=history_data.get('notes'),
        timestamp=datetime.utcnow()
    )
    history.save()
    return history

def get_or_create_chat_session(session_id, patient_id=None):
    """Get existing chat session or create new one"""
    session = ChatSession.objects(session_id=session_id).first()
    
    if not session:
        patient = None
        if patient_id:
            patient = Patient.objects(patient_id=patient_id.strip().upper()).first()
        
        session = ChatSession(
            session_id=session_id,
            patient_db_id=patient,
            patient_id=patient_id
        )
        session.save()
    
    return session

def save_chat_message(session_id, role, content):
    """Save a chat message to a session"""
    session = ChatSession.objects(session_id=session_id).first()
    
    if not session:
        raise ValueError(f"Chat session {session_id} not found")
    
    message = ChatMessage(
        session_db_id=session,
        role=role,
        content=content,
        timestamp=datetime.utcnow()
    )
    message.save()
    
    session.updated_at = datetime.utcnow()
    session.save()
    
    return message

def get_chat_history(session_id, limit=50):
    """Get chat history for a session"""
    session = ChatSession.objects(session_id=session_id).first()
    
    if not session:
        return []
    
    messages = ChatMessage.objects(session_db_id=session).order_by('timestamp').limit(limit)
    return [msg.to_dict() for msg in messages]

def save_rag_document(doc_type, content, patient_id=None, metadata=None):
    """Save a document for RAG retrieval"""
    patient = None
    if patient_id:
        patient = Patient.objects(patient_id=patient_id.strip().upper()).first()
    
    doc = RAGDocument(
        doc_type=doc_type,
        patient_db_id=patient,
        content=content,
        metadata=metadata if metadata else {}
    )
    doc.save()
    return doc

def search_rag_documents(query, doc_type=None, patient_id=None, limit=10):
    """Simple text search for RAG documents"""
    query_params = {}
    if doc_type:
        query_params['doc_type'] = doc_type
    
    if patient_id:
        patient = Patient.objects(patient_id=patient_id.strip().upper()).first()
        if patient:
            query_params['patient_db_id'] = patient
    
    # MongoDB simple string matching using regex
    query_params['content__icontains'] = query
    
    documents = RAGDocument.objects(**query_params).order_by('-updated_at').limit(limit)
    return [doc.to_dict() for doc in documents]

def get_patient_comparison_data(patient_id):
    """Get current and historical data for patient comparison"""
    patient = Patient.objects(patient_id=patient_id.strip().upper()).first()
    
    if not patient:
        return None, []
    
    current_data = patient.to_dict()
    
    history_data = []
    history_records = PatientHistory.objects(patient_db_id=patient).order_by('-timestamp')
    for record in history_records:
        history_data.append(record.to_dict())
    
    return current_data, history_data

def index_patient_for_rag(patient_id):
    """Index patient data for RAG retrieval"""
    patient = Patient.objects(patient_id=patient_id.strip().upper()).first()
    
    if not patient:
        return None
    
    # Create comprehensive text for RAG
    content_parts = [
        f"Patient ID: {patient.patient_id}",
        f"Name: {patient.name or 'Unknown'}",
        f"Age: {patient.age or 'Unknown'}",
        f"Gender: {patient.gender or 'Unknown'}",
        f"Symptoms: {patient.symptoms or 'None reported'}"
    ]
    
    latest_vitals = Vitals.objects(patient_db_id=patient).order_by('-timestamp').first()
    if latest_vitals:
        content_parts.append(f"Blood Pressure: {latest_vitals.bp or 'Not recorded'}")
        content_parts.append(f"Heart Rate: {latest_vitals.hr or 'Not recorded'} bpm")
        content_parts.append(f"SpO2: {latest_vitals.spo2 or 'Not recorded'}%")
    
    latest_labs = LabResult.objects(patient_db_id=patient).order_by('-timestamp').first()
    if latest_labs:
        content_parts.append(f"ECG: {latest_labs.ecg or 'Not done'}")
        content_parts.append(f"Troponin: {latest_labs.troponin or 'Not tested'}")
        content_parts.append(f"Cholesterol: {latest_labs.cholesterol or 'Not tested'}")
    
    content = "\n".join(content_parts)
    
    metadata = {
        'patient_id': patient.patient_id,
        'indexed_at': datetime.utcnow().isoformat()
    }
    
    save_rag_document('patient_data', content, patient_id=patient.patient_id, metadata=metadata)

# -------------------- CRUD Functions for Components --------------------

def save_appointment(data):
    """Save or update appointment"""
    appointment_id = data.get('id')
    appointment = Appointment.objects(appointment_id=appointment_id).first()
    patient = get_or_create_patient(data.get('patient_id'), name=data.get('patient_name'))
    
    if appointment:
        appointment.doctor_name = data.get('doctor_name', appointment.doctor_name)
        appointment.date = data.get('appointment_date', appointment.date)
        appointment.time = data.get('appointment_time', appointment.time)
        appointment.duration = str(data.get('duration', appointment.duration))
        appointment.reason = data.get('reason', appointment.reason)
        appointment.notes = data.get('notes', appointment.notes)
        appointment.status = data.get('status', appointment.status)
        appointment.save()
    else:
        appointment = Appointment(
            appointment_id=appointment_id,
            patient_db_id=patient,
            doctor_name=data.get('doctor_name'),
            date=data.get('appointment_date'),
            time=data.get('appointment_time'),
            duration=str(data.get('duration')),
            reason=data.get('reason'),
            notes=data.get('notes'),
            status=data.get('status', 'scheduled'),
            created_at=datetime.fromisoformat(data['created_at']) if data.get('created_at') else datetime.utcnow()
        )
        appointment.save()
    
    return appointment

def get_all_appointments_db():
    appointments = Appointment.objects().order_by('-created_at')
    return [a.to_dict() for a in appointments]

def save_prescription(data):
    """Save or update a prescription in the database"""
    prescription_id = data.get('id')
    patient_id = data.get('patient_id')
    
    # Try to find existing prescription
    rx = Prescription.objects(prescription_id=prescription_id).first()
    
    # Get reference to patient document
    patient = None
    if patient_id:
        patient = Patient.objects(patient_id=patient_id).first()
        
    if rx:
        rx.medicines = data.get('medicines', [])
        rx.notes = data.get('notes', rx.notes)
        rx.priority = data.get('priority', rx.priority)
        rx.status = data.get('status', rx.status)
        rx.pharmacist_name = data.get('pharmacist_name', rx.pharmacist_name)
        
        if data.get('preparing_at'):
             rx.prepared_at = datetime.fromisoformat(data['preparing_at'])
        if data.get('delivered_at'):
             rx.delivered_at = datetime.fromisoformat(data['delivered_at'])
        rx.save()
    else:
        rx = Prescription(
            prescription_id=prescription_id,
            patient_db_id=patient,
            doctor_name=data.get('doctor_name'),
            medicines=data.get('medicines', []),
            notes=data.get('notes'),
            priority=data.get('priority', 'normal'),
            status=data.get('status', 'pending'),
            pharmacist_name=data.get('pharmacist_name'),
            created_at=datetime.fromisoformat(data['created_at']) if data.get('created_at') else datetime.utcnow()
        )
        rx.save()
    
    return rx

def get_all_prescriptions_db():
    prescriptions = Prescription.objects().order_by('-created_at')
    return [p.to_dict() for p in prescriptions]

def save_video_call_request(data):
    """Save or update video call request"""
    request_id = data.get('id')
    req = VideoCallRequest.objects(request_id=request_id).first()
    patient = get_or_create_patient(data.get('patient_id'), name=data.get('patient_name'))
    
    if req:
        req.reason = data.get('reason', req.reason)
        req.status = data.get('status', req.status)
        req.read = data.get('read', req.read)
        req.doctor_name = data.get('doctor_name', req.doctor_name)
        if data.get('meeting_link'):
            req.meeting_link = data['meeting_link']
        req.save()
    else:
        req = VideoCallRequest(
            request_id=request_id,
            patient_db_id=patient,
            doctor_name=data.get('doctor_name'),
            reason=data.get('reason'),
            status=data.get('status', 'pending'),
            meeting_link=data.get('meeting_link'),
            read=data.get('read', False),
            requested_at=datetime.fromisoformat(data['requested_at']) if data.get('requested_at') else datetime.utcnow()
        )
        req.save()
        
    return req

def get_all_video_requests_db():
    requests = VideoCallRequest.objects().order_by('-requested_at')
    return [r.to_dict() for r in requests]

def save_pharmacy_message(data):
    """Save pharmacy message"""
    msg_id = data.get('id')
    msg = PharmacyMessage.objects(message_id=msg_id).first()
    
    if msg:
        msg.read = data.get('read', msg.read)
        msg.save()
    else:
        msg = PharmacyMessage(
            message_id=msg_id,
            from_name=data.get('from_name'),
            to_role=data.get('to_role'),
            message=data.get('message'),
            related_prescription_id=data.get('prescription_id'),
            read=data.get('read', False),
            created_at=datetime.fromisoformat(data['created_at']) if data.get('created_at') else datetime.utcnow()
        )
        msg.save()
        
    return msg

def get_all_pharmacy_messages_db():
    messages = PharmacyMessage.objects().order_by('-created_at')
    return [m.to_dict() for m in messages]

def migrate_json_to_sql(app):
    """
    One-time migration helper to move data from JSON files to Mongo
    (Renamed backwards-compatibility layer)
    """
    print("Starting data migration from JSON to MongoDB...")
    basedir = os.path.dirname(os.path.abspath(__file__))
    
    with app.app_context():
        # 1. Appointments
        apt_path = os.path.join(basedir, "appointments.json")
        if os.path.exists(apt_path):
            with open(apt_path, 'r') as f:
                appointments = json.load(f)
                for apt in appointments:
                    try:
                        save_appointment(apt)
                        print(f"Migrated appointment {apt.get('id')}")
                    except Exception as e:
                        print(f"Error migrating appointment {apt.get('id')}: {e}")
            
            try:
                os.rename(apt_path, apt_path + ".bak")
            except Exception: pass
        
        # 2. Prescriptions
        rx_path = os.path.join(basedir, "prescriptions.json")
        if os.path.exists(rx_path):
            with open(rx_path, 'r') as f:
                prescriptions = json.load(f)
                for rx in prescriptions:
                    try:
                        save_prescription(rx)
                        print(f"Migrated prescription {rx.get('id')}")
                    except Exception as e:
                        print(f"Error migrating prescription {rx.get('id')}: {e}")
            try:
                os.rename(rx_path, rx_path + ".bak")
            except Exception: pass

        # 3. Video Calls
        vc_path = os.path.join(basedir, "video_calls.json")
        if os.path.exists(vc_path):
            with open(vc_path, 'r') as f:
                calls = json.load(f)
                for call in calls:
                    try:
                        save_video_call_request(call)
                        print(f"Migrated video request {call.get('id')}")
                    except Exception as e:
                         print(f"Error migrating video call {call.get('id')}: {e}")
            try:
                os.rename(vc_path, vc_path + ".bak")
            except Exception: pass
                 
        # 4. Pharmacy Messages
        pm_path = os.path.join(basedir, "pharmacy_messages.json")
        if os.path.exists(pm_path):
            with open(pm_path, 'r') as f:
                messages = json.load(f)
                for msg in messages:
                    try:
                        save_pharmacy_message(msg)
                        print(f"Migrated message {msg.get('id')}")
                    except Exception as e:
                         print(f"Error migrating message {msg.get('id')}: {e}")
            try:
                os.rename(pm_path, pm_path + ".bak")
            except Exception: pass

    print("Migration completed.")

# -------------------- Lab Test Functions --------------------
from models import LabTest, LabCenter, LabBooking

def get_all_lab_tests(category=None):
    """Get all active lab tests, optionally filtered by category"""
    query = {'active': True}
    if category:
        query['category'] = category
    tests = LabTest.objects(**query).order_by('category', 'name')
    return [t.to_dict() for t in tests]

def get_lab_test_by_id(test_id):
    test = LabTest.objects(test_id=test_id).first()
    return test.to_dict() if test else None

def get_all_lab_centers():
    """Get all active diagnostic centers"""
    centers = LabCenter.objects(active=True).order_by('-rating')
    return [c.to_dict() for c in centers]

def get_lab_center_by_id(center_id):
    center = LabCenter.objects(center_id=center_id).first()
    return center.to_dict() if center else None

def save_lab_booking(data):
    """Save a lab test booking"""
    booking_id = data.get('id')
    booking = LabBooking.objects(booking_id=booking_id).first()
    
    patient = None
    if data.get('patient_id'):
        patient = Patient.objects(patient_id=data['patient_id']).first()
    
    if booking:
        booking.status = data.get('status', booking.status)
        booking.result_summary = data.get('result_summary', booking.result_summary)
        if data.get('status') == 'completed':
            booking.completed_at = datetime.utcnow()
        booking.save()
    else:
        booking = LabBooking(
            booking_id=booking_id,
            patient_db_id=patient,
            patient_name=data.get('patient_name'),
            test_name=data.get('test_name'),
            test_id=data.get('test_id'),
            center_name=data.get('center_name'),
            center_id=data.get('center_id'),
            booking_date=data.get('booking_date'),
            booking_time=data.get('booking_time'),
            collection_type=data.get('collection_type', 'center'),
            home_address=data.get('home_address'),
            price=data.get('price', 0),
            status='booked'
        )
        booking.save()
    return booking

def get_patient_lab_bookings(patient_name):
    """Get lab bookings for a specific patient"""
    bookings = LabBooking.objects(patient_name=patient_name).order_by('-created_at')
    return [b.to_dict() for b in bookings]

def get_all_lab_bookings():
    bookings = LabBooking.objects().order_by('-created_at')
    return [b.to_dict() for b in bookings]

def seed_lab_data():
    """Seed default lab tests and centers if none exist"""
    if LabTest.objects.count() > 0:
        return  # Already seeded
    
    print("Seeding lab test catalog...")
    
    tests = [
        {"test_id": "LT001", "name": "Complete Blood Count (CBC)", "category": "blood", 
         "description": "Measures red & white blood cells, hemoglobin, platelets. Screens for anemia, infection, and blood disorders.",
         "price": 350, "duration": "2-4 hours", "preparation": "No special preparation needed", "home_collection": True},
        {"test_id": "LT002", "name": "Blood Sugar (Fasting)", "category": "blood",
         "description": "Measures blood glucose levels after 8-12 hours of fasting. Used to diagnose diabetes.",
         "price": 150, "duration": "2-3 hours", "preparation": "12 hours fasting required", "home_collection": True},
        {"test_id": "LT003", "name": "Lipid Profile", "category": "blood",
         "description": "Measures total cholesterol, HDL, LDL, and triglycerides. Assesses heart disease risk.",
         "price": 500, "duration": "4-6 hours", "preparation": "12 hours fasting required", "home_collection": True},
        {"test_id": "LT004", "name": "Thyroid Panel (T3, T4, TSH)", "category": "blood",
         "description": "Comprehensive thyroid function test. Detects hypothyroidism and hyperthyroidism.",
         "price": 600, "duration": "4-6 hours", "preparation": "No special preparation", "home_collection": True},
        {"test_id": "LT005", "name": "Urinalysis", "category": "urine",
         "description": "Complete urine analysis for infections, kidney disease, and diabetes screening.",
         "price": 200, "duration": "2-3 hours", "preparation": "Mid-stream sample preferred", "home_collection": True},
        {"test_id": "LT006", "name": "Liver Function Test (LFT)", "category": "blood",
         "description": "Measures liver enzymes and bilirubin. Assesses liver health and detects liver disease.",
         "price": 450, "duration": "4-6 hours", "preparation": "No special preparation", "home_collection": True},
        {"test_id": "LT007", "name": "Kidney Function Test (KFT)", "category": "blood",
         "description": "Measures creatinine, BUN, and uric acid. Evaluates kidney health.",
         "price": 500, "duration": "4-6 hours", "preparation": "No special preparation", "home_collection": True},
        {"test_id": "LT008", "name": "HbA1c (Glycated Hemoglobin)", "category": "blood",
         "description": "Shows average blood sugar over last 3 months. Key test for diabetes management.",
         "price": 400, "duration": "3-4 hours", "preparation": "No fasting required", "home_collection": True},
        {"test_id": "LT009", "name": "Vitamin D Test", "category": "blood",
         "description": "Measures Vitamin D levels. Common deficiency test.",
         "price": 550, "duration": "4-6 hours", "preparation": "No special preparation", "home_collection": True},
        {"test_id": "LT010", "name": "ECG / EKG", "category": "imaging",
         "description": "Records electrical activity of the heart. Detects heart rhythm problems.",
         "price": 300, "duration": "30 minutes", "preparation": "No special preparation", "home_collection": False},
        {"test_id": "LT011", "name": "X-Ray (Chest)", "category": "imaging",
         "description": "Chest X-ray for lung and heart evaluation.",
         "price": 400, "duration": "1 hour", "preparation": "Remove metal jewelry", "home_collection": False},
        {"test_id": "PKG001", "name": "Basic Health Checkup", "category": "package",
         "description": "Essential health screening: CBC, Blood Sugar, Lipid Profile, Urinalysis, LFT.",
         "price": 1299, "duration": "1 day", "preparation": "12 hours fasting required",
         "tests_included": ["CBC", "Blood Sugar Fasting", "Lipid Profile", "Urinalysis", "LFT"], "home_collection": True},
        {"test_id": "PKG002", "name": "Comprehensive Health Checkup", "category": "package",
         "description": "Full body checkup: CBC, Lipid Profile, LFT, KFT, Thyroid, HbA1c, Vitamin D, Urinalysis, ECG.",
         "price": 2999, "duration": "1-2 days", "preparation": "12 hours fasting required",
         "tests_included": ["CBC", "Lipid Profile", "LFT", "KFT", "Thyroid Panel", "HbA1c", "Vitamin D", "Urinalysis", "ECG"], "home_collection": True},
        {"test_id": "PKG003", "name": "Diabetes Care Package", "category": "package",
         "description": "Complete diabetes monitoring: Blood Sugar, HbA1c, KFT, Lipid Profile, Urinalysis.",
         "price": 1499, "duration": "1 day", "preparation": "12 hours fasting required",
         "tests_included": ["Blood Sugar Fasting", "HbA1c", "KFT", "Lipid Profile", "Urinalysis"], "home_collection": True},
    ]
    
    for t in tests:
        try:
            LabTest(**t).save()
        except Exception as e:
            print(f"  Error seeding test {t['test_id']}: {e}")
    
    centers = [
        {"center_id": "LC001", "name": "MediPilot Diagnostics", "address": "123 Health Avenue, City Center",
         "phone": "+91-9876543210", "email": "diagnostics@medipilot.com", "timing": "7:00 AM - 9:00 PM",
         "services": ["blood", "urine", "imaging", "package"], "home_collection": True, "rating": 4.8},
        {"center_id": "LC002", "name": "CityLab Pathology", "address": "456 Medical Road, Green Park",
         "phone": "+91-9876543211", "email": "contact@citylab.com", "timing": "8:00 AM - 8:00 PM",
         "services": ["blood", "urine", "package"], "home_collection": True, "rating": 4.5},
        {"center_id": "LC003", "name": "ProScan Imaging Center", "address": "789 Scan Street, Tech Park",
         "phone": "+91-9876543212", "email": "info@proscan.com", "timing": "9:00 AM - 6:00 PM",
         "services": ["imaging"], "home_collection": False, "rating": 4.6},
        {"center_id": "LC004", "name": "QuickTest Express Lab", "address": "321 Fast Lane, Railway Station",
         "phone": "+91-9876543213", "email": "tests@quicktest.com", "timing": "6:00 AM - 10:00 PM",
         "services": ["blood", "urine", "package"], "home_collection": True, "rating": 4.3},
    ]
    
    for c in centers:
        try:
            LabCenter(**c).save()
        except Exception as e:
            print(f"  Error seeding center {c['center_id']}: {e}")
    
    print(f"  Seeded {len(tests)} lab tests and {len(centers)} diagnostic centers.")
