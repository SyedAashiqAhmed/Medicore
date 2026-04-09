import requests
import json
import time

BASE_URL = "http://127.0.0.1:5001"
SESSION = requests.Session()

def cleanup():
    # Only if we had a reset db endpoint, but we don't.
    # We will use unique usernames
    pass

TIMESTAMP = int(time.time())
PATIENT_USER = f"pat_{TIMESTAMP}"
DOCTOR_USER = f"doc_{TIMESTAMP}"
PHARM_USER = f"pharm_{TIMESTAMP}"
PASSWORD = "password123"

def test_register_and_login_patient():
    print(f"Testing Patient Registration ({PATIENT_USER})...")
    # Register
    res = SESSION.post(f"{BASE_URL}/register", data={
        "username": PATIENT_USER,
        "email": f"{PATIENT_USER}@test.com",
        "password": PASSWORD,
        "role": "patient"
    })
    if res.url.endswith("/login"):
        print("✅ Patient Register Success (Redirected to login)")
    else:
        print(f"❌ Patient Register Failed. URL: {res.url}")

    # Login
    print("Testing Patient Login...")
    res = SESSION.post(f"{BASE_URL}/login", data={
        "username": PATIENT_USER,
        "password": PASSWORD
    })
    if res.url.endswith("/patient"):
        print("✅ Patient Login Success (Redirected to /patient)")
    else:
        print(f"❌ Patient Login Failed. URL: {res.url}")
        
    # Check access to /pharmacy (should fail/redirect)
    print("Testing Unauthorized Access to /pharmacy...")
    res = SESSION.get(f"{BASE_URL}/pharmacy")
    # It might redirect to index -> patient portal
    if "/pharmacy" not in res.url: 
        print(f"✅ User correctly redirected key away from Pharmacy Portal. Final URL: {res.url}")
    else:
        print(f"❌ User remained on Pharmacy Portal. URL: {res.url} Code: {res.status_code}")
        
    SESSION.get(f"{BASE_URL}/logout")
    print("Logged out Patient.")

def test_register_pharmacy_and_api():
    print(f"\nTesting Pharmacy Registration ({PHARM_USER})...")
    # Logout first just in case
    SESSION.get(f"{BASE_URL}/logout")
    
    res = SESSION.post(f"{BASE_URL}/register", data={
        "username": PHARM_USER,
        "email": f"{PHARM_USER}@test.com",
        "password": PASSWORD,
        "role": "pharmacy",
        "location": "123 Test St"
    })
    
    # Login as Pharmacy
    print("Testing Pharmacy Login...")
    res = SESSION.post(f"{BASE_URL}/login", data={
        "username": PHARM_USER,
        "password": PASSWORD
    })
    
    if "/pharmacy" in res.url:
        print("✅ Pharmacy Login Success (Redirected to /pharmacy)")
    else:
        print(f"❌ Pharmacy Login Failed. URL: {res.url}")
        return

    # Check Dashboard content (simple check)
    if "Pharmacy Dashboard" in res.text or "Prescriptions" in res.text:
         print("✅ Pharmacy Dashboard loaded correctly")
    
    # Test Get Prescriptions API
    print("Testing Get Prescriptions API...")
    res = SESSION.get(f"{BASE_URL}/api/get_prescriptions")
    if res.status_code == 200:
        data = res.json()
        if data['status'] == 'success':
            print(f"✅ Prescriptions API accessible. Count: {len(data.get('prescriptions', []))}")
        else:
            print(f"❌ Prescriptions API returned error status: {data}")
    else:
        print(f"❌ Prescriptions API Failed. Code: {res.status_code}")

    # Logout
    SESSION.get(f"{BASE_URL}/logout")
    
    # Login as Patient to check API list
    SESSION.post(f"{BASE_URL}/login", data={
        "username": PATIENT_USER,
        "password": PASSWORD
    })
    
    print("Testing Pharmacy List API (as Patient)...")
    res = SESSION.get(f"{BASE_URL}/api/pharmacies")
    if res.status_code == 200:
        data = res.json()
        found = any(p['username'] == PHARM_USER for p in data)
        if found:
            print(f"✅ Pharmacy {PHARM_USER} found in API list")
        else:
            print(f"❌ Pharmacy {PHARM_USER} NOT found in API list. Data: {data}")
    else:
        print(f"❌ API Request Failed. Code: {res.status_code}")

if __name__ == "__main__":
    try:
        test_register_and_login_patient()
        test_register_pharmacy_and_api()
    except Exception as e:
        print(f"❌ Error: {e}")
