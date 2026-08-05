# app.py - Flask Web Server
import os
import uuid
import json
import sqlite3
import time
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
import warnings
warnings.filterwarnings('ignore')

# ============================================
# PATHS - MUHIMU!
# ============================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(BASE_DIR, 'frontend')
STATIC_DIR = os.path.join(BASE_DIR, 'static')
DB_PATH = os.path.join(BASE_DIR, 'pulmoxai.db')

print(f"BASE_DIR: {BASE_DIR}")
print(f"FRONTEND_DIR: {FRONTEND_DIR}")
print(f"STATIC_DIR: {STATIC_DIR}")

# ============================================
# FLASK APP
# ============================================

app = Flask(__name__, template_folder=FRONTEND_DIR, static_folder=STATIC_DIR)
CORS(app)

app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
app.config['UPLOAD_FOLDER'] = os.path.join(STATIC_DIR, 'uploads')
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(os.path.join(STATIC_DIR, 'results'), exist_ok=True)

# ============================================
# DATABASE
# ============================================

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db_connection()
    conn.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            first_name TEXT NOT NULL,
            last_name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            specialty TEXT,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

init_db()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

# ============================================
# PAGE ROUTES
# ============================================

@app.route('/')
def index():
    return render_template('login.html')

@app.route('/login')
def login_page():
    return render_template('login.html')

@app.route('/home')
def home_page():
    return render_template('index.html')

@app.route('/register')
def register_page():
    return render_template('register.html')

@app.route('/dashboard')
def dashboard_page():
    return render_template('dashboard.html')

@app.route('/upload')
def upload_page():
    return render_template('upload.html')

@app.route('/result')
def result_page():
    return render_template('result.html')

@app.route('/explain')
def explain_page():
    return render_template('explain.html')

@app.route('/report')
def report_page():
    return render_template('report.html')

@app.route('/history')
def history_page():
    return render_template('history.html')

@app.route('/about')
def about_page():
    return render_template('about.html')

# ============================================
# AUTH API
# ============================================

@app.route('/api/register', methods=['POST'])
def register_user():
    try:
        data = request.get_json(silent=True) or {}
        first_name = (data.get('firstName') or '').strip()
        last_name = (data.get('lastName') or '').strip()
        email = (data.get('email') or '').strip().lower()
        specialty = (data.get('specialty') or '').strip()
        password = data.get('password', '')
        confirm_password = data.get('confirmPassword', '')

        if not all([first_name, last_name, email, password]):
            return jsonify({'success': False, 'error': 'All required fields must be provided'}), 400
        if password != confirm_password:
            return jsonify({'success': False, 'error': 'Passwords do not match'}), 400

        from werkzeug.security import generate_password_hash

        conn = get_db_connection()
        try:
            conn.execute(
                'INSERT INTO users (first_name, last_name, email, specialty, password_hash, created_at) VALUES (?, ?, ?, ?, ?, ?)',
                (first_name, last_name, email, specialty, generate_password_hash(password), datetime.utcnow().isoformat())
            )
            conn.commit()
        except sqlite3.IntegrityError:
            conn.close()
            return jsonify({'success': False, 'error': 'User already exists'}), 409
        finally:
            conn.close()

        return jsonify({'success': True, 'message': 'User registered successfully'}), 201
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/login', methods=['POST'])
def login_user():
    try:
        data = request.get_json(silent=True) or {}
        email = (data.get('email') or '').strip().lower()
        password = data.get('password', '')

        if not email or not password:
            return jsonify({'success': False, 'error': 'Email and password are required'}), 400

        from werkzeug.security import check_password_hash

        conn = get_db_connection()
        user = conn.execute('SELECT * FROM users WHERE email = ?', (email,)).fetchone()
        conn.close()

        if not user or not check_password_hash(user['password_hash'], password):
            return jsonify({'success': False, 'error': 'Invalid credentials'}), 401

        return jsonify({
            'success': True,
            'message': 'Login successful',
            'user': {
                'id': user['id'],
                'firstName': user['first_name'],
                'lastName': user['last_name'],
                'email': user['email'],
                'specialty': user['specialty']
            }
        }), 200
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

# ============================================
# API - PREDICTION
# ============================================

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        from model_handler import get_detector
        
        if 'image' not in request.files:
            return jsonify({'success': False, 'error': 'No file uploaded'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'success': False, 'error': 'File type not allowed'}), 400
        
        filename = secure_filename(f"{uuid.uuid4().hex}_{file.filename}")
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        patient_id = request.form.get('patient_id', 'Unknown')
        patient_age = request.form.get('patient_age', 'Unknown')
        patient_gender = request.form.get('patient_gender', 'Unknown')
        
        detector = get_detector()
        time.sleep(30)
        result = detector.predict(filepath)
        
        if result['success']:
            result['patient_id'] = patient_id
            result['patient_age'] = patient_age
            result['patient_gender'] = patient_gender
            result['image_path'] = f'/static/uploads/{filename}'
            
            # Save to history
            history_file = os.path.join(STATIC_DIR, 'history.json')
            try:
                with open(history_file, 'r') as f:
                    history = json.load(f)
            except:
                history = []
            
            history.append({
                'date': datetime.now().isoformat(),
                'patientId': patient_id,
                'diagnosis': result['diagnosis'],
                'confidence': result['confidence'],
                'image_path': f'/static/uploads/{filename}'
            })
            
            with open(history_file, 'w') as f:
                json.dump(history[-50:], f)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

# ============================================
# STATIC FILES
# ============================================

@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory(STATIC_DIR, filename)

@app.route('/clear_history', methods=['POST'])
def clear_history():
    try:
        history_file = os.path.join(STATIC_DIR, 'history.json')
        if os.path.exists(history_file):
            os.remove(history_file)

        with open(history_file, 'w') as f:
            json.dump([], f)

        return jsonify({'success': True, 'message': 'History cleared successfully'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

# ============================================
# MAIN
# ============================================

if __name__ == '__main__':
    print("\n" + "="*60)
    print("PULMOXAI - Pulmonary Edema Detection System")
    print("="*60)
    print(f"\nTemplate folder: {FRONTEND_DIR}")
    print(f"Static folder: {STATIC_DIR}")
    print("Open: http://127.0.0.1:5000")
    print("="*60 + "\n")
    
    app.run(debug=False, use_reloader=False, threaded=True, host='127.0.0.1', port=5000)