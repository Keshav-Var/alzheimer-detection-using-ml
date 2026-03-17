from flask import Flask, request, render_template, jsonify, redirect, url_for, flash, session
import pandas as pd
import numpy as np
import joblib
import json
import os
import sys
import traceback
import tensorflow as tf
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime

# Print version info for debugging
print(f"Python version: {sys.version}")
print(f"NumPy version: {np.__version__}")
print(f"Pandas version: {pd.__version__}")
try:
    import sklearn

    print(f"scikit-learn version: {sklearn.__version__}")
except ImportError:
    print("scikit-learn not installed")

# Create application directory structure if it doesn't exist
for directory in ['templates', 'static', 'static/uploads', 'instance']:
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"Created {directory} directory")

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.secret_key = 'your_secret_key_here'  # Change this to a random secret key in production

# Initialize SQLAlchemy
db = SQLAlchemy(app)


# User model
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f'<User {self.username}>'


# Create the database tables
with app.app_context():
    db.create_all()
    print("Database tables created")

# Global variables for the traditional ML model
ml_model = None
scaler = None
feature_columns = []  # Will be populated from feature_names.json
original_features = []  # Will be populated from feature_names.json
encoded_features = []  # Will be populated from feature_names.json
numerical_columns = []  # Will be populated from feature_names.json
categorical_columns = []  # Will be populated from feature_names.json
diagnosis_mapping = {0: 'Non-Demented', 1: 'Mild Demented', 2: 'Moderate Demented', 3: 'Very Mild Demented'}

# Global variables for the image-based model
image_model = None
class_labels = ['Mild Demented', 'Moderate Demented', 'Non Demented', 'Very Mild Demented']


def allowed_file(filename):
    """Check if the file has an allowed extension"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def load_models():
    """Load all models and their dependencies"""
    global ml_model, scaler, original_features, encoded_features, numerical_columns, categorical_columns, diagnosis_mapping, image_model, feature_columns

    # Try to load the traditional ML model and associated files
    try:
        print("Loading traditional ML model from Alzheimer_detection.pkl...")
        ml_model = joblib.load('Alzheimer_detection.pkl')
        print("ML model loaded successfully!")

        print("Loading scaler from scaler.pkl...")
        scaler = joblib.load('scaler.pkl')
        print("Scaler loaded successfully!")

        # Try to load feature information
        try:
            print("Loading feature information from feature_names.json...")
            with open('feature_names.json', 'r') as f:
                feature_info = json.load(f)
                original_features = feature_info.get('original_features', [])
                encoded_features = feature_info.get('encoded_features', [])
                numerical_columns = feature_info.get('numerical_columns', [])
                categorical_columns = feature_info.get('categorical_columns', [])

            # Set feature columns for the form
            feature_columns = original_features
            print(f"Loaded feature information:")
            print(f"Original features ({len(original_features)}): {original_features}")
            print(f"Encoded features ({len(encoded_features)}): {encoded_features}")
            print(f"Numerical columns ({len(numerical_columns)}): {numerical_columns}")
            print(f"Categorical columns ({len(categorical_columns)}): {categorical_columns}")

        except FileNotFoundError:
            print("Warning: feature_names.json not found. Using default feature columns.")
            # Set some reasonable defaults if feature_names.json doesn't exist
            feature_columns = ['Age', 'Gender', 'MMSE', 'CDR']
            original_features = feature_columns.copy()
            encoded_features = feature_columns.copy()
            numerical_columns = feature_columns.copy()

        # Try to load class mapping
        try:
            print("Loading class labels from class_labels.json...")
            with open('class_labels.json', 'r') as f:
                class_mapping = json.load(f)
                # Convert string keys back to integers
                diagnosis_mapping = {int(k): v for k, v in class_mapping.items()}
            print(f"Loaded {len(diagnosis_mapping)} class labels")

        except FileNotFoundError:
            print("Warning: class_labels.json not found. Using default diagnosis mapping.")

    except Exception as e:
        print(f"Error loading ML model: {str(e)}")
        traceback.print_exc()
        print("WARNING: The ML-based prediction functionality won't work without the model")

    # Try to load the image-based model
    try:
        print("Loading image-based model from improved_alzheimers_model.keras...")
        image_model = tf.keras.models.load_model("improved_alzheimers_model.keras")
        print("Image model loaded successfully!")
    except Exception as e:
        print(f"Error loading image model: {str(e)}")
        traceback.print_exc()
        print("WARNING: The image-based prediction functionality won't work without the model")


def preprocess_image(image_path):
    """Preprocess an image for prediction."""
    IMG_SIZE = (256, 256)
    try:
        img = load_img(image_path, target_size=IMG_SIZE)
        img_array = img_to_array(img) / 255.0  # Normalize
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
        return img_array
    except Exception as e:
        print(f"Error preprocessing image: {str(e)}")
        traceback.print_exc()
        return None


def predict_alzheimers_from_image(image_path):
    """Predict Alzheimer's status from an image."""
    if image_model is None:
        return "Model not loaded", 0

    img_array = preprocess_image(image_path)
    if img_array is None:
        return "Error processing image", 0

    prediction = image_model.predict(img_array)
    predicted_class = np.argmax(prediction, axis=1)[0]
    confidence = float(np.max(prediction) * 100)

    return class_labels[predicted_class], confidence


# User authentication helper
def login_required(view_func):
    """Decorator to require login for certain views"""

    def wrapped_view(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in to access this page')
            return redirect(url_for('login'))
        return view_func(*args, **kwargs)

    wrapped_view.__name__ = view_func.__name__
    return wrapped_view


# Authentication routes
@app.route('/register', methods=['GET', 'POST'])
def register():
    """User registration page"""
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')

        # Validate form data
        if not username or not email or not password:
            flash('All fields are required')
            return render_template('register.html')

        if password != confirm_password:
            flash('Passwords must match')
            return render_template('register.html')

        # Check if username or email already exists
        existing_user = User.query.filter((User.username == username) | (User.email == email)).first()
        if existing_user:
            flash('Username or email already in use')
            return render_template('register.html')

        # Create new user
        hashed_password = generate_password_hash(password)
        new_user = User(username=username, email=email, password_hash=hashed_password)
        db.session.add(new_user)

        try:
            db.session.commit()
            flash('Registration successful! Please log in.')
            return redirect(url_for('login'))
        except Exception as e:
            db.session.rollback()
            flash(f'Registration failed: {str(e)}')
            return render_template('register.html')

    return render_template('register.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    """User login page"""
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')

        # Find user by username
        user = User.query.filter_by(username=username).first()

        if user and check_password_hash(user.password_hash, password):
            session['user_id'] = user.id
            session['username'] = user.username
            flash('Login successful!')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password')

    return render_template('login.html')


@app.route('/logout')
def logout():
    """Log out a user"""
    session.pop('user_id', None)
    session.pop('username', None)
    flash('You have been logged out')
    return redirect(url_for('home'))


@app.route('/dashboard')
@login_required
def dashboard():
    """User dashboard"""
    return render_template('dashboard.html')


# Main routes
@app.route('/')
def home():
    """Render the home page with options for both detection methods"""
    return render_template('index.html')


@app.route('/form')
@login_required
def form():
    """Render the traditional ML model form"""
    # Check if feature information is loaded
    if not feature_columns:
        flash('Warning: No feature information available. Using default features.')

    return render_template('form.html',
                           feature_columns=feature_columns,
                           numerical_columns=numerical_columns,
                           categorical_columns=categorical_columns)


@app.route('/upload')
@login_required
def upload():
    """Render the image upload form"""
    return render_template('upload.html')


@app.route('/predict_ml', methods=['POST'])
@login_required
def predict_ml():
    """Endpoint to make predictions based on form input (traditional ML model)"""
    if request.method == 'POST':
        try:
            # Check if model and scaler are loaded
            if ml_model is None or scaler is None:
                return render_template('error.html',
                                       error="ML model or scaler not loaded. Please check server logs and make sure both files exist.")

            # Get values from form
            features = {}
            print("Processing form inputs:")

            # Process all expected original features
            for column in original_features:
                value = request.form.get(column)
                print(f"  - {column}: {value}")

                if value is not None and value != '':
                    # Try to convert numerical values
                    if column in numerical_columns:
                        try:
                            features[column] = float(value)
                        except ValueError:
                            # Fallback for invalid numerical values
                            features[column] = 0
                            print(f"Warning: Invalid numerical value for {column}, using 0")
                    else:
                        # For categorical values, keep as string
                        features[column] = value
                else:
                    # Handle missing values
                    if column in numerical_columns:
                        features[column] = 0  # Default for numerical
                    else:
                        features[column] = ""  # Default for categorical
                    print(f"Warning: Missing value for {column}, using default")

            # Convert to DataFrame
            input_df = pd.DataFrame([features])
            print(f"Input dataframe created with shape: {input_df.shape}")

            # Handle categorical columns with one-hot encoding
            if categorical_columns:
                print(f"Applying one-hot encoding to categorical columns: {categorical_columns}")
                input_df = pd.get_dummies(input_df, columns=categorical_columns)
                print(f"After one-hot encoding, shape: {input_df.shape}")

            # Get expected features for model
            model_columns = encoded_features
            print(f"Model expects {len(model_columns)} features: {model_columns}")

            # For compatibility with older scikit-learn versions
            # Ensure all expected columns exist
            for col in model_columns:
                if col not in input_df.columns:
                    print(f"Adding missing column: {col}")
                    input_df[col] = 0

            # Remove extra columns not expected by model
            for col in list(input_df.columns):
                if col not in model_columns:
                    print(f"Removing extra column: {col}")
                    input_df = input_df.drop(col, axis=1)

            # Ensure dataframe has all columns in the right order
            input_df = input_df[model_columns]
            print(f"Final input dataframe shape: {input_df.shape}")
            print(f"Final columns: {input_df.columns.tolist()}")

            # Apply scaling
            print("Applying scaling transformation...")
            input_array = scaler.transform(input_df)

            # Make prediction
            print("Making prediction...")
            prediction = ml_model.predict(input_array)
            print(f"Raw prediction value: {prediction[0]}")

            # Calculate confidence score if possible
            try:
                prediction_proba = ml_model.predict_proba(input_array)
                confidence = np.max(prediction_proba) * 100
                print(f"Confidence: {confidence:.2f}%")
            except:
                print("Could not calculate confidence (predict_proba not available)")
                confidence = None

            # Map prediction to diagnosis label
            diagnosis = diagnosis_mapping.get(int(prediction[0]), f"Unknown Class ({prediction[0]})")
            print(f"Mapped diagnosis: {diagnosis}")

            # Return the result
            return render_template('result.html',
                                   diagnosis=diagnosis,
                                   confidence=confidence,
                                   features=features,
                                   prediction_type="Feature-based")

        except Exception as e:
            print(f"Error during ML prediction: {str(e)}")
            traceback.print_exc()
            return render_template('error.html',
                                   error=f"An error occurred during prediction: {str(e)}")

    return redirect(url_for('form'))


@app.route('/predict_image', methods=['POST'])
@login_required
def predict_image():
    """Endpoint to make predictions based on uploaded image"""
    if request.method == 'POST':
        try:
            # Check if model is loaded
            if image_model is None:
                return render_template('error.html',
                                       error="Image model not loaded. Please check server logs and make sure the model file exists.")

            # Check if a file was uploaded
            if 'file' not in request.files:
                return render_template('error.html', error="No file part")

            file = request.files['file']

            # Check if a file was selected
            if file.filename == '':
                return render_template('error.html', error="No selected file")

            # Check if the file is allowed
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)

                # Make prediction
                diagnosis, confidence = predict_alzheimers_from_image(filepath)

                # Return the result
                return render_template('image_result.html',
                                       diagnosis=diagnosis,
                                       confidence=confidence,
                                       image_path=filepath,
                                       prediction_type="Image-based")
            else:
                return render_template('error.html',
                                       error="File type not allowed. Please upload a JPG, JPEG, or PNG image.")

        except Exception as e:
            print(f"Error during image prediction: {str(e)}")
            traceback.print_exc()
            return render_template('error.html',
                                   error=f"An error occurred during prediction: {str(e)}")

    return redirect(url_for('upload'))


# Helper context processor for templates
@app.context_processor
def utility_processor():
    def now():
        return datetime.now()

    return dict(now=now)


if __name__ == '__main__':
    load_models()
    print(f"Starting Flask app on http://127.0.0.1:5000/")
    print(f"Press CTRL+C to quit")
    app.run(debug=True)