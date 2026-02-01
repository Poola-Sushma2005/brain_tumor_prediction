import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image
import cv2
import os
import time
from datetime import datetime
import base64
import io
import matplotlib.pyplot as plt
import requests
import json
import pandas as pd

# Attempt PDF generation library
try:
    import pdfkit
    PDFKIT_AVAILABLE = True
except ImportError:
    st.error("pdfkit is not installed. Install it with 'pip install pdfkit' and ensure wkhtmltopdf is installed.")
    PDFKIT_AVAILABLE = False

# Set page config
st.set_page_config(page_title="Brain Tumor Detection", layout="wide")

# Initialize session state
for key, default in {
    'logged_in': False,
    'username': None,
    'page': 'Login',
    'users': {},
    'prediction_history': {},  # Stores user predictions
    'theme': 'Light',
    'feedback_history': {},    # Stores user feedback
    'patient_metadata': {},    # Stores patient metadata
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# Load model
MODEL_PATH = "model/brain_tumor_model.h5"
try:
    model = load_model(MODEL_PATH)
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# Doctor recommendation function (Placeholder for API integration)
def get_doctor_recommendations(location, specialty="Neurologist", min_rating=4.0):
    try:
        # Mock API response
        mock_doctors = [
            {"name": "Dr. John Smith", "specialty": "Neurologist", "rating": 4.8, "location": "New York, NY", "contact": "123-456-7890"},
            {"name": "Dr. Jane Doe", "specialty": "Neurosurgeon", "rating": 4.5, "location": "New York, NY", "contact": "987-654-3210"},
        ]
        return [doc for doc in mock_doctors if doc["rating"] >= min_rating and specialty in doc["specialty"]]
    except Exception as e:
        st.error(f"Error fetching doctor recommendations: {e}")
        return []

# Appointment booking function (Placeholder for API integration)
def book_appointment(doctor_name, user_name, date_time):
    try:
        return {"status": "success", "message": f"Appointment booked with {doctor_name} for {user_name} on {date_time}"}
    except Exception as e:
        st.error(f"Error booking appointment: {e}")
        return {"status": "error", "message": str(e)}

# Precautions and recommendations
def get_precautions_and_recommendations(result):
    if result == "Tumor":
        precautions = [
            "Avoid physical exertion until consulting a specialist.",
            "Monitor symptoms like headaches, seizures, or vision changes.",
            "Maintain a healthy diet and stay hydrated."
        ]
        recommendations = [
            "Consult a neurologist or neurosurgeon immediately.",
            "Consider additional imaging (e.g., CT, MRI) for confirmation.",
            "Discuss treatment options, including surgery or radiation."
        ]
    else:
        precautions = [
            "Maintain regular health check-ups.",
            "Report any new neurological symptoms promptly."
        ]
        recommendations = [
            "Follow up with routine MRI scans as advised.",
            "Adopt a healthy lifestyle to support brain health."
        ]
    return precautions, recommendations

# Generate PDF report
def generate_pdf_report(patient_data, prediction_data, image):
    if not PDFKIT_AVAILABLE:
        st.error("PDF generation not available. Install pdfkit and wkhtmltopdf.")
        return None
    
    # Convert image to base64 for embedding
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()

    html_content = f"""
    <html>
    <head><title>Brain Tumor Detection Report</title></head>
    <body>
        <h1>Brain Tumor Detection Report</h1>
        <h2>Patient Information</h2>
        <p><b>Name:</b> {patient_data.get('name', 'N/A')}</p>
        <p><b>Age:</b> {patient_data.get('age', 'N/A')}</p>
        <p><b>Gender:</b> {patient_data.get('gender', 'N/A')}</p>
        <p><b>Medical History:</b> {patient_data.get('medical_history', 'N/A')}</p>
        <h2>Prediction Results</h2>
        <p><b>Date:</b> {prediction_data['date']}</p>
        <p><b>Result:</b> {prediction_data['result']}</p>
        <p><b>Confidence:</b> {prediction_data['confidence']:.2f}%</p>
        <h2>Uploaded MRI</h2>
        <img src="data:image/png;base64,{img_str}" width="224" height="224"/>
        <h2>Precautions</h2>
        <ul>
            {"".join([f"<li>{p}</li>" for p in prediction_data['precautions']])}
        </ul>
        <h2>Recommendations</h2>
        <ul>
            {"".join([f"<li>{r}</li>" for r in prediction_data['recommendations']])}
        </ul>
    </body>
    </html>
    """
    try:
        pdf_buffer = io.BytesIO()
        pdf_bytes = pdfkit.from_string(html_content, output_path=False, options={'encoding': 'UTF-8'})
        pdf_buffer.write(pdf_bytes)
        return pdf_buffer
    except Exception as e:
        st.error(f"Error generating PDF: {e}")
        return None

# Time-series analysis
def plot_time_series(username):
    if username in st.session_state.prediction_history and st.session_state.prediction_history[username]:
        df = pd.DataFrame(st.session_state.prediction_history[username])
        df['date'] = pd.to_datetime(df['date'])
        df['tumor'] = df['result'].apply(lambda x: 1 if x == "Tumor" else 0)
        fig, ax = plt.subplots()
        ax.plot(df['date'], df['tumor'], marker='o')
        ax.set_title("Tumor Prediction Trend Over Time")
        ax.set_xlabel("Date")
        ax.set_ylabel("Tumor (1) / No Tumor (0)")
        plt.xticks(rotation=45)
        st.pyplot(fig)
    else:
        st.info("No prediction history available for time-series analysis.")

# Login and registration
def login(username, password):
    if username in st.session_state.users and st.session_state.users[username] == password:
        st.session_state.logged_in = True
        st.session_state.username = username
        st.session_state.page = 'Main'
        st.success(f"Welcome, {username}!")
    else:
        st.error("Invalid credentials.")

def register(username, password, confirm_password):
    if password != confirm_password:
        st.error("Passwords do not match.")
    elif username in st.session_state.users:
        st.error("Username already exists.")
    else:
        st.session_state.users[username] = password
        st.success("Registered successfully. Please login.")
        st.session_state.page = 'Login'

# Theme toggle
with st.sidebar:
    st.header("🎨 Theme")
    theme = st.selectbox("Select Theme", ["Light", "Dark"], index=0 if st.session_state.theme == 'Light' else 1)
    if theme != st.session_state.theme:
        st.session_state.theme = theme
        st.rerun()

if st.session_state.theme == 'Dark':
    st.markdown("""
        <style>
            .stApp { background-color: #1E1E1E; color: #FFFFFF; }
        </style>
    """, unsafe_allow_html=True)

# Sidebar Navigation
with st.sidebar:
    st.header("🦯 Navigation")
    page_options = ["Login", "Register"] if not st.session_state.logged_in else [
        "Main",
        "Dashboard",
        "Patient Metadata",
        "Precautions & Recommendations",
        "Generate PDF Report",
        "Feedback",
        "Doctor Consultancy",
        "Time-Series Analysis",
        "Test Guidance",
        "Logout"
    ]
    page = st.selectbox("Choose Page", page_options)
    if page == "Logout":
        st.session_state.logged_in = False
        st.session_state.username = None
        st.session_state.page = "Login"
        st.rerun()
    else:
        st.session_state.page = page

# Login page
if st.session_state.page == "Login" and not st.session_state.logged_in:
    st.title("🔐 Login")
    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Login"):
            login(username, password)

# Register page
elif st.session_state.page == "Register" and not st.session_state.logged_in:
    st.title("📝 Register")
    with st.form("register_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        confirm_password = st.text_input("Confirm Password", type="password")
        if st.form_submit_button("Register"):
            register(username, password, confirm_password)

# Dashboard page
elif st.session_state.page == "Dashboard" and st.session_state.logged_in:
    st.title("📊 AI Dashboard")
    username = st.session_state.username
    st.subheader(f"Welcome, {username}!")

    st.markdown("### Prediction History")
    if username in st.session_state.prediction_history and st.session_state.prediction_history[username]:
        for pred in st.session_state.prediction_history[username]:
            st.write(f"**Date**: {pred['date']} | **Result**: {pred['result']} | **Confidence**: {pred['confidence']:.2f}%")
    else:
        st.info("No predictions yet.")

    st.markdown("### Feedback History")
    if username in st.session_state.feedback_history and st.session_state.feedback_history[username]:
        for feedback in st.session_state.feedback_history[username]:
            st.write(f"**Date**: {feedback['date']} | **Feedback**: {feedback['feedback']}")
    else:
        st.info("No feedback submitted yet.")

# Patient Metadata page
elif st.session_state.page == "Patient Metadata" and st.session_state.logged_in:
    st.title("🧑‍⚕️ Patient Metadata")
    username = st.session_state.username
    with st.form("metadata_form"):
        name = st.text_input("Patient Name")
        age = st.number_input("Age", min_value=0, max_value=150, step=1)
        gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        medical_history = st.text_area("Medical History")
        if st.form_submit_button("Save Metadata"):
            st.session_state.patient_metadata[username] = {
                "name": name,
                "age": age,
                "gender": gender,
                "medical_history": medical_history
            }
            st.success("Patient metadata saved successfully!")

# Precautions & Recommendations page
elif st.session_state.page == "Precautions & Recommendations" and st.session_state.logged_in:
    st.title("⚠️ Precautions & Recommendations")
    username = st.session_state.username
    if username in st.session_state.prediction_history and st.session_state.prediction_history[username]:
        latest_prediction = st.session_state.prediction_history[username][-1]
        precautions, recommendations = get_precautions_and_recommendations(latest_prediction['result'])
        st.markdown("### Precautions")
        for p in precautions:
            st.write(f"- {p}")
        st.markdown("### Recommendations")
        for r in recommendations:
            st.write(f"- {r}")
    else:
        st.info("No predictions available. Please upload an MRI image first.")

# Generate PDF Report page
elif st.session_state.page == "Generate PDF Report" and st.session_state.logged_in:
    st.title("📄 Generate PDF Report")
    username = st.session_state.username
    if username in st.session_state.prediction_history and st.session_state.prediction_history[username]:
        latest_prediction = st.session_state.prediction_history[username][-1]
        patient_data = st.session_state.patient_metadata.get(username, {})
        if st.button("Generate Report"):
            if 'image' in latest_prediction:
                pdf_buffer = generate_pdf_report(patient_data, latest_prediction, latest_prediction['image'])
                if pdf_buffer:
                    st.download_button(
                        label="Download PDF Report",
                        data=pdf_buffer,
                        file_name=f"report_{username}_{latest_prediction['date'].replace(' ', '_')}.pdf",
                        mime="application/pdf"
                    )
            else:
                st.error("No image available for the latest prediction.")
    else:
        st.info("No predictions available. Please upload an MRI image first.")

# Feedback page
elif st.session_state.page == "Feedback" and st.session_state.logged_in:
    st.title("📝 Feedback")
    username = st.session_state.username
    with st.form("feedback_form"):
        feedback = st.text_area("Provide Feedback")
        if st.form_submit_button("Submit Feedback"):
            if feedback:
                if username not in st.session_state.feedback_history:
                    st.session_state.feedback_history[username] = []
                st.session_state.feedback_history[username].append({
                    "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "feedback": feedback
                })
                st.success("Feedback submitted successfully!")
            else:
                st.warning("Please provide feedback before submitting.")

# Doctor Consultancy page
elif st.session_state.page == "Doctor Consultancy" and st.session_state.logged_in:
    st.title("🩺 Doctor Consultancy")
    username = st.session_state.username
    if username in st.session_state.prediction_history and st.session_state.prediction_history[username]:
        latest_prediction = st.session_state.prediction_history[username][-1]
        if latest_prediction['result'] == "Tumor":
            location = st.text_input("Enter your location (e.g., New York, NY)", value="New York, NY")
            if st.button("Find Doctors"):
                doctors = get_doctor_recommendations(location)
                if doctors:
                    st.markdown("### Recommended Neurologists/Neurosurgeons")
                    for doc in doctors:
                        st.write(f"**Name**: {doc['name']} | **Specialty**: {doc['specialty']} | **Rating**: {doc['rating']} | **Contact**: {doc['contact']}")
                        with st.form(f"book_appointment_{doc['name']}"):
                            date_time = st.text_input("Preferred Appointment Date & Time (e.g., 2025-08-10 10:00 AM)")
                            if st.form_submit_button("Book Appointment"):
                                booking = book_appointment(doc['name'], username, date_time)
                                if booking["status"] == "success":
                                    st.success(booking["message"])
                                else:
                                    st.error(booking["message"])
                else:
                    st.warning("No doctors found in your area.")
        else:
            st.info("No tumor detected in the latest prediction. Consultancy not required.")
    else:
        st.info("No predictions available. Please upload an MRI image first.")

# Time-Series Analysis page
elif st.session_state.page == "Time-Series Analysis" and st.session_state.logged_in:
    st.title("📈 Time-Series Analysis")
    username = st.session_state.username
    plot_time_series(username)

# Test Guidance page
elif st.session_state.page == "Test Guidance" and st.session_state.logged_in:
    st.title("🧪 Test Guidance")
    st.markdown("""
    ### How to Test the Brain Tumor Detection App

    Follow these steps to create a dummy dataset and run the app:

    #### 1. Create a Dummy Dataset
    Save the following script as `generate_dummy_images.py` to create sample MRI images:

    ```python
    import os
    import numpy as np
    from PIL import Image

    os.makedirs("dataset/tumor", exist_ok=True)
    os.makedirs("dataset/no_tumor", exist_ok=True)

    for i in range(5):
        tumor_img = np.random.rand(224, 224, 3) * 255
        tumor_img[100:150, 100:150, :] = 200
        Image.fromarray(tumor_img.astype(np.uint8)).save(f"dataset/tumor/tumor_{i}.jpg")
        no_tumor_img = np.random.rand(224, 224, 3) * 255
        Image.fromarray(no_tumor_img.astype(np.uint8)).save(f"dataset/no_tumor/no_tumor_{i}.jpg")

    print("Dummy images generated!")
    ```

    Run the script:
    ```bash
    python generate_dummy_images.py
    ```

    #### 2. Preprocess the Dataset
    Run `preprocess.py` to preprocess the images and save them as `X.npy` and `y.npy`:
    ```bash
    python preprocess.py
    ```

    #### 3. Train the Model
    Run `cnn_model.py` to train the model and save it as `model/brain_tumor_model.h5`:
    ```bash
    python cnn_model.py
    ```

    #### 4. Install Dependencies
    Ensure all dependencies are installed:
    ```bash
    pip install -r requirements.txt
    ```

    #### 5. Run the Streamlit App
    Start the app:
    ```bash
    streamlit run main.py
    ```

    #### 6. Test the App
    - Open the app in your browser (usually `http://localhost:8501`).
    - Register a user (e.g., username: `testuser`, password: `test123`).
    - Log in.
    - Navigate to **Patient Metadata** and enter details (e.g., Name: John Doe, Age: 45, Gender: Male, Medical History: Hypertension).
    - Go to **Main**, upload a dummy image (e.g., `dataset/tumor/tumor_0.jpg`).
    - View the prediction result.
    - Check **Precautions & Recommendations** for tailored advice.
    - Generate and download a PDF report via **Generate PDF Report**.
    - Submit feedback in **Feedback**.
    - If a tumor is detected, book a mock appointment in **Doctor Consultancy**.
    - View prediction trends in **Time-Series Analysis** (requires multiple predictions).
    - Check history in **Dashboard**.

    #### Notes
    - Ensure `wkhtmltopdf` is installed for PDF generation (`sudo apt-get install wkhtmltopdf` on Ubuntu).
    - For real-world use, replace mock doctor data with a real API (e.g., Zocdoc).
    - Use a public dataset (e.g., Kaggle's Brain Tumor Classification) for more realistic testing.
    """)

# Main page
elif st.session_state.page == "Main" and st.session_state.logged_in:
    st.title("🧠 Brain Tumor Detection")
    st.markdown("Upload an MRI image (224x224) to classify tumor presence.")

    uploaded = st.file_uploader("Upload MRI Image", type=["jpg", "png", "jpeg"])

    if uploaded:
        try:
            image = Image.open(uploaded).convert("RGB")
            image_resized = image.resize((224, 224))
            img_array = np.array(image_resized) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            st.image(image, caption="Uploaded MRI", use_container_width=True)

            st.subheader("🔄 Predicting...")
            with st.spinner("Analyzing image..."):
                prediction = model.predict(img_array)[0][0]
                result = "Tumor" if prediction >= 0.5 else "No Tumor"
                confidence = prediction * 100 if prediction >= 0.5 else (1 - prediction) * 100

            if result == "Tumor":
                st.error(f"Prediction: {result} ({confidence:.2f}%)")
            else:
                st.success(f"Prediction: {result} ({confidence:.2f}%)")

            # Save prediction to history with image
            username = st.session_state.username
            if username not in st.session_state.prediction_history:
                st.session_state.prediction_history[username] = []
            precautions, recommendations = get_precautions_and_recommendations(result)
            st.session_state.prediction_history[username].append({
                "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "result": result,
                "confidence": confidence,
                "precautions": precautions,
                "recommendations": recommendations,
                "image": image_resized  # Store image for PDF report
            })

        except Exception as e:
            st.error(f"Error: {str(e)}")

else:
    st.warning("Please log in to access the application.")