
import streamlit as st
import pandas as pd
import pickle
import sqlite3
import hashlib
import secrets
import hmac
import re
from datetime import datetime
from urllib.parse import quote_plus

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="HealthAI | Smart Healthcare",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

DB_NAME = "healthai_users.db"
ITERATIONS = 310000

# =====================================================
# 2. DATABASE AND AUTHENTICATION
# =====================================================

def init_database():
    with sqlite3.connect(DB_NAME) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                salt TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

def hash_password(password, salt):
    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        ITERATIONS
    ).hex()

def register_user(username, password):
    username = username.strip().lower()

    if not re.fullmatch(r"[a-z0-9_]{3,30}", username):
        return False, "Username must be 3-30 characters (letters, numbers or underscores)."

    if len(password) < 8:
        return False, "Password must contain at least 8 characters."

    salt = secrets.token_hex(16)
    password_hash = hash_password(password, salt)

    try:
        with sqlite3.connect(DB_NAME) as conn:
            conn.execute("""
                INSERT INTO users
                (username, salt, password_hash, created_at)
                VALUES (?, ?, ?, ?)
            """, (
                username,
                salt,
                password_hash,
                datetime.now().isoformat(timespec="seconds")
            ))

        return True, "Account created successfully. Please log in."

    except sqlite3.IntegrityError:
        return False, "Username already exists."

def verify_user(username, password):
    username = username.strip().lower()

    with sqlite3.connect(DB_NAME) as conn:
        user = conn.execute("""
            SELECT salt, password_hash
            FROM users
            WHERE username = ?
        """, (username,)).fetchone()

    if not user:
        return False

    salt, stored_hash = user
    entered_hash = hash_password(password, salt)

    return hmac.compare_digest(entered_hash, stored_hash)

init_database()

# =====================================================
# 3. LOAD MACHINE LEARNING MODEL
# =====================================================

@st.cache_resource
def load_model():
    with open("disease_model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("symptom_columns.pkl", "rb") as f:
        symptoms = pickle.load(f)

    return model, symptoms

try:
    model, symptom_columns = load_model()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

# =====================================================
# 4. DISEASE TO SPECIALIST MAPPING
# =====================================================

SPECIALIST_DATA = {
    "Fungal infection": (
        "Dermatologist",
        "Skin, hair and nail conditions"
    ),
    "Acne": (
        "Dermatologist",
        "Acne and skin conditions"
    ),
    "Psoriasis": (
        "Dermatologist",
        "Inflammatory skin conditions"
    ),
    "Impetigo": (
        "Dermatologist",
        "Skin infections"
    ),
    "Diabetes": (
        "Endocrinologist",
        "Diabetes and metabolic conditions"
    ),
    "Hypertension": (
        "General Physician / Cardiologist",
        "Blood pressure and cardiovascular health"
    ),
    "Heart attack": (
        "Emergency Department / Cardiologist",
        "Urgent cardiovascular assessment"
    ),
    "Migraine": (
        "Neurologist",
        "Headache and nervous system conditions"
    ),
    "Pneumonia": (
        "Pulmonologist",
        "Lung and respiratory conditions"
    ),
    "Bronchial Asthma": (
        "Pulmonologist",
        "Respiratory conditions"
    ),
    "Tuberculosis": (
        "Pulmonologist / Infectious Disease Specialist",
        "Respiratory and infectious conditions"
    ),
    "Arthritis": (
        "Rheumatologist",
        "Joint and inflammatory conditions"
    ),
    "Osteoarthristis": (
        "Orthopedic Specialist",
        "Bone and joint conditions"
    ),
    "Varicose veins": (
        "Vascular Surgeon",
        "Vein and vascular conditions"
    ),
    "Hypothyroidism": (
        "Endocrinologist",
        "Thyroid conditions"
    ),
    "Hyperthyroidism": (
        "Endocrinologist",
        "Thyroid conditions"
    ),
    "Urinary tract infection": (
        "General Physician / Urologist",
        "Urinary system conditions"
    ),
    "GERD": (
        "Gastroenterologist",
        "Digestive system conditions"
    ),
    "Gastroenteritis": (
        "General Physician / Gastroenterologist",
        "Digestive conditions"
    ),
    "hepatitis A": (
        "Gastroenterologist / Hepatologist",
        "Liver conditions"
    ),
    "Hepatitis B": (
        "Gastroenterologist / Hepatologist",
        "Liver conditions"
    ),
    "Hepatitis C": (
        "Gastroenterologist / Hepatologist",
        "Liver conditions"
    ),
    "Hepatitis D": (
        "Gastroenterologist / Hepatologist",
        "Liver conditions"
    ),
    "Hepatitis E": (
        "Gastroenterologist / Hepatologist",
        "Liver conditions"
    ),
    "Alcoholic hepatitis": (
        "Gastroenterologist / Hepatologist",
        "Liver conditions"
    ),
    "Cervical spondylosis": (
        "Orthopedic Specialist / Neurologist",
        "Spine and nerve conditions"
    ),
    "Malaria": (
        "General Physician / Internal Medicine",
        "Infectious disease assessment"
    ),
    "Dengue": (
        "General Physician / Internal Medicine",
        "Infectious disease assessment"
    ),
    "Typhoid": (
        "General Physician / Internal Medicine",
        "Infectious disease assessment"
    ),
    "Chicken pox": (
        "General Physician / Dermatologist",
        "Infectious and skin conditions"
    ),
    "Common Cold": (
        "General Physician",
        "General medical assessment"
    ),
    "Allergy": (
        "Allergist / Immunologist",
        "Allergic conditions"
    ),
    "Drug Reaction": (
        "Dermatologist / Allergist",
        "Possible medication reactions"
    ),
    "Jaundice": (
        "Gastroenterologist / Hepatologist",
        "Liver conditions"
    ),
    "Hypoglycemia": (
        "General Physician / Endocrinologist",
        "Blood glucose conditions"
    ),
    "AIDS": (
        "Infectious Disease Specialist",
        "Infectious disease care"
    ),
    "Paralysis (brain hemorrhage)": (
        "Emergency Department / Neurologist",
        "Urgent neurological assessment"
    ),
    "Peptic ulcer diseae": (
        "Gastroenterologist",
        "Stomach and digestive conditions"
    ),
    "Dimorphic hemmorhoids(piles)": (
        "General Surgeon / Proctologist",
        "Anorectal conditions"
    ),
    "(vertigo) Paroymsal  Positional Vertigo": (
        "ENT Specialist / Neurologist",
        "Balance and vestibular conditions"
    )
}

# =====================================================
# 5. SESSION STATE
# =====================================================

defaults = {
    "logged_in": False,
    "username": "",
    "prediction_result": None,
    "selected_symptoms": [],
    "prediction_history": [],
    "doctor_url": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# =====================================================
# 6. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #F3F7FC;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #102B46, #174D69);
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.block-container {
    max-width: 1350px;
    padding: 2rem 3rem;
}

h1, h2, h3 {
    color: #17324D;
    font-weight: 700;
}

p {
    color: #52677D;
}

.hero {
    background: linear-gradient(120deg, #123B60, #087E8B);
    padding: 38px;
    border-radius: 18px;
    margin-bottom: 25px;
}

.hero h1 {
    color: white !important;
    font-size: 36px;
}

.hero p {
    color: #EAF7FA !important;
}

.card {
    background: white;
    border: 1px solid #E0EAF2;
    border-radius: 16px;
    padding: 24px;
    margin-bottom: 16px;
    box-shadow: 0 4px 15px rgba(20,50,80,0.04);
}

.result-card {
    background: #E6F6EF;
    border-left: 6px solid #159565;
    border-radius: 15px;
    padding: 25px;
    margin: 20px 0;
}

.result-card h2 {
    color: #137A52 !important;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #E0EAF2;
}

div.stButton > button {
    background: #087E8B;
    color: white;
    border-radius: 10px;
    border: none;
    font-weight: 600;
    min-height: 43px;
}

div.stButton > button:hover {
    background: #075F6B;
    color: white;
}

.footer {
    text-align: center;
    color: #8293A5;
    padding: 25px;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# 7. LOGIN / REGISTRATION SCREEN
# =====================================================

def authentication_screen():

    st.markdown("""
    <div class="hero">
        <h1>🩺 Welcome to HealthAI</h1>
        <p>AI-Based Disease Prediction and Clinical
        Decision Support System</p>
        <p>Your intelligent healthcare academic prototype.</p>
    </div>
    """, unsafe_allow_html=True)

    left, right = st.columns([1.2, 1])

    with left:

        st.markdown("""
        <div class="card">
            <h2>Intelligent Healthcare Platform</h2>
            <p>Explore symptom-based disease category prediction
            using machine learning.</p>
            <br>
            <h4>Platform Features</h4>
            <p>🔐 User Registration and Login</p>
            <p>🧠 Random Forest Prediction</p>
            <p>👨‍⚕️ Specialist Recommendations</p>
            <p>📍 Nearby Doctor Search</p>
            <p>📚 Medical Information</p>
            <p>📊 Prediction History</p>
        </div>
        """, unsafe_allow_html=True)

    with right:

        st.markdown("### Account Access")

        choice = st.radio(
            "Choose an option",
            ["Login", "Create Account"],
            horizontal=True
        )

        if choice == "Login":

            with st.form("login_form"):

                username = st.text_input("Username")

                password = st.text_input(
                    "Password",
                    type="password"
                )

                submit = st.form_submit_button(
                    "Login",
                    use_container_width=True
                )

                if submit:

                    if verify_user(username, password):

                        st.session_state.logged_in = True
                        st.session_state.username = username.strip().lower()

                        st.rerun()

                    else:
                        st.error("Invalid username or password.")

        else:

            with st.form("register_form"):

                username = st.text_input("Create Username")

                password = st.text_input(
                    "Create Password",
                    type="password"
                )

                confirm = st.text_input(
                    "Confirm Password",
                    type="password"
                )

                submit = st.form_submit_button(
                    "Create Account",
                    use_container_width=True
                )

                if submit:

                    if password != confirm:

                        st.error("Passwords do not match.")

                    else:

                        success, message = register_user(
                            username,
                            password
                        )

                        if success:
                            st.success(message)
                        else:
                            st.error(message)

    st.caption(
        "Academic prototype. Do not enter real patient records."
    )

# =====================================================
# 8. AUTHENTICATION CHECK
# =====================================================

if not st.session_state.logged_in:

    authentication_screen()
    st.stop()

# =====================================================
# 9. SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:

    st.markdown("# 🩺 HealthAI")

    st.caption("SMART HEALTHCARE PLATFORM")

    st.divider()

    st.markdown(
        f"### Welcome, {st.session_state.username.title()}!"
    )

    page = st.radio(
        "MAIN NAVIGATION",
        [
            "Dashboard",
            "Disease Prediction",
            "Find Doctors",
            "Medical Information",
            "Prediction History",
            "About Project"
        ]
    )

    st.divider()

    st.markdown("### MODEL INFORMATION")

    st.write("Algorithm: Random Forest")
    st.write("Decision Trees: 100")
    st.write("Features: 132")
    st.write("Disease Classes: 41")

    st.divider()

    if st.button("Logout", use_container_width=True):

        st.session_state.logged_in = False
        st.session_state.username = ""
        st.session_state.prediction_result = None
        st.session_state.selected_symptoms = []
        st.session_state.prediction_history = []
        st.session_state.doctor_url = None

        st.rerun()

# =====================================================
# 10. DASHBOARD
# =====================================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>Welcome to HealthAI</h1>
        <p>AI-Based Disease Prediction and Clinical
        Decision Support System</p>
        <p>Explore intelligent symptom analysis and
        healthcare information.</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("System Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Disease Categories", "41")
    c2.metric("Symptom Features", "132")
    c3.metric("Decision Trees", "100")
    c4.metric("Training Records", "4,920")

    st.write("")

    left, right = st.columns(2)

    with left:

        st.markdown("""
        <div class="card">
            <h3>🧠 Disease Prediction</h3>
            <p>Predict disease categories based on
            selected symptoms using Random Forest.</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Open Prediction"):

            st.session_state["prediction_result"] = None
            st.rerun()

    with right:

        st.markdown("""
        <div class="card">
            <h3>👨‍⚕️ Find Specialists</h3>
            <p>Get a suggested medical specialty and
            search for healthcare providers near you.</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Find Healthcare Providers"):
            st.session_state["open_doctors"] = True
            st.rerun()

    st.subheader("How HealthAI Works")

    a, b, c = st.columns(3)

    with a:
        st.markdown("""
        <div class="card">
            <h3>01. Input</h3>
            <p>Select symptoms from the dataset.</p>
        </div>
        """, unsafe_allow_html=True)

    with b:
        st.markdown("""
        <div class="card">
            <h3>02. Processing</h3>
            <p>Random Forest processes symptom features.</p>
        </div>
        """, unsafe_allow_html=True)

    with c:
        st.markdown("""
        <div class="card">
            <h3>03. Prediction</h3>
            <p>Display the predicted disease category.</p>
        </div>
        """, unsafe_allow_html=True)

    st.info(
        "HealthAI is an educational prototype, not a clinically "
        "validated diagnostic system."
    )

# =====================================================
# 11. DISEASE PREDICTION
# =====================================================

elif page == "Disease Prediction":

    st.title("🔍 AI Disease Prediction")

    st.write(
        "Select symptoms to generate a machine-learning prediction."
    )

    with st.form("prediction_form"):

        selected = st.multiselect(
            "Search and select symptoms",
            options=symptom_columns,
            format_func=lambda x: x.replace("_", " ").title(),
            placeholder="Type to search symptoms..."
        )

        submit = st.form_submit_button(
            "Predict Disease",
            use_container_width=True
        )

    if submit:

        if not selected:

            st.warning("Please select at least one symptom.")

        else:

            input_data = pd.DataFrame(
                0,
                index=[0],
                columns=symptom_columns
            )

            for symptom in selected:
                input_data[symptom] = 1

            prediction = model.predict(input_data)[0]

            st.session_state.prediction_result = prediction
            st.session_state.selected_symptoms = selected

            st.session_state.prediction_history.append({
                "date": datetime.now().strftime("%d-%m-%Y %H:%M"),
                "disease": prediction,
                "symptoms": ", ".join(selected)
            })

    if st.session_state.prediction_result:

        prediction = st.session_state.prediction_result

        st.divider()

        st.subheader("Prediction Result")

        st.markdown(
            f"""
            <div class="result-card">
                <p>RANDOM FOREST MODEL OUTPUT</p>
                <h2>{prediction}</h2>
                <p>Predicted disease category</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.subheader("Selected Symptoms")

        for symptom in st.session_state.selected_symptoms:
            st.write("✓", symptom.replace("_", " ").title())

        specialist, reason = SPECIALIST_DATA.get(
            prediction,
            (
                "General Physician / Internal Medicine",
                "Initial medical assessment"
            )
        )

        st.subheader("👨‍⚕️ Suggested Medical Specialist")

        st.markdown(
            f"""
            <div class="card">
                <h2>{specialist}</h2>
                <p>{reason}</p>
                <p>Suggested using the configured
                disease-to-specialty mapping.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.warning(
            "This is an educational prediction, not a confirmed "
            "diagnosis. Specialist suggestions are general guidance. "
            "Consult a qualified healthcare professional."
        )

        if st.button("Find Recommended Doctors"):

            st.session_state["go_to_doctors"] = True
            st.rerun()

# =====================================================
# 12. FIND DOCTORS
# =====================================================

elif page == "Find Doctors":

    st.title("📍 Find Recommended Specialists")

    prediction = st.session_state.prediction_result

    if prediction:

        specialist, reason = SPECIALIST_DATA.get(
            prediction,
            (
                "General Physician",
                "Initial medical assessment"
            )
        )

        st.success(f"Latest model prediction: {prediction}")

        st.markdown(
            f"""
            <div class="card">
                <p>RECOMMENDED MEDICAL SPECIALTY</p>
                <h2>👨‍⚕️ {specialist}</h2>
                <p>{reason}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    else:

        specialist = "General Physician"

        st.info(
            "No prediction available. Searching for general physicians."
        )

    st.divider()

    st.subheader("Search Healthcare Providers")

    location = st.text_input(
        "Enter your city, locality or PIN code",
        placeholder="Example: Ghaziabad, Uttar Pradesh"
    )

    if st.button(
        "Search Recommended Doctors",
        use_container_width=True
    ):

        if not location.strip():

            st.warning("Please enter your location.")

        else:

            query = f"{specialist} near {location.strip()}"

            st.session_state.doctor_url = (
                "https://www.google.com/maps/search/?api=1&query="
                + quote_plus(query)
            )

    if st.session_state.doctor_url:

        st.success("Your specialist search is ready.")

        st.link_button(
            "📍 View Specialists on Google Maps",
            st.session_state.doctor_url,
            use_container_width=True
        )

    st.info(
        "Google Maps search results are external listings. "
        "HealthAI does not verify medical qualifications, reviews "
        "or appointment availability."
    )

# =====================================================
# 13. MEDICAL INFORMATION
# =====================================================

elif page == "Medical Information":

    st.title("📚 Medical Information Centre")

    st.write(
        "Explore educational medical information "
        "from established health information sources."
    )

    if st.session_state.prediction_result:

        disease = st.session_state.prediction_result

        st.subheader("Latest Prediction")

        st.info(f"Model output: {disease}")

        medical_url = (
            "https://medlineplus.gov/search/?query="
            + quote_plus(disease)
        )

        st.link_button(
            "Read Information on MedlinePlus",
            medical_url,
            use_container_width=True
        )

    else:

        st.info("Generate a prediction to see relevant information links.")

    st.divider()

    st.subheader("Treatment and Recovery Information")

    st.markdown("""
    **Treatment success rate**

    This prototype does not calculate treatment success rates
    because its dataset does not contain treatment outcome data.

    **Average recovery time**

    Recovery varies by individual, condition severity,
    and treatment. HealthAI does not estimate it.

    **Treatment recommendations**

    This application does not prescribe medicines or treatments.
    Consult a qualified healthcare professional.
    """)

# =====================================================
# 14. PREDICTION HISTORY
# =====================================================

elif page == "Prediction History":

    st.title("📋 Prediction History")

    st.caption("History is maintained temporarily in this session.")

    history = st.session_state.prediction_history

    if history:

        history_df = pd.DataFrame(history)

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download History as CSV",
            data=csv_data,
            file_name="healthai_prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear History"):

            st.session_state.prediction_history = []
            st.session_state.prediction_result = None
            st.session_state.selected_symptoms = []

            st.rerun()

    else:

        st.info("No predictions generated yet.")

# =====================================================
# 15. ABOUT PROJECT
# =====================================================

elif page == "About Project":

    st.title("📘 About HealthAI")

    st.markdown("""
    <div class="hero">
        <h1>AI-Based Disease Prediction</h1>
        <p>Machine Learning Based Clinical Decision Support System</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Project Objective")

    st.write(
        "Develop an academic machine-learning prototype that "
        "predicts disease categories based on user-selected symptoms."
    )

    st.subheader("Technology Stack")

    c1, c2, c3 = st.columns(3)

    c1.markdown("""
    <div class="card">
        <h3>🐍 Python</h3>
        <p>Programming language</p>
    </div>
    """, unsafe_allow_html=True)

    c2.markdown("""
    <div class="card">
        <h3>🧠 Scikit-learn</h3>
        <p>Machine learning</p>
    </div>
    """, unsafe_allow_html=True)

    c3.markdown("""
    <div class="card">
        <h3>💻 Streamlit</h3>
        <p>Web application</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Model Configuration")

    c1, c2, c3 = st.columns(3)

    c1.metric("Training Records", "4,920")
    c2.metric("Testing Records", "42")
    c3.metric("Input Features", "132")

    st.write("Algorithm: Random Forest Classifier")
    st.write("Number of Estimators: 100")
    st.write("Random State: 42")
    st.write("Disease Categories: 41")

    st.subheader("Model Evaluation")

    st.metric("Supplied Test Set Accuracy", "97.62%")

    st.warning(
        "All 41 test symptom patterns also occur in the training "
        "dataset. This accuracy does not establish independent "
        "clinical validation or real-world diagnostic accuracy."
    )

    st.subheader("Future Scope")

    st.write("• Independent model validation")
    st.write("• Verified doctor directory integration")
    st.write("• Permanent prediction history")
    st.write("• Improved analytics")
    st.write("• Trusted medical API integration")

# =====================================================
# 16. FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    <hr>
    <p>HealthAI | AI-Based Disease Prediction and Clinical Decision Support</p>
    <p>Python | Pandas | Scikit-learn | Random Forest | Streamlit | SQLite</p>
    <p>Academic Prototype | Not for Medical Diagnosis</p>
</div>
""", unsafe_allow_html=True)
