import streamlit as st
import pickle
import numpy as np

# --- 1. CONFIGURATION ---
st.set_page_config(
    page_title="Iris AI Predictor",
    page_icon="🌿",
    layout="centered"
)

# --- 2. CUSTOM CSS FOR AESTHETICS ---
st.markdown("""
    <style>
    /* Button Styling */
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-size: 16px; /* Slightly smaller font */
        padding: 8px;    /* Reduced padding */
        border-radius: 8px;
        border: none;
    }
    .stButton>button:hover {
        background-color: #45a049;
        color: white;
    }
    
    /* Result Card Styling - Made Concise */
    .result-card {
        background-color: #f0fdf4;
        padding: 15px;              /* Reduced padding */
        border-radius: 8px;
        border-left: 4px solid #4CAF50;
        text-align: center;
        margin-top: 15px;
        box-shadow: 0 2px 5px rgba(0,0,0,0.05); /* Subtle shadow */
    }
    </style>
""", unsafe_allow_html=True)

# --- 3. LOAD MODEL ---
try:
    with open('decision_tree_model.pkl', 'rb') as file:
        clf = pickle.load(file)
except FileNotFoundError:
    st.error("⚠️ Model file not found. Please run the training script first.")
    st.stop()

# --- 4. SIDEBAR INPUTS ---
st.sidebar.header("🌸 Input Features")
st.sidebar.write("Adjust the sliders below:")

def user_input_features():
    sepal_length = st.sidebar.slider('Sepal Length (cm)', 4.3, 7.9, 5.4)
    sepal_width = st.sidebar.slider('Sepal Width (cm)', 2.0, 4.4, 3.4)
    petal_length = st.sidebar.slider('Petal Length (cm)', 1.0, 6.9, 1.3)
    petal_width = st.sidebar.slider('Petal Width (cm)', 0.1, 2.5, 0.2)
    
    return np.array([[sepal_length, sepal_width, petal_length, petal_width]])

input_df = user_input_features()

# --- 5. MAIN PAGE UI ---
st.title("Iris Species Predictor")
st.write("This app predicts the **Iris flower species** based on the measurements provided in the sidebar.")

# Display current selection as a clean table (optional, looks pro)
st.write("---")
st.subheader("Current Measurements")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Sepal Length", f"{input_df[0][0]} cm")
col2.metric("Sepal Width", f"{input_df[0][1]} cm")
col3.metric("Petal Length", f"{input_df[0][2]} cm")
col4.metric("Petal Width", f"{input_df[0][3]} cm")
st.write("---")

# --- 6. PREDICTION LOGIC ---
if st.button("🔍 Predict Species"):
    
    # Predict
    prediction= clf.predict(input_df)[0]
    
    # UI Effects
    st.balloons()
    
    # Custom HTML Result Card
    st.markdown(f"""
        <div class="result-card">
            <h4 style="color: #2e7d32; font-size: 48px; margin: 10px 0;">{prediction}</h4>
        </div>
    """, unsafe_allow_html=True) 