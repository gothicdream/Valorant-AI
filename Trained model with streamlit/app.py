import streamlit as st
import os
import ctypes

# Fix TensorFlow Windows GPU DLL bug + prevent OOM
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CUDNN_USE_AUTOTUNE"] = "0"

# Explicitly load zlibwapi.dll from the environment Scripts folder
try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Ascend to project root, then down into tf_210_env\Scripts
    env_scripts_dir = os.path.join(os.path.dirname(script_dir), "tf_210_env", "Scripts")
    dll_path = os.path.join(env_scripts_dir, "zlibwapi.dll")
    if os.path.exists(dll_path):
        ctypes.CDLL(dll_path)
        print(f"[INFO] Successfully loaded {dll_path} via ctypes for Streamlit.")
    else:
        print(f"[WARNING] zlibwapi.dll not found at {dll_path}")
except Exception as e:
    print(f"[ERROR] Failed to loud zlibwapi.dll: {e}")

# Now safe to import TensorFlow
import tensorflow as tf
import numpy as np
from PIL import Image
import json
import cv2
import google.generativeai as genai

# Enable dynamic GPU memory allocation to prevent OOM crashes on the GTX 1650
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("[INFO] GPU Memory Growth Enabled.")
    except RuntimeError as e:
        print(f"[WARNING] Could not set GPU memory growth: {e}")

# Set page layout and aesthetics
st.set_page_config(
    page_title="Valorant Recon HQ",
    page_icon="🔫",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (CSS) - Premium Valorant Aesthetic
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Oswald:wght@400;600;700&display=swap');
    
    /* Main Background */
    .stApp {
        background-color: #0f1923;
        background-image: radial-gradient(circle at 10% 20%, rgba(250, 68, 84, 0.05) 0%, transparent 20%),
                          radial-gradient(circle at 90% 80%, rgba(250, 68, 84, 0.05) 0%, transparent 20%);
        color: #ece8e1;
        font-family: 'Oswald', sans-serif;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #ff4655 !important;
        font-family: 'Oswald', sans-serif !important;
        text-transform: uppercase;
        letter-spacing: 2px;
    }
    
    /* Buttons */
    .stButton>button {
        background-color: #ff4655;
        color: #ece8e1;
        border: 2px solid transparent;
        border-radius: 0px;
        font-family: 'Oswald', sans-serif;
        text-transform: uppercase;
        letter-spacing: 1px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 6px rgba(255, 70, 85, 0.2);
    }
    .stButton>button:hover {
        background-color: #0f1923;
        color: #ff4655;
        border: 2px solid #ff4655;
        box-shadow: 0 0 15px rgba(255, 70, 85, 0.5);
    }
    
    /* Metric Boxes (Glassmorphism) */
    [data-testid="stMetric"] {
        background: rgba(31, 35, 38, 0.7);
        backdrop-filter: blur(10px);
        border-left: 4px solid #ff4655;
        padding: 15px;
        border-radius: 4px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    }
    
    [data-testid="stMetricValue"] {
        color: #ece8e1 !important;
        font-family: 'Oswald', sans-serif !important;
        font-size: 36px !important;
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #1a2128 !important;
        border-right: 1px solid rgba(255, 70, 85, 0.2);
    }
    
    /* File Uploader / Containers */
    .css-1v0mbdj, .stImage {
        border-radius: 8px;
        border: 1px solid rgba(255, 70, 85, 0.1);
        padding: 5px;
        background: rgba(15, 25, 35, 0.5);
    }
    
    hr {
        border-color: rgba(255, 70, 85, 0.3) !important;
    }
</style>
""", unsafe_allow_html=True)

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "valorant_model.h5")
CLASSES_PATH = os.path.join(BASE_DIR, "classes.json")
GRAPH_PATH = os.path.join(BASE_DIR, "accuracy_graph.png")

# Attempt to load model and classes optimally to prevent RAM blocking
@st.cache_resource
def load_classification_model():
    if os.path.exists(MODEL_PATH):
        # By loading the model via st.cache_resource, Streamlit doesn't reload the 70MB model into VRAM every button click
        return tf.keras.models.load_model(MODEL_PATH)
    return None

@st.cache_data
def load_classes():
    if os.path.exists(CLASSES_PATH):
        with open(CLASSES_PATH, "r") as f:
            return json.load(f)
    return ["agents", "maps", "weapons"] # Fallback default

model = load_classification_model()
class_names = load_classes()

# Sidebar for Navigation / Stats
with st.sidebar:
    st.image('https://upload.wikimedia.org/wikipedia/commons/thumb/f/fc/Valorant_logo_-_pink_color_version.svg/1200px-Valorant_logo_-_pink_color_version.svg.png', width=120)
    st.markdown("## V-NET TERMINAL")
    st.markdown("Authenticate via biometrics to access Kingdom Corporation visual datasets.")
    
    st.markdown("---")
    st.markdown("### GEMINI UPLINK")
    gemini_api_key = st.text_input("Gemini API Key", type="password", placeholder="Enter your key for specific entity classification")
    if gemini_api_key:
        genai.configure(api_key=gemini_api_key)
        st.success("API Key activated.")
    else:
        st.warning("Specific entity classification offline.")

    st.markdown("---")
    view_mode = st.radio("SELECT PROTOCOL:", ["VISUAL CLASSIFICATION", "NEURAL ANALYTICS"])
    
    st.markdown("---")
    st.caption("SYSTEM STATUS: ONLINE")
    st.caption("MODEL: MobileNetV2 (Transfer Learning)")
    st.caption("ACCURACY: 85.90%")

def classify_image(img_raw):
    """
    Takes a PIL Image or Numpy array, processes it to exactly 64x64 matrices, 
    and asks the GPU model for predictions. 
    """
    # Force RGB colorspace (prevent RGBA/Binary crashing model)
    if isinstance(img_raw, Image.Image):
        img_rgb = img_raw.convert("RGB")
    else:
        # It's an array directly from the camera
        img_rgb = Image.fromarray(img_raw).convert("RGB")
        
    img_resized = img_rgb.resize((64, 64))
    img_array = tf.keras.preprocessing.image.img_to_array(img_resized)
    # The models are trained on batches. Wrap it in a single batch (1, 64, 64, 3)
    img_batch = np.expand_dims(img_array, axis=0)

    # Inference step (the model already has a preprocess_input layer inside it)
    predictions = model.predict(img_batch)
    scores = tf.nn.softmax(predictions[0]) # Converts logits to standardized percentages
    
    top_class = class_names[np.argmax(scores)]
    confidence = 100 * np.max(scores)
    return img_rgb, top_class, confidence, predictions[0]

def get_specific_name(api_key, img_pil, category):
    """
    Uses Gemini API to extract the specific entity name if an API key is provided.
    """
    if not api_key:
        return None
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-1.5-flash-latest')
        prompt = f"This is an image of a Valorant {category[:-1] if category.endswith('s') else category}. Please tell me EXACTLY the specific name of this {category[:-1] if category.endswith('s') else category}. Reply with ONLY the name, nothing else. For example, if it's an agent, just reply 'Jett'. If it's a map, 'Ascent'. If it's a weapon, 'Vandal'."
        response = model.generate_content([prompt, img_pil])
        return response.text.strip().upper()
    except Exception as e:
        return f"ERROR: {e}"

# View Handling
if view_mode == "VISUAL CLASSIFICATION":
    # Application Header
    st.title("RADIANT INTELLIGENCE NETWORK")
    st.markdown("Upload intercepted imagery or link tactical camera feed for real-time neural classification.")
    st.markdown("---")
    
    col_input1, col_input2 = st.columns([1, 1])
    
    with col_input1:
        st.subheader("UPLINK: SECURE DATASET")
        uploaded_file = st.file_uploader("Drop image files here", type=["jpg", "jpeg", "png"])
        
    with col_input2:
        st.subheader("UPLINK: LIVE OPTICS")
        # Streamlit handles the HTML5 Video to OpenCV backend natively via st.camera_input
        camera_file = st.camera_input("Initialize Camera")
        
    final_image = None
    
    # Resolve the input method
    if camera_file is not None:
        final_image = Image.open(camera_file)
    elif uploaded_file is not None:
        final_image = Image.open(uploaded_file)
        
    if final_image is not None:
        st.markdown("---")
        st.subheader("ANALYSIS IN PROGRESS...")
        
        col_img, col_results = st.columns([1, 1])
        
        with col_img:
            st.image(final_image, caption="Intercepted Intel", use_container_width=True)
            
        with col_results:
            if model is None:
                st.error("Model Weights not found! Base grid offline.")
            else:
                with st.spinner("Decoding parameters..."):
                    processed_img, predicted_class, conf, raw_scores = classify_image(final_image)
                
                # Big glowing metric box for the result
                st.metric(label="CLASSIFICATION MATCH", value=predicted_class.upper(), delta=f"{conf:.1f}% CONFIDENCE", delta_color="normal")
                
                # Fetch specific name using Gemini if available
                # Pass the original high-resolution final_image, not the 64x64 processed_img
                specific_name = get_specific_name(gemini_api_key, final_image, predicted_class)
                
                if specific_name:
                    if specific_name.startswith("ERROR"):
                        st.error(f"Gemini Uplink Failed: {specific_name}")
                    else:
                        st.metric(label="SPECIFIC ENTITY IDENTIFIED", value=specific_name, delta="Uplink Confirmed", delta_color="normal")
                elif not gemini_api_key:
                    st.info("Input Gemini API key in the sidebar for specific entity identification.")

                st.markdown("### NEURAL PROBABILITIES")
                probs = dict(zip(class_names, raw_scores))
                st.bar_chart(probs, use_container_width=True, color="#ff4655")
                
        # Intel brief expander
        with st.expander("DECRYPT TACTICAL BRIEFING", expanded=True):
            if predicted_class == "weapons":
                st.info("🎯 **ARMORY DETECTED**: Object matched to Kingdom Corp ballistic signatures. Weapons dictate combat pacing and economy rounds. Key geometry: sharp angles, metallic synthetic textures.")
            elif predicted_class == "agents":
                st.info("👤 **RADIANT / OPERATIVE DETECTED**: Humanoid features matched with Protocol parameters. May possess anomalous abilities (Duelist, Initiator, Controller, Sentinel).")
            elif predicted_class == "maps":
                st.info("🗺️ **TERRAIN DATA DETECTED**: Environment scan matched to known conflict zones. Key geometry: Horizon lines, high spatial frequency, distinct architectural skyboxes.")

elif view_mode == "NEURAL ANALYTICS":
    st.title("KINGDOM NEURAL ANALYTICS")
    st.markdown("Review the performance metrics of the V-NET convolutional classifier during its isolated training epoch.")
    
    col_met1, col_met2, col_met3 = st.columns(3)
    col_met1.metric("PEAK VALIDATION ACCURACY", "85.90%", "+60% from baseline")
    col_met2.metric("CONVERGENCE EPOCH", "16", "Early Stop Triggered")
    col_met3.metric("ARCHITECTURE", "MobileNetV2", "Transfer Learning")
    
    st.markdown("---")
    
    if os.path.exists(GRAPH_PATH):
        st.subheader("TRAINING TRAJECTORY")
        st.write("Dynamic loss and accuracy telemetry captured from the GPU cluster.")
        
        # Adding a container for the image
        with st.container():
            image_eval = Image.open(GRAPH_PATH)
            st.image(image_eval, use_container_width=True)
            
        st.markdown("""
        > **INTEL BRIEF:** 
        > - The network utilized the `Adam` optimizer to descend the loss gradient.
        > - Data Augmentation (randomized rotation, scaling) was introduced to harden the model against overfitting.
        > - The gap between Training and Validation lines tightened significantly compared to Custom CNN trials.
        """)
    else:
        st.warning(f"Telemetry missing. File `{GRAPH_PATH}` corrupted or purged from grid.")
