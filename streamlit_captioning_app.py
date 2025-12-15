#!/usr/bin/env python3
"""
Streamlit Image Captioning Interface
Compare pretrained vs finetuned BLIP model outputs
"""

import streamlit as st
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
import os
import time
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="BLIP Image Captioning Comparison",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .model-card {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #007bff;
        margin: 1rem 0;
    }
    .pretrained-card {
        border-left-color: #28a745;
    }
    .finetuned-card {
        border-left-color: #dc3545;
    }
    .caption-box {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 8px;
        border: 2px solid #e9ecef;
        font-size: 1.1rem;
        font-style: italic;
        margin: 1rem 0;
    }
    .metric-box {
        background-color: #ffffff;
        padding: 0.8rem;
        border-radius: 6px;
        border: 1px solid #dee2e6;
        text-align: center;
        margin: 0.5rem;
    }
    .stButton > button {
        width: 100%;
        background-color: #007bff;
        color: white;
        border: none;
        border-radius: 5px;
        padding: 0.5rem 1rem;
        font-size: 1rem;
    }
    .stButton > button:hover {
        background-color: #0056b3;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'models_loaded' not in st.session_state:
    st.session_state.models_loaded = False
if 'pretrained_model' not in st.session_state:
    st.session_state.pretrained_model = None
if 'finetuned_model' not in st.session_state:
    st.session_state.finetuned_model = None
if 'processor' not in st.session_state:
    st.session_state.processor = None
if 'finetuned_model_path' not in st.session_state:
    st.session_state.finetuned_model_path = None

def _resolve_finetuned_model_path() -> str:
    """Resolve finetuned model directory from env or local outputs/ path."""
    # 1) Environment override
    env_path = os.environ.get("FINETUNED_MODEL_PATH")
    if env_path and os.path.exists(env_path):
        return env_path
    
    # 2) Look for best_model under outputs/models/*/best_model
    script_dir = os.path.dirname(os.path.abspath(__file__))
    models_root = os.path.join(script_dir, "outputs", "models")
    candidates = []
    if os.path.isdir(models_root):
        for run_dir in os.listdir(models_root):
            candidate = os.path.join(models_root, run_dir, "best_model")
            if os.path.isdir(candidate):
                candidates.append(candidate)
    if candidates:
        # choose most recently modified
        candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return candidates[0]
    
    # 3) Fallback to outputs/best_model
    fallback = os.path.join(script_dir, "outputs", "best_model")
    return fallback

@st.cache_resource
def load_models():
    """Load both pretrained and finetuned models."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load processor
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    
    # Load pretrained model
    pretrained_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    pretrained_model.to(device)
    pretrained_model.eval()
    
    # Resolve and load finetuned model
    finetuned_model_path = _resolve_finetuned_model_path()
    finetuned_model = BlipForConditionalGeneration.from_pretrained(finetuned_model_path)
    finetuned_model.to(device)
    finetuned_model.eval()
    
    return pretrained_model, finetuned_model, processor, device, finetuned_model_path

def generate_caption(image, model, processor, device, max_length=50):
    """Generate caption for an image."""
    inputs = processor(images=image, return_tensors="pt").to(device)
    
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_length=max_length,
            num_beams=4,
            early_stopping=True,
            do_sample=False
        )
    
    caption = processor.decode(generated_ids[0], skip_special_tokens=True)
    return caption.strip()

def main():
    # Header
    st.markdown('<h1 class="main-header">🖼️ BLIP Image Captioning Comparison</h1>', unsafe_allow_html=True)
    st.markdown("### Compare Pretrained vs Finetuned Model Outputs")
    
    # Sidebar (static info + settings)
    with st.sidebar:
        st.header("📊 Model Information")
        st.markdown("""
        **Pretrained Model:**
        - Salesforce BLIP Base
        - General purpose training
        
        **Finetuned Model:**
        - Trained on 500 Flickr8k images
        - 3 epochs, batch size 8
        - 85.8% BLEU improvement
        - Best validation loss: 0.2216
        """)
        
        st.header("⚙️ Settings")
        max_length = st.slider("Max Caption Length", 20, 100, 50)
    
    # Load models
    if not st.session_state.models_loaded:
        with st.spinner("Loading models..."):
            try:
                pretrained_model, finetuned_model, processor, device, finetuned_path = load_models()
                st.session_state.pretrained_model = pretrained_model
                st.session_state.finetuned_model = finetuned_model
                st.session_state.processor = processor
                st.session_state.device = device
                st.session_state.finetuned_model_path = finetuned_path
                st.session_state.models_loaded = True
                st.success("✅ Models loaded successfully!")
            except Exception as e:
                st.error(f"❌ Error loading models: {e}")
                st.stop()
    
    # Show resolved model paths
    with st.sidebar:
        st.header("📁 Model Files")
        st.code(f"""
Pretrained: Salesforce/blip-image-captioning-base
Finetuned: {st.session_state.finetuned_model_path}
""")
    
    # Image upload
    st.header("📸 Upload Your Image")
    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=['jpg', 'jpeg', 'png', 'bmp', 'tiff'],
        help="Upload any image to get captions from both models"
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file).convert("RGB")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("📷 Uploaded Image")
            st.image(image, caption=f"Uploaded: {uploaded_file.name}", use_column_width=True)
            st.write(f"**Image Size:** {image.size}")
            st.write(f"**File Name:** {uploaded_file.name}")
        
        with col2:
            st.subheader("🎯 Generate Captions")
            if st.button("🚀 Generate Captions", type="primary"):
                # Generate captions
                with st.spinner("Generating captions..."):
                    start_time = time.time()
                    
                    # Pretrained model caption
                    pretrained_caption = generate_caption(
                        image, 
                        st.session_state.pretrained_model, 
                        st.session_state.processor, 
                        st.session_state.device, 
                        max_length
                    )
                    
                    # Finetuned model caption
                    finetuned_caption = generate_caption(
                        image, 
                        st.session_state.finetuned_model, 
                        st.session_state.processor, 
                        st.session_state.device, 
                        max_length
                    )
                    
                    generation_time = time.time() - start_time
                
                # Display results
                st.success(f"✅ Captions generated in {generation_time:.2f} seconds!")
                
                # Results comparison
                st.header("📝 Caption Results")
                
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    st.markdown('<div class="model-card pretrained-card">', unsafe_allow_html=True)
                    st.subheader("🤖 Pretrained Model")
                    st.markdown('<div class="caption-box">', unsafe_allow_html=True)
                    st.write(f'**"{pretrained_caption}"**')
                    st.markdown('</div>', unsafe_allow_html=True)
                    st.markdown("**Model:** Salesforce BLIP Base")
                    st.markdown("**Training:** General purpose")
                    st.markdown("</div>", unsafe_allow_html=True)
                
                with col2:
                    st.markdown('<div class="model-card finetuned-card">', unsafe_allow_html=True)
                    st.subheader("🎯 Finetuned Model")
                    st.markdown('<div class="caption-box">', unsafe_allow_html=True)
                    st.write(f'**"{finetuned_caption}"**')
                    st.markdown('</div>', unsafe_allow_html=True)
                    st.markdown("**Model:** BLIP + Flickr8k")
                    st.markdown("**Training:** 500 images, 3 epochs")
                    st.markdown("</div>", unsafe_allow_html=True)
                
                # Analysis
                st.header("🔍 Analysis")
                
                col1, col2, col3 = st.columns([1, 1, 1])
                
                with col1:
                    st.markdown('<div class="metric-box">', unsafe_allow_html=True)
                    st.metric("Caption Length", f"{len(finetuned_caption.split())} words", 
                             delta=f"{len(finetuned_caption.split()) - len(pretrained_caption.split())}")
                    st.markdown('</div>', unsafe_allow_html=True)
                
                with col2:
                    st.markdown('<div class="metric-box">', unsafe_allow_html=True)
                    st.metric("Generation Time", f"{generation_time:.2f}s")
                    st.markdown('</div>', unsafe_allow_html=True)
                
                with col3:
                    st.markdown('<div class="metric-box">', unsafe_allow_html=True)
                    st.metric("Device", str(st.session_state.device))
                    st.markdown('</div>', unsafe_allow_html=True)
                
                # Detailed comparison
                st.subheader("📊 Detailed Comparison")
                
                comparison_data = {
                    "Model": ["Pretrained", "Finetuned"],
                    "Caption": [pretrained_caption, finetuned_caption],
                    "Word Count": [len(pretrained_caption.split()), len(finetuned_caption.split())],
                    "Character Count": [len(pretrained_caption), len(finetuned_caption)]
                }
                
                st.dataframe(comparison_data, use_container_width=True)
                
                # Download results
                st.subheader("💾 Download Results")
                
                results = {
                    "timestamp": datetime.now().isoformat(),
                    "image_name": uploaded_file.name,
                    "image_size": image.size,
                    "pretrained_caption": pretrained_caption,
                    "finetuned_caption": finetuned_caption,
                    "generation_time": generation_time,
                    "max_length": max_length,
                    "device": str(st.session_state.device)
                }
                
                import json
                json_str = json.dumps(results, indent=2)
                
                st.download_button(
                    label="📥 Download Results as JSON",
                    data=json_str,
                    file_name=f"caption_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json"
                )
    
    else:
        # Show example
        st.info("👆 Please upload an image to see the comparison between pretrained and finetuned models.")
        
        # Show example with training images
        st.subheader("🎯 Example Results")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("**Example Image:** Stage Performance")
            st.markdown("**Pretrained:** 'people on a stage'")
            st.markdown("**Finetuned:** 'a group of people perform on a stage.'")
        
        with col2:
            st.markdown("**Example Image:** Horseback Riders")
            st.markdown("**Pretrained:** 'the trees are green'")
            st.markdown("**Finetuned:** 'a group of people riding horses through a wooded area.'")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>🖼️ BLIP Image Captioning Comparison | Trained on Flickr8k Dataset</p>
        <p>Model Performance: 85.8% BLEU improvement over pretrained</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()







