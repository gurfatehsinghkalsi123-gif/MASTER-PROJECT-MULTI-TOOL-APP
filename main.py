from hf import generate_response
import io,re
import streamlit as st
from huggingface_hub import InferenceClient
import config

def main():
    st.sidebar.title("choose AI feature")
    opt = st.sidebar.selectbox("", ["AI Teaching assistant", "Math MAster Mind", "safe ai image generator"])
    if opt == "AI Teaching assistant": run_ai_teaching_assistant()
    elif opt == "Math Master Mind": run_math_master_mind()
    else: run_safe_ai_image_generator()

if __name__ == "__main__":
    main()