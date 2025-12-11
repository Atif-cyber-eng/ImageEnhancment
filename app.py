
import streamlit as st
from PIL import Image, ImageEnhance, ImageFilter
import numpy as np
import cv2
import io

# --- UI ---
st.title("Image Enhancement Web App")

uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "png", "jpeg"])
if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Original Image", use_column_width=True)
    
    st.sidebar.header("Enhancement Options")

    # --- Sliders ---
    brightness = st.sidebar.slider("Brightness", 0.5, 2.0, 1.0)
    contrast = st.sidebar.slider("Contrast", 0.5, 2.0, 1.0)
    gamma = st.sidebar.slider("Gamma", 0.1, 3.0, 1.0)
    saturation = st.sidebar.slider("Saturation", 0.0, 2.0, 1.0)
    sharpness = st.sidebar.slider("Sharpness", 0.0, 2.0, 1.0)
    denoise = st.sidebar.checkbox("Apply Denoising")
    apply_filter = st.sidebar.selectbox("Filters", ["None", "BLUR", "CONTOUR", "DETAIL", "EDGE_ENHANCE"])
    color_enhance = st.sidebar.checkbox("Color Enhancement")

    # --- Image Enhancement ---
    img = image.copy()

    # Brightness
    enhancer = ImageEnhance.Brightness(img)
    img = enhancer.enhance(brightness)

    # Contrast
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(contrast)

    # Saturation
    enhancer = ImageEnhance.Color(img)
    img = enhancer.enhance(saturation)

    # Sharpness
    enhancer = ImageEnhance.Sharpness(img)
    img = enhancer.enhance(sharpness)

    # Denoising
    if denoise:
        img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        img_cv = cv2.fastNlMeansDenoisingColored(img_cv, None, 10, 10, 7, 21)
        img = Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))

    # Filters
    if apply_filter != "None":
        if apply_filter == "BLUR":
            img = img.filter(ImageFilter.BLUR)
        elif apply_filter == "CONTOUR":
            img = img.filter(ImageFilter.CONTOUR)
        elif apply_filter == "DETAIL":
            img = img.filter(ImageFilter.DETAIL)
        elif apply_filter == "EDGE_ENHANCE":
            img = img.filter(ImageFilter.EDGE_ENHANCE)

    # Gamma correction
    img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255
                      for i in np.arange(256)]).astype("uint8")
    img_cv = cv2.LUT(img_cv, table)
    img = Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))

    # Show Enhanced Image
    st.image(img, caption="Enhanced Image", use_column_width=True)

    # Download button
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    byte_im = buf.getvalue()
    st.download_button("Download Enhanced Image", byte_im, file_name="enhanced_image.png")

    # Optional Reset button
    if st.button("Reset"):
        st.image(image, caption="Original Image", use_column_width=True)
