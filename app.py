import io
import cv2
import httpx
import numpy as np
import requests
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Lightweight CV Filter Studio", layout="wide")


def load_image_from_url(url: str) -> np.ndarray | None:
    """Fetch an image using httpx (HTTP/2) with requests as a fallback."""
    try:
        with httpx.Client(http2=True, timeout=10.0, follow_redirects=True) as client:
            resp = client.get(url)
            resp.raise_for_status()
            data = resp.content
    except Exception:
        try:
            resp = requests.get(url, timeout=10)
            resp.raise_for_status()
            data = resp.content
        except Exception as e:
            st.error(f"Failed to fetch image: {e}")
            return None

    image = Image.open(io.BytesIO(data)).convert("RGB")
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def apply_cv_filter(img: np.ndarray, filter_name: str, intensity: int) -> np.ndarray:
    """Apply standard computer vision filters."""
    ksize = intensity if intensity % 2 == 1 else intensity + 1

    if filter_name == "None":
        return img
    elif filter_name == "Grayscale":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    elif filter_name == "Gaussian Blur":
        return cv2.GaussianBlur(img, (ksize, ksize), 0)
    elif filter_name == "Canny Edge Detection":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    elif filter_name == "Sharpen":
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        return cv2.filter2D(img, -1, kernel)
    elif filter_name == "Sepia":
        kernel = np.array(
            [
                [0.272, 0.534, 0.131],
                [0.349, 0.686, 0.168],
                [0.393, 0.769, 0.189],
            ]
        )
        sepia = cv2.transform(img, kernel)
        return np.clip(sepia, 0, 255).astype(np.uint8)
    elif filter_name == "Pixelate":
        h, w = img.shape[:2]
        factor = max(2, intensity)
        small = cv2.resize(
            img, (max(1, w // factor), max(1, h // factor)), interpolation=cv2.INTER_LINEAR
        )
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    return img


@st.cache_data(show_spinner=False)
def extract_foreground_mask(img_bytes: bytes, margin_pct: int, iterations: int) -> np.ndarray:
    """Segment foreground from background using OpenCV GrabCut (no ML frameworks)."""
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    h, w = img.shape[:2]

    mask = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    margin_x = max(1, int(w * (margin_pct / 100.0)))
    margin_y = max(1, int(h * (margin_pct / 100.0)))
    rect = (margin_x, margin_y, max(1, w - 2 * margin_x), max(1, h - 2 * margin_y))

    cv2.grabCut(img, mask, rect, bgd_model, fgd_model, iterations, cv2.GC_INIT_WITH_RECT)
    fg_mask = np.where((mask == 2) | (mask == 0), 0, 1).astype("uint8")
    return fg_mask


def apply_background_filtering(
    img: np.ndarray,
    bg_mode: str,
    margin_pct: int,
    iterations: int,
    blur_strength: int,
) -> np.ndarray:
    """Apply effects selectively to the background while keeping the foreground intact."""
    if bg_mode == "None":
        return img

    _, buf = cv2.imencode(".png", img)
    fg_mask = extract_foreground_mask(buf.tobytes(), margin_pct, iterations)
    fg_mask_3ch = fg_mask[:, :, np.newaxis]

    if bg_mode == "Remove Background (Transparent)":
        bgra = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        bgra[:, :, 3] = fg_mask * 255
        return bgra
    elif bg_mode == "Blur Background (Bokeh)":
        k = blur_strength if blur_strength % 2 == 1 else blur_strength + 1
        blurred_bg = cv2.GaussianBlur(img, (k, k), 0)
        return np.where(fg_mask_3ch == 1, img, blurred_bg)
    elif bg_mode == "Grayscale Background (Color Pop)":
        gray_bg = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        return np.where(fg_mask_3ch == 1, img, gray_bg)

    return img


# --- UI Layout ---
st.title("Computer Vision & Background Filter Studio")

with st.sidebar:
    st.header("1. Image Source")
    source_type = st.radio("Choose Input Method", ["Upload File", "Image URL"])

    bgr_image = None
    if source_type == "Upload File":
        uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "webp"])
        if uploaded_file is not None:
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            bgr_image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    else:
        url_input = st.text_input(
            "Enter Image URL",
            placeholder="https://example.com",
        )
        if url_input:
            with st.spinner("Downloading via HTTP/2..."):
                bgr_image = load_image_from_url(url_input)

    st.header("2. CV Filter Settings")
    selected_filter = st.selectbox(
        "Global Filter",
        [
            "None",
            "Grayscale",
            "Gaussian Blur",
            "Canny Edge Detection",
            "Sharpen",
            "Sepia",
            "Pixelate",
        ],
    )
    filter_intensity = st.slider("Filter Kernel / Intensity", min_value=3, max_value=51, value=15, step=2)

    st.header("3. Background Filtering (GrabCut)")
    bg_mode = st.selectbox(
        "Background Effect",
        [
            "None",
            "Blur Background (Bokeh)",
            "Grayscale Background (Color Pop)",
            "Remove Background (Transparent)",
        ],
    )
    margin_pct = st.slider("Foreground Box Margin (%)", min_value=2, max_value=30, value=10)
    grabcut_iters = st.slider("GrabCut Iterations", min_value=1, max_value=10, value=5)
    bg_blur = st.slider("Background Blur Strength", min_value=5, max_value=75, value=31, step=2)

if bgr_image is not None:
    # 1. Apply global CV filter
    processed = apply_cv_filter(bgr_image, selected_filter, filter_intensity)

    # 2. Apply background filter
    with st.spinner("Processing image..."):
        processed = apply_background_filtering(
            processed, bg_mode, margin_pct, grabcut_iters, bg_blur
        )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original")
        st.image(cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB), use_container_width=True)

    with col2:
        st.subheader("Filtered Output")
        if processed.shape[2] == 4:
            display_img = cv2.cvtColor(processed, cv2.COLOR_BGRA2RGBA)
        else:
            display_img = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
        st.image(display_img, use_container_width=True)

        # Download button
        is_success, buffer = cv2.imencode(".png", processed)
        if is_success:
            st.download_button(
                label="Download Processed PNG",
                data=buffer.tobytes(),
                file_name="filtered_output.png",
                mime="image/png",
            )
else:
    st.info("Upload an image or paste a direct image URL in the sidebar to begin.")
