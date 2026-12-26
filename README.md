# Lightweight Computer Vision & Background Filter Studio

A fast, lightweight **Streamlit** computer vision application built on **Python 3.13** and **OpenCV**. It performs real-time image filtering and foreground/background segmentation without heavy deep-learning frameworks like PyTorch or TensorFlow.

---

## Features

* **Flexible Image Input:** Upload local image files (`PNG`, `JPG`, `JPEG`, `WEBP`) or load remote images directly via URL using `httpx` (HTTP/2 enabled) with automatic `requests` fallback.
* **Classic Computer Vision Filters:**
  * Grayscale
  * Gaussian Blur
  * Canny Edge Detection
  * Sharpen (2D Convolution Kernel)
  * Sepia Tone Transform
  * Pixelate
* **Lightweight Background Filtering (GrabCut):**
  * **Bokeh Blur:** Keeps the foreground sharp while blurring the background.
  * **Color Pop:** Converts the background to grayscale while preserving foreground colors.
  * **Background Removal:** Exports the foreground with a transparent alpha channel (`PNG`).
* **Container-Ready:** Includes a slim Python 3.13 `Dockerfile` and a GitHub Actions workflow to automatically build and publish images to GitHub Container Registry (`ghcr.io`).

---

## Project Structure

```text
├── .github/
│   └── workflows/
│       └── containerize.yml   # CI/CD pipeline for building & pushing to GHCR
├── app.py                     # Main Streamlit & OpenCV application
├── Dockerfile                 # Multi-layer slim Python 3.13 container image
├── README.md                  # Project documentation
└── requirements.txt           # Lightweight Python dependencies
```

---

## Getting Started

### Prerequisites

* **Python 3.13+** (for local execution)
* **Docker** (optional, for containerized execution)

### 1. Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com<your-username>/<your-repo>.git
   cd <your-repo>
   ```

2. **Create and activate a virtual environment:**
   * **Linux / macOS:**
     ```bash
     python3.13 -m venv venv
     source venv/bin/activate
     ```
   * **Windows (PowerShell):**
     ```powershell
     py -3.13 -m venv venv
     .\venv\Scripts\Activate.ps1
     ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the app:**
   ```bash
   streamlit run app.py
   ```
   Open your browser and navigate to `http://localhost:8501`.

---

### 2. Run with Docker

1. **Build the image:**
   ```bash
   docker build -t cv-filter-app .
   ```

2. **Run the container:**
   ```bash
   docker run -p 8501:8501 cv-filter-app
   ```
   Access the app at `http://localhost:8501`.

---

## CI/CD with GitHub Actions

Pushing changes to the `main` branch automatically triggers `.github/workflows/containerize.yml`, which builds the Docker image and pushes it to GitHub Container Registry (`ghcr.io`).

To pull and run the pre-built image from GHCR:

```bash
docker pull ghcr.io/<your-username>/<your-repo>:latest
docker run -p 8501:8501 ghcr.io/<your-username>/<your-repo>:latest
```

---

## Tech Stack

* **Frontend / UI:** [Streamlit](https://streamlit.io)
* **Computer Vision:** [OpenCV (`opencv-python-headless`)](https://opencv.org), [NumPy](https://numpy.org), [Pillow](https://python-pillow.org)
* **Networking:** [HTTPX (HTTP/2)](https://python-httpx.org), [Requests](https://readthedocs.io)
* **Runtime & Deployment:** Python 3.13, Docker, GitHub Actions
