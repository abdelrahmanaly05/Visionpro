# VisionPro

**An Intelligent Computer Vision and Image Processing Platform**

VisionPro is a Python-based computer vision platform designed to provide image processing and analysis tools through a user-friendly web interface. It combines traditional computer vision techniques with automated image enhancement workflows using OpenCV and other Python libraries.

## Features

VisionPro currently provides four main processing modules:

### 1. Automatic Image Enhancement
- Analyzes image characteristics, including brightness, contrast, and sharpness.
- Automatically classifies images according to their visual conditions.
- Selects an appropriate enhancement strategy.
- Supports dark, bright, low-contrast, and normal images.

### 2. Document Cleaning
- Provides document image preprocessing.
- Includes binarization and denoising techniques.
- Supports shadow removal and document cleaning operations.

### 3. X-Ray Image Processing
- Provides multiple image processing pipelines for X-ray images.
- Supports comparison of different processing approaches.

### 4. Object Recognition
- Extracts and compares image features.
- Uses keypoints and descriptors for feature matching.
- Supports matching between reference and target images.

## Technologies

- **Python 3.11+**
- **OpenCV** – Computer vision and image processing.
- **NumPy** – Numerical operations.
- **scikit-image** – Image processing and quality evaluation.
- **Matplotlib** – Image visualization.
- **FastAPI** – Backend API.
- **Streamlit** – Interactive frontend.
- **Uvicorn** – ASGI server.

## Project Architecture

The project separates image processing functionality from the web application:

- `visionpro/` – Core computer vision and image processing modules.
- `api/` – FastAPI backend.
- `app.py` – Streamlit frontend.
- `Test_Images/` – Images used for testing image enhancement strategies.

## Installation

### 1. Clone the repository

```bash
git clone <(https://github.com/abdelrahmanaly05/Visionpro)>
cd Visionpro
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Running VisionPro

The application uses a FastAPI backend and a Streamlit frontend. Run them in two separate terminals from the project root.

### 1. Start the backend

```powershell
python -m uvicorn api.api.main:app --reload
```

The API will be available at:

`http://127.0.0.1:8000`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

### 2. Start the frontend

In a second terminal:

```powershell
streamlit run app.py
```

The Streamlit interface will be available at:

`http://localhost:8501`

## Running Tests

Run the test suite from the project root:

```powershell
python -m unittest discover -s visionpro -p "test_*.py" -v
```

## Development Status

VisionPro is an ongoing computer vision project. Its current implementation includes automatic image enhancement, document cleaning, X-ray processing, and object recognition.

Further improvements may focus on code quality, testing, performance, documentation, and usability.

## License

No license has been specified yet.
