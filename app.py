
import requests
import streamlit as st


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="VisionPro | Computer Vision Toolkit",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = "http://127.0.0.1:8000"


# --------------------------------------------------
# CUSTOM STYLE
# --------------------------------------------------

st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.7rem;
        font-weight: 800;
        margin-bottom: 0;
    }

    .subtitle {
        color: #888888;
        font-size: 1.05rem;
        margin-top: 5px;
        margin-bottom: 25px;
    }

    .tool-card {
        padding: 18px;
        border: 1px solid rgba(128,128,128,0.25);
        border-radius: 12px;
        min-height: 120px;
    }

    div.stButton > button {
        width: 100%;
        border-radius: 8px;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# API FUNCTIONS
# --------------------------------------------------

def check_api():
    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=5,
        )
        return response.status_code == 200
    except requests.RequestException:
        return False


def process_image(endpoint, uploaded_file):
    files = {
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            uploaded_file.type or "application/octet-stream",
        )
    }

    response = requests.post(
        f"{API_URL}{endpoint}",
        files=files,
        timeout=120,
    )

    if response.status_code != 200:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text

        raise RuntimeError(
            f"API Error {response.status_code}: {detail}"
        )

    content_type = response.headers.get("content-type", "")

    if "image/" not in content_type:
        raise RuntimeError("The API did not return an image.")

    return response.content


def recognize_object(reference_file, target_file):
    files = {
        "reference": (
            reference_file.name,
            reference_file.getvalue(),
            reference_file.type or "application/octet-stream",
        ),
        "target": (
            target_file.name,
            target_file.getvalue(),
            target_file.type or "application/octet-stream",
        ),
    }

    response = requests.post(
        f"{API_URL}/process/object-recognition",
        files=files,
        timeout=120,
    )

    if response.status_code != 200:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text

        raise RuntimeError(
            f"API Error {response.status_code}: {detail}"
        )

    return response.json()


# --------------------------------------------------
# IMAGE PROCESSING DISPLAY
# --------------------------------------------------

def display_image_result(original_file, result_bytes, filename):
    st.success("Image processed successfully!")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(
            original_file.getvalue(),
            use_container_width=True,
        )

    with col2:
        st.subheader("Processed Image")
        st.image(
            result_bytes,
            use_container_width=True,
        )

    st.download_button(
        label="⬇️ Download Processed Image",
        data=result_bytes,
        file_name=filename,
        mime="image/png",
        use_container_width=True,
    )


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.title("👁️ VisionPro")

    st.caption("Computer Vision Toolkit")

    st.divider()

    selected_tool = st.radio(
        "Select a tool",
        [
            "Dashboard",
            "Auto Enhancement",
            "Document Cleaning",
            "X-Ray Enhancement",
            "Object Recognition",
        ],
    )

    st.divider()

    st.subheader("API Status")

    if check_api():
        st.success("Connected to VisionPro API")
    else:
        st.error("API is offline")

    st.caption("FastAPI: http://127.0.0.1:8000")


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

st.markdown(
    '<p class="main-title">VisionPro</p>',
    unsafe_allow_html=True,
)

st.markdown(
    '<p class="subtitle">Computer Vision & Image Processing Toolkit</p>',
    unsafe_allow_html=True,
)

if selected_tool == "Dashboard":

    st.header("Welcome to VisionPro")

    st.write(
        "An image processing toolkit powered by Python, "
        "OpenCV, NumPy, and computer vision algorithms."
    )

    st.subheader("Available Tools")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            <div class="tool-card">
                <h3>✨ Auto Enhancement</h3>
                <p>Automatically analyze and improve image quality.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="tool-card">
                <h3>📄 Document Cleaning</h3>
                <p>Reduce shadows and noise and improve document readability.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="tool-card">
                <h3>🩻 X-Ray Enhancement</h3>
                <p>Improve image contrast and highlight visual details.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="tool-card">
                <h3>🔍 Object Recognition</h3>
                <p>Detect matching objects between two images.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()

    st.subheader("Technology Stack")

    st.write(
        "Python  •  OpenCV  •  NumPy  •  FastAPI  •  "
        "Streamlit  •  scikit-image"
    )


# --------------------------------------------------
# SINGLE IMAGE PROCESSING TOOLS
# --------------------------------------------------

tools = {
    "Auto Enhancement": {
        "endpoint": "/process/auto-enhancement",
        "description": "Automatically analyze and enhance your image.",
        "filename": "enhanced.png",
        "icon": "✨",
    },
    "Document Cleaning": {
        "endpoint": "/process/document-cleaning",
        "description": "Clean document images and improve text readability.",
        "filename": "cleaned_document.png",
        "icon": "📄",
    },
    "X-Ray Enhancement": {
        "endpoint": "/process/xray",
        "description": "Improve contrast and visibility in X-ray images.",
        "filename": "xray_enhanced.png",
        "icon": "🩻",
    },
}


if selected_tool in tools:

    config = tools[selected_tool]

    st.header(f"{config['icon']} {selected_tool}")

    st.write(config["description"])

    st.divider()

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
        key=selected_tool,
    )

    if uploaded_file is not None:

        st.subheader("Input Preview")

        st.image(
            uploaded_file.getvalue(),
            caption=uploaded_file.name,
            width=500,
        )

        if st.button(
            f"Process Image",
            type="primary",
            use_container_width=True,
        ):

            try:
                with st.spinner("Processing image..."):

                    result = process_image(
                        config["endpoint"],
                        uploaded_file,
                    )

                st.divider()

                display_image_result(
                    uploaded_file,
                    result,
                    config["filename"],
                )

            except requests.RequestException as error:
                st.error(f"Could not connect to the API: {error}")

            except RuntimeError as error:
                st.error(str(error))

            except Exception as error:
                st.error(f"Unexpected error: {error}")


# --------------------------------------------------
# OBJECT RECOGNITION
# --------------------------------------------------

if selected_tool == "Object Recognition":

    st.header("🔍 Object Recognition")

    st.write(
        "Upload a reference image and a target image. "
        "VisionPro will search for the reference object in the target."
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        reference_file = st.file_uploader(
            "Reference Image",
            type=["jpg", "jpeg", "png", "bmp"],
            key="reference",
        )

        if reference_file:
            st.image(
                reference_file.getvalue(),
                caption="Reference Image",
                use_container_width=True,
            )

    with col2:
        target_file = st.file_uploader(
            "Target Image",
            type=["jpg", "jpeg", "png", "bmp"],
            key="target",
        )

        if target_file:
            st.image(
                target_file.getvalue(),
                caption="Target Image",
                use_container_width=True,
            )

    if st.button(
        "Find Object",
        type="primary",
        use_container_width=True,
    ):

        if reference_file is None or target_file is None:
            st.warning("Please upload both images.")

        else:
            try:
                with st.spinner("Searching for the object..."):

                    result = recognize_object(
                        reference_file,
                        target_file,
                    )

                st.divider()

                st.subheader("Recognition Result")

                recognition = result.get("result", "Unknown")

                if recognition == "Object Found":
                    st.success("Object Found!")

                elif recognition == "Object Not Found":
                    st.warning("Object Not Found.")

                else:
                    st.info(str(recognition))

            except requests.RequestException as error:
                st.error(f"Could not connect to the API: {error}")

            except RuntimeError as error:
                st.error(str(error))

            except Exception as error:
                st.error(f"Unexpected error: {error}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "VisionPro | Computer Vision & Image Processing Toolkit"
)
