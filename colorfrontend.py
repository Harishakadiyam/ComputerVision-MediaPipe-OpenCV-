import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile

st.set_page_config(page_title="Color Detection", layout="wide")

st.title("🎨 Color Detection in Video using OpenCV + Streamlit")

# Sidebar options
st.sidebar.header("⚙️ Settings")
color_choice = st.sidebar.selectbox("Select Color to Detect", ["Red", "Green", "Blue"])
# Upload video
uploaded_file = st.sidebar.file_uploader("upload a video", type=["mp4", "mov", "avi"])  
if uploaded_file:
    #save the vedio file
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())
    vedio_path = tfile.name
else:
    st.warning("Please upload a video file.")
    st.stop()

# HSV ranges for colors
color_ranges = {
    "Red": [
        (np.array([0, 120, 70]), np.array([10, 255, 255])),
        (np.array([161, 155, 84]), np.array([179, 255, 255]))
    ],
    "Green": [(np.array([36, 25, 25]), np.array([86, 255, 255]))],
    "Blue": [(np.array([94, 80, 2]), np.array([126, 255, 255]))]
}

# Run detection
stframe = st.empty()
cap = cv2.VideoCapture(r"C:\Users\Admin\Downloads\greenblueredd.mp4")
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    masks = []

    for (low, high) in color_ranges[color_choice]:
        mask = cv2.inRange(hsv, low, high)
        masks.append(mask)

    full_mask = masks[0]
    if len(masks) > 1:
        for m in masks[1:]:
            full_mask = cv2.bitwise_or(full_mask, m)

    result = cv2.bitwise_and(frame, frame, mask=full_mask)

    # Convert BGR → RGB for Streamlit display
    frame_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
    stframe.image(frame_rgb, channels="RGB", use_container_width=True)

cap.release()
st.success("✅ Video processing completed.")    