import streamlit as st
import cv2
import numpy as np
import os
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration

st.set_page_config(page_title="Object Detection App", layout="centered")
st.title("Object Detection (SSD MobileNet COCO)")

# ---------------- LOAD MODEL ---------------- #

frozen_model = "frozen_inference_graph.pb"
config_file = "ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt"
label_file = "Labels.text"

if not os.path.exists(frozen_model) or not os.path.exists(config_file):
    st.error("Model files not found!")
    st.stop()

model = cv2.dnn_DetectionModel(frozen_model, config_file)
model.setInputSize(320, 320)
model.setInputScale(1.0 / 127.5)
model.setInputMean((127.5, 127.5, 127.5))
model.setInputSwapRB(True)

# ---------------- LOAD LABELS ---------------- #

if not os.path.exists(label_file):
    st.error("Labels file not found!")
    st.stop()

with open(label_file, "rt") as f:
    classLabels = f.read().rstrip("\n").split("\n")

confidence_threshold = st.slider("Confidence Threshold", 0.1, 1.0, 0.5)

# ====================================================
# =============== IMAGE UPLOAD SECTION ==============
# ====================================================

st.subheader("Upload Image")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)

    classIndex, confidence, bbox = model.detect(
        img,
        confThreshold=confidence_threshold,
        nmsThreshold=0.4
    )

    if len(classIndex) != 0:
        for classInd, conf, boxes in zip(classIndex.flatten(), confidence.flatten(), bbox):
            class_id = int(classInd) - 1

            if 0 <= class_id < len(classLabels):
                label = f"{classLabels[class_id]}: {round(conf*100,2)}%"
            else:
                label = "Unknown"

            cv2.rectangle(img, boxes, (255, 0, 0), 2)
            cv2.putText(img, label,
                        (boxes[0] + 10, boxes[1] + 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2)

    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

# ====================================================
# =============== REAL-TIME WEBCAM ==================
# ====================================================

st.subheader("Real-Time Webcam Detection")

RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

class VideoProcessor(VideoProcessorBase):
    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")

        classIndex, confidence, bbox = model.detect(
            img,
            confThreshold=confidence_threshold,
            nmsThreshold=0.4
        )

        if len(classIndex) != 0:
            for classInd, conf, boxes in zip(classIndex.flatten(), confidence.flatten(), bbox):
                class_id = int(classInd) - 1

                if 0 <= class_id < len(classLabels):
                    label = f"{classLabels[class_id]}: {round(conf*100,2)}%"
                else:
                    label = "Unknown"

                cv2.rectangle(img, boxes, (255, 0, 0), 2)
                cv2.putText(img, label,
                            (boxes[0] + 10, boxes[1] + 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (0, 255, 0),
                            2)

        return img

webrtc_streamer(
    key="object-detection",
    video_processor_factory=VideoProcessor,
    rtc_configuration=RTC_CONFIGURATION
)
