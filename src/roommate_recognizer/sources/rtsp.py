import os
import cv2

def open_rtsp(url):
    # A number like 0 means a local webcam
    if url.isdigit():
        capture = cv2.VideoCapture(int(url))
        if not capture.isOpened():
            raise RuntimeError("Could not open the webcam")
        return capture
    # TCP is usually more stable than UDP on Wi-Fi
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
    capture = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    if not capture.isOpened():
        raise RuntimeError("Could not open the RTSP stream")
    return capture