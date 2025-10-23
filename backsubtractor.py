import cv2

import numpy as np

cap = cv2.VideoCapture(r"C:\Users\Admin\Downloads\16th. Advanced opnecv project\video frame\los_angeles.mp4")

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()
    
objectdetector = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=40)    

while True: 
    ret, frame = cap.read()
    if not ret:
        print("End of video or cannot read the video.")
        break
    mask = objectdetector.apply(frame)
    cv2.imshow("Frame", frame)
    cv2.imshow("Mask", mask)
    key = cv2.waitKey(30)
    if key == 27:  # Press 'Esc' to exit
        break   
cap.release()
cv2.destroyAllWindows()     
