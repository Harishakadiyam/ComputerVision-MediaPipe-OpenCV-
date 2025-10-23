import cv2
import urllib
import numpy as np
import mediapipe as mp
import matplotlib.pyplot as plt

mp_objectron = mp.solutions.objectron
mp_drawing = mp.solutions.drawing_utils

def url_to_array(url):
    req = urllib.request.urlopen(url)
    arr = np.array(bytearray(req.read()), dtype=np.int8)
    arr = cv2.imdecode(arr, -1)
    arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    return arr

# ---- Load a local image ----
chair = "https://www.ikea.com/in/en/images/products/pinntorp-chair-light-brown-stained__1296225_pe935730_s5.jpg"
chair = url_to_array(chair)



# ---- MediaPipe Objectron ----
with mp_objectron.Objectron(static_image_mode=True,
                            max_num_objects=5,
                            min_detection_confidence=0.2,
                            model_name='Chair') as objectron:

    results = objectron.process(chair)

# ---- Draw results ----
if not results.detected_objects:
    print('No box landmarks detected.')
else:
    annotated_image = chair.copy()
    for detected_object in results.detected_objects:
        mp_drawing.draw_landmarks(annotated_image,
                                  detected_object.landmarks_2d,
                                  mp_objectron.BOX_CONNECTIONS)
        mp_drawing.draw_axis(annotated_image,
                             detected_object.rotation,
                             detected_object.translation)

    plt.figure(figsize=(10,10))
    plt.imshow(annotated_image)
    plt.axis('off')
    plt.show()