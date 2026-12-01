import time, urllib.request
import numpy as np
import cv2

URL = "http://localhost:7001/shot.jpg"   # the filmed shot (zoom and dutch tilt applied)
print("Showing the filmed shot from the drone. Click the video window and press Q to close.")
while True:
    try:
        data = urllib.request.urlopen(URL, timeout=2).read()
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        cv2.imshow("Drone camera", img)
    except Exception as e:
        print(f"Waiting for the drone camera... ({e})")
        time.sleep(1)
    if cv2.waitKey(30) & 0xFF == ord("q"):
        break
cv2.destroyAllWindows()