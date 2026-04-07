from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")

results = model("https://ultralytics.com/images/bus.jpg")

img = results[0].plot()

cv2.imshow("output", img)
cv2.waitKey(0)
cv2.destroyAllWindows()