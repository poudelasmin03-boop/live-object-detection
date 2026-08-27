import cv2

from ultralytics import YOLO

model = YOLO('yolo11n.pt')

face_model = YOLO("yolov11l-face.pt")
cap = cv2.VideoCapture(0)


while True:
  ret,frame = cap.read()
  
  #object detcrion
  result = model(frame,verbose=False)
  
  object_process = result[0].plot()
  
  #face detetcion
  face_result = face_model(frame,verbose=False)
  
  #for smooth video
  # face_process = face_result[0].plot(img=object_process)

  if not ret:
    print("Error ocuur while loading an video")
    break
  
 
  
  cv2.imshow("New window",object_process)
  
  if cv2.waitKey(1) & 0xFF == ord('q'):
    print("quite")
    break
  
cap.release()
cv2.destroyAllWindows()  


