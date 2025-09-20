import cv2
import numpy as np

cap = cv2.VideoCapture("traffic_vid.mp4")

#Object detection for stable bg
object_detector = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=50, detectShadows=False)



object_id = 0
object_list = []
while True :
    ret , frame = cap.read()


    #height , width , _= frame.shape

    #roi

    roi = frame[250:460, 400:720]
    mask = object_detector.apply(roi)
    _ , mask = cv2.threshold(mask , 254, 255, cv2.THRESH_BINARY)
    contours , _ = cv2.findContours(mask , cv2.RETR_TREE , cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 500:
            x , y , height , width = cv2.boundingRect(cnt)
            object_id+=1
            object_list.append((object_id , (x, y,height,width)))
            cv2.rectangle(roi , (x,y),  (x+width, y+height) , (0,255,0),3)
            cv2.putText(roi , f"ID {object_id}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            #cv2.drawContours(roi, [cnt], -1, (0,255, 0), 2)
            print(object_id)


    cv2.imshow("roi", roi)
    cv2.imshow("Frame", frame)
    cv2.imshow("Mask", mask)


    key = cv2.waitKey(0)
    if key==27:
        break
cap.release()
cv2.destroyAllWindows()