import cv2
k=cv2.CascadeClassifier("face.xml")
s=cv2.VideoCapture(0)
while True:
    c_rect,d_imag=s.read()
    e=cv2.cvtColor(d_imag,cv2.COLOR_BGR2GRAY)
    f=k.detectMultiScale(e,1.3,5)
    for(x1,y1,w,h) in f:
        cv2.rectangle(d_imag,(x1,y1),(x1+w,y1+h),(0,0,255),8)

    cv2.imshow("Face Detection",d_imag)
    h=cv2.waitKey(8) & 0xff#can able to wait for detection 
    if h==10:
        break
s.release()
cv2.destroyAllWindows()
