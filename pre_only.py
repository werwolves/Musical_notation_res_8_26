from assist_loc.yolo_Mobilenet_pb import YOLO
import os,cv2


need_detect_path = r'D:\my_projects\shiyan\yolov3_pre\tmp_testdirs'

if __name__=="__main__":

    # weight_path = r'./assist_weight/ep107-loss2.194-val_loss2.181.h5'
    weight_path = r'./assist_weight'
    yolo=YOLO(model_path=weight_path,use_pb=False)

    for i in os.listdir(need_detect_path):
        if i.endswith('.jpg') or i.endswith('.png'):
            print('=-'*5)
            detail_path = os.path.join(need_detect_path,i)
            cv_img = cv2.imread(detail_path)
            res, boxes, other_cls = yolo.detect_image(img_path=detail_path)
            boxes = sorted(boxes,key=lambda x:x[0])

            for box,other_cls_ in zip(boxes,other_cls):
                x1, y1, x2, y2, predicted_class, score = box
                print(f'score:{score}')
                print(f'predicted_class:{predicted_class}')
                print(f'box:{box}')
                print(f'other_cls:{other_cls_}')
                try:
                    cv2.rectangle(cv_img,(x1,y1),(x2,y2),(0,0,255),1)
                except:
                    pass

            cv2.imshow('',cv_img)
            cv2.waitKey()









