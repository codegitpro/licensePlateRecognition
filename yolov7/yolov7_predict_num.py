import torch
import random
import cv2
import numpy as np




# 预测车牌图像并返回截取的车牌图像以及在原图中框出车牌框
from UI.utils.plots import plot_one_box_PIL
from tools.lpr_predict import LPR_predict, build_lprnet
from tools.yolov7_predict import skew_detection, findContoursAndDrawBoundingBox, finemappingVertical
from yolov7.models.experimental import attempt_load
from yolov7.utils.datasets import letterbox
from yolov7.utils.general import check_img_size, non_max_suppression, scale_coords, xyxy2xywh



def yolov7_detect_rec_nums(img, yolov7,lprnet):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # 设置图像大小
    with torch.no_grad():
        imgsz = 640
        stride = int(yolov7.stride.max())  # model stride
        # 图像归一化
        imgsz = check_img_size(imgsz, s=stride)  # check img_size
        # Get names and colors
        names = yolov7.module.names if hasattr(yolov7, 'module') else yolov7.names
        colors = [[random.randint(0, 255) for _ in range(3)] for _ in names]
        # 加载图像
        img0 = img
        # Padded resize
        im = letterbox(img0, imgsz)[0]
        # Convert
        im = im[:, :, ::-1].transpose(2, 0, 1)  # BGR to RGB, to 3x416x416
        im = np.ascontiguousarray(im)
        im = torch.from_numpy(im).to(device)
        im = im.float()  # uint8 to fp16/32
        im /= 255.0  # 0 - 255 to 0.0 - 1.0
        if im.ndimension() == 3:
            im = im.unsqueeze(0)
        # Inference
        pred = yolov7(im)[0]
        # NMS
        pred = non_max_suppression(pred)

        # 用于存放结果
        detections = []
        # Process predictions
        for i, det in enumerate(pred):  # per image
            if len(det):
                # Rescale boxes from img_size to im0 size
                det[:, :4] = scale_coords(im.shape[2:], det[:, :4], img0.shape).round()
                # Write results
                for *xyxy, conf, cls in reversed(det):
                    xywh = (xyxy2xywh(torch.tensor(xyxy).view(1, 4))).view(-1).tolist()
                    xywh = [round(x) for x in xywh]
                    xywh = [
                        xywh[0] - xywh[2] // 2, xywh[1] - xywh[3] // 2, xywh[2],
                        xywh[3]
                    ]  # 检测到目标位置（x，y，w，h）
                    cls = names[int(cls)]  # 类别
                    conf = float(conf)  # 置信度
                    detections.append({
                        'class': cls,
                        'conf': conf,
                        'xyxy': xyxy,
                        'xywh':xywh
                    })
        if len(detections):
            # 画出预测框
            img_copy = img0.copy()
            for information in detections:
                xyxy = information["xyxy"]
                xywh = information["xywh"]
                license_color = information["class"]
                # 在高度和宽度上分别增加10将车牌图像可以完全截取
                img_cut = img[xywh[1]:xywh[1] + xywh[3], xywh[0]:xywh[0] + xywh[2]]
                # 对截取的蓝牌车牌图像进行校正
                image_gray = cv2.cvtColor(img_cut, cv2.COLOR_BGR2GRAY)
                skew_h, skew_v = skew_detection(image_gray)
                if abs(skew_v - 90) > 5 or abs(skew_h) > 2 and license_color == "green":
                    img_cut = cv2.resize(img_cut, (136, 36))
                    license_image = findContoursAndDrawBoundingBox(img_cut, license_color)
                    license_image = finemappingVertical(license_image)
                elif license_color == "blue":
                    img_cut = cv2.resize(img_cut, (136, 36))
                    license_image = findContoursAndDrawBoundingBox(img_cut, license_color)
                    license_image = finemappingVertical(license_image)
                else:
                    license_image = img_cut

                license_image = cv2.resize(license_image, (240, 80))
                license_name = LPR_predict(license_image, lprnet)
                img_copy = plot_one_box_PIL(xyxy, img_copy, label=license_name, color=(0,0,255), line_thickness=3)
        return img_copy



if __name__ == '__main__':
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    yolov7 = attempt_load('../weights/yolov7_30_2class.pt', map_location=device)
    lprnet = build_lprnet(lpr_max_len=8, phase=True, class_num=68, dropout_rate=0.5)
    lprnet.to(torch.device('cpu'))
    lprnet.load_state_dict(torch.load('../weights/LPRNET.pth', map_location=torch.device('cpu')))

    images_path = "../tools/image_test/22.jpg"
    img = cv2.imread(images_path)
    img_label = yolov7_detect_rec_nums(img,yolov7,lprnet)
    cv2.imshow("img_label",img_label)
    cv2.waitKey(0)
