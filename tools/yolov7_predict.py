import torch
import random

from tools.lpr_predict import LPR_predict, LPR_predict_video
from UI.utils.plots import plot_one_box_PIL
from tools.operate import get_license_plate_color
from yolov7.utils.datasets import letterbox
from yolov7.utils.general import check_img_size, non_max_suppression, scale_coords, xyxy2xywh
from yolov7.utils.plots import plot_one_box
from tensorflow.keras.layers import Conv2D, Input, MaxPool2D, Reshape, Activation, Flatten, Dense
from tensorflow.keras.models import Model, Sequential

import cv2
import numpy as np
import math
import time
from scipy.ndimage import gaussian_filter1d


def fitLine_ransac(pts, zero_add=0):
    '''
    璇ュ嚱鏁扮殑浣滅敤鏄娇鐢ㄩ殢鏈洪噰鐢ㄤ竴鑷寸畻娉?RANSAC)瀵硅緭鍏ョ偣杩涜鐩寸嚎鎷熷悎,骞惰繑鍥炴嫙鍚堢殑鐩寸嚎鍦ㄥ浘鍍忎腑鐨勪袱涓鐐瑰潗鏍?
    鍑芥暟鎺ユ敹涓€涓偣闆?pts)浣滀负杈撳叆,浣跨敤cv2.fitline瀵圭偣闆嗚繘琛屾嫙鍚?鐒跺悗鏍规嵁鎷熷悎鐨勭洿绾挎枩鐜囧拰鎴窛璁＄畻鍑虹洿绾跨殑
    涓や釜绔偣鍧愭爣
    '''
    if len(pts) >= 2:
        [vx, vy, x, y] = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01)
        lefty = int((-x * vy / vx) + y)
        righty = int(((136 - x) * vy / vx) + y)
        return lefty + 30 + zero_add, righty + 30 + zero_add
    return 0, 0


def angle(x, y):
    '''
    璁＄畻鍚戦噺(x,y)涓庢按骞虫柟鍚戠殑澶硅
    '''
    return int(math.atan2(float(y), float(x)) * 180.0 / 3.1415)


def skew_detection(image_gray):
    '''
    skew_detection鍑芥暟瀹炵幇鍥惧儚鍊炬枩妫€娴嬬殑鍔熻兘,鍑芥暟鎺ユ敹涓€寮犵伆搴﹀浘鍍廼mg_gray浣滀负杈撳叆,浣跨敤cv2.cornerEigenValsAndVecs
    鍑芥暟璁＄畻鍥惧儚涓瘡涓儚绱犵殑鐗瑰緛鍊间笌鐗瑰緛鍚戦噺,鐒跺悗鏍规嵁鐗瑰緛鍚戦噺璁＄畻鍥惧儚鐨勫€炬枩瑙掑害
    '''
    h, w = image_gray.shape[:2]
    # 璁＄畻鍥惧儚涓殑姣忎釜鍍忕礌鐨勭壒寰佸€煎拰鐗瑰緛鍚戦噺灏嗗叾瀛樺偍鍒癳igen鍚戦噺涓?
    eigen = cv2.cornerEigenValsAndVecs(image_gray, 12, 5)
    # 鍒濆鍖栦竴涓暱搴︿负180鐨勬暟缁刟ngle_sur,鎵€鏈夊厓绱犺缃负0(鏁版嵁绫诲瀷涓烘棤绗﹀彿鏁存暟)
    angle_sur = np.zeros(180, np.uint)
    # 浣跨敤reshape()鏂规硶灏唀igen鍙橀噺鐨勫舰鐘舵洿鏀逛负(h, w, 3, 2)
    eigen = eigen.reshape(h, w, 3, 2)
    # 鎻愬彇eigen鐨勭涓変釜閫氶亾锛堢储寮曚负2锛夊苟灏嗗叾璧嬪€肩粰flow鍙橀噺
    flow = eigen[:, :, 2]
    # 鍒涘缓涓€涓笌image_gray鐩稿悓褰㈢姸鐨剉is鍙橀噺,骞跺皢鍏跺€艰缃负(192 + vis鐨勬棤绗﹀彿鏁存暟鍊? / 2
    vis = image_gray.copy()
    vis[:] = (192 + np.uint32(vis)) / 2
    d = 12
    # 浣跨敤np.mgrid鍜宺eshape()鏂规硶鍒涘缓涓€涓偣鏁扮粍points,鍏跺舰鐘朵负(-1, 2)
    points = np.dstack(np.mgrid[d / 2:w:d, d / 2:h:d]).reshape(-1, 2)
    for x, y in points:
        vx, vy = np.int32(flow[int(y), int(x)] * d)
        # cv2.line(rgb, (x-vx, y-vy), (x+vx, y+vy), (0, 355, 0), 1, cv2.LINE_AA)
        ang = angle(vx, vy)
        angle_sur[(ang + 180) % 180] += 1

    # torr_bin = 30
    angle_sur = angle_sur.astype(float)
    # 褰掍竴鍖栧鐞?
    angle_sur = (angle_sur - angle_sur.min()) / (angle_sur.max() - angle_sur.min())
    # 楂樻柉婊ゆ尝澶勭悊锛屾爣鍑嗗樊涓?
    angle_sur = gaussian_filter1d(angle_sur, 5)
    # 璁＄畻鍨傜洿鍊炬枩鐨勬渶澶у€約kew_v_val鍜屾渶澶у€兼墍鍦ㄧ殑绱㈠紩skew_v
    skew_v_val = angle_sur[20:180 - 20].max()
    skew_v = angle_sur[30:180 - 30].argmax() + 30
    # 璁＄畻姘村钩鍊炬枩鐨勪袱涓€約kew_h_A鍜宻kew_h_B,鍒嗗埆琛ㄧずangle_sur鏁扮粍鍦?鍒?0涔嬮棿鍜?50鍒?80涔嬮棿鐨勬渶澶у€?
    skew_h_A = angle_sur[0:30].max()
    skew_h_B = angle_sur[150:180].max()
    skew_h = 0
    if (skew_h_A > skew_v_val * 0.3 or skew_h_B > skew_v_val * 0.3):
        if skew_h_A >= skew_h_B:
            skew_h = angle_sur[0:20].argmax()
        else:
            skew_h = - angle_sur[160:180].argmax()
    return skew_h, skew_v  # 姘村钩鍜屽瀭鐩存柟鍚戠殑鍊炬枩瑙掑害


def v_rot(img, angel, shape, max_angel):
    '''
    鏃嬭浆鍥惧儚骞朵繚鎸佸叾鍐呭鍦ㄨ瑙変笂姘村钩
    img:闇€瑕佹棆杞殑鍥惧儚
    angel:鏃嬭浆瑙掑害
    shape:杈撳嚭鍥惧儚鐨勫舰鐘?
    max_angel:鍙兘鐨勬渶澶ф棆杞搴?
    '''
    size_o = [shape[1], shape[0]]
    size = (shape[1] + int(shape[0] * np.cos((float(max_angel) / 180) * 3.14)), shape[0])
    interval = abs(int(np.sin((float(angel) / 180) * 3.14) * shape[0]))
    # pts1鐨勬诞鐐规暟鏁扮粍,琛ㄧず鍘熷鍥惧儚涓殑鍥涗釜椤剁偣(宸︿笂銆佸乏涓嬨€佸彸涓婂拰鍙充笅)
    pts1 = np.float32([[0, 0], [0, size_o[1]], [size_o[0], 0], [size_o[0], size_o[1]]])
    # 鏍规嵁鏃嬭浆瑙掑害angel鐨勬璐?瀹氫箟涓€涓悕涓簆ts2鐨勬诞鐐规暟鏁扮粍,琛ㄧず鏃嬭浆鍚庡浘鍍忕殑鍥涗釜椤剁偣銆?
    if (angel > 0):
        pts2 = np.float32([[interval, 0], [0, size[1]], [size[0], 0], [size[0] - interval, size_o[1]]])
    else:
        pts2 = np.float32([[0, 0], [interval, size[1]], [size[0] - interval, 0], [size[0], size_o[1]]])

    M = cv2.getPerspectiveTransform(pts1, pts2)
    dst = cv2.warpPerspective(img, M, size)
    # 杩斿洖鍙樻崲鍚庣殑鍥惧儚dst鍜岄€忚鍙樻崲鐭╅樀M
    return dst, M


def fastDeskew(image):
    '''
    fastDeskew鍑芥暟鐢ㄤ簬蹇€熺煫姝ｈ緭鍏ュ浘鍍忎腑鐨勫€炬枩
    '''
    image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # 鑾峰彇姘村钩鍊炬枩瑙掑害skew_h鍜屽瀭鐩村€炬枩瑙掑害skew_v
    skew_h, skew_v = skew_detection(image_gray)
    deskew, M = v_rot(image, int((90 - skew_v) * 1.5), image.shape, 60)
    return deskew, M


#绮惧畾浣嶇畻娉?
def findContoursAndDrawBoundingBox(image_rgb,license_color="blue"):
    # 瀛樺偍杈圭晫妗嗕俊鎭?
    line_upper  = []
    line_lower = []
    line_experiment = []
    grouped_rects = []
    # 灏嗗浘鐗囪浆鍖栦负鐏板害鍥?
    gray_image = cv2.cvtColor(image_rgb,cv2.COLOR_BGR2GRAY)
    if license_color == "green":
        # 灏嗗儚绱犲€煎皬浜?28鐨勫儚绱犺缃负255锛屽惁鍒欒缃负0
        ret, img_thresh = cv2.threshold(gray_image, 90, 255, cv2.THRESH_BINARY_INV)
        # 灏嗕簩鍊煎浘鍍忚浆鎹负鐏板害鍥惧儚
        gray_image = img_thresh
    # 閬嶅巻-80鍒?鐨勭瓑闂撮殧鏁板垪,鍏?5涓厓绱?鐢ㄤ簬璋冩暣浜屽€煎寲闃堝€间互渚垮畬鎴愬湪涓嶅悓浜害鏉′欢涓嬫娴嬭疆寤?
    for k in np.linspace(-80, 0, 15):
        # 瀵圭伆搴﹀浘鍍?
        binary_niblack = cv2.adaptiveThreshold(gray_image,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY,17,k)
        # 鍦ㄤ簩鍊煎浘鍍忎腑鏌ユ壘杞粨,杩斿洖杞粨鍒楄〃contours鍜屽眰娆＄粨鏋刪ierarchy
        contours, hierarchy = cv2.findContours(binary_niblack.copy(),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            # 璁＄畻澶栫晫鐭╁舰bdbox
            bdbox = cv2.boundingRect(contour)
            # 鏍规嵁澶栨帴鐭╁舰鍒ゆ柇(渚嬪:楂樺姣斿拰闈㈢Н绛?鏄惁婊¤冻鏌愮鏉′欢
            # 濡傛灉婊¤冻灏嗗乏涓婅鍧愭爣娣诲姞鍒發ine_upper,灏嗗叾鍙充笂瑙掑潗鏍囨坊鍔犲埌line_lower
            # 鍚屾椂灏嗚繖涓や釜鐐规坊鍔犲埌line_experiment
            if (bdbox[3]/float(bdbox[2])>0.7 and bdbox[3]*bdbox[2]>100 and bdbox[3]*bdbox[2]<1200) or (bdbox[3]/float(bdbox[2])>3 and bdbox[3]*bdbox[2]<100):
                # cv2.rectangle(rgb,(bdbox[0],bdbox[1]),(bdbox[0]+bdbox[2],bdbox[1]+bdbox[3]),(255,0,0),1)
                line_upper.append([bdbox[0],bdbox[1]])
                line_lower.append([bdbox[0]+bdbox[2],bdbox[1]+bdbox[3]])

                line_experiment.append([bdbox[0],bdbox[1]])
                line_experiment.append([bdbox[0]+bdbox[2],bdbox[1]+bdbox[3]])
                # grouped_rects.append(bdbox)
    # 涓鸿緭鍏ュ浘鍍忔坊鍔犱笂涓嬭竟鐣?
    rgb = cv2.copyMakeBorder(image_rgb,30,30,0,0,cv2.BORDER_REPLICATE)
    # 浣跨敤fitLine_ransac瀵筶ine_lower涓殑鐐硅繘琛屾嫙鍚?杩斿洖鎷熷悎鐩寸嚎鐨勫乏绔偣leftyA鍜屽彸绔偣rightyA
    leftyA, rightyA = fitLine_ransac(np.array(line_lower),3)
    rows,cols = rgb.shape[:2]
    # 杩斿洖鎷熷悎鐩寸嚎宸︾鐐筶eftyB鍜屽彸绔偣rightyB
    leftyB, rightyB = fitLine_ransac(np.array(line_upper),-3)

    rows,cols = rgb.shape[:2]
    # 杩涜閫忚鍙樻崲
    # rgb = cv2.line(rgb, (cols - 1, rightyB), (0, leftyB), (0,255, 0), 1,cv2.LINE_AA)
    pts_map1  = np.float32([[cols - 1, rightyA], [0, leftyA],[cols - 1, rightyB], [0, leftyB]])
    pts_map2 = np.float32([[136,36],[0,36],[136,0],[0,0]])
    mat = cv2.getPerspectiveTransform(pts_map1,pts_map2)
    image = cv2.warpPerspective(rgb,mat,(136,36),flags=cv2.INTER_CUBIC)

    # cv2.imshow("img", image)
    # cv2.waitKey(0)

    image,M = fastDeskew(image)

    return image

# 娑堥櫎宸﹀彸杈圭晫
# 瀹氫箟CNN鍥炲綊纭畾杞︾墝鍥惧儚宸﹀彸杈圭晫妯″瀷
def getModel():
    input = Input(shape=[16, 66, 3])  # change this shape to [None,None,3] to enable arbitraty shape input
    x = Conv2D(10, (3, 3), strides=1, padding='valid', name='conv1')(input)
    x = Activation("relu", name='relu1')(x)
    x = MaxPool2D(pool_size=2)(x)
    x = Conv2D(16, (3, 3), strides=1, padding='valid', name='conv2')(x)
    x = Activation("relu", name='relu2')(x)
    x = Conv2D(32, (3, 3), strides=1, padding='valid', name='conv3')(x)
    x = Activation("relu", name='relu3')(x)
    x = Flatten()(x)
    output = Dense(2, name="dense")(x)
    output = Activation("relu", name='relu4')(output)
    model = Model([input], [output])
    return model


model = getModel()
model.load_weights("../weights/model12.h5")


def safe_crop(img, xywh):
    x, y, w, h = [int(v) for v in xywh]
    img_h, img_w = img.shape[:2]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(img_w, x + w)
    y2 = min(img_h, y + h)
    if x2 <= x1 or y2 <= y1:
        return None
    crop = img[y1:y2, x1:x2]
    if crop is None or crop.size == 0:
        return None
    return crop


def postprocess_plate(img_cut, license_color):
    if img_cut is None or img_cut.size == 0:
        return None
    try:
        image_gray = cv2.cvtColor(img_cut, cv2.COLOR_BGR2GRAY)
        skew_h, skew_v = skew_detection(image_gray)
        if abs(skew_v - 90) > 5 or (abs(skew_h) > 2 and license_color == "green"):
            img_cut = cv2.resize(img_cut, (136, 36))
            license_image = findContoursAndDrawBoundingBox(img_cut, license_color)
            license_image = finemappingVertical(license_image)
        elif license_color == "blue":
            img_cut = cv2.resize(img_cut, (136, 36))
            license_image = findContoursAndDrawBoundingBox(img_cut, license_color)
            license_image = finemappingVertical(license_image)
        else:
            license_image = img_cut
        return cv2.resize(license_image, (240, 80))
    except Exception:
        return cv2.resize(img_cut, (240, 80))


def finemappingVertical(image):
    resized = cv2.resize(image, (66, 16))
    resized = resized.astype(np.float32) / 255
    res = model.predict(np.array([resized]))[0]
    res = res * image.shape[1]
    res = res.astype(np.uint32)
    H, T = res
    H -= 3
    if H < 0:
        H = 0
    T += 2

    if T >= image.shape[1] - 1:
        T = image.shape[1] - 1

    image = image[0:35, H:T + 2]

    image = cv2.resize(image, (int(136), int(36)))
    return image


# 棰勬祴杞︾墝鍥惧儚骞惰繑鍥炴埅鍙栫殑杞︾墝鍥惧儚浠ュ強鍦ㄥ師鍥句腑妗嗗嚭杞︾墝妗?
def yolov7_detect(img, model):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        imgsz = 640
        stride = int(model.stride.max())
        imgsz = check_img_size(imgsz, s=stride)
        names = model.module.names if hasattr(model, 'module') else model.names
        img0 = img
        im = letterbox(img0, imgsz)[0]
        im = im[:, :, ::-1].transpose(2, 0, 1)
        im = np.ascontiguousarray(im)
        im = torch.from_numpy(im).to(device)
        im = im.float()
        im /= 255.0
        if im.ndimension() == 3:
            im = im.unsqueeze(0)
        pred = model(im)[0]
        pred = non_max_suppression(pred)

        detections = []
        for det in pred:
            if len(det):
                det[:, :4] = scale_coords(im.shape[2:], det[:, :4], img0.shape).round()
                for *xyxy, conf, cls in reversed(det):
                    xywh = (xyxy2xywh(torch.tensor(xyxy).view(1, 4))).view(-1).tolist()
                    xywh = [round(x) for x in xywh]
                    xywh = [
                        xywh[0] - xywh[2] // 2,
                        xywh[1] - xywh[3] // 2,
                        xywh[2],
                        xywh[3],
                    ]
                    detections.append({
                        'class': names[int(cls)],
                        'conf': float(conf),
                        'position': xywh,
                        'xyxy': xyxy,
                    })

        if not detections:
            return None, img, None

        img_copy = img0.copy()
        best_det = max(detections, key=lambda d: d['conf'])
        license_color = best_det['class']
        plot_one_box(best_det['xyxy'], img_copy, label='license plate ' + license_color, color=(0, 0, 255), line_thickness=3)

        img_cut = safe_crop(img, best_det['position'])
        license_image = postprocess_plate(img_cut, license_color)
        if license_image is None:
            return None, img_copy, None
        return license_image, img_copy, license_color
def yolov7_detect_recogntion(img, model, device, catcher, lprnet, hight_rec=False):
    with torch.no_grad():
        imgsz = 640
        stride = int(model.stride.max())
        imgsz = check_img_size(imgsz, s=stride)
        names = model.module.names if hasattr(model, 'module') else model.names

        if device.type != 'cpu':
            model(torch.zeros(1, 3, imgsz, imgsz).to(device).type_as(next(model.parameters())))

        img0 = img
        im = letterbox(img0, imgsz)[0]
        im = im[:, :, ::-1].transpose(2, 0, 1)
        im = np.ascontiguousarray(im)
        im = torch.from_numpy(im).to(device)
        im = im.float()
        im /= 255.0
        if im.ndimension() == 3:
            im = im.unsqueeze(0)
        pred = model(im)[0]
        pred = non_max_suppression(pred)

        detections = []
        for det in pred:
            if len(det):
                det[:, :4] = scale_coords(im.shape[2:], det[:, :4], img0.shape).round()
                for *xyxy, conf, cls in reversed(det):
                    xywh = (xyxy2xywh(torch.tensor(xyxy).view(1, 4))).view(-1).tolist()
                    xywh = [round(x) for x in xywh]
                    xywh = [
                        xywh[0] - xywh[2] // 2,
                        xywh[1] - xywh[3] // 2,
                        xywh[2],
                        xywh[3],
                    ]
                    detections.append({
                        'class': names[int(cls)],
                        'conf': float(conf),
                        'xyxy': xyxy,
                        'xywh': xywh,
                    })

        if not detections:
            return None

        img_copy = img0.copy()
        if hight_rec:
            info = catcher(img0)
            if info:
                license_name = info[0][0]
                best_det = max(detections, key=lambda d: d['conf'])
                return plot_one_box_PIL(best_det['xyxy'], img0, label=f'{license_name}', color=(0, 0, 255), line_thickness=3)
            return img_copy

        for information in detections:
            xyxy = information['xyxy']
            xywh = information['xywh']
            license_color = information['class']
            img_cut = safe_crop(img, xywh)
            license_image = postprocess_plate(img_cut, license_color)
            if license_image is None:
                continue
            license_name = LPR_predict_video(license_image, lprnet)
            if not license_name:
                license_name = 'unknown'
            img_copy = plot_one_box_PIL(xyxy, img_copy, label=license_name, color=(0, 0, 255), line_thickness=4)
        return img_copy
def yolov7_detect_rec_nums(img, yolov7, lprnet):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    with torch.no_grad():
        imgsz = 640
        stride = int(yolov7.stride.max())
        imgsz = check_img_size(imgsz, s=stride)
        names = yolov7.module.names if hasattr(yolov7, 'module') else yolov7.names
        img0 = img
        im = letterbox(img0, imgsz)[0]
        im = im[:, :, ::-1].transpose(2, 0, 1)
        im = np.ascontiguousarray(im)
        im = torch.from_numpy(im).to(device)
        im = im.float()
        im /= 255.0
        if im.ndimension() == 3:
            im = im.unsqueeze(0)
        pred = yolov7(im)[0]
        pred = non_max_suppression(pred)

        detections = []
        for det in pred:
            if len(det):
                det[:, :4] = scale_coords(im.shape[2:], det[:, :4], img0.shape).round()
                for *xyxy, conf, cls in reversed(det):
                    xywh = (xyxy2xywh(torch.tensor(xyxy).view(1, 4))).view(-1).tolist()
                    xywh = [round(x) for x in xywh]
                    xywh = [
                        xywh[0] - xywh[2] // 2,
                        xywh[1] - xywh[3] // 2,
                        xywh[2],
                        xywh[3],
                    ]
                    detections.append({
                        'class': names[int(cls)],
                        'conf': float(conf),
                        'xyxy': xyxy,
                        'xywh': xywh,
                    })

        if not detections:
            return img0, [], 0.0

        img_copy = img0.copy()
        results = []
        for information in detections:
            xyxy = information['xyxy']
            xywh = information['xywh']
            license_color = information['class']
            t_plate = time.time()
            img_cut = safe_crop(img, xywh)
            license_image = postprocess_plate(img_cut, license_color)
            if license_image is None:
                continue
            license_name = LPR_predict(license_image, lprnet)
            if not license_name:
                license_name = 'unknown'
            img_copy = plot_one_box_PIL(xyxy, img_copy, label=license_name, color=(0, 0, 255), line_thickness=4)
            plate_kind = "unknown"
            if license_color == "blue":
                plate_kind = "普通小型汽车"
            elif license_color == "green":
                plate_kind = "新能源汽车"
            results.append({
                "plate_image": license_image,
                "plate_color": license_color,
                "plate_kind": plate_kind,
                "plate_number": license_name,
                "elapsed": time.time() - t_plate,
            })
        return img_copy, results, time.time() - t0
