from PIL import Image
import cv2
from tools.enhance_tools import Cv2Pil, Pil2Cv2
import copy
import numpy as np

class GetStaffZone_Loc:
    def __init__(self,Model):
        # self.unet = Unet()
        self.unet = Model
    def pre(self, img_path=None,pil_img=None):
        if pil_img is None:
            image = Image.open(img_path)
        else:
            image = pil_img


        r_image, seg_image, _ = self.unet.detect_image(image, need_re_seg_img=True)

        seg_img = Pil2Cv2(seg_image)
        seg_img_h, seg_img_w, _ = seg_img.shape
        seg_img_ares = seg_img_h * seg_img_w

        gray = cv2.cvtColor(seg_img, cv2.COLOR_BGR2GRAY)
        ret, thresh1 = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU | cv2.THRESH_BINARY_INV)
        contours, hierarchy = cv2.findContours(thresh1, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)

        # 获取区域
        staff_zone_l = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if seg_img_ares * 0.02 < w * h < seg_img_ares * 0.5:
                staff_zone_l.append([x,y,x + w, y + h])
        return staff_zone_l, r_image


class Analystaff:

    def get_bar_line_x(self, staff_info):
        """
          输入-staff_info: staff 分割的全部内容 staff_info
          返回值: 小节线的 y中点 坐标
        """
        staff_content = staff_info  # ['zone_txt']
        collect_bar_coord = []
        for box_coord, key in staff_content.items():
            if key == 'bar_line':
                box_center_y = (box_coord[0] + box_coord[2]) // 2
                collect_bar_coord.append(box_center_y)
        return sorted(collect_bar_coord)

    def get_per_bar_content(self, staff_info, is_re_bar_line_corrd=False,Silent=False):
        """
         输入-staff_info: staff 分割的全部内容 staff_info
         输入-is_re_bar_line_corrd: 是否返回小节线的坐标位置 （这里仅仅返回对应的y坐标）

         返回值： 返回每一小节的内容
        """
        max_x_val = 5000
        bars_line_x = self.get_bar_line_x(staff_info)
        bars_line_x.insert(0, 0)
        bars_line_x.append(max_x_val)

        bars_info_dict = {}
        for box_coord, key in staff_info.items():
            if Silent: print(f'===box_coord:{box_coord}')

            if key != 'bar_line' and key != 'bar_no':  # 非小节线内容 也非 小节号内容
                box_center_y = (box_coord[0] + box_coord[2]) // 2
                for index, coord_left_right in enumerate(zip(bars_line_x[:-1], bars_line_x[1:])):
                    left_x, right_x = coord_left_right
                    if left_x < box_center_y < right_x:
                        if index not in list(bars_info_dict.keys()):
                            bars_info_dict[index] = []
                        bars_info_dict[index].append({"coord": box_coord, "type": key})

        if Silent: print(f'=====bars_info_dict:{bars_info_dict}')
        if is_re_bar_line_corrd:  # 当允许返回小节线 坐标是
            return bars_info_dict, bars_line_x
        return bars_info_dict, None
        # print('=============',bars_info_dict[index])


class Prestaff:
    def __init__(self,Model):
        # self.unet = Unet()
        self.unet = Model
        self.cls2index = {  # 类别与将来设计的层的次序相关的   第 0 层为 背景层
            "tone_8": 9,  # "#228B22",  # 音调高（低）1个8度
            "arc_line": 10,  # "#A020F0",  # 连音线 （圆弧线）
            "bar_line": 11,  # "#4169E1",  # 小节线
            "bar_no": 12,  # "#00BFFF", # 小节号
            "beat": 13,  # "#5F9EA0",  # 节拍
            "tone_mark": 14,  # "#FFFF00",  # 调号
            ############################################################### 要把音符扩展看看
            'bg': 0,  # 背景
            "note_0": 1,  # 音符0
            "note_1": 2,  # 音符1
            "note_2": 3,  # 音符2
            "note_3": 4,  # 音符3
            "note_4": 5,  # 音符4
            "note_5": 6,  # 音符5
            "note_6": 7,  # 音符6
            "note_7": 8,  # 音符7
            ################################################################
            "under_line": 15,  # "#E9967A", # 音符下方向的下划线
            "up": 16,  # "#808000"  # 上升记号
            "special_point": 17  # 附点   使用个肉色
        }
        self.index2cls = {value: key for key, value in self.cls2index.items()}

    def pre(self, img_path=None, pil_img=None):
        """
        img_path : 检测图像的路径
        pil_img: 检测
        """
        if pil_img is None:
            image = Image.open(img_path)
        else:
            image = pil_img

        re_zone_cls = {}
        bar_line_x = [] # 收集 每一个 小节线 x 坐标值
        bar_line_y_up = []  # 收集 每一个 小节线 的 上端点 y 坐标
        bar_line_y_down = []  # 收集 每一个 小节线 的 下端点 y 坐标

        beat_zone = []  # 记录beat 区域坐标， 目前的是为了去除 beat(2/4)记号，否则影响 后续的小节内容的识别

        r_image, seg_img, class_img = self.unet.detect_image(image, need_re_seg_img=True)
        raw_img = image.copy()

        raw_class_img = copy.deepcopy(class_img)
        class_img[class_img > 0] = 255

        contours, _ = cv2.findContours(
            class_img.astype(np.uint8),
            cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        cv_r_image = Pil2Cv2(r_image)
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            x0, y0, x1, y1 = x, y, x + w, y + h
            data = raw_class_img[y0:y1, x0:x1].reshape(-1)
            data = data[data > 0]
            if len(data) > 0:
                count_data = np.bincount(data)
                classes_index = np.argmax(count_data)
            else:
                classes_index = 0

            cv2.rectangle(cv_r_image, (x, y), (x + w, y + h), (0, 0, 255), 1)
            re_zone_cls[(x, y, x + w, y + h)] = self.index2cls[classes_index]

            # ----------------把暂时用不到的信息收集起来，以后做屏蔽-------------------
            if self.index2cls[classes_index] == "beat": # 节拍符号, 即
                beat_zone = [x0,y0,x1,y1]
                # beat_cut_img = Pil2Cv2(raw_img)[y0:y1,x0:x1,:]
                # cv2.imshow('beat',beat_cut_img)
                # cv2.waitKey()

            # -----------------------------------
            # TODO: 还要设法补充2端没有的小节线
            if self.index2cls[classes_index] == "bar_line":

                bar_line_x.append(int(x+w//2))

                bar_line_y_up.append(y)
                bar_line_y_down.append(y + h)

        bar_line_x = sorted(bar_line_x,key=lambda x:x)

        bar_line_y_up = sorted(bar_line_y_up, key=lambda y: y)
        bar_line_y_down = sorted(bar_line_y_down, key=lambda y: y)
        try:
            if bar_line_y_up[1:-1][0] > 5:
                y_up = bar_line_y_up[1:-1][0] - 5 # 5
            else:
                y_up = bar_line_y_up[1:-1][0]
            y_down = bar_line_y_down[1:-1][-1] + 5 # 5
        except:
            return None, None, None, None, None
        return cv_r_image, raw_img, re_zone_cls, bar_line_x, (y_up,y_down), beat_zone
        # return Cv2Pil(cv_r_image), raw_img, re_zone_cls
