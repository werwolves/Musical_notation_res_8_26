"""
Time:   2022-08-16
author: alex
version: 0.1
description: 该版本(0.1)暂时不考虑多声部的情况。。。
"""
import sys
import logging
import argparse

import cv2
import json
from unet.unet import Unet
import Latex_ocr_pre as LatexOmrModel

from tools.get_staff_detail_info import Prestaff, GetStaffZone_Loc
from tools.enhance_tools import Cv2Pil, Pil2Cv2
from tools.convert2ly import Label_restore
from tools.structue import ResStructure
from tools.img_deal_tool import ImageTool
from zero_server import ZeroServer

from streamPredictor import StreamPredictor, arrayFromImageBuffer

logging.basicConfig(stream=sys.stderr, level=logging.INFO)

# ------------是否展示 staff 定位 效果图---------------
SHOW_STAFF_LOC_EFFECT_FLAG = False
# ------------是否展示 staff 内部各个部件 分割效果图-----
SHOW_DETAIL_STAFF_FLAG = False
# ------------是否展示 staff 中每一小节的 识别结果 ------
SHOW_BAR_REC_FLAG = False


class MusicalNoteRec(StreamPredictor):
    """
     音乐简谱的识别
    """

    def __init__(self, **config):

        # staff 定位模型
        logging.info('config:%s', config)
        self.staff_locer = GetStaffZone_Loc(
            Model=Unet(model_device=config['device1'], model_path=config['staff_loc_weight'],
                       num_classes=config['seg_class_num1'], input_shape=[512, 512]))
        # staff 各个元素分割模型（现在用到其小节线位置的确定）
        self.locor = Prestaff(Model=Unet(model_device=config['device1'], model_path=config['staff_element_loc_weight'],
                                         num_classes=config['seg_class_num2']))
        # 对每一小节识别模型
        self.latex_model = LatexOmrModel.Model_init(model_device=config['device1'], conf_path=config['omr'])
        self.label2ly = Label_restore()
        self.count = 0

    def predict(self, buffers):

        # 返回，新的数据结构
        res_dict = {}

        res_dict["pages"] = []
        res_dict["pages"].append({"systems":[]})


        # -------------------------
        res_dict["Spartito"] = {}

        timesignate, keysignature = "3/4", "1=G"


        image = arrayFromImageBuffer(buffers[0])

        logging.info(f"images.shape:{image.shape}")

        # image # Image.open(img_path)
        # TODO: image 的格式选哟进一步确认

        cv_img = image  # Pil2Cv2(pil_img)
        pil_img = Cv2Pil(cv_img)

        staff_zones_l, seg_img = self.staff_locer.pre(pil_img=pil_img)

        cv_seg_img = Pil2Cv2(seg_img)
        staff_zones_l = sorted(staff_zones_l, key=lambda x: x[1])

        if SHOW_STAFF_LOC_EFFECT_FLAG:
            for index, staff_zone in enumerate(staff_zones_l):
                # img_name, _ = os.path.splitext(img_path)
                x0, y0, x1, y1 = staff_zone
                cv2.rectangle(cv_seg_img, (x0, y0), (x1, y1), (0, 0, 255), 2)
            pil_seg_img = Cv2Pil(cv_seg_img)
            pil_seg_img.show()

        # --------------- 为了确定音乐演奏的先后循序，所以分割staff的前后循序是重要的  ---------------------
        all_stave_loc = [] # 包含多个 system  该版本 忽略 多声部的概念
        all_stave_con = []
        bar_id = 0
        # 遍历 所有的 staff
        for index, staff_zone in enumerate(staff_zones_l):
            this_stave_loc_info = []       # 收集 该 stave 下 各个小节 的定位信息
            this_stave_content_info = []  # 收集 该 stave 下 各个小节 的内容信息
            # this_stave_content_info["staves"] = []

            x0, y0, x1, y1 = staff_zone
            cv_staff_zone_cut = cv_img[y0:y1, x0:x1, :]
            cv2.rectangle(cv_seg_img, (x0, y0), (x1, y1), (0, 0, 255), 2)
            pil_staff_zone_cut = Cv2Pil(cv_staff_zone_cut)
            staff_w = pil_staff_zone_cut.width
            # bar_lines_corrd_x_l  小节线的 x 坐标值 列表
            cv_detail_staff_seg_img, _, zone_txt, bar_lines_corrd_x_l, h_limt, beat_zone = self.locor.pre(
                pil_img=pil_staff_zone_cut)
            if beat_zone != []:
                cv_staff_zone_cut[beat_zone[1]:beat_zone[3], beat_zone[0]:beat_zone[2], :] = 255
            ########### 临时补丁 #############
            if cv_detail_staff_seg_img is None:
                continue

            ###########################
            bar_lines_corrd_x_l.insert(0, 0)
            bar_lines_corrd_x_l.append(staff_w)

            # 遍历该 staff 的所有小节
            staff_tmp_l = []
            for bar_index, lr_range in enumerate(zip(bar_lines_corrd_x_l[:-1], bar_lines_corrd_x_l[1:])):
                begin, end = lr_range
                # print(f'bar-img-len:{end - begin}')
                if end - begin < 20:
                    continue
                bar_img = cv_staff_zone_cut[h_limt[0]:h_limt[1], begin:end, :]
                try:
                    pil_bar_img = Cv2Pil(bar_img)
                except:
                    print(f'find an err........')
                # print(f'=' * 10)
                # print(f'img_cut_shape:{bar_img.shape}')
                ####  整理后的图像 高度: 32  宽度> 10

                bar_img_h, bar_img_w = bar_img.shape[:2]
                want_img_w, want_img_h = 128, 64
                if bar_img_w < want_img_w:
                    left = (want_img_w - bar_img_w) // 2
                    right = want_img_w - left - bar_img_w
                    bar_img = cv2.copyMakeBorder(bar_img, 0, 0, left, right, cv2.BORDER_CONSTANT,
                                                 value=(255, 255, 255))  # 给图像加白边

                # text = LatexOmrModel.predict(self.latex_model, bar_img)  # 常规预测
                text, note_bbox = LatexOmrModel.predict2(self.latex_model, bar_img)  #
                # add a patch
                if len(self.label2ly.find_num_index(text)) == 0:
                    continue

                bar_zone_loc = [begin, h_limt[0], end, h_limt[1]]
                bar_loc_info_dict, bar_content_info_dict = ResStructure.bar_info_structing(bar_zone_loc, text, note_bbox, bar_id,timesignate,keysignature)

                # ------------在这里面完善 返回的结构化信息--------------------##
                # this_stave_loc_info.append(bar_loc_info_dict)
                this_stave_content_info.append(bar_content_info_dict)


                staff_tmp_l.append({
                    # "y_corrd1":bar_loc_info_dict["y_coord"],
                    "Bar_left_x": bar_loc_info_dict["Bar_left_x"] ,
                    "Bar_left_y": bar_loc_info_dict["Bar_left_y"] ,
                    "Bar_width": bar_loc_info_dict["Bar_width"]
                })

                bar_id += 1
                # --------------------------------------------------------##



                if SHOW_BAR_REC_FLAG:
                    bar_img_h, bar_img_w = bar_img.shape[:2]
                    bj_img = ImageTool.gen_img(bar_img_h * 2, bar_img_w * 5)
                    bj_img[0:bar_img_h, 0:bar_img_w, :] = bar_img
                    # print(f'text:{text}')
                    cv2.putText(bj_img, text, (bar_img_w, bar_img_h + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                                color=(0, 0, 255))
                    cv2.imshow('', bj_img)
                    cv2.waitKey()

                self.count += 1


            tmp_dict = {
                    "y_corrd": bar_loc_info_dict["y_coord"],
                    "measure": staff_tmp_l
            }






            res_dict["pages"][0]["systems"].append({"staves":[tmp_dict]})
            # res_dict["pages"][0]["systems"] = []








            all_stave_con.append(this_stave_content_info)


            # print(f'zone_txt:{zone_txt}')
            if SHOW_DETAIL_STAFF_FLAG:
                cv2.imshow(f'detail_staff_seg_{index}', cv_detail_staff_seg_img)

        if SHOW_DETAIL_STAFF_FLAG or SHOW_STAFF_LOC_EFFECT_FLAG:
            cv2.waitKey()

        res_dict["Spartito"]["measures"] = all_stave_con

        ######################
        with open('test.json', 'w', encoding='utf-8') as f:

            json.dump(res_dict, f, ensure_ascii=False, indent=4)
        ######################

        return res_dict


# def test(**kwargs):
#     print(kwargs)

def main():
    parser = argparse.ArgumentParser(description="jianpu stream predictor")

    parser.add_argument('-m1', '--staff_loc_weight', type=str, default='./staff_whole_seg_weight',
                        help="staff zone loc model's weights")

    parser.add_argument('-c_num1', '--seg_class_num1', type=int, default=2, help='staff loc seg class num')

    parser.add_argument('-m2', '--staff_element_loc_weight', type=str, default='./staff_element_seg_weight',
                        help="staff detail elements loc model's weights")

    parser.add_argument('-c_num2', '--seg_class_num2', type=int, default=18,
                        help='staff detail element loc seg class num')

    parser.add_argument('-m3', '--omr', type=str, default='./latex_weight',
                        help="a bar cut img recong model's weights")

    ############ 新增 选择 模型 运行的环境，在哪个 GPU （或仅仅在cpu） 上运行
    """  
    pytorch :   torch.device(‘cuda:0‘) 
    tensorflow: tf.device('/gpu:0')
    """
    parser.add_argument('-device1', type=str, default='cpu', help="staff zone loc model's run device....")
    parser.add_argument('-device2', type=str, default='cpu', help="staff detail elements loc model's run device....")
    parser.add_argument('-device3', type=str, default='cpu', help="omr model's run device....")
    ######################################################################

    parser.add_argument('-p', '--port', type=int, help='zmq server port')

    args = parser.parse_args()
    # test(**vars(args))

    # 启动模型
    predictor = MusicalNoteRec(**vars(args))
    if args.port:
        app = ZeroServer(predictor)
        app.bind(args.port)
    else:
        while predictor.session():
            pass


if __name__ == '__main__':
    main()
