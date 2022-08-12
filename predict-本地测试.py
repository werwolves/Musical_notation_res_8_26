# ----------------------------------------------------#
#   将单张图片预测、摄像头检测和FPS测试功能
#   整合到了一个py文件中，通过指定mode进行模式的修改。
# ----------------------------------------------------#
import shutil
import time, os, cv2
from tools.img_deal_tool import ImageTool



from tools.get_staff_detail_info import Prestaff, GetStaffZone_Loc
from unet.unet import Unet
import Latex_ocr_pre as LatexOmrModel
from PIL import Image
from tools.enhance_tools import Cv2Pil, Pil2Cv2
from tools.convert2ly import Label_restore
from tools.structue import ResStructure




# ------------是否展示 staff 定位 效果图---------------
SHOW_STAFF_LOC_EFFECT_FLAG = False
# ------------是否展示 staff 内部各个部件 分割效果图-----
SHOW_DETAIL_STAFF_FLAG = False
# ------------是否展示 staff 中每一小节的 识别结果 ------
SHOW_BAR_REC_FLAG = False



collect_bar_img_dir = r'bar_cut_img_dir_batch2'
# if os.path.exists(collect_bar_img_dir):
#     shutil.rmtree(collect_bar_img_dir)
# os.mkdir(collect_bar_img_dir)

has_dealed_img = []
for i in os.listdir(collect_bar_img_dir):
    if i.endswith('.jpg'):
        real_name, _ = i.split('_')
        mother_name = real_name + '.jpg'
        if mother_name not in has_dealed_img:
                has_dealed_img.append(mother_name)
print(f'has dealed img count: {len(has_dealed_img)}')
print(f'has_dealed_img:{has_dealed_img}')







class MusicalNoteRec:
    """
     音乐简谱的识别
    """

    def __init__(self,staff_zone_cut_path = r'./staff_whole_seg_weight/best_epoch_weights.pth',\
                 staff_detail_info_model_path = r'./staff_element_seg_weight/best_epoch_weights.pth',\
                 latex_weight_path = r'./latex_weight'\
                 ):
        # staff 定位模型
        self.staff_locer = GetStaffZone_Loc(Model=Unet(model_path=staff_zone_cut_path, num_classes=2, input_shape=[512, 512]))
        # staff 各个元素分割模型（现在用到其小节线位置的确定）
        self.locor = Prestaff(Model=Unet(model_path=staff_detail_info_model_path, num_classes=18))
        # 对每一小节识别模型
        self.latex_model = LatexOmrModel.Model_init(conf_path=latex_weight_path)
        self.label2ly = Label_restore()
        self.count = 0

    def predict(self, img_path):
        img_name, img_format = os.path.splitext(os.path.basename(img_path))

        pil_img = Image.open(img_path)
        cv_img = Pil2Cv2(pil_img)
        staff_zones_l, seg_img = self.staff_locer.pre(pil_img=pil_img)

        cv_seg_img = Pil2Cv2(seg_img)
        staff_zones_l = sorted(staff_zones_l, key=lambda x: x[1])

        if SHOW_STAFF_LOC_EFFECT_FLAG:
            for index, staff_zone in enumerate(staff_zones_l):
                img_name,_ = os.path.splitext(img_path)
                x0, y0, x1, y1 = staff_zone
                cv2.rectangle(cv_seg_img, (x0, y0), (x1, y1), (0, 0, 255), 2)
            pil_seg_img = Cv2Pil(cv_seg_img)
            pil_seg_img.show(img_name)
            # cv2.imshow(img_name, cv_seg_img)

        # --------------- 为了确定音乐演奏的先后循序，所以分割staff的前后循序是重要的  ---------------------

        for index, staff_zone in enumerate(staff_zones_l):
            x0, y0, x1, y1 = staff_zone
            cv_staff_zone_cut = cv_img[y0:y1, x0:x1, :]
            cv2.rectangle(cv_seg_img, (x0, y0), (x1, y1), (0, 0, 255), 2)
            pil_staff_zone_cut = Cv2Pil(cv_staff_zone_cut)
            staff_w = pil_staff_zone_cut.width
            # bar_lines_corrd_x_l  小节线的 x 坐标值 列表
            cv_detail_staff_seg_img, _, zone_txt, bar_lines_corrd_x_l, h_limt, beat_zone = self.locor.pre(pil_img=pil_staff_zone_cut)
            if beat_zone != []:
                cv_staff_zone_cut[beat_zone[1]:beat_zone[3],beat_zone[0]:beat_zone[2],:] = 255
            ########### 临时补丁 #############
            if cv_detail_staff_seg_img is None:
                continue

            ###########################
            bar_lines_corrd_x_l.insert(0, 0)
            bar_lines_corrd_x_l.append(staff_w)
            for bar_index, lr_range in enumerate(zip(bar_lines_corrd_x_l[:-1], bar_lines_corrd_x_l[1:])):
                begin, end = lr_range
                print(f'bar-img-len:{end-begin}')
                if end - begin < 20:
                    continue
                bar_img = cv_staff_zone_cut[h_limt[0]:h_limt[1], begin:end, :]
                try:
                     pil_bar_img = Cv2Pil(bar_img)
                except:
                    print(f'find an err........')
                print(f'='*10)
                print(f'img_cut_shape:{bar_img.shape}')
                ####  整理后的图像 高度: 32  宽度> 10

                bar_img_h, bar_img_w = bar_img.shape[:2]
                want_img_w, want_img_h = 128, 64
                if bar_img_w < want_img_w:
                    left = (want_img_w - bar_img_w) // 2
                    right = want_img_w - left - bar_img_w
                    bar_img = cv2.copyMakeBorder(bar_img, 0, 0, left, right, cv2.BORDER_CONSTANT,
                                                    value=(255, 255, 255))  # 给图像加白边

                # text = LatexOmrModel.predict(self.latex_model, bar_img)  # 常规预测
                text, note_bbox = LatexOmrModel.predict2(self.latex_model, bar_img)   #
                # add a patch
                if len(self.label2ly.find_num_index(text)) == 0:
                    continue

                print(f'text:{text}')
                print(f'note_bbox:{note_bbox}')

                findal_res = ResStructure.structing(text,note_bbox)
                print(f'findal_res:{findal_res}')
                # TODO: 处理
                # detail_bar_img_cut_path = os.path.join(collect_bar_img_dir,"%s_%s%s"%(img_name,bar_index,img_format))
                # pil_bar_img.save(detail_bar_img_cut_path)
                if SHOW_BAR_REC_FLAG:
                    bar_img_h, bar_img_w = bar_img.shape[:2]
                    bj_img = ImageTool.gen_img(bar_img_h*2, bar_img_w*5)
                    bj_img[0:bar_img_h,0:bar_img_w,:] = bar_img
                    print(f'text:{text}')
                    cv2.putText(bj_img,text,(bar_img_w, bar_img_h+2),cv2.FONT_HERSHEY_SIMPLEX,0.4,color=(0,0,255))
                    cv2.imshow('',bj_img)
                    cv2.waitKey()

                self.count += 1
                print(f'self.count:{self.count}')

                #ly_label = self.label2ly.convert(text.replace(" ",""))  # 获取 ly 格式的 标签（这里指的是预测结果）
                # cv2.imshow('', bar_img)
                # cv2.waitKey()

            # print(f'zone_txt:{zone_txt}')
            if SHOW_DETAIL_STAFF_FLAG:
                cv2.imshow(f'detail_staff_seg_{index}', cv_detail_staff_seg_img)



        if SHOW_DETAIL_STAFF_FLAG or SHOW_STAFF_LOC_EFFECT_FLAG:
            cv2.waitKey()




if __name__ == '__main__':
    OMR = MusicalNoteRec()
    # jianpu_whole_path = r'D:\my_projects\find\乐谱\tools\svgexport-master\svg2img_batch_2_nocolor'
    jianpu_whole_path = r'D:\my_projects\find\乐谱\tools\svgexport-master\svg2img_batch_2_nocolor'
    support_img_format = ['.jpg','.png']
    for i in os.listdir(jianpu_whole_path):
        _, img_format = os.path.splitext(i)
        if img_format in support_img_format:
            # if i in has_dealed_img:
            #     print(f'{i} has dealed over.......')
            #     continue
            detail_path = os.path.join(jianpu_whole_path,i)

            rec = OMR.predict(detail_path)
            print(f'rec:{rec}')

