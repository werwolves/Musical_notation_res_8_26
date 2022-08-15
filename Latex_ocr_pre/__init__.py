import os
import cv2
import logging
import numpy as np
from PIL import Image
import PIL.Image as PILImage
import tensorflow.compat.v1 as tf

from Latex_ocr_pre.model.img2seq import Img2SeqModel
from Latex_ocr_pre.model.utils.general import Config
from Latex_ocr_pre.model.utils.text import Vocab
from Latex_ocr_pre.model.utils.image import greyscale
import Latex_ocr_pre.model as latex_model


# new add
import Latex_ocr_pre.model.components.attention_mechanism as attention_mech

def clear_global_attention_slice_stack():
    '''
    这是 attention 的全局变量
    务必在调用 img2SeqModel.predict() 之前把 attention slices 栈清空
    不然每预测一次，各自不同公式的 attention slices 会堆在一起
    '''
    latex_model.components.attention_mechanism.need_to_export = True
    latex_model.components.attention_mechanism.ctx_vector = []


def readImageAndShape(cv_img):
    img = greyscale(cv_img)
    img_w, img_h = cv_img.shape[1], cv_img.shape[0]
    return img, img_w, img_h

def getWH(img_w, img_h):
    '''
    模仿卷积层 encoder 缩放
    '''
    img_w, img_h = np.ceil(img_w / 2), np.ceil(img_h / 2)
    img_w, img_h = np.ceil(img_w / 2), np.ceil(img_h / 2)
    img_w, img_h = np.ceil(img_w / 2), np.ceil(img_h / 2)
    img_w, img_h = np.ceil(img_w - 2), np.ceil(img_h - 2)
    return int(img_w), int(img_h)


def getOutArray(attentionVector, att_w, att_h):
    '''
    将 attentionVector 重新构建为宽 att_w, 高 att_h 的图片矩阵
    '''
    att = sorted(list(enumerate(attentionVector[0].flatten())),
                 key=lambda tup: tup[1],
                 reverse=True)  # attention 按权重从大到小递减排序
    idxs, att = zip(*att)

    positions = idxs[:]

    # 把扁平化的一维的 attention slice 重整成二维的图片矩阵，像素颜色值范围 [0, 255]
    outarray = np.ones((att_h, att_w)) * 255.

    for i in range(len(positions)):
        pos = positions[i]
        loc_x = int(pos / att_w)
        loc_y = int(pos % att_w)
        att_pos = att[i]
        outarray[loc_x, loc_y] = (1 - att_pos) * 255.
        # (1 - att_pos) * 255. 而不是直接 att_pos * 255
        # 因为颜色值越小越暗，而权重需要越大越暗

    return outarray

def Pil2Cv2(pil_img,is_gray=False):
    if not is_gray:
        cv_img = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
    else:
        cv_img = np.asarray(pil_img)
    return cv_img

def getBoundingbox(pil_img):
    cv_img = Pil2Cv2(pil_img)
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    ret, thresh1 = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU | cv2.THRESH_BINARY_INV)
    rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))
    dilation = cv2.dilate(thresh1, rect_kernel, iterations=1)
    contours, hierarchy = cv2.findContours(dilation, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    # im2 = cv_img.copy()
    get_box_by_cv2 = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        get_box_by_cv2.append((x, y, x + w, y + h))
        # cv2.rectangle(im2, (x, y), (x + w, y + h), (0, 255, 0), 2)
    return get_box_by_cv2[0]

def vis_attention_slices(cv_img, hyps):
    img, img_w, img_h = readImageAndShape(cv_img)
    att_w, att_h = getWH(img_w, img_h)
    LaTeX_symbols = hyps[0].split(" ")
    LaTeX_symbols_count = len(LaTeX_symbols)

    # for i in range(len(model.components.attention_mechanism.ctx_vector)):
    re_bounding_boxes = []
    for i in range(LaTeX_symbols_count): # 暂时先这样
        if LaTeX_symbols[i] in ['1','2','3','4','5','6','7']:
            attentionVector = model.components.attention_mechanism.ctx_vector[i]
            outarray = getOutArray(attentionVector, att_w, att_h)
            out_image = PILImage.fromarray(outarray).resize((img_w, img_h), PILImage.NEAREST)
            pil_rgb_mode_img = out_image.convert('RGB')
            boxes_l = getBoundingbox(pil_rgb_mode_img)
            re_bounding_boxes.append(boxes_l)
    return re_bounding_boxes



class ImageTools:
    
    @staticmethod
    def resize_by_height(im, h):
        '''
        根据高度拉伸图像
        :param im:
        :param h:
        :return:
        '''
        im_h, im_w = im.shape[:2]
        if im_h != h:
            new_w = int(1.0 * h / im_h * im_w)
            return ImageTools.resize_im(im, (h, new_w), interp='bicubic')
            # return cv2.resize(im, (new_w, h))
        return im

    @staticmethod
    def resize_im(im, size, interp='bicubic'):
        methods = ['nearest', 'lanczos', 'bilinear', 'bicubic', 'cubic']
        return np.array(Image.fromarray(im).resize((size[1], size[0]), resample=methods.index(interp)))


tool = ImageTools()

def Model_init(model_device,conf_path=None):

    with tf.device('/%s'%model_device):
        logging.info('conf_path: %s',conf_path)
        logging.info('model_device: %s', model_device)

        config_vocab = Config(os.path.join(conf_path , "vocab.json") )
        config_model = Config(os.path.join(conf_path , "model.json") )

        vocab_set_path = os.path.join(conf_path, 'vocab.txt')

        vocab = Vocab(config_vocab,vocab_set_path)

        model = Img2SeqModel(config_model, conf_path, vocab)
        model.build_pred()

        return model

def predict(model, img):
    if False:
        img_h, img_w, _ = img.shape
        want_h = 32
        ##############################################
        new_cv_img = tool.resize_by_height(img, want_h)
        # print(f'new_img_shape:{new_cv_img.shape}')
        new_h, new_w = new_cv_img.shape[:2]
        ####  整理后的图像 高度: 32  宽度> 10
        if new_w < 10:
            want_img_w = 10
            left = (want_img_w - new_w) // 2
            right = want_img_w - left - new_w
            new_cv_img = cv2.copyMakeBorder(new_cv_img, 0, 0, left, right, cv2.BORDER_CONSTANT,
                                        value=(255, 255, 255))  # 给图像加白边
        ##############################################
        img = greyscale(new_cv_img)
    else:
        img = greyscale(img)
    hyps = model.predict(img)
    pre_val = hyps[0]
    return pre_val

def predict2(img2SeqModel,cv_img):
    """
    把模型的注意力图打印出来
    """
    raw_img = cv_img.copy()
    clear_global_attention_slice_stack()
    img, img_w, img_h = readImageAndShape(cv_img)
    hyps = img2SeqModel.predict(img)
    bounding_box_l = vis_attention_slices(raw_img,hyps)

    for box in bounding_box_l:
        x0,y0,x1,y1 = box
        x_shift = int((x1 - x0) * 0.3)
        cv2.rectangle(raw_img, (x0+x_shift, y0), (x1+x_shift, y1), (0, 255, 0), 2)
    # print('hyps======',hyps[0])
    # cv2.imshow('attention_map_test',raw_img)
    # cv2.waitKey()
    return hyps[0], bounding_box_l









