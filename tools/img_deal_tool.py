
import numpy as np
from PIL import Image

class ImageTool:

    @staticmethod
    def gen_img(img_h,img_w,color=(0,255,255)):
        new_img = np.ones(shape=(img_h,img_w,3),dtype=np.uint8)
        new_img[:,:,0] = color[0]
        new_img[:,:,1] = color[1]
        new_img[:,:,2] = color[2]
        return new_img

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
            return ImageTool.resize_im(im, (h, new_w), interp='bicubic')
            # return cv2.resize(im, (new_w, h))
        return im

    @staticmethod
    def resize_im(im, size, interp='bicubic'):
        methods = ['nearest', 'lanczos', 'bilinear', 'bicubic', 'cubic']
        return np.array(Image.fromarray(im).resize((size[1], size[0]), resample=methods.index(interp)))