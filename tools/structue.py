from tools.convert2ly import Label_restore
from operator import methodcaller
import collections
import time

Lr = Label_restore()


class ResStructure:
    """ 把 识别出来音乐小节内容 结构化 """

    @staticmethod
    def id(arg,loc=None):
        """ 一个单音符的全部内容 """
        return time.time()

    @staticmethod
    def division(arg,loc=None):
        """ 一个单音符的全部内容 """
        # [(key1,val1),(key2,val2),...]
        div_ = [("---","全音符"),("--","符点半音符"),("-","半音符"),("h","六十四分"),("d","三十二分"),("s","十六分"),("q","八分")]
        sym2mean = collections.OrderedDict(div_)
        for i in sym2mean:
            if i in arg:
                return sym2mean[i]
        return "四分"

    @staticmethod
    def dots(arg,loc=None):
        """
            arg: 一个单音符的全部内容
            return : 是否有附点 （☞的是音符左边的点，表示时值增 其修饰音符 的 1/2）
        """
        if '.' in arg:
            return True
        return False

    @staticmethod
    def note(arg,loc=None):
        """ arg: 一个单音符的全部内容 """
        num_index_l = Lr.find_num_index(arg)

        assert len(num_index_l) == 1
        # if len(num_index_l) != 1:
        #     print('=-'*10)
        #     print(arg)
        raw_note_val = int(num_index_l[0])

        pitch_val = [("''",14),("'",7),(",,",-14),(",",-7)]
        sym2val = collections.OrderedDict(pitch_val) # 音高符号 与 对应的值
        for i in sym2val:
            if i in arg:
                return raw_note_val - 1 + sym2val[i]
        return raw_note_val - 1


    @staticmethod
    def alter(arg,loc=None):
        """ 一个单音符的全部内容 """
        # TODO：符号对应的值还要进一步确认
        alter_val = [("bb", -2), ("b", -1), ("##", 2), ("#", 1)]
        sym2val = collections.OrderedDict(alter_val)  # 升降符号 与 对应的值
        for i in sym2val:
            if i in arg:
                return sym2val[i]
        return 0  # 当没有升降 符号时



    @staticmethod
    def coord(arg,loc=None):
        """ 一个单音符的全部内容 """
        return loc

    @staticmethod
    def get_detail_info(note_whole_str,loc):
        """
        note_whole_str: 表示围绕着一个音符的全部信息。 eg: "q6'", "#4’‘"
        """
        re_dict = {}
        want_infoes_l = ["id","division","dots","note","alter","coord"]
        for index,want_info in enumerate(want_infoes_l):
            re_val = methodcaller(want_info,note_whole_str,loc)(ResStructure)
            re_dict[want_info] = re_val
        return re_dict



    @staticmethod
    def structing(rec_str, bbox=None):
        """ 使结构化"""
        rec_str = rec_str.replace(' ', '')
        predict_label = rec_str.replace(" ", "")
        res = Lr.convert(predict_label)

        res_ls = res.split(' ')
        this_bar_all_content_l = []                                 # 获取一个小节的全部内容
        for res_, loc_ in zip(res_ls, bbox):
            # print('='*10)
            # print(f'res_:{res_}')
            # print(f'loc_:{loc_}')
            a_note_content = ResStructure.get_detail_info(res_,loc_)     # 获取 小节中 一个音符的 内容
            this_bar_all_content_l.append(a_note_content)
        return this_bar_all_content_l


if __name__ == '__main__':
    rec_con, bbox = "2 2 ^ { . }", [[1, 2, 3, 4], [5, 6, 7, 8]]
    res = ResStructure.structing(rec_con, bbox)
    print(f'==res:{res}')