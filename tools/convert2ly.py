import os

max_border_val = 5000


class Label_restore:
    """
    该类功能： 标签的还原
    <<5>><<5>><#3>3^{.}  =====> s 5 s 5 q # 3 3 '
    """

    def is_number(self, s):
        try:
            float(s)
            return True
        except ValueError:
            pass
        return False

    def find_num_index(self, predict_label):
        """
        :param predict_label:  就是自定义的标签
        :return:
        """
        num_index_l = []
        for index, i in enumerate(predict_label):
            if self.is_number(i):
                num_index_l.append(index)
        return num_index_l

    def search_num_activate_Zone(self, predict_label):
        """
        找到每个数字的模糊边界, 特别说明, 第一个数字元素的边界是 ["左边界",“右边界”), 其余都是 （“左边界”,“右边界”]
        :param num_index_l:
        :return: {"num_index_1":["左边界","右边界"],"num_index_2":["左边界","右边界"]}
        """
        num_index_l = self.find_num_index(predict_label)
        raw_num_index_l = num_index_l.copy()

        num_index_l.append(max_border_val)
        tot_index = []

        if num_index_l[0] != 0:
            num_index_l.insert(0, 0)
            odd_index = [i for i in num_index_l[::2]]  # 奇数位索引
            even_index = [i for i in num_index_l[1::2]]  # 偶数位索引

        else:
            tot_index_reserved_zero_index = [num_index_l[0], num_index_l[1]]
            # tot_index.append([num_index_l[0],num_index_l[1]])  # 特殊的存在
            even_index = [i for i in num_index_l[1::2]]
            odd_index = [i for i in num_index_l[::2]]

        for start, end in zip(odd_index[:-1], odd_index[1:]):
            tot_index.append([start, end])
        for start, end in zip(even_index[:-1], even_index[1:]):
            tot_index.append([start, end])
        tot_index = sorted(tot_index, key=lambda x: x[0])

        if raw_num_index_l[0] == 0:  # 该情况下, 从 索引为0 的地方 出发的有2条路径， 所以需要特殊处理
            tot_index.insert(0, tot_index_reserved_zero_index)

        assert len(raw_num_index_l) == len(tot_index)

        re_new_dict = {}
        for key, val in zip(raw_num_index_l, tot_index):
            re_new_dict[key] = val

        return re_new_dict

    def left_and_right_scan(self, predict_label, scan_zone, num_index, is_left_open_right_close=False):
        """
        :param predict_label:  原始的没有空格的标签
        :scan_zone: 粗略的范围   ["左边界","右边界"]
        :num_index: 该区域内的数字索引
        :is_left_open_right_close: 是否是左开右闭
        :return: 精准的边界范围 ["左边界","右边界"]
        """
        makesure_left_border_symbol = [".", "}", ">",'0','1','2','3','4','5','6','7']  # TODO: 后续左边界还要在继续补充。。。。
        makesure_right_border_symbol = ["<",'0','1','2','3','4','5','6','7']  # TODO: 后续右边界还要在继续补充。。。。
        scan_zone_left, scan_zone_right = scan_zone
        if is_left_open_right_close:  # 这种情况下已经不必要向左看了
            pass
            # assert scan_zone_left == num_index
        else:
            # 向左看看
            for index, ele in enumerate(predict_label[scan_zone_left:num_index][::-1]):
                if ele in makesure_left_border_symbol:
                    scan_zone_left = num_index - index
                    break
        # 向右看看
        for index, ele in enumerate(predict_label[num_index + 1:scan_zone_right]):
            if ele in makesure_right_border_symbol:
                scan_zone_right = num_index + index + 1
                break

        return [scan_zone_left,scan_zone_right]

    def search_num_precise_border(self, predict_label):
        """
        :param predict_label:  原始的没有空格的标签
        :return: {"num_index_1":["左边界","右边界"],"num_index_2":["左边界","右边界"]}
        """
        precise_border_dict = {}
        num_border_dict = self.search_num_activate_Zone(predict_label)
        # ---------处理 num_border_dict--------------
        for index, key in enumerate(list(num_border_dict.keys())):
            if key == 8:
                print(f'key:{key}')
            if index == 0:
                # 第一个数字 空间 是要 做 左闭右开的
                fix_precise_zone = self.left_and_right_scan(predict_label, num_border_dict[key], key, True)
            else:
                fix_precise_zone = self.left_and_right_scan(predict_label, num_border_dict[key], key, False)
            precise_border_dict[key] = fix_precise_zone
        # ------------------------------------------
        return precise_border_dict

    def trans_num_correspond_full_info(self, num_full_info):
        """
        把 一个 完整的 音符内容 转换 出来  , 难道要穷举所有的情况
        :param num_full_info: <5>
        :return:               q5
        """
        # num_full_info = num_full_info.replace("_{.}",",")
        # num_full_info = num_full_info.replace("_{..}", ",,")
        # num_full_info = num_full_info.replace("^{.}", "'")
        # num_full_info = num_full_info.replace("^{..}", "''")

        add_str = ''
        if num_full_info.count('<') == 1:
            add_str = 'q'
        elif num_full_info.count('<') == 2:
            add_str = 's'

        note_num = None
        for index, i in enumerate(num_full_info):
            if self.is_number(i):
                note_num = i
                if index == 0:
                    num_full_info = add_str + num_full_info
                else:
                    num_full_info = num_full_info[:index] + add_str + num_full_info[index:]
                break

        num_full_info = num_full_info.replace("_{.}",",")
        num_full_info = num_full_info.replace("_{..}", ",,")
        num_full_info = num_full_info.replace("^{.}", "'")
        num_full_info = num_full_info.replace("^{..}", "''")


        num_full_info = num_full_info.replace("<","")
        num_full_info = num_full_info.replace(">", "")


        if note_num is None:
            raise ValueError


        return num_full_info

    def convert(self, predict_label):
        # num_index_l = self.find_num_index(predict_label)
        # num_border_dict = self.search_num_activate_Zone(num_index_l)
        # --------- 精确边界位置
        num_correspond_full_infoes = self.search_num_precise_border(predict_label)

        final_whole_info = ""
        for start, end in list(num_correspond_full_infoes.values()):
            tmp_part_info = self.trans_num_correspond_full_info(predict_label[start:end])
            final_whole_info += tmp_part_info
            final_whole_info += ' '
        return final_whole_info


if __name__ == '__main__':
    predict_label = r'<5><5><#3>3^{.}'
    predict_label = "< < 7 ^ { . } > > < < 1 > > < 1 > 1"
    # predict_label = "< 4 ^ { . } > 4 ^ { . . } ."
    # predict_label = "2 2 ^ { . }"   # 这个样本有 bug
    # predict_label = "2 2 1 4"
    predict_label = predict_label.replace(" ","")

    Lr = Label_restore()
    res = Lr.convert(predict_label)



    print(f'res:{res}')
    # print('='*10)
    # print(f'predict_label:{predict_label}')
    # for start, end in list(res.values()):
    #     print(f'cut_string:{predict_label[start:end]}')



