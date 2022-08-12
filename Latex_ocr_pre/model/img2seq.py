import numpy as np
# import tensorflow as tf
import tensorflow.compat.v1 as tf
tf.disable_eager_execution()

import Latex_ocr_pre.model.components.attention_mechanism
from Latex_ocr_pre.model.base import BaseModel
from Latex_ocr_pre.model.decoder import Decoder
from Latex_ocr_pre.model.encoder import Encoder
from Latex_ocr_pre.model.evaluation.text import truncate_end

from Latex_ocr_pre.model.utils.image import pad_batch_images
from Latex_ocr_pre.model.utils.text import pad_batch_formulas


class Img2SeqModel(BaseModel):
    """Specialized class for Img2Seq Model"""

    def __init__(self, config, dir_output, vocab):
        """
        Args:
            config: Config instance defining hyperparams
            vocab: Vocab instance defining useful vocab objects like tok_to_id
        """
        super(Img2SeqModel, self).__init__(config, dir_output)
        Latex_ocr_pre.model.components.attention_mechanism.ctx_vector = []
        self._vocab = vocab


    def build_pred(self):
        # self.logger.info("Building model...")
        self.build_base_component()
        self.init_session()
        # self.logger.info("- done.")

    def build_base_component(self):
        # hyper params
        self.lr = tf.placeholder(tf.float32, shape=(), name='lr')  # learning rate
        self.dropout = tf.placeholder(tf.float32, shape=(),   name='dropout')

        # input of the graph
        self.img = tf.placeholder(tf.uint8, shape=(None, None, None, 1),  name='img')  # (N, H, W, C)，这里C=1，因为是灰度图
        self.formula = tf.placeholder(tf.int32, shape=(None, None),  name='formula')  # (N, formula_tokens)
        self.formula_length = tf.placeholder(tf.int32, shape=(None, ),   name='formula_length')  # (N, 1)

        # self.pred_train, self.pred_test
        # tensorflow 只有静态计算图，只好同时把 train 和 test 部分的计算图都建了
        self.encoder = Encoder(self._config)
        self.decoder = Decoder(self._config, self._vocab.n_tok, self._vocab.id_end)
        encoded_img = self.encoder(self.img, self.dropout)
        train, test = self.decoder(encoded_img, self.formula, self.dropout)
        self.pred_train = train
        self.pred_test = test

        # self.loss
        losses = tf.nn.sparse_softmax_cross_entropy_with_logits(logits=self.pred_train, labels=self.formula)
        mask = tf.sequence_mask(self.formula_length)
        losses = tf.boolean_mask(losses, mask)
        self.loss = tf.reduce_mean(losses)

        # to compute perplexity for test
        self.ce_words = tf.reduce_sum(losses)  # sum of CE for each word
        self.n_words = tf.reduce_sum(self.formula_length)  # number of words


    def _get_feed_dict(self, img, formula=None, lr=None, dropout=1):
        """Returns a dict 网络的输入"""
        img = pad_batch_images(img)

        fd = {
            self.img: img,
            self.dropout: dropout,
        }

        if formula is not None:
            formula, formula_length = pad_batch_formulas(formula, self._vocab.id_pad, self._vocab.id_end)
            # print img.shape, formula.shape
            fd[self.formula] = formula
            fd[self.formula_length] = formula_length
        if lr is not None:
            fd[self.lr] = lr

        return fd



    def predict_batch(self, images):
        if self._config.decoding == "greedy":
            hyps = [[]]
        elif self._config.decoding == "beam_search":
            hyps = [[] for i in range(self._config.beam_size)]

        fd = self._get_feed_dict(images, dropout=1)
        ids_eval, = self.sess.run([self.pred_test.ids], feed_dict=fd)

        if self._config.decoding == "greedy":
            ids_eval = np.expand_dims(ids_eval, axis=1)
        elif self._config.decoding == "beam_search":
            ids_eval = np.transpose(ids_eval, [0, 2, 1])

        for preds in ids_eval:
            for i, pred in enumerate(preds):
                p = truncate_end(pred, self._vocab.id_end)
                p = " ".join([self._vocab.id_to_tok[idx] for idx in p])
                hyps[i].append(p)

        return hyps

    def predict(self, img):
        preds = self.predict_batch([img])
        preds_ = []
        # extract only one element (no batch)
        for hyp in preds:
            preds_.append(hyp[0])

        return preds_
