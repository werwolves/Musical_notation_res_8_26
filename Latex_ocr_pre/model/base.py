import os
import time

# import tensorflow as tf
import tensorflow.compat.v1 as tf
from .utils.general import init_dir, get_logger
import logging


class BaseModel(object):
    """Generic class for tf models"""

    def __init__(self, config, dir_output):
        """Defines self._config

        Args:
            config: (Config instance) class with hyper parameters, vocab and embeddings

        """
        self._config = config
        self._dir_output = dir_output
        init_dir(self._dir_output)
        # self.logger = get_logger(self._dir_output + "model.log")
        # config.show(fun = self.logger.info)
        tf.reset_default_graph()  # save guard if previous model was defined

    def build_pred(self, config=None):
        """Similar to build_train but no need to define train_op"""
        raise NotImplementedError

    def init_session(self):
        """Defines self.sess, self.saver and initialize the variables"""
        # self.sess = tf.Session()  # config=tf.ConfigProto(log_device_placement=True))
        
        gpu_options = tf.GPUOptions(allow_growth=True)
        self.sess = tf.Session(config=tf.ConfigProto(gpu_options=gpu_options))
        
        self.sess.run(tf.global_variables_initializer())
        self.saver = tf.train.Saver(max_to_keep=1)
        #dir_model = self._dir_output + "model_weights\\"
        #dir_model = self._dir_output + "model_weights"
        dir_model = os.path.join(self._dir_output , "model_weights")
        init_dir(dir_model)
        self.ckeck_point = tf.train.latest_checkpoint(dir_model)
        # print("checkpoint", self.ckeck_point)
        self.startepoch = 0
        if self.ckeck_point != None:
            self.saver.restore(self.sess, self.ckeck_point)
            #idx = self.ckeck_point.find("-")

            _, file_name = os.path.split(self.ckeck_point)
            idx = file_name.find("-") 

            # self.startepoch = int(self.ckeck_point[idx+1:])

            self.startepoch = int(file_name[idx+1:])
            logging.info('!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!! find a checkpoint, load epoch: %s', self.startepoch)
        else:
            logging.error('cannot find a checkpoint in Latex_ocr_pre')
            # print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!! find a checkpoint, load epoch ", self.startepoch)

    def restore_session(self, dir_model):
        """Reload weights into session

        Args:
            sess: tf.Session()
            dir_model: dir with weights

        """
        # self.logger.info("Reloading the latest trained model...")
        self.saver.restore(self.sess, dir_model)



    def close_session(self):
        """Closes the session"""
        self.sess.close()