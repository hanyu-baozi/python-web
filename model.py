import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import numpy as np

# CNN模型 (SVHN)
# - 网络结构 : 8层卷积层 + 2层全连接层
# - 输出 :
#   - length_logits : 预测数字长度 (1-6)
#   - digits_logits : 预测5个独立数字 (每个0-9，10表示空白)
#                   RNN模型 (音频)
# - 音频处理流程 : 加载音频 → MFCC特征提取 → 模型预测
# - 输出 : 数字0-9及其置信度            
class Model(object):

    @staticmethod
    def inference(x, drop_rate):
        # 使用 TensorFlow 1.x 风格的 API，确保兼容性
        with tf.variable_scope('hidden1'):
            conv = tf.layers.conv2d(x, filters=48, kernel_size=[5, 5], padding='same')
            norm = tf.layers.batch_normalization(conv)
            activation = tf.nn.relu(norm)
            pool = tf.layers.max_pooling2d(activation, pool_size=[2, 2], strides=2, padding='same')
            dropout = tf.layers.dropout(pool, rate=drop_rate)
            hidden1 = dropout

        with tf.variable_scope('hidden2'):
            conv = tf.layers.conv2d(hidden1, filters=64, kernel_size=[5, 5], padding='same')
            norm = tf.layers.batch_normalization(conv)
            activation = tf.nn.relu(norm)
            pool = tf.layers.max_pooling2d(activation, pool_size=[2, 2], strides=1, padding='same')
            dropout = tf.layers.dropout(pool, rate=drop_rate)
            hidden2 = dropout

        with tf.variable_scope('hidden3'):
            conv = tf.layers.conv2d(hidden2, filters=128, kernel_size=[5, 5], padding='same')
            norm = tf.layers.batch_normalization(conv)
            activation = tf.nn.relu(norm)
            pool = tf.layers.max_pooling2d(activation, pool_size=[2, 2], strides=2, padding='same')
            dropout = tf.layers.dropout(pool, rate=drop_rate)
            hidden3 = dropout

        with tf.variable_scope('hidden4'):
            conv = tf.layers.conv2d(hidden3, filters=160, kernel_size=[5, 5], padding='same')
            norm = tf.layers.batch_normalization(conv)
            activation = tf.nn.relu(norm)
            pool = tf.layers.max_pooling2d(activation, pool_size=[2, 2], strides=1, padding='same')
            dropout = tf.layers.dropout(pool, rate=drop_rate)
            hidden4 = dropout

        with tf.variable_scope('hidden5'):
            conv = tf.layers.conv2d(hidden4, filters=192, kernel_size=[5, 5], padding='same')
            norm = tf.layers.batch_normalization(conv)
            activation = tf.nn.relu(norm)
            pool = tf.layers.max_pooling2d(activation, pool_size=[2, 2], strides=2, padding='same')
            dropout = tf.layers.dropout(pool, rate=drop_rate)
            hidden5 = dropout

        with tf.variable_scope('hidden6'):
            conv = tf.layers.conv2d(hidden5, filters=192, kernel_size=[5, 5], padding='same')
            norm = tf.layers.batch_normalization(conv)
            activation = tf.nn.relu(norm)
            pool = tf.layers.max_pooling2d(activation, pool_size=[2, 2], strides=1, padding='same')
            dropout = tf.layers.dropout(pool, rate=drop_rate)
            hidden6 = dropout

        with tf.variable_scope('hidden7'):
            conv = tf.layers.conv2d(hidden6, filters=192, kernel_size=[5, 5], padding='same')
            norm = tf.layers.batch_normalization(conv)
            activation = tf.nn.relu(norm)
            pool = tf.layers.max_pooling2d(activation, pool_size=[2, 2], strides=2, padding='same')
            dropout = tf.layers.dropout(pool, rate=drop_rate)
            hidden7 = dropout

        with tf.variable_scope('hidden8'):
            conv = tf.layers.conv2d(hidden7, filters=192, kernel_size=[5, 5], padding='same')
            norm = tf.layers.batch_normalization(conv)
            activation = tf.nn.relu(norm)
            pool = tf.layers.max_pooling2d(activation, pool_size=[2, 2], strides=1, padding='same')
            dropout = tf.layers.dropout(pool, rate=drop_rate)
            hidden8 = dropout

        # 恢复原始Reshape操作，与checkpoint匹配
        # 原始模型设计时使用的是4*4*192=3072个特征
        flatten = tf.reshape(hidden8, [-1, 4 * 4 * 192])

        with tf.variable_scope('hidden9'):
            dense = tf.layers.dense(flatten, units=3072, activation=tf.nn.relu)
            hidden9 = dense

        with tf.variable_scope('hidden10'):
            dense = tf.layers.dense(hidden9, units=3072, activation=tf.nn.relu)
            hidden10 = dense

        with tf.variable_scope('digit_length'):
            dense = tf.layers.dense(hidden10, units=7)
            length = dense

        with tf.variable_scope('digit1'):
            dense = tf.layers.dense(hidden10, units=11)
            digit1 = dense

        with tf.variable_scope('digit2'):
            dense = tf.layers.dense(hidden10, units=11)
            digit2 = dense

        with tf.variable_scope('digit3'):
            dense = tf.layers.dense(hidden10, units=11)
            digit3 = dense

        with tf.variable_scope('digit4'):
            dense = tf.layers.dense(hidden10, units=11)
            digit4 = dense

        with tf.variable_scope('digit5'):
            dense = tf.layers.dense(hidden10, units=11)
            digit5 = dense

        digits_logits = tf.stack([digit1, digit2, digit3, digit4, digit5], axis=1)
        return length, digits_logits

    @staticmethod
    def loss(length_logits, digits_logits, length_labels, digits_labels):
        # 使用 TensorFlow 1.x 风格的损失函数
        length_loss = tf.losses.sparse_softmax_cross_entropy(labels=length_labels, logits=length_logits)
        
        digit_losses = []
        for i in range(5):
            digit_loss = tf.losses.sparse_softmax_cross_entropy(labels=digits_labels[:, i], logits=digits_logits[:, i, :])
            digit_losses.append(digit_loss)
        
        total_loss = length_loss + tf.reduce_sum(digit_losses)
        return total_loss
    
    @staticmethod
    def create_keras_model(input_shape=(54, 54, 3)):
        #创建Keras模型包装器，用于保存为h5格式
        import tensorflow.compat.v1 as tf
        import tensorflow.keras as keras
        from tensorflow.keras import layers
        
        # 直接在当前图中创建模型，避免图上下文问题
        # 创建输入张量
        inputs = keras.Input(shape=input_shape)
        
        # 直接使用Keras层构建模型，避免使用legacy tf.layers.*
        x = tf.cast(inputs, tf.float32)
        
        # hidden1 - 输入: (32,32,3) -> 输出: (16,16,48)
        x = layers.Conv2D(48, (5, 5), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D(pool_size=(2, 2), strides=2, padding='same')(x)
        x = layers.Dropout(0.0)(x)
        
        # hidden2 - 输出: (16,16,64)  (步长1，保持尺寸)
        x = layers.Conv2D(64, (5, 5), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D(pool_size=(2, 2), strides=1, padding='same')(x)
        x = layers.Dropout(0.0)(x)
        
        # hidden3 - 输出: (8,8,128)
        x = layers.Conv2D(128, (5, 5), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D(pool_size=(2, 2), strides=2, padding='same')(x)
        x = layers.Dropout(0.0)(x)
        
        # hidden4 - 输出: (8,8,160)  (步长1，保持尺寸)
        x = layers.Conv2D(160, (5, 5), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D(pool_size=(2, 2), strides=1, padding='same')(x)
        x = layers.Dropout(0.0)(x)
        
        # hidden5 - 输出: (4,4,192)
        x = layers.Conv2D(192, (5, 5), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D(pool_size=(2, 2), strides=2, padding='same')(x)
        x = layers.Dropout(0.0)(x)
        
        # hidden6 - 输出: (4,4,192)  (步长1，保持尺寸)
        x = layers.Conv2D(192, (5, 5), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D(pool_size=(2, 2), strides=1, padding='same')(x)
        x = layers.Dropout(0.0)(x)
        
        # hidden7 - 输出: (4,4,192)  (步长1，保持尺寸 - 原始模型此处步长为2但有padding)
        x = layers.Conv2D(192, (5, 5), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        # 关键调整：步长改为1，保持尺寸为4x4
        x = layers.MaxPooling2D(pool_size=(2, 2), strides=1, padding='same')(x)
        x = layers.Dropout(0.0)(x)
        
        # hidden8 - 输出: (4,4,192)  (步长1，保持尺寸)
        x = layers.Conv2D(192, (5, 5), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D(pool_size=(2, 2), strides=1, padding='same')(x)
        x = layers.Dropout(0.0)(x)
        
        # 输出: (4,4,192) -> 展平为 4*4*192=3072
        x = layers.Flatten()(x)
        
        # hidden9
        x = layers.Dense(3072, activation='relu')(x)
        
        # hidden10
        x = layers.Dense(3072, activation='relu')(x)
        
        # digit_length
        length_logits = layers.Dense(7)(x)
        
        # digits
        digit1 = layers.Dense(11)(x)
        digit2 = layers.Dense(11)(x)
        digit3 = layers.Dense(11)(x)
        digit4 = layers.Dense(11)(x)
        digit5 = layers.Dense(11)(x)
        digits_logits = tf.stack([digit1, digit2, digit3, digit4, digit5], axis=1)
        
        # 创建Keras模型
        model = keras.Model(inputs=inputs, outputs=[length_logits, digits_logits])
        
        return model


class RNNModel:
    """RNN模型类，用于音频识别"""
    
    @staticmethod
    def predict_from_file(model_path, audio_path):
        """直接从文件路径预测音频中的数字，使用独立脚本避免环境冲突"""
        import subprocess
        import sys
        import os
        
        # 获取当前脚本所在目录
        current_dir = os.path.dirname(os.path.abspath(__file__))
        
        # 构建音频预测脚本的完整路径
        script_path = os.path.join(current_dir, 'audio_predict.py')
        
        # 运行预测脚本
        result = subprocess.run(
            [sys.executable, script_path, model_path, audio_path],
            capture_output=True,
            text=True
        )
        
        # 检查执行结果
        if result.returncode != 0:
            # 打印错误信息用于调试
            print(f"Audio prediction error: {result.stderr}")
            raise Exception(f"音频预测失败: {result.stderr}")
        
        # 解析输出结果
        output = result.stdout.strip()
        digit_str, prob_str = output.split(',')
        
        digit = int(digit_str)
        prob = float(prob_str)
        
        return digit, prob
