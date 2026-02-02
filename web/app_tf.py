import os
import sys
import tempfile
# 添加父目录到Python路径，以便导入model模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import tensorflow.compat.v1 as tf
tf.compat.v1.disable_eager_execution()
from tensorflow.keras.models import load_model
from PIL import Image
from flask import Flask, request, jsonify, render_template, send_from_directory
import onnxruntime as ort

app = Flask(__name__)

# 模型加载状态跟踪
model_status = {
    'svhn_model': {
        'status': 'not_loaded',
        'path': '',
        'error': None
    },
    'audio_model': {
        'status': 'not_loaded',
        'path': '',
        'error': None
    },
    'cyclegan_model': {
        'status': 'not_loaded',
        'path': '',
        'error': None
    }
}

# 模型路径
checkpoint_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'model', 'cnn', 'model.ckpt-15000')
rnn_model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'model', 'rnn', 'digit_recognition_model.h5')
# CycleGAN模型路径 - 使用用户指定的绝对路径
cyclegan_model_path = 'c:\\Users\\admin\\Desktop\\pyrthon-web\\model\\cyclegan'

# 上传和输出目录
# 修改为web目录下的uploads和outputs子目录
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
OUTPUT_FOLDER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'outputs')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# 定义模型输入输出
class SVHNModel:
    def __init__(self, checkpoint_path):
        global model_status
        
        # 更新状态为加载中
        model_status['svhn_model']['status'] = 'loading'
        model_status['svhn_model']['path'] = checkpoint_path
        
        try:
            # 初始化TensorFlow 1.x会话和图
            self.graph = tf.Graph()
            with self.graph.as_default():
                # 创建占位符
                self.input_image = tf.placeholder(tf.float32, [None, 54, 54, 3], name='input_image')
                self.drop_rate = tf.placeholder(tf.float32, name='drop_rate')
                
                # 导入模型
                from model import Model
                self.length_logits, self.digits_logits = Model.inference(self.input_image, self.drop_rate)
                
                # 计算预测结果
                self.length_pred = tf.argmax(self.length_logits, axis=1)
                self.digits_pred = tf.argmax(self.digits_logits, axis=2)
                
                # 计算概率（使用softmax）
                self.length_probs = tf.nn.softmax(self.length_logits)
                self.digits_probs = tf.nn.softmax(self.digits_logits)
                
                # 初始化会话
                self.sess = tf.Session()
                
                # 创建saver并恢复模型
                saver = tf.train.Saver()
                saver.restore(self.sess, checkpoint_path)
                print(f"Model restored from {checkpoint_path}")
                
                # 更新状态为加载完成
                model_status['svhn_model']['status'] = 'loaded'
                model_status['svhn_model']['error'] = None
        except Exception as e:
            # 更新状态为加载失败
            model_status['svhn_model']['status'] = 'failed'
            model_status['svhn_model']['error'] = str(e)
            print(f"Failed to load SVHN model: {e}")
            raise
    
    def preprocess_image(self, image):
        """预处理图片：调整大小、归一化"""
        # 调整为54x54
        image = image.resize((54, 54))
        # 转换为numpy数组
        image = np.array(image, dtype=np.float32)
        # 归一化到[0, 1]
        image = image / 255.0
        # 增加batch维度
        image = np.expand_dims(image, axis=0)
        return image
    
    def predict(self, image):
        """预测图片中的数字"""
        processed_image = self.preprocess_image(image)
        
        # 运行模型
        feed_dict = {
            self.input_image: processed_image,
            self.drop_rate: 0.0  # 预测时不使用dropout
        }
        
        length_pred, digits_pred, length_probs, digits_probs = self.sess.run(
            [self.length_pred, self.digits_pred, self.length_probs, self.digits_probs],
            feed_dict=feed_dict
        )
        
        # 处理结果
        result = {
            'length': int(length_pred[0]),
            'length_prob': float(np.max(length_probs[0])),
            'digits': [],
            'digits_probs': []
        }
        
        # 处理每个数字的预测结果
        for i in range(5):
            digit = int(digits_pred[0][i])
            # 将10转换为空白（模型设计中的空白类）
            result_digit = digit if digit < 10 else ''
            result_prob = float(np.max(digits_probs[0][i]))
            
            result['digits'].append(result_digit)
            result['digits_probs'].append(result_prob)
        
        return result
    
    def close(self):
        """关闭会话"""
        self.sess.close()

class AudioModel:
    def __init__(self, model_path):
        global model_status
        
        # 保存模型路径，不提前加载模型
        self.model_path = model_path
        
        # 更新状态为已初始化（未加载）
        model_status['audio_model']['status'] = 'initialized'
        model_status['audio_model']['path'] = model_path
        model_status['audio_model']['error'] = None
    
    def predict(self, audio_path):
        """预测音频中的数字"""
        global model_status
        
        try:
            # 更新状态为预测中
            model_status['audio_model']['status'] = 'predicting'
            
            from model import RNNModel
            digit, prob = RNNModel.predict_from_file(self.model_path, audio_path)
            
            result = {
                'digit': int(digit),
                'prob': float(prob)
            }
            
            # 更新状态为预测完成
            model_status['audio_model']['status'] = 'initialized'
            model_status['audio_model']['error'] = None
            
            return result
        except Exception as e:
            # 更新状态为预测失败
            model_status['audio_model']['status'] = 'error'
            model_status['audio_model']['error'] = str(e)
            raise

# CycleGAN模型类，用于风格转换
class CycleGANModel:
    def __init__(self, model_path, model_version='epoch_200'):
        global model_status
        
        # 更新状态为加载中
        model_status['cyclegan_model']['status'] = 'loading'
        model_status['cyclegan_model']['path'] = model_path
        
        try:
            print(f"加载CycleGAN模型，路径：{model_path}")
            print(f"模型版本：{model_version}")
            
            # 创建一个新的图和会话，专门用于CycleGAN模型
            self.graph = tf.Graph()
            with self.graph.as_default():
                self.sess = tf.compat.v1.Session()
                with self.sess.as_default():
                    # 根据版本选择模型格式和命名
                    if model_version == 'epoch_1':
                        # 加载ONNX格式模型
                        print("加载ONNX格式模型...")
                        # 创建ONNX Runtime会话
                        self.g_session = ort.InferenceSession(os.path.join(model_path, 'G_AB_epoch_1.onnx'))
                        self.f_session = ort.InferenceSession(os.path.join(model_path, 'G_BA_epoch_1.onnx'))
                        print("ONNX模型加载完成")
                    else:
                        # 加载H5格式模型
                        # 加载生成器模型
                        self.generator_g = load_model(os.path.join(model_path, f'generator_g_{model_version}.h5'), compile=False)  # 现实 -> 油画
                        self.generator_f = load_model(os.path.join(model_path, f'generator_f_{model_version}.h5'), compile=False)  # 油画 -> 现实
            print("CycleGAN模型加载完成")
            
            # 更新状态为加载完成
            model_status['cyclegan_model']['status'] = 'loaded'
            model_status['cyclegan_model']['error'] = None
        except Exception as e:
            # 更新状态为加载失败
            model_status['cyclegan_model']['status'] = 'failed'
            model_status['cyclegan_model']['error'] = str(e)
            print(f"Failed to load CycleGAN model: {e}")
            raise
    
    def preprocess_image(self, image, target_size=(256, 256)):
        """预处理图片：调整大小、归一化"""
        # 调整大小
        image = image.resize(target_size)
        # 转换为numpy数组
        image = np.array(image, dtype=np.float32)
        # 归一化到[-1, 1]
        image = (image - 127.5) / 127.5
        # 增加batch维度
        image = np.expand_dims(image, axis=0)
        return image
    
    def deprocess_image(self, img):
        """后处理图片：反归一化、转换为PIL格式"""
        # 反归一化到[0, 255]
        img = img * 127.5 + 127.5
        # 裁剪到有效范围
        img = np.clip(img, 0, 255).astype(np.uint8)
        # 移除batch维度
        if len(img.shape) == 4:
            img = img[0]
        # 转换为PIL图像
        return Image.fromarray(img)
    
    def transform(self, image, conversion_type='real_to_painting'):
        """执行风格转换"""
        # 预处理图片
        processed_img = self.preprocess_image(image)
        
        # 执行转换时，确保使用CycleGAN模型自己的图和会话
        with self.graph.as_default():
            with self.sess.as_default():
                if hasattr(self, 'g_session') and hasattr(self, 'f_session'):
                    # ONNX模型预测 - 需要NCHW格式
                    # 将NHWC格式转换为NCHW格式
                    onnx_input = np.transpose(processed_img, (0, 3, 1, 2))
                    
                    if conversion_type == 'real_to_painting':
                        generated = self.g_session.run(None, {self.g_session.get_inputs()[0].name: onnx_input.astype(np.float32)})[0]
                    else:  # painting_to_real
                        generated = self.f_session.run(None, {self.f_session.get_inputs()[0].name: onnx_input.astype(np.float32)})[0]
                    
                    # ONNX模型输出也是NCHW格式，需要转换回NHWC格式
                    generated = np.transpose(generated, (0, 2, 3, 1))
                else:
                    # H5模型预测 - 使用NHWC格式
                    if conversion_type == 'real_to_painting':
                        generated = self.generator_g.predict(processed_img, verbose=0)
                    else:  # painting_to_real
                        generated = self.generator_f.predict(processed_img, verbose=0)
        
        # 后处理生成的图片
        result_img = self.deprocess_image(generated)
        
        return result_img

# 初始化模型
tf_model = SVHNModel(checkpoint_path)
audio_model = AudioModel(rnn_model_path)
# 初始加载默认模型版本
cyclegan_model = CycleGANModel(cyclegan_model_path)

# 预处理函数
@app.route('/')
def index():
    return render_template('index_tf.html')

@app.route('/predict', methods=['POST'])
def predict_api():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    try:
        import uuid
        
        # 保存上传的文件到UPLOAD_FOLDER目录
        unique_filename = str(uuid.uuid4()) + os.path.splitext(file.filename)[1]
        upload_path = os.path.join(UPLOAD_FOLDER, unique_filename)
        file.save(upload_path)
        
        # 读取图片
        image = Image.open(upload_path)
        # 确保图片为RGB格式
        if image.mode != 'RGB':
            image = image.convert('RGB')
        # 预测
        result = tf_model.predict(image)
        
        # 在结果中添加文件名
        result['filename'] = unique_filename
        
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict_audio', methods=['POST'])
def predict_audio_api():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    try:
        import uuid
        
        # 保存上传的音频文件到UPLOAD_FOLDER目录
        unique_filename = str(uuid.uuid4()) + os.path.splitext(file.filename)[1]
        upload_path = os.path.join(UPLOAD_FOLDER, unique_filename)
        file.save(upload_path)
        
        # 预测
        result = audio_model.predict(upload_path)
        
        # 在结果中添加文件名
        result['filename'] = unique_filename
        
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# CycleGAN风格转换路由
@app.route('/transform', methods=['POST'])
def transform_api():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    try:
        import uuid
        
        # 保存上传的原始图片到UPLOAD_FOLDER目录
        original_filename = str(uuid.uuid4()) + os.path.splitext(file.filename)[1]
        original_path = os.path.join(UPLOAD_FOLDER, original_filename)
        file.save(original_path)
        
        # 获取转换类型
        conversion_type = request.form.get('conversion_type', 'real_to_painting')
        # 获取模型版本，默认为epoch_200
        model_version = request.form.get('model_version', 'epoch_200')
        
        # 读取图片
        image = Image.open(original_path)
        # 确保图片为RGB格式
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # 全局变量，用于跟踪当前加载的模型版本
        global cyclegan_model
        # 检查是否需要重新加载模型
        if not hasattr(cyclegan_model, 'model_version') or cyclegan_model.model_version != model_version:
            # 关闭当前会话
            cyclegan_model.sess.close()
            # 重新加载模型
            cyclegan_model = CycleGANModel(cyclegan_model_path, model_version)
            # 保存当前模型版本
            cyclegan_model.model_version = model_version
        
        # 执行风格转换
        transformed_image = cyclegan_model.transform(image, conversion_type)
        
        # 保存结果图片
        unique_filename = str(uuid.uuid4()) + os.path.splitext(file.filename)[1]
        output_path = os.path.join(OUTPUT_FOLDER, unique_filename)
        transformed_image.save(output_path)
        
        # 返回结果
        return jsonify({
            'success': True,
            'input_filename': original_filename,
            'output_filename': unique_filename,
            'conversion_type': conversion_type,
            'model_version': model_version
        })
    except Exception as e:
        print(f"风格转换错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

# 提供上传和输出文件的访问路由
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

@app.route('/outputs/<filename>')
def output_file(filename):
    return send_from_directory(OUTPUT_FOLDER, filename)

# 模型状态查询端点
@app.route('/model_status', methods=['GET'])
def get_model_status():
    """获取所有模型的加载和运行状态"""
    return jsonify(model_status)

if __name__ == '__main__':
    # 确保templates目录存在
    templates_dir = os.path.join(os.path.dirname(__file__), 'templates')
    if not os.path.exists(templates_dir):
        os.makedirs(templates_dir)
    # 确保上传和输出目录存在
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    # 启动Flask应用
    app.run(debug=True, host='0.0.0.0', port=5000)
