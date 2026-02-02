
import sys
import os
import numpy as np
import tensorflow as tf
import librosa
# 工作模式 -音频服务
# - 启动时加载模型
# - 循环读取音频路径 → 预测 → 输出结果 优化特点
# - 模型只加载一次
# - 持续的输入/输出处理循环

# 配置参数
SAMPLE_RATE = 16000
MAX_PAD_LENGTH = 40
N_MFCC = 40

# 固定标签顺序
LABELS = ['zero', 'one', 'two', 'three', 'four',
          'five', 'six', 'seven', 'eight', 'nine']

# 提取MFCC特征 - 优化版本
def extract_mfcc(audio_data, sample_rate=SAMPLE_RATE, n_mfcc=N_MFCC, max_pad_len=MAX_PAD_LENGTH):
    try:
        if audio_data is None or len(audio_data) == 0:
            return None
        
        # 提取MFCC特征 - 直接计算，不需要中间步骤
        mfccs = librosa.feature.mfcc(y=audio_data, sr=sample_rate, n_mfcc=n_mfcc)
        
        # 标准化 - 使用更高效的计算方式
        mean = np.mean(mfccs)
        std = np.std(mfccs)
        mfccs = (mfccs - mean) / std if std != 0 else mfccs - mean
        
        # 固定长度填充 - 减少不必要的计算
        current_len = mfccs.shape[1]
        if current_len > max_pad_len:
            mfccs = mfccs[:, :max_pad_len]
        elif current_len < max_pad_len:
            pad_width = max_pad_len - current_len
            mfccs = np.pad(mfccs, pad_width=((0, 0), (0, pad_width)), mode='constant')
        
        return mfccs.T
    except Exception as e:
        print(f"提取MFCC特征时出错: {e}")
        return None

# 加载音频文件 - 优化版本
def load_audio(filepath):
    try:
        audio, sr = librosa.load(filepath, sr=SAMPLE_RATE)
        if audio.size == 0 or np.all(audio == 0):
            return None
        return audio
    except Exception as e:
        print(f"加载音频时出错: {e}")
        return None

# 主函数
def main():
    if len(sys.argv) != 2:
        print("用法: python audio_service.py <model_path>")
        sys.exit(1)
    
    model_path = sys.argv[1]
    
    # 加载模型 - 只加载一次
    print(f"正在从 {model_path} 加载音频模型...")
    model = tf.keras.models.load_model(model_path)
    print("音频模型加载成功")
    
    # 等待输入循环
    while True:
        # 读取输入
        audio_path = sys.stdin.readline().strip()
        if not audio_path:
            continue
        
        try:
            # 加载并预处理音频
            audio = load_audio(audio_path)
            if audio is None:
                print("错误: 加载音频失败")
                sys.stdout.flush()
                continue
            
            features = extract_mfcc(audio)
            if features is None:
                print("错误: 提取特征失败")
                sys.stdout.flush()
                continue
            
            # 预测
            features = np.expand_dims(features, axis=0)
            predictions = model.predict(features, verbose=0)
            
            predicted_index = int(np.argmax(predictions[0]))
            predicted_label = LABELS[predicted_index]
            confidence = float(predictions[0][predicted_index])
            
            # 数字映射
            digit_map = {
                'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4,
                'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9
            }
            
            digit = digit_map.get(predicted_label, -1)
            
            # 输出结果
            print(f"{digit},{confidence}")
            sys.stdout.flush()
            
        except Exception as e:
            print(f"错误: {e}")
            sys.stdout.flush()

if __name__ == "__main__":
    main()
