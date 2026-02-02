import sys
import os
import numpy as np
import tensorflow as tf
import librosa
#独立音频预测脚本
# 配置参数
SAMPLE_RATE = 16000# - 采样率: 16000Hz
DURATION = 3.0
MAX_PAD_LENGTH = 40# - MFCC特征: 40维
N_MFCC = 40# - 固定长度填充: 40帧



# 固定标签顺序
LABELS = ['zero', 'one', 'two', 'three', 'four',
          'five', 'six', 'seven', 'eight', 'nine']

# 提取MFCC特征
def extract_mfcc(audio_data, sample_rate=SAMPLE_RATE, n_mfcc=N_MFCC, max_pad_len=MAX_PAD_LENGTH):
    try:
        if audio_data is None or len(audio_data) == 0:
            return None
        mfccs = librosa.feature.mfcc(y=audio_data, sr=sample_rate, n_mfcc=n_mfcc)
        mfccs = (mfccs - np.mean(mfccs)) / np.std(mfccs)
        if mfccs.shape[1] > max_pad_len:
            mfccs = mfccs[:, :max_pad_len]
        else:
            pad_width = max_pad_len - mfccs.shape[1]
            mfccs = np.pad(mfccs, pad_width=((0, 0), (0, pad_width)), mode='constant')
        return mfccs.T
    except Exception as e:
        print(f"Error extracting MFCC: {e}")
        return None

# 加载音频文件
def load_audio(filepath):
    try:
        audio, sr = librosa.load(filepath, sr=SAMPLE_RATE)
        if audio.size == 0 or np.all(audio == 0):
            return None
        return audio
    except Exception as e:
        print(f"Error loading audio: {e}")
        return None

# 主函数
def main():
    if len(sys.argv) != 3:
        print("Usage: python audio_predict.py <model_path> <audio_path>")
        sys.exit(1)
    
    model_path = sys.argv[1]
    audio_path = sys.argv[2]
    
    # 加载模型
    try:
        model = tf.keras.models.load_model(model_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
    
    # 加载音频
    audio = load_audio(audio_path)
    if audio is None:
        print("Error: Failed to load audio")
        sys.exit(1)
    
    # 提取特征
    features = extract_mfcc(audio)
    if features is None:
        print("Error: Failed to extract features")
        sys.exit(1)
    
    # 预测
    features = np.expand_dims(features, axis=0)
    predictions = model.predict(features, verbose=0)
    predicted_index = int(np.argmax(predictions[0]))
    predicted_label = LABELS[predicted_index]
    confidence = float(predictions[0][predicted_index])
    
    # 将英文数字转换为阿拉伯数字
    digit_map = {
        'zero': 0,
        'one': 1,
        'two': 2,
        'three': 3,
        'four': 4,
        'five': 5,
        'six': 6,
        'seven': 7,
        'eight': 8,
        'nine': 9
    }
    
    digit = digit_map.get(predicted_label, -1)
    
    # 输出结果，格式为：digit,probability
    print(f"{digit},{confidence}")

if __name__ == "__main__":
    main()
