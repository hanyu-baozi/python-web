# Python-Web - 深度学习模型 Web 应用

这是一个基于 Flask 的 Web 应用，用于加载和展示 `python-system` 项目中训练的深度学习模型。它提供了一个用户友好的界面，让你能够轻松地与 CNN、CycleGAN 和 RNN 模型进行交互。

## ✨ 功能特性

*   **模型集成**: 加载了 `python-system` 项目中的 CNN、CycleGAN 和 RNN 模型。
*   **Web 界面**: 提供一个简单直观的 Web 界面，用于：
    *   **CNN**: 上传图片并进行图像分类。
    *   **CycleGAN**: 上传图片并进行风格迁移。
    *   **RNN**: （可能）通过上传音频文件进行语音识别。
*   **实时推理**: 在服务器端进行实时模型推理，并将结果返回给用户。

## 📂 项目结构

```
python-web/
├── model/              # 存放预训练模型
│   ├── cnn/
│   ├── cyclegan/
│   └── rnn/
├── outputs/            # 存放模型输出的图片
├── web/                # Flask Web 应用
│   ├── templates/
│   │   └── index_tf.html
│   └── app_tf.py
├── audio_predict.py    # 音频预测脚本
├── audio_service.py    # 音频服务脚本
├── model.py            # 模型加载脚本
└── README.md           # 本文档
```

## 🚀 快速开始

### 依赖环境

*   Python 3.10+
*   Flask
*   TensorFlow
*   以及 `python-system` 项目的 `requirements.txt` 中列出的其他库。

### 安装

1.  **确保 `python-system` 的依赖已安装**

    如果你还没有安装 `python-system` 的依赖，请先返回 `python-system` 的根目录，并运行：

    ```bash
    pip install -r requirements.txt
    ```

2.  **安装 Flask**

    ```bash
    pip install Flask
    ```

## 💻 使用说明

1.  **启动 Web 应用**:

    进入 `web` 目录，运行 Flask 应用：

    ```bash
    cd web
    python app_tf.py
    ```

2.  **访问应用**:

    在浏览器中打开 `http://127.0.0.1:5000`，即可开始使用。

---

感谢使用！