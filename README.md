# 人脸情绪识别系统（AI Facial Emotion Recognition）

<p align="center">
  <img src="assets/cover-16x9.png" alt="人脸情绪识别系统封面" width="85%">
</p>

基于 **PaddlePaddle** 深度学习框架构建的人脸情绪识别桌面应用：上传一张人脸照片，自动识别 **7 类情绪**，给出情绪概率分布与 AI 心理建议，并支持导出识别报告。
宣传视频：https://www.bilibili.com/video/BV1NgUez5EVx/
> 本仓库为「项目对比研究」成果：在同一数据集上分别搭建经典 **LeNet-5** 与 **增强 ResNet**（残差块 + 空间注意力）两种网络，训练、验证、测试并对比识别准确率；最终基于更优的增强 ResNet 开发了本可视化交互程序。

---

## ✨ 功能特性

- 🖼️ **一键识别**：选择本地图片，自动识别 7 类情绪
- 📊 **概率分布**：显示 7 类情绪各自置信度（进度条）
- 💡 **AI 心理建议**：按识别结果给出对应情绪建议
- 📄 **导出报告**：保存识别时间、图片名、结果、概率分布与建议
- 🔁 **重新分析**：对同一图片重复识别

### 7 类情绪标签

| 情绪 | 建议 |
|------|------|
| 😠 生气 | 深呼吸，适当放松。 |
| 🤢 厌恶 | 远离让你不舒服的环境。 |
| 😨 害怕 | 保持冷静，你比想象中更强大。 |
| 😄 开心 | 保持好心情，分享快乐。 |
| 😐 中性 | 保持稳定的节奏。 |
| 😢 伤心 | 给自己一点时间恢复。 |
| 😲 惊讶 | 记录这份特别的感受。 |

### 界面预览

使用流程：启动程序 → 选择人脸照片 → 自动识别情绪，给出 7 类概率分布与 AI 心理建议。

<p align="center">
  <img src="assets/app-wait.png" alt="① 程序启动界面" width="80%">
  <br><sub>① 启动程序，等待选择图片</sub>
</p>

<p align="center">
  <img src="assets/app-happy.png" alt="② 识别为开心 100%" width="80%">
  <br><sub>② 识别结果：开心 100.00%（7 类概率分布 + AI 建议）</sub>
</p>

<p align="center">
  <img src="assets/app-surp.png" alt="③ 识别为惊讶 100%" width="80%">
  <br><sub>③ 另一张人脸：识别为惊讶 100.00%</sub>
</p>

---

## 🚀 快速开始

### 环境要求

- Python **3.8+**（建议 3.8 ~ 3.12）
- Windows / Linux / macOS

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行

在项目根目录（包含 `app.py` 和 `best_model.pdparams`）执行：

```bash
python app.py
```

> ⚠️ `app.py` 默认加载当前目录下的 `best_model.pdparams`（已随仓库提供）。若放在其他目录，请将权重文件与 `app.py` 放在同一目录。

### 3. 使用

1. 点击 **「📁 选择图片」** 导入本地人脸照片（jpg / png / jpeg）
2. 程序自动识别，右侧显示 **情绪 + 置信度** 与 **7 类概率分布**
3. 左下显示 **AI 心理建议**
4. 点击 **「💾 保存结果」** 导出识别报告（txt）

---

## 🧠 模型结构（增强 ResNet）

```
输入 48×48×3
  └─ Conv(3→32,3×3) → BN → ReLU → ResidualBlock(32)
  └─ Conv(32→64,3×3,s2) → BN → ReLU → ResidualBlock(64)
  └─ Conv(64→128,3×3,s2) → BN → ReLU → ResidualBlock(128)
  └─ Conv(128→256,3×3,s2) → BN → ReLU → ResidualBlock(256)
  └─ SpatialAttention（平均池化+最大池化 → 卷积 → Sigmoid，逐像素相乘）
  └─ GlobalAvgPool → FC(256→256, ReLU, Dropout0.5) → FC(256→7)
```

- **残差块**：两层 3×3 卷积 + 批量归一化 + ReLU，短路连接将原始输入与卷积特征相加，解决深层网络梯度消失
- **空间注意力**：对通道做平均/最大池化，拼接后经卷积与 Sigmoid 生成 0~1 空间权重图，逐像素相乘，自适应强化眉眼嘴角等关键区域、抑制背景干扰

---

## 📈 实验结果对比

| 模型 | 最佳验证精度 |
|------|-------------|
| LeNet-5 | 约 76.1% |
| **增强 ResNet** | **91.98%** |

增强 ResNet 依靠残差块与短路连接构建深层网络，逐层提取纹理、轮廓、语义特征，配合空间注意力聚焦表情关键区域、数据增强与 Dropout 提升泛化，识别精度显著高于浅层 LeNet。

---

## 🔬 重新训练（可选）

本仓库提供两个训练脚本，用于复现对比实验：

- `LeNet.py`：训练经典 LeNet-5
- `ResNet.py`：训练增强 ResNet（含空间注意力、少数类过采样、数据增强）

### 数据集

使用 **飞桨 AI Studio 开源人脸表情数据集 `ficial_expression`**（train/test，共 5 万余张 48×48 图片，7 类）。

> 训练脚本内的路径 `/home/aistudio/data/ficial_expression/...` 为 AI Studio 环境路径；在本机运行前请改为实际数据集路径。数据集体积较大（约 386MB），未纳入本仓库，请从飞桨 AI Studio 下载。

```bash
python LeNet.py      # 训练 LeNet，保存 lenet.pdparams
python ResNet.py     # 训练增强 ResNet，保存 best_model.pdparams
```

---

## 📁 目录结构

```
emotion-recognition/
├── app.py               # 识别 GUI 主程序（入口）
├── LeNet.py             # LeNet-5 训练脚本
├── ResNet.py            # 增强 ResNet 训练脚本
├── best_model.pdparams  # 训练好的增强 ResNet 权重
├── requirements.txt     # 依赖清单
└── README.md
```

---

## 🛠 技术栈

- **深度学习框架**：PaddlePaddle 3.x（paddlepaddle）
- **GUI 界面**：customtkinter（深色科技风）
- **图像处理**：Pillow、NumPy
- **数据分析**：pandas、matplotlib（训练曲线）

---

## 📄 License

[MIT](LICENSE)
