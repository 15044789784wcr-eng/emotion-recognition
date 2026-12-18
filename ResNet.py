import warnings
warnings.filterwarnings("ignore")
import os
import numpy as np
import paddle
import paddle.nn as nn
from PIL import Image, ImageEnhance
from paddle.io import Dataset, DataLoader
from collections import Counter
import pandas as pd
import matplotlib.pyplot as plt  # 只加这个

# ===================== 【空间注意力模块】 =====================
class SpatialAttention(nn.Layer):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()

        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.conv1 = nn.Conv2D(2, 1, kernel_size, padding=padding, bias_attr=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = paddle.mean(x, axis=1, keepdim=True)
        max_out = paddle.max(x, axis=1, keepdim=True)
        x = paddle.concat([avg_out, max_out], axis=1)
        x = self.conv1(x)
        return self.sigmoid(x)

# ===================== 固定参数 =====================
IMG_SIZE = 48
optimizer_name = "Adam"
lr = 0.005
epochs = 30
batch_size = 256
use_aug = True

# ===================== 你的数据集路径（不变） =====================
train_dir = "/home/aistudio/data/data269432/ficial_expression/ficial_expression/ficial_expression/train"
test_dir = "/home/aistudio/data/data269432/ficial_expression/ficial_expression/ficial_expression/test"

# ===================== 自动检测 2 分类标签 =====================
def get_exist_labels(train_dir):
    exist = []
    for folder in os.listdir(train_dir):
        if os.path.isdir(os.path.join(train_dir, folder)):
            exist.append(folder)
    return sorted(exist)

emotion_labels = get_exist_labels(train_dir)
label_to_idx = {label: idx for idx, label in enumerate(emotion_labels)}
idx_to_label = {idx: label for label, idx in label_to_idx.items()}
NUM_CLASSES = len(emotion_labels)
print("✅ 检测到标签：", emotion_labels)
print("✅ 分类数量：", NUM_CLASSES)

# ===================== 数据加载 =====================
def load_all_emotion_data(data_dir):
    images, labels = [], []
    for emotion_folder in os.listdir(data_dir):
        emotion_path = os.path.join(data_dir, emotion_folder)
        if os.path.isdir(emotion_path) and emotion_folder in label_to_idx:
            label = label_to_idx[emotion_folder]
            for f in os.listdir(emotion_path):
                if f.lower().endswith(('png','jpg','jpeg','bmp')) and not f.startswith('._'):
                    try:
                        img = Image.open(os.path.join(emotion_path, f)).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
                        images.append(np.array(img, dtype="float32") / 255.0)
                        labels.append(label)
                    except:
                        continue
    return np.array(images), np.array(labels, dtype=np.int64)

def load_test_images(test_dir):
    images, filenames = [], []
    for root, _, files in os.walk(test_dir):
        for f in files:
            if f.lower().endswith(('png','jpg','jpeg','bmp')) and not f.startswith('._'):
                try:
                    img_path = os.path.join(root, f)
                    img = Image.open(img_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
                    images.append(np.array(img, dtype="float32") / 255.0)
                    filenames.append(f)
                except:
                    continue
    return np.array(images), filenames

print("加载数据中...")
X_train, y_train = load_all_emotion_data(train_dir)
X_test, test_filenames = load_test_images(test_dir)
print(f"训练集: {len(X_train)} 张, 测试集: {len(X_test)} 张")

# ===================== 少数类平衡 =====================
def oversample_minority(X, y, min_count=2000):
    counter = Counter(y)
    X_new, y_new = [], []
    for cls, cnt in counter.items():
        idxs = np.where(y==cls)[0]
        X_cls, y_cls = X[idxs], y[idxs]
        repeat = max(1, min_count // cnt)
        for _ in range(repeat):
            X_new.append(X_cls)
            y_new.append(y_cls)
    X_new = np.concatenate(X_new, axis=0)
    y_new = np.concatenate(y_new, axis=0)
    perm = np.random.permutation(len(X_new))
    return X_new[perm], y_new[perm]

X_train, y_train = oversample_minority(X_train, y_train, min_count=2000)

# ===================== 数据增强 =====================
class EmotionSet(Dataset):
    def __init__(self, x, y, use_aug=True):
        self.x = x
        self.y = y
        self.use_aug = use_aug

    def __getitem__(self, i):
        img = self.x[i]
        label = self.y[i]
        if self.use_aug:
            if np.random.random() < 0.5:
                img = np.fliplr(img).copy()
            angle = np.random.uniform(-10,10)
            img = Image.fromarray((img*255).astype(np.uint8)).rotate(angle)
            img = np.array(img, dtype="float32") / 255.0
            if np.random.random() < 0.5:
                img_pil = Image.fromarray((img*255).astype(np.uint8))
                img_pil = ImageEnhance.Brightness(img_pil).enhance(np.random.uniform(0.85,1.15))
                img_pil = ImageEnhance.Contrast(img_pil).enhance(np.random.uniform(0.85,1.15))
                img = np.array(img_pil, dtype="float32") / 255.0
            if np.random.random() < 0.2:
                noise = np.random.normal(0,0.02,img.shape).astype("float32")
                img = np.clip(img+noise,0,1)
        return img.transpose(2,0,1), label

    def __len__(self):
        return len(self.x)

train_loader = DataLoader(EmotionSet(X_train, y_train, use_aug=True), batch_size=batch_size, shuffle=True)

# ===================== ResNet Block =====================
class ResidualBlock(nn.Layer):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2D(channels, channels, 3, 1, 1)
        self.bn1 = nn.BatchNorm2D(channels)
        self.conv2 = nn.Conv2D(channels, channels, 3, 1, 1)
        self.bn2 = nn.BatchNorm2D(channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += identity
        out = self.relu(out)
        return out

# ===================== CNN 模型 + 空间注意力 =====================
class EnhancedResNet96(nn.Layer):
    def __init__(self, num_classes=2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2D(3, 32, 3, 1, 1), nn.BatchNorm2D(32), nn.ReLU(),
            ResidualBlock(32),
            nn.Conv2D(32, 64, 3, 2, 1), nn.BatchNorm2D(64), nn.ReLU(),
            ResidualBlock(64),
            nn.Conv2D(64, 128, 3, 2, 1), nn.BatchNorm2D(128), nn.ReLU(),
            ResidualBlock(128),
            nn.Conv2D(128, 256, 3, 2, 1), nn.BatchNorm2D(256), nn.ReLU(),
            ResidualBlock(256),
        )
        self.space_att = SpatialAttention()
        self.pool = nn.AdaptiveAvgPool2D(1)
        
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self,x):
        x = self.conv(x)
        x = self.space_att(x) * x
        x = self.pool(x)
        x = self.fc(x)
        return x

model = EnhancedResNet96(num_classes=NUM_CLASSES)

# ===================== 损失函数 & 优化器 =====================
class_counts = np.bincount(y_train, minlength=NUM_CLASSES)
weights = 1.0 / (class_counts + 1e-6)
weights = paddle.to_tensor(weights, dtype='float32')
loss_fn = nn.CrossEntropyLoss(weight=weights)
opt = paddle.optimizer.Adam(learning_rate=lr, parameters=model.parameters())

# ===================== 记录训练曲线 =====================
train_loss_history = []
train_acc_history = []

best_train_acc = 0
for epoch in range(epochs):
    model.train()
    train_loss, train_correct, train_total = 0, 0, 0
    for x, y in train_loader:
        x = paddle.to_tensor(x, dtype='float32')
        y = paddle.to_tensor(y, dtype='int64')
        pred = model(x)
        loss = loss_fn(pred, y)
        opt.clear_grad()
        loss.backward()
        opt.step()

        train_loss += loss.item()
        train_correct += (paddle.argmax(pred,1) == y).sum().item()
        train_total += len(x)
    
    train_acc = train_correct / train_total
    avg_loss = train_loss / len(train_loader)
    
    # 记录
    train_loss_history.append(avg_loss)
    train_acc_history.append(train_acc)
    
    if train_acc > best_train_acc:
        best_train_acc = train_acc
        paddle.save(model.state_dict(),'best_model.pdparams')
    
    print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Acc: {train_acc:.4f}")

# ===================== 加载最佳模型 =====================
model.set_state_dict(paddle.load('best_model.pdparams'))

# ===================== 测试集预测 =====================
model.eval()
test_preds = []
with paddle.no_grad():
    for i in range(0, len(X_test), batch_size):
        batch_x = X_test[i:i+batch_size]
        batch_x = paddle.to_tensor(batch_x.transpose(0,3,1,2), dtype='float32')
        pred = model(batch_x)
        test_preds.extend(paddle.argmax(pred,1).numpy().tolist())

predicted_labels = [idx_to_label[p] for p in test_preds]
result_df = pd.DataFrame({'filename': test_filenames,'label': predicted_labels})
result_df.to_csv('submission.csv', index=False)

# ===================== 仅绘制：Loss & ACC 曲线 =====================
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(train_loss_history, 'r-', linewidth=2, label='Train Loss')
plt.title('Train Loss')
plt.xlabel('Epoch')
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(train_acc_history, 'g-', linewidth=2, label='Train Accuracy')
plt.title('Train Accuracy')
plt.xlabel('Epoch')
plt.grid(True)

plt.tight_layout()
plt.show()

# ===================== 结果 =====================
print("="*60)
print(f"训练集：{len(X_train)} 张")
print(f"测试集：{len(X_test)} 张")
print(f"最佳训练精度：{best_train_acc:.4f}")
print(f"预测完成！结果已保存到 submission.csv")
print("="*60)