!unzip /home/aistudio/data/data269432/ficial_expression.zip -d /home/aistudio/data
import os
import numpy as np
from PIL import Image
import paddle
from paddle.io import Dataset
from paddle.vision.transforms import Compose, Resize, ToTensor, Normalize
import paddle.nn as nn
import paddle.nn.functional as F
from paddle.nn import Conv2D, MaxPool2D, Linear

# ===================== 生成数据集文件 =====================
dataset_path = '/home/aistudio/data/ficial_expression/ficial_expression'
def get_data_list(dataset_path):
    traindata = []
    testdata = []
    valdata = []
    label = 0
    classes_label = []
    trainset_path = os.path.join(dataset_path, 'train')
    testset_path = os.path.join(dataset_path, 'test')

    count = 0
    for classes_name in os.listdir(trainset_path):
        classes_label.append(f'{label}\t{classes_name}\n')
        for image_name in os.listdir(os.path.join(trainset_path, classes_name)):
            count += 1
            image_path = os.path.join(trainset_path, classes_name, image_name)
            if count % 9 == 0:
                valdata.append(f'{image_path}\t{label}\n')
            else:
                traindata.append(f'{image_path}\t{label}\n')
        label += 1

    label = 0
    for classes_name in os.listdir(testset_path):
        for image_name in os.listdir(os.path.join(testset_path, classes_name)):
            image_path = os.path.join(testset_path, classes_name, image_name)
            testdata.append(f'{image_path}\t{label}\n')
        label += 1

    with open('/home/aistudio/train.txt', 'w') as f:
        for i in traindata:
            f.write(i)
    with open('/home/aistudio/test.txt', 'w') as f:
        for i in testdata:
            f.write(i)
    with open('/home/aistudio/val.txt', 'w') as f:
        for i in valdata:
            f.write(i)
    with open('/home/aistudio/label.txt', 'w') as f:
        for i in classes_label:
            f.write(i)

    print('文本文件已生成！')

get_data_list(dataset_path)

# 清理无效行
txt_list = ['./train.txt', './test.txt', './val.txt']
for path in txt_list:
    with open(path, 'r') as f:
        lines = f.readlines()
    with open(path, 'w') as f:
        for line in lines:
            if '.ipynb_checkpoints' not in line:
                f.write(line)

# ===================== 计算均值方差 =====================
def mean_std():
    mean = np.zeros(3)
    std = np.zeros(3)
    count = 0
    with open('./train.txt', 'r') as f:
        for line in f.readlines():
            image_path = line.strip().split('\t')[0]
            image = Image.open(image_path).convert('RGB')
            image = np.asarray(image) / 255.0
            count += 1
            for d in range(3):
                mean[d] += image[:, :, d].mean()
                std[d] += image[:, :, d].std()
    return mean / count, std / count

mean, std = mean_std()

# ===================== 数据集定义 =====================
class MyDataset(Dataset):
    def __init__(self, datamode):
        super(MyDataset, self).__init__()
        self.images = []
        self.labels = []
        self.datamode = datamode

        with open(f'/home/aistudio/{self.datamode}.txt', 'r') as f:
            for line in f.readlines():
                img_path, label = line.strip().split('\t')
                self.images.append(img_path)
                self.labels.append(int(label))

        self.transform = Compose([
            Resize((224, 224)),
            ToTensor(),
            Normalize(mean, std)
        ])

    def __getitem__(self, idx):
        img = Image.open(self.images[idx])
        label = np.array([self.labels[idx]], dtype='int64')
        return self.transform(img), label

    def __len__(self):
        return len(self.images)

# ===================== 纯 LeNet 网络（唯一模型）=====================
class LeNet(nn.Layer):
    def __init__(self, num_classes=7):
        super(LeNet, self).__init__()
        self.conv1 = Conv2D(3, 6, 5)
        self.max_pool1 = MaxPool2D(2, 2)
        self.conv2 = Conv2D(6, 16, 5)
        self.max_pool2 = MaxPool2D(2, 2)
        self.fc1 = Linear(16*53*53, 120)
        self.fc2 = Linear(120, 84)
        self.fc3 = Linear(84, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.max_pool1(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = self.max_pool2(x)
        x = paddle.reshape(x, [x.shape[0], -1])
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)
        return x

# ===================== 训练函数（纯LeNet）=====================
def train(model, opt, train_loader, valid_loader):
    print('start training ...')
    model.train()
    EPOCH_NUM = 30

    for epoch in range(EPOCH_NUM):
        epoch_loss = 0.0
        epoch_acc = 0.0

        for batch_id, data in enumerate(train_loader):
            img, label = data
            logits = model(img)
            pred = F.softmax(logits)

            loss = F.cross_entropy(logits, label)
            acc = paddle.metric.accuracy(pred, label)

            epoch_loss += loss.numpy()
            epoch_acc += acc.numpy()

            loss.backward()
            opt.step()
            opt.clear_grad()

            if batch_id % 200 == 0:
                print(f"epoch {epoch} | batch {batch_id} | loss {loss.numpy():.4f} | acc {acc.numpy():.4f}")

        print(f"[train epoch {epoch}] loss: {epoch_loss/len(train_loader):.4f} | acc: {epoch_acc/len(train_loader):.4f}")

        # 验证
        model.eval()
        val_loss = 0.0
        val_acc = 0.0
        with paddle.no_grad():
            for data in valid_loader:
                img, label = data
                logits = model(img)
                pred = F.softmax(logits)
                loss = F.cross_entropy(logits, label)
                acc = paddle.metric.accuracy(pred, label)
                val_loss += loss.numpy()
                val_acc += acc.numpy()

        print(f"[valid epoch {epoch}] loss: {val_loss/len(valid_loader):.4f} | acc: {val_acc/len(valid_loader):.4f}")
        model.train()

    paddle.save(model.state_dict(), 'lenet.pdparams')
    print("模型已保存：lenet.pdparams")

# ===================== 启动训练 =====================
model = LeNet(num_classes=7)
opt = paddle.optimizer.Adam(learning_rate=0.001, parameters=model.parameters())
train_loader = paddle.io.DataLoader(MyDataset('train'), batch_size=32, shuffle=True)
valid_loader = paddle.io.DataLoader(MyDataset('val'), batch_size=32)
train(model, opt, train_loader, valid_loader)