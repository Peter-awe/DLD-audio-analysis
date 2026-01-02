import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import os

# 1. 配置基础信息
base_path = os.path.expanduser("~/Desktop/DLD audio sample/Mel Spectrogram")
batch_size = 32  # 每次喂给 AI 32 张图
epochs = 10      # 所有的图看 10 遍

# 2. 图像预处理（把图片缩放到 AI 要求的大小 224x224，并转成数字张量）
data_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]) # 工业标准归一化
])

# 3. 加载刚才整理好的数据集
dataset = datasets.ImageFolder(base_path, transform=data_transforms)
train_size = int(0.8 * len(dataset)) # 80% 用来学习
test_size = len(dataset) - train_size # 20% 用来考试
train_db, test_db = torch.utils.data.random_split(dataset, [train_size, test_size])

train_loader = DataLoader(train_db, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_db, batch_size=batch_size, shuffle=False)

# 4. 召唤“预训练 ResNet-18 大脑”
model = models.resnet18(pretrained=True)
# 把 ResNet 最后一层改成 2 分类（DLD vs TD）
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 2)

# 5. 设置训练参数
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 6. 开始训练
print("🚀 AI 开始学习了，请稍等...")
model.train()
for epoch in range(epochs):
    running_loss = 0.0
    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    
    print(f"第 {epoch+1} 轮学习完成，误差(Loss): {running_loss/len(train_loader):.4f}")

# 7. 保存这个学好的大脑
torch.save(model.state_dict(), "dld_model.pth")
print("\n✅ 训练完成！大脑模型已保存为 dld_model.pth")

# 8. 考试：看看准确率
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f"🎓 考试准确率: {100 * correct / total:.2f}%")