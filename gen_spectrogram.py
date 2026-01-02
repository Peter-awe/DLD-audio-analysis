import os
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from glob import glob

# --- 设置路径 ---
base_path = os.path.expanduser("~/Desktop/DLD audio sample")
input_folder = os.path.join(base_path, "DLD audio sample cut")
output_folder = os.path.join(base_path, "Mel Spectrogram")

# 如果输出文件夹不存在，就创建一个
if not os.path.exists(output_folder):
    os.makedirs(output_folder)
    print(f"创建了输出文件夹: {output_folder}")

# --- 开始处理 ---
# 找到所有切好的小 wav 文件
audio_files = glob(os.path.join(input_folder, "*.wav"))
print(f"总共找到 {len(audio_files)} 个小音频片段。开始转换图片...")

# 为了不让电脑卡死，我们关闭 matplotlib 的窗口显示
plt.ioff()

for i, file_path in enumerate(audio_files):
    file_name = os.path.basename(file_path).replace(".wav", ".png")
    save_path = os.path.join(output_folder, file_name)
    
    # 如果图片已经存在，就跳过（方便断点续传）
    if os.path.exists(save_path):
        continue

    # 1. 加载音频 (5秒片段)
    y, sr = librosa.load(file_path, sr=16000)
    
    # 2. 生成 Mel 频谱图数据
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
    
    # 3. 将功率转为分贝单位 (更符合人耳听觉，也是 AI 喜欢的特征)
    S_dB = librosa.power_to_db(S, ref=np.max)
    
    # 4. 绘图并保存
    # 我们只需要纯图，不要坐标轴、不要边框，这样 AI 看得最准
    fig = plt.figure(figsize=(3, 3), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis('off') # 关掉坐标轴
    librosa.display.specshow(S_dB, sr=sr, fmax=8000, ax=ax)
    
    # 保存图片
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
    plt.close(fig) # 释放内存
    
    # 每处理100张打印一次进度
    if (i + 1) % 100 == 0:
        print(f"进度: 已完成 {i + 1} / {len(audio_files)}")

print(f"\n✅ 转换完成！图片存放在: {output_folder}")