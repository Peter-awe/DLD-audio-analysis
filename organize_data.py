import os
import shutil

# 路径设置
base_path = os.path.expanduser("~/Desktop/DLD audio sample")
spec_path = os.path.join(base_path, "Mel Spectrogram")

# 创建两个子文件夹：DLD（病态）和 TD（健康）
dld_dir = os.path.join(spec_path, "DLD")
td_dir = os.path.join(spec_path, "TD")

os.makedirs(dld_dir, exist_ok=True)
os.makedirs(td_dir, exist_ok=True)

# 开始搬家
all_images = [f for f in os.listdir(spec_path) if f.endswith('.png')]

for img in all_images:
    old_path = os.path.join(spec_path, img)
    # 如果文件名里有 DLD，就去 DLD 文件夹，否则去 TD 文件夹
    if "DLD" in img.upper():
        shutil.move(old_path, os.path.join(dld_dir, img))
    else:
        shutil.move(old_path, os.path.join(td_dir, img))

print("✅ 数据整理完成！现在 Mel Spectrogram 文件夹里有两个分类文件夹了。")