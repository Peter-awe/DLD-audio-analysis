import os
import librosa
import soundfile as sf
from glob import glob

# --- 设置路径 ---
# 使用 os.path.expanduser("~") 会自动找到你 Mac 的当前用户名路径
base_path = os.path.expanduser("~/Desktop/DLD audio sample")
input_folder = os.path.join(base_path, "DLD audio sample origin")
output_folder = os.path.join(base_path, "DLD audio sample cut")

# 如果输出文件夹不存在，就创建一个
if not os.path.exists(output_folder):
    os.makedirs(output_folder)
    print(f"创建了输出文件夹: {output_folder}")

# --- 设置切分参数 ---
segment_duration = 5  # 每个片段 5 秒
sr = 16000           # 统一采样率 16kHz (对后续 AI 模型最友好)

# --- 开始处理 ---
# 找到所有 .wav 文件
audio_files = glob(os.path.join(input_folder, "*.wav"))
print(f"总共找到 {len(audio_files)} 个音频文件。")

for file_path in audio_files:
    file_name = os.path.basename(file_path).replace(".wav", "")
    
    # 1. 加载音频
    # y 是声音信号数据，sr 是采样率
    y, _ = librosa.load(file_path, sr=sr)
    
    # 2. 计算总长度和可以切成多少段
    total_duration = librosa.get_duration(y=y, sr=sr)
    num_segments = int(total_duration // segment_duration)
    
    print(f"正在处理: {file_name} | 长度: {total_duration:.2f}s | 可切成 {num_segments} 段")
    
    # 3. 循环切分并保存
    for i in range(num_segments):
        start_sample = i * segment_duration * sr
        end_sample = start_sample + segment_duration * sr
        
        # 截取片段
        y_cut = y[start_sample:end_sample]
        
        # 生成新文件名：原名_part1.wav
        new_file_name = f"{file_name}_part{i+1}.wav"
        save_path = os.path.join(output_folder, new_file_name)
        
        # 保存文件
        sf.write(save_path, y_cut, sr)

print("\n✅ 所有音频切分完成！请去桌面查看 'DLD audio sample cut' 文件夹。")