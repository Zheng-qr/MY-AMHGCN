import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# ================= 0. 核心路径与 BUG 修复 =================
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from utils import data_utils
# 修复原作者 BUG
if not hasattr(data_utils, 'expmap2rotmat'):
    data_utils.expmap2rotmat = data_utils.xrotmat

import forward_kinematics

# ================= 1. 数据加载 =================
# 你可以替换为你想测试的任何动作序列 (如 eating, walking)
file_path = r"C:\Users\dell\Desktop\论文相关\HisRepItself-master\datasets\h3.6m\S1\directions_2.txt"

try:
    data = np.loadtxt(file_path, delimiter=',', encoding='utf-8')
except UnicodeDecodeError:
    data = np.loadtxt(file_path, delimiter=',', encoding='gbk')

print(f"成功加载序列，总帧数: {data.shape[0]}")

# ================= 2. 获取运动学树参数 =================
parent, offset, rotInd, expmapInd = forward_kinematics._some_variables()

# 根据 image_f9cd60.jpg 定义靶点单轴关节
target_joints = {
    'Right Knee (Node 2)': 2,
    'Left Knee (Node 7)': 7,
    'Left Elbow (Node 18)': 18,
    'Right Elbow (Node 26)': 26
}

# 用于存储欧拉角结果的字典
euler_angles_seq = {name: [] for name in target_joints.keys()}

# ================= 3. 数据转换与收集 =================
for frame_idx in range(data.shape[0]):
    frame_expmap = data[frame_idx]
    
    for name, j_idx in target_joints.items():
        # 获取该关节对应的 3 维 Exponential Map
        r = frame_expmap[expmapInd[j_idx]]
        
        # 将 ExpMap 转换为 3x3 旋转矩阵 (局部坐标系)
        R = data_utils.expmap2rotmat(r)
        
        # 将旋转矩阵转换为 3 维欧拉角 (弧度)
        euler_rad = data_utils.rotmat2euler(R)
        
        # 转换为角度度数并存储
        euler_deg = np.degrees(euler_rad)
        euler_angles_seq[name].append(euler_deg)

# ================= 4. 统计计算与可视化 =================
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('Variance of Euler Angles in Uniaxial Joints (H3.6M)', fontsize=16)
axes = axes.flatten()

print("\n" + "="*50)
print("🎯 局部坐标系下欧拉角统计 (单位: 度°)")
print("="*50)

for idx, (name, angles_list) in enumerate(euler_angles_seq.items()):
    angles_arr = np.array(angles_list) # shape: (num_frames, 3)
    
    # 计算方差和极差 (Max - Min)
    variances = np.var(angles_arr, axis=0)
    ranges = np.ptp(angles_arr, axis=0)
    
    print(f"\n[{name}]")
    axis_names = ['X-Axis', 'Y-Axis', 'Z-Axis']
    for i in range(3):
        print(f"  {axis_names[i]}: 方差 = {variances[i]:8.2f} | 极差(活动范围) = {ranges[i]:6.2f}°")
        
    # 绘制柱状图
    ax = axes[idx]
    x_pos = np.arange(len(axis_names))
    
    # 标出主轴 (方差最大的轴) 和副轴 (违禁轴)
    colors = ['red' if v == max(variances) else 'gray' for v in variances]
    bars = ax.bar(x_pos, variances, color=colors, alpha=0.7)
    
    ax.set_xticks(x_pos)
    ax.set_xticklabels(axis_names)
    ax.set_ylabel('Variance (deg^2)')
    ax.set_title(name)
    
    # 在柱子上添加数值标签
    for bar, var, rng in zip(bars, variances, ranges):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'Var: {var:.1f}\nRng: {rng:.1f}°',
                ha='center', va='bottom', fontsize=9)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()
