import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# ================= 0. 核心路径与 BUG 修复 =================
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

# 【强行修复原作者的 BUG】
from utils import data_utils
# 如果发现 data_utils 里面没有 expmap2rotmat，就把 xrotmat 强行赋给它
if not hasattr(data_utils, 'expmap2rotmat'):
    data_utils.expmap2rotmat = data_utils.xrotmat

import forward_kinematics

# ================= 1. 数据加载 =================
file_path = r"C:\Users\dell\Desktop\论文相关\HisRepItself-master\datasets\h3.6m\S1\directions_2.txt"

try:
    data = np.loadtxt(file_path, delimiter=',', encoding='utf-8')
except UnicodeDecodeError:
    data = np.loadtxt(file_path, delimiter=',', encoding='gbk')

print(f"原始旋转数据形状: {data.shape}")

frame_idx = 101  # 测试第 102 帧
frame_expmap = data[frame_idx] 

# ================= 2. 正向运动学转换 =================
parent, offset, rotInd, expmapInd = forward_kinematics._some_variables()
xyz_3d = forward_kinematics.fkl(frame_expmap, parent, offset, rotInd, expmapInd)
print(f"转换后的 3D 物理坐标形状: {xyz_3d.shape}")

# ================= 3. 3D 可视化 =================
joints_left = [6, 7, 8, 9, 10, 16, 17, 18, 19, 20, 21, 22, 23]
joints_right = [1, 2, 3, 4, 5, 24, 25, 26, 27, 28, 29, 30, 31]

fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(111, projection='3d')

# 3.1 绘制骨骼连线
for i in range(len(parent)):
    p_idx = parent[i]
    if p_idx != -1: 
        x_coords = [xyz_3d[i][0], xyz_3d[p_idx][0]]
        y_coords = [xyz_3d[i][1], xyz_3d[p_idx][1]]
        z_coords = [xyz_3d[i][2], xyz_3d[p_idx][2]]
        
        if i in joints_left or p_idx in joints_left: line_color = 'blue'
        elif i in joints_right or p_idx in joints_right: line_color = 'red'
        else: line_color = 'green'
        
        ax.plot(x_coords, y_coords, z_coords, color=line_color, linewidth=2.5)

# 3.2 绘制关节点并标上序号
for i in range(len(xyz_3d)):
    x, y, z = xyz_3d[i]
    
    if i in joints_left: point_color = 'blue'
    elif i in joints_right: point_color = 'red'
    else: point_color = 'green'
    
    ax.scatter(x, y, z, c=point_color, marker='o', s=25)
    ax.text(x, y, z, f' {i}', color='black', fontsize=15)

# ================= 4. GitHub 同款等比例视角 =================
mid_x = (xyz_3d[:, 0].max() + xyz_3d[:, 0].min()) * 0.5
mid_y = (xyz_3d[:, 1].max() + xyz_3d[:, 1].min()) * 0.5
mid_z = (xyz_3d[:, 2].max() + xyz_3d[:, 2].min()) * 0.5
max_range = np.array([
    xyz_3d[:, 0].max() - xyz_3d[:, 0].min(),
    xyz_3d[:, 1].max() - xyz_3d[:, 1].min(),
    xyz_3d[:, 2].max() - xyz_3d[:, 2].min()
]).max() / 2.0

ax.set_xlim(mid_x - max_range, mid_x + max_range)
ax.set_ylim(mid_y - max_range, mid_y + max_range)
ax.set_zlim(mid_z - max_range, mid_z + max_range)

ax.view_init(elev=15, azim=45)
ax.set_xlabel('X Axis')
ax.set_ylabel('Y Axis')
ax.set_zlabel('Z Axis')
plt.title("H3.6M True 3D Physics Skeleton")

plt.show()
