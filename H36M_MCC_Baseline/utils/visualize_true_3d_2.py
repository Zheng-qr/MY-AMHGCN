import numpy as np
import matplotlib.pyplot as plt
import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

import data_utils
if not hasattr(data_utils, 'expmap2rotmat'):
    data_utils.expmap2rotmat = data_utils.xrotmat
import forward_kinematics

# ================= 1. 数据加载与解算 =================
file_path = r"C:\Users\dell\Desktop\论文相关\HisRepItself-master\datasets\h3.6m\S1\directions_2.txt"

try:
    data = np.loadtxt(file_path, delimiter=',', encoding='utf-8')
except UnicodeDecodeError:
    data = np.loadtxt(file_path, delimiter=',', encoding='gbk')

frame_idx = 101  
frame_expmap = data[frame_idx] 

parent, offset, rotInd, expmapInd = forward_kinematics._some_variables()
# 此时 xyz_32 是包含了全部 32 个节点的原始坐标 (32, 3)
xyz_32 = forward_kinematics.fkl(frame_expmap, parent, offset, rotInd, expmapInd)

# ================= 2. 提取“黄金 17 关节” (核心更新!) =================
# 这是学术界通用的 17 关节在 32 关节中的原始索引号
H36M_17_JOINTS = [0, 1, 2, 3, 6, 7, 8, 12, 13, 14, 15, 17, 18, 19, 25, 26, 27]

# 利用 numpy 的切片，瞬间提取 17 个核心关节，变成 (17, 3) 的矩阵
xyz_17 = xyz_32[H36M_17_JOINTS]

# ================= 3. 为 17 关节重新定义拓扑关系 =================
# 此时索引已经变成了 0 到 16，我们需要告诉代码它们谁连着谁
# 0:骨盆, 1:右髋, 2:右膝, 3:右踝, 4:左髋, 5:左膝, 6:左踝, 
# 7:脊椎, 8:脖子, 9:鼻子/下巴, 10:头顶, 
# 11:左肩, 12:左肘, 13:左腕, 14:右肩, 15:右肘, 16:右腕

parents_17 = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 9, 8, 11, 12, 8, 14, 15]

joints_left_17 = [4, 5, 6, 11, 12, 13]  # 左侧肢体的新索引
joints_right_17 = [1, 2, 3, 14, 15, 16] # 右侧肢体的新索引

# ================= 4. 清爽版 3D 可视化 =================
fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(111, projection='3d')

# 绘制连线
for i in range(len(parents_17)):
    p_idx = parents_17[i]
    if p_idx != -1: 
        x_coords = [xyz_17[i][0], xyz_17[p_idx][0]]
        y_coords = [xyz_17[i][1], xyz_17[p_idx][1]]
        z_coords = [xyz_17[i][2], xyz_17[p_idx][2]]
        
        if i in joints_left_17 or p_idx in joints_left_17: line_color = 'blue'
        elif i in joints_right_17 or p_idx in joints_right_17: line_color = 'red'
        else: line_color = 'green'
        
        ax.plot(x_coords, y_coords, z_coords, color=line_color, linewidth=3.0)

# 绘制节点与纯净的数字
for i in range(len(xyz_17)):
    x, y, z = xyz_17[i]
    
    if i in joints_left_17: point_color = 'blue'
    elif i in joints_right_17: point_color = 'red'
    else: point_color = 'green'
    
    ax.scatter(x, y, z, c=point_color, marker='o', s=40, edgecolors='white')
    # 给数字加了一点点偏移量，让画面更干净
    ax.text(x+10, y+10, z+10, f'{i}', color='black', fontsize=12, fontweight='bold')

# 视角与比例尺控制
mid_x = (xyz_17[:, 0].max() + xyz_17[:, 0].min()) * 0.5
mid_y = (xyz_17[:, 1].max() + xyz_17[:, 1].min()) * 0.5
mid_z = (xyz_17[:, 2].max() + xyz_17[:, 2].min()) * 0.5
max_range = np.array([
    xyz_17[:, 0].max() - xyz_17[:, 0].min(),
    xyz_17[:, 1].max() - xyz_17[:, 1].min(),
    xyz_17[:, 2].max() - xyz_17[:, 2].min()
]).max() / 2.0

ax.set_xlim(mid_x - max_range, mid_x + max_range)
ax.set_ylim(mid_y - max_range, mid_y + max_range)
ax.set_zlim(mid_z - max_range, mid_z + max_range)

ax.view_init(elev=15, azim=45)
ax.set_xlabel('X Axis')
ax.set_ylabel('Y Axis')
ax.set_zlabel('Z Axis')
plt.title("H3.6M Clean 17-Joint Skeleton (ST-GCN Standard)")

plt.show()
