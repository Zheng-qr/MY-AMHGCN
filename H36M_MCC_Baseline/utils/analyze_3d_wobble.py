import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# ================= 0. 核心路径与准备 =================
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

import data_utils
import forward_kinematics

if not hasattr(data_utils, 'expmap2rotmat'):
    data_utils.expmap2rotmat = data_utils.xrotmat

# ================= 1. 最终正确版核心函数：拟合平均平面计算侧摆 =================
def calc_wobble_correct(p_parent, p_joint, p_child, debug_print=False):
    """
    正确逻辑：
    1. 所有帧父骨骼统一对齐到Z轴，剥离全局朝向
    2. SVD拟合所有帧的平均屈伸平面
    3. 计算单帧偏离平均平面的角度，即纯侧摆角
    """
    num_frames = p_parent.shape[0]
    aligned_children = []
    
    # ========== 第一步：所有帧的父骨骼统一对齐到Z轴 ==========
    for t in range(num_frames):
        v_parent = p_parent[t] - p_joint[t]
        v_child = p_child[t] - p_joint[t]
        
        v_parent_norm = v_parent / (np.linalg.norm(v_parent) + 1e-8)
        v_child_norm = v_child / (np.linalg.norm(v_child) + 1e-8)
        
        # Rodrigues旋转：父骨骼对齐到Z轴
        target_z = np.array([0.0, 0.0, 1.0])
        cross_prod = np.cross(v_parent_norm, target_z)
        sin_angle = np.linalg.norm(cross_prod)
        cos_angle = np.dot(v_parent_norm, target_z)
        
        if sin_angle > 1e-6:
            axis = cross_prod / sin_angle
            K = np.array([
                [0, -axis[2], axis[1]],
                [axis[2], 0, -axis[0]],
                [-axis[1], axis[0], 0]
            ])
            R = np.eye(3) + sin_angle * K + (1 - cos_angle) * (K @ K)
        else:
            R = np.eye(3) if cos_angle > 0 else -np.eye(3)
        
        # 对齐子骨骼
        aligned_child = R @ v_child_norm
        aligned_children.append(aligned_child)
    
    aligned_children = np.array(aligned_children)
    
    # ========== 第二步：SVD拟合所有帧的平均屈伸平面 ==========
    # 理想单轴关节：所有子骨骼向量分布在一个2D平面内
    # 最小奇异值对应的右奇异向量，就是平面的法向量
    _, S, Vh = np.linalg.svd(aligned_children)
    plane_normal = Vh[2, :]  # 平均屈伸平面的法向量
    
    # 【监测】打印奇异值分布，验证平面拟合是否正确
    if debug_print:
        print(f"\n=== 奇异值分布 ===")
        print(f"σ1: {S[0]:.2f} | σ2: {S[1]:.2f} | σ3: {S[2]:.6f}")
        print(f"σ2/σ3 比值: {S[1]/(S[2]+1e-8):.2f} (正常应>10，代表二维平面分布)")
        print(f"平均平面法向量: {plane_normal.round(6)}")
    
    # ========== 第三步：计算每一帧偏离平均平面的侧摆角 ==========
    wobble_angles = []
    for t in range(num_frames):
        v = aligned_children[t]
        # 子骨骼与法向量的点积 = sin(侧摆角)
        wobble_sin = np.dot(v, plane_normal)
        wobble_angle = np.degrees(np.arcsin(np.clip(wobble_sin, -1.0, 1.0)))
        wobble_angles.append(wobble_angle)
        
        # 【监测】每200帧打印一次
        if debug_print and t % 200 == 0:
            print(f"[帧 {t}] 侧摆角: {wobble_angle:.4f}°")
    
    wobble_angles = np.array(wobble_angles)
    wobble_angles -= np.mean(wobble_angles)  # 平移均值到0，消除法向量符号影响
    
    return wobble_angles

# ================= 2. 数据加载与 3D 转换 =================
file_path = r"C:\Users\dell\Desktop\论文相关\HisRepItself-master\datasets\h3.6m\S1\directions_2.txt"
try:
    data = np.loadtxt(file_path, delimiter=',', encoding='utf-8')
except UnicodeDecodeError:
    data = np.loadtxt(file_path, delimiter=',', encoding='gbk')

parent, offset, rotInd, expmapInd = forward_kinematics._some_variables()

print("正在执行 3D 坐标转换...")
xyz_seq = np.array([forward_kinematics.fkl(frame, parent, offset, rotInd, expmapInd) for frame in data])

# ================= 3. 定义靶点拓扑关系 =================
wobble_targets = {
    'Right Knee': (1, 2, 3),    # 髋->膝->踝
    'Left Knee':  (6, 7, 8),    # 髋->膝->踝
    'Right Elbow': (25, 26, 27), # 肩->肘->腕
    'Left Elbow':  (17, 18, 19)  # 肩->肘->腕
}

# ================= 4. 计算与可视化 =================
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('Correct Lateral Wobble: Average Plane Fitting', fontsize=16)
axes = axes.flatten()

print("\n🎯 最终正确版 侧摆角度统计:")
print("="*50)

for idx, (name, nodes) in enumerate(wobble_targets.items()):
    p_par, p_jnt, p_chd = nodes
    
    # 对手肘开启详细监测
    debug_flag = (idx == 2 or idx == 3)
    wobble_angles = calc_wobble_correct(
        xyz_seq[:, p_par, :], xyz_seq[:, p_jnt, :], xyz_seq[:, p_chd, :],
        debug_print=debug_flag
    )
    
    variance = np.var(wobble_angles)
    rng = np.ptp(wobble_angles)
    
    print(f"[{name}] -> 方差: {variance:.2f} | 极差(Range): {rng:.2f}°")
    
    # 绘图
    ax = axes[idx]
    ax.plot(wobble_angles, color='teal', alpha=0.8, linewidth=1.2)
    ax.set_title(f"{name}\nVariance: {variance:.2f} | Range: {rng:.2f}°")
    ax.set_xlabel('Frame')
    ax.set_ylabel('Lateral Wobble Angle (deg)')
    ax.axhline(0, color='black', linestyle='--', linewidth=1)
    ax.grid(True, linestyle=':', alpha=0.5)
    
    # 统一Y轴范围，适配真实侧摆的幅度
    max_val = max(abs(np.max(wobble_angles)), abs(np.min(wobble_angles)))
    y_lim = max(5, max_val * 1.2)
    ax.set_ylim(-y_lim, y_lim)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()
