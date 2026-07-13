import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import os

# 标准 H3.6M 32 关节点父子拓扑树
H36M_32_PARENT = [-1, 0, 1, 2, 3, 4, 0, 6, 7, 8, 9, 0, 11, 12, 13, 14, 13,
                  16, 17, 18, 19, 20, 21, 20, 13, 24, 25, 26, 27, 28, 29, 28]

# 左右关节定义
JOINTS_LEFT = [6, 7, 8, 9, 10, 16, 17, 18, 19, 20, 21, 22, 23]
JOINTS_RIGHT = [1, 2, 3, 4, 5, 24, 25, 26, 27, 28, 29, 30, 31]

def plot_3d_skeleton(pose_gt, pose_pred, save_path="pose_vis.png"):
    """
    生成三视图+3D视图的叠影对比图
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # 将米转换为毫米
    pose_gt = pose_gt * 1000.0
    pose_pred = pose_pred * 1000.0
    
    fig = plt.figure(figsize=(16, 16))
    
    # 计算全局边界以保持比例一致
    min_vals = np.minimum(pose_gt.min(axis=0), pose_pred.min(axis=0))
    max_vals = np.maximum(pose_gt.max(axis=0), pose_pred.max(axis=0))
    mid_vals = (max_vals + min_vals) / 2
    max_range = (max_vals - min_vals).max() / 2.0

    # 1. 3D 视图 (左上)
    ax_3d = fig.add_subplot(221, projection='3d')
    _draw_skeleton_3d(ax_3d, pose_gt, pose_pred)
    ax_3d.set_xlim(mid_vals[0] - max_range, mid_vals[0] + max_range)
    ax_3d.set_ylim(mid_vals[1] - max_range, mid_vals[1] + max_range)
    ax_3d.set_zlim(mid_vals[2] - max_range, mid_vals[2] + max_range)
    ax_3d.view_init(elev=20, azim=70) # 调整了 3D 视角使其更直观
    ax_3d.set_title("3D View", fontsize=14, fontweight='bold')
    ax_3d.set_xlabel('X Axis')
    ax_3d.set_ylabel('Y Axis')
    ax_3d.set_zlabel('Z Axis')

    # 2. X-Y 平面俯视图 (右上)
    ax_xy = fig.add_subplot(222)
    _draw_skeleton_2d(ax_xy, pose_gt, pose_pred, dim1=0, dim2=1, title="Top View (X-Y Plane)", xl='X Axis', yl='Y Axis')
    
    # 3. X-Z 平面主视图 (左下)
    ax_xz = fig.add_subplot(223)
    _draw_skeleton_2d(ax_xz, pose_gt, pose_pred, dim1=0, dim2=2, title="Front View (X-Z Plane)", xl='X Axis', yl='Z Axis')
    
    # 4. Z-Y 平面侧视图 (右下)
    ax_zy = fig.add_subplot(224)
    _draw_skeleton_2d(ax_zy, pose_gt, pose_pred, dim1=2, dim2=1, title="Side View (Z-Y Plane)", xl='Z Axis', yl='Y Axis')

    # 添加全局图例
    legend_elements = [
        Line2D([0], [0], color='blue', lw=3, label='Ground Truth (Left)'),
        Line2D([0], [0], color='red', lw=3, label='Ground Truth (Right)'),
        Line2D([0], [0], color='green', lw=3, label='Ground Truth (Torso)'),
        Line2D([0], [0], color='gray', lw=2, linestyle='--', marker='o', markersize=5, label='Prediction (Gray Dotted)')
    ]
    fig.legend(handles=legend_elements, loc='upper center', ncol=4, fontsize=14, bbox_to_anchor=(0.5, 0.98))

    plt.tight_layout(rect=[0, 0, 1, 0.95]) # 留出顶部空间给图例
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

def _draw_skeleton_3d(ax, pose_gt, pose_pred):
    for i in range(len(H36M_32_PARENT)):
        p_idx = H36M_32_PARENT[i]
        if p_idx != -1: 
            # 绘制 Prediction (灰色虚线，放置在底层)
            ax.plot([pose_pred[i, 0], pose_pred[p_idx, 0]], 
                    [pose_pred[i, 1], pose_pred[p_idx, 1]], 
                    [pose_pred[i, 2], pose_pred[p_idx, 2]], 
                    color='gray', linestyle='--', linewidth=2.0, alpha=0.8, zorder=1)

            # 绘制 Ground Truth (亮色实线，放置在顶层)
            if i in JOINTS_LEFT or p_idx in JOINTS_LEFT: line_color = 'blue'
            elif i in JOINTS_RIGHT or p_idx in JOINTS_RIGHT: line_color = 'red'
            else: line_color = 'green'
            
            ax.plot([pose_gt[i, 0], pose_gt[p_idx, 0]], 
                    [pose_gt[i, 1], pose_gt[p_idx, 1]], 
                    [pose_gt[i, 2], pose_gt[p_idx, 2]], 
                    color=line_color, linewidth=3.0, zorder=2)

    # 绘制关节点
    for i in range(len(pose_gt)):
        if i in JOINTS_LEFT: color_gt = 'blue'
        elif i in JOINTS_RIGHT: color_gt = 'red'
        else: color_gt = 'green'
        ax.scatter(pose_pred[i, 0], pose_pred[i, 1], pose_pred[i, 2], c='gray', marker='o', s=15, alpha=0.8, zorder=3)
        ax.scatter(pose_gt[i, 0], pose_gt[i, 1], pose_gt[i, 2], c=color_gt, marker='o', s=35, edgecolors='black', zorder=4)

def _draw_skeleton_2d(ax, pose_gt, pose_pred, dim1, dim2, title, xl, yl):
    for i in range(len(H36M_32_PARENT)):
        p_idx = H36M_32_PARENT[i]
        if p_idx != -1:
            # 绘制 Prediction (灰色虚线)
            ax.plot([pose_pred[i, dim1], pose_pred[p_idx, dim1]], 
                    [pose_pred[i, dim2], pose_pred[p_idx, dim2]], 
                    color='gray', linestyle='--', linewidth=2.0, alpha=0.8, zorder=1)
            
            # 绘制 Ground Truth (亮色实线)
            if i in JOINTS_LEFT or p_idx in JOINTS_LEFT: line_color = 'blue'
            elif i in JOINTS_RIGHT or p_idx in JOINTS_RIGHT: line_color = 'red'
            else: line_color = 'green'
            
            ax.plot([pose_gt[i, dim1], pose_gt[p_idx, dim1]], 
                    [pose_gt[i, dim2], pose_gt[p_idx, dim2]], 
                    color=line_color, linewidth=3.0, zorder=2)
            
    for i in range(len(pose_gt)):
        if i in JOINTS_LEFT: color_gt = 'blue'
        elif i in JOINTS_RIGHT: color_gt = 'red'
        else: color_gt = 'green'
        ax.scatter(pose_pred[i, dim1], pose_pred[i, dim2], c='gray', s=15, alpha=0.8, zorder=3)
        ax.scatter(pose_gt[i, dim1], pose_gt[i, dim2], c=color_gt, s=35, edgecolors='black', zorder=4)

    # 强制等比例缩放，保证2D视图中人物不变形
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    ax.grid(True, linestyle=':', alpha=0.6)
