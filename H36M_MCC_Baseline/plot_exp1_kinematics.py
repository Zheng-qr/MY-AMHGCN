import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import os
from torch.utils.data import DataLoader
from models.config import config
from models.HypergraphModel import HypergraphRep as Model
from datasets_setting.h36m_eval import Datasets as H36MEval

# ================= 1. 关节点精细化分组 =================
CORE_JOINTS = [0, 1, 6, 11, 12, 13, 16, 24] 
MIDDLE_JOINTS = [2, 7, 18, 26]             
TERMINAL_JOINTS = [3, 4, 8, 9, 19, 20, 27, 28] 

PELVIS = 0
ANKLES = [3, 8]
WRISTS = [19, 27]

# 25 个时间点 (40ms, 80ms, ..., 1000ms)
TIME_MS = [40 * i for i in range(1, 26)]

def get_dct_matrix(N):
    dct_m = np.eye(N)
    for k in np.arange(N):
        for i in np.arange(N):
            w = np.sqrt(2 / N)
            if k == 0: w = np.sqrt(1 / N)
            dct_m[k, i] = w * np.cos(np.pi * (i + 1 / 2) * k / N)
    idct_m = np.linalg.inv(dct_m)
    return dct_m, idct_m

dct_m, idct_m = get_dct_matrix(config.motion.input_length_dct)
dct_m = torch.tensor(dct_m).float().cuda().unsqueeze(0)
idct_m = torch.tensor(idct_m).float().cuda().unsqueeze(0)

def extract_kinematics_full(model, dataloader):
    model.eval()
    joint_used_xyz = np.array([2,3,4,5,7,8,9,10,12,13,14,15,17,18,19,21,22,25,26,27,29,30]).astype(np.int64)
    joint_to_ignore = np.array([16, 20, 23, 24, 28, 31]).astype(np.int64)
    joint_equal = np.array([13, 19, 22, 13, 27, 30]).astype(np.int64)

    err_core_sum = np.zeros(25)
    err_mid_sum = np.zeros(25)
    err_term_sum = np.zeros(25)
    err_rel_ankle_sum = np.zeros(25)
    err_rel_wrist_sum = np.zeros(25)
    
    num_samples = 0
    for (motion_input, motion_target) in dataloader:
        motion_input = motion_input.cuda()
        b, l, c = motion_input.shape
        num_samples += b

        motion_input = motion_input.reshape(b, l, 32, 3)
        motion_input = motion_input[:, :, joint_used_xyz].reshape(b, l, -1)
        outputs = []
        # ======= 找到这两行原始代码 =======
        # step = config.motion.target_length_train
        # num_step = 1 if step == 25 else 25 // step + 1

        # ======= 替换为以下代码，强行接管推理步长 =======
        # 在这里手动修改测试步长！比如改为 8
        override_test_step = 25
        step = override_test_step
        num_step = 1 if step == 25 else 25 // step + 1
        
        for idx in range(num_step):
            with torch.no_grad():
                motion_input_ = torch.matmul(dct_m[:, :, :config.motion.input_length], motion_input.clone().cuda()) if config.deriv_input else motion_input.clone()
                output = model(motion_input_)
                output = torch.matmul(idct_m[:, :config.motion.input_length, :], output)[:, :step, :]
                if config.deriv_output: output = output + motion_input[:, -1:, :].repeat(1, step, 1)

            output = output.reshape(-1, 22*3).reshape(b, step, -1)
            outputs.append(output)
            motion_input = torch.cat([motion_input[:, step:], output], axis=1)
        
        motion_pred = torch.cat(outputs, axis=1)[:, :25]
        motion_target = motion_target.detach()
        motion_gt = motion_target.clone()
        motion_pred = motion_pred.detach().cpu()
        pred_rot = motion_pred.clone().reshape(b, 25, config._curUsed.node_n, 3)
        motion_pred = motion_target.clone().reshape(b, 25, 32, 3)
        motion_pred[:, :, joint_used_xyz] = pred_rot
        tmp = motion_gt.clone().reshape(b, 25, 32, 3)
        tmp[:, :, joint_used_xyz] = motion_pred[:, :, joint_used_xyz]
        motion_pred = tmp
        motion_pred[:, :, joint_to_ignore] = motion_pred[:, :, joint_equal]

        motion_pred = motion_pred.reshape(b, 25, 32, 3) * 1000
        motion_gt = motion_gt.reshape(b, 25, 32, 3) * 1000

        # 分组误差
        err_abs = torch.norm(motion_pred - motion_gt, dim=3)
        err_core_sum += err_abs[:, :, CORE_JOINTS].mean(dim=2).sum(dim=0).cpu().numpy()
        err_mid_sum += err_abs[:, :, MIDDLE_JOINTS].mean(dim=2).sum(dim=0).cpu().numpy()
        err_term_sum += err_abs[:, :, TERMINAL_JOINTS].mean(dim=2).sum(dim=0).cpu().numpy()

        # 相对锚定误差
        pred_rel = motion_pred - motion_pred[:, :, PELVIS:PELVIS+1, :]
        gt_rel = motion_gt - motion_gt[:, :, PELVIS:PELVIS+1, :]
        err_rel = torch.norm(pred_rel - gt_rel, dim=3)
        err_rel_ankle_sum += err_rel[:, :, ANKLES].mean(dim=2).sum(dim=0).cpu().numpy()
        err_rel_wrist_sum += err_rel[:, :, WRISTS].mean(dim=2).sum(dim=0).cpu().numpy()

    return {
        'core': err_core_sum / num_samples,
        'mid': err_mid_sum / num_samples,
        'term': err_term_sum / num_samples,
        'rel_ankle': err_rel_ankle_sum / num_samples,
        'rel_wrist': err_rel_wrist_sum / num_samples
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline-pth', type=str, required=True)
    parser.add_argument('--centric-pth', type=str, required=True)
    args = parser.parse_args()

    config._curUsed = config.h36m
    config.motion_mlp.num_layers = 64
    config.motion.target_length = config.motion.target_length_eval
    
    actions = ["walking", "eating", "smoking", "discussion", "directions", "greeting", "phoning", "posing", "purchases", "sitting", "sittingdown", "takingphoto", "waiting", "walkingdog", "walkingtogether"]
    test_datasets = [H36MEval(config, actions=[act], split=2, data_aug=False) for act in actions]
    combined_dataset = torch.utils.data.ConcatDataset(test_datasets)
    dataloader = DataLoader(combined_dataset, batch_size=256, num_workers=0, shuffle=False)

    # ================= 修复：老老实实拆步加载 Baseline 模型 =================
    print("Evaluating Baseline Model...")
    config.ablation_mode = 'baseline'
    model_b = Model(config).cuda()
    model_b.load_state_dict(torch.load(args.baseline_pth), strict=True)
    res_b = extract_kinematics_full(model_b, dataloader)

    # ================= 修复：老老实实拆步加载 Centric 模型 =================
    print("Evaluating Centric Model...")
    config.ablation_mode = 'centric'
    model_c = Model(config).cuda()
    model_c.load_state_dict(torch.load(args.centric_pth), strict=True)
    res_c = extract_kinematics_full(model_c, dataloader)

    # ================= 计算差值 (Improvement = Baseline - Centric) =================
    diff_core = res_b['core'] - res_c['core']
    diff_mid = res_b['mid'] - res_c['mid']
    diff_term = res_b['term'] - res_c['term']
    diff_ankle = res_b['rel_ankle'] - res_c['rel_ankle']
    diff_wrist = res_b['rel_wrist'] - res_c['rel_wrist']

    # ================= 绘图 1: 分组改进量 =================
    plt.figure(figsize=(10, 6))
    plt.axhline(0, color='black', linewidth=1.5, alpha=0.5, linestyle='--') # 零基准线
    plt.plot(TIME_MS, diff_core, 'g-o', linewidth=3, markersize=4, label='Core Improvement (Pelvis/Spine)')
    plt.plot(TIME_MS, diff_mid, 'b-o', linewidth=3, markersize=4, label='Middle Improvement (Knee/Elbow)')
    plt.plot(TIME_MS, diff_term, 'r-o', linewidth=3, markersize=4, label='Terminal Improvement (Ankle/Wrist)')
    
    plt.title("Error Reduction by Centric Topology (Higher is Better)", fontsize=16, fontweight='bold')
    plt.xlabel("Prediction Horizon (ms)", fontsize=14)
    plt.ylabel("Improvement over Baseline (mm)", fontsize=14)
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig("Fig1_Error_Reduction_Trend.png", dpi=300)

    # ================= 绘图 2: 锚定效应改进量 =================
    plt.figure(figsize=(10, 6))
    plt.axhline(0, color='black', linewidth=1.5, alpha=0.5, linestyle='--')
    plt.plot(TIME_MS, diff_ankle, color='orange', marker='s', linewidth=3, markersize=4, label='Ankle-Pelvis Anchoring Improvement')
    plt.plot(TIME_MS, diff_wrist, color='purple', marker='s', linewidth=3, markersize=4, label='Wrist-Pelvis Anchoring Improvement')

    plt.title("Anchoring Improvement: Relative Error Reduction", fontsize=16, fontweight='bold')
    plt.xlabel("Prediction Horizon (ms)", fontsize=14)
    plt.ylabel("Reduction in Relative Error (mm)", fontsize=14)
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig("Fig2_Anchoring_Improvement.png", dpi=300)

    print("Success! High-res improvement figures saved.")
