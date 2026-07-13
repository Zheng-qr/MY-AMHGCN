import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import pandas as pd
from torch.utils.data import DataLoader
from models.config import config
from models.HypergraphModel import HypergraphRep as Model
from datasets_setting.h36m_eval import Datasets as H36MEval

# 取前 25 帧 (1 到 25)
FRAMES = np.arange(1, 26)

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

def extract_first_pass_autopsy(model, dataloader):
    """
    【尸检核心逻辑】: 剥离自回归循环！
    只做一次 Forward，直接读取前 25 帧的原生输出，计算逐帧误差。
    """
    model.eval()
    joint_used_xyz = np.array([2,3,4,5,7,8,9,10,12,13,14,15,17,18,19,21,22,25,26,27,29,30]).astype(np.int64)
    joint_to_ignore = np.array([16, 20, 23, 24, 28, 31]).astype(np.int64)
    joint_equal = np.array([13, 19, 22, 13, 27, 30]).astype(np.int64)

    err_sum_per_frame = np.zeros(25)
    num_samples = 0
    
    for (motion_input, motion_target) in dataloader:
        motion_input = motion_input.cuda()
        b, l, c = motion_input.shape
        num_samples += b

        motion_input = motion_input.reshape(b, l, 32, 3)
        motion_input = motion_input[:, :, joint_used_xyz].reshape(b, l, -1)
        
        # ================= 核心手术区 =================
        # 不使用任何 step 循环，直接一口气预测并截取前 25 帧！
        with torch.no_grad():
            motion_input_ = torch.matmul(dct_m[:, :, :config.motion.input_length], motion_input.clone().cuda()) if getattr(config, 'deriv_input', False) else motion_input.clone()
            
            output = model(motion_input_) # 吐出完整的频域序列
            
            # 直接取前 25 帧的还原结果
            output = torch.matmul(idct_m[:, :config.motion.input_length, :], output)[:, :25, :]
            if getattr(config, 'deriv_output', False): 
                output = output + motion_input[:, -1:, :].repeat(1, 25, 1)

        motion_pred = output.reshape(b, 25, -1)
        # ==============================================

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

        # 计算全身平均逐帧误差
        err_abs = torch.norm(motion_pred - motion_gt, dim=3)
        err_sum_per_frame += err_abs.mean(dim=2).sum(dim=0).cpu().numpy()

    return err_sum_per_frame / num_samples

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

    print("Running Autopsy on Baseline Model...")
    config.ablation_mode = 'baseline'
    model_b = Model(config).cuda()
    model_b.load_state_dict(torch.load(args.baseline_pth), strict=True)
    res_b = extract_first_pass_autopsy(model_b, dataloader)
    
    print("Running Autopsy on Centric Model...")
    config.ablation_mode = 'centric'
    model_c = Model(config).cuda()
    model_c.load_state_dict(torch.load(args.centric_pth), strict=True)
    res_c = extract_first_pass_autopsy(model_c, dataloader)

    # ================= 终端打印核心证据 =================
    df = pd.DataFrame(index=[f"Frame_{i}" for i in FRAMES])
    df['Baseline_Raw_Error'] = np.round(res_b, 2)
    df['Centric_Raw_Error'] = np.round(res_c, 2)
    
    print("\n" + "="*50)
    print(" 【第一口输出的逐帧尸检报告】 ")
    print(" 请死死盯住 Frame_10 到 Frame_11 的数值跳变！")
    print("="*50)
    print(df.to_string())

    # ================= 绘制尸检报告图 =================
    plt.figure(figsize=(12, 6))
    
    plt.plot(FRAMES, res_b, color='blue', linestyle='--', linewidth=2, marker='o', markersize=4, label='Baseline (No Autoregressive)')
    plt.plot(FRAMES, res_c, color='red', linestyle='-', linewidth=2.5, marker='s', markersize=4, label='Centric (No Autoregressive)')
    
    # 画出那道致命的“结界”
    plt.axvline(x=10, color='black', linestyle=':', linewidth=2, label='Training Loss Boundary (Frame 10)')
    plt.text(10.2, max(res_b.max(), res_c.max()) * 0.8, '<- Unconstrained "Garbage" Data Begins', color='black', fontsize=12, fontweight='bold')

    plt.title("First-Pass Autopsy: Investigating the Loss Blind Spot", fontsize=16, fontweight='bold')
    plt.xlabel("Frame Sequence (1 to 25)", fontsize=14)
    plt.ylabel("Raw Absolute MPJPE (mm)", fontsize=14)
    plt.xticks(FRAMES)
    plt.grid(True, linestyle='-', alpha=0.3)
    plt.legend(loc='upper left', fontsize=12)
    plt.tight_layout()
    plt.savefig("Fig_First_Pass_Autopsy.png", dpi=300)
    print("\n[Success] Autopsy graph saved to Fig_First_Pass_Autopsy.png")
