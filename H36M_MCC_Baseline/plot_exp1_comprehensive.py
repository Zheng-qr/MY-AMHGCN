import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import math
import pandas as pd
from torch.utils.data import DataLoader
from models.config import config
from models.HypergraphModel import HypergraphRep as Model
from datasets_setting.h36m_eval import Datasets as H36MEval

# ================= 1. 关节点精细化分组 =================
CORE_JOINTS = [0, 1, 6, 11, 12, 13, 16, 24] 
MIDDLE_JOINTS = [2, 7, 18, 26]             
TERMINAL_JOINTS = [3, 4, 8, 9, 19, 20, 27, 28] 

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

def extract_comprehensive_data(model, dataloader, override_step):
    """
    提取指定步长下的所有关节群的绝对误差数据
    """
    model.eval()
    joint_used_xyz = np.array([2,3,4,5,7,8,9,10,12,13,14,15,17,18,19,21,22,25,26,27,29,30]).astype(np.int64)
    joint_to_ignore = np.array([16, 20, 23, 24, 28, 31]).astype(np.int64)
    joint_equal = np.array([13, 19, 22, 13, 27, 30]).astype(np.int64)

    err_core_sum = np.zeros(25)
    err_mid_sum = np.zeros(25)
    err_term_sum = np.zeros(25)
    num_samples = 0
    
    for (motion_input, motion_target) in dataloader:
        motion_input = motion_input.cuda()
        b, l, c = motion_input.shape
        num_samples += b

        motion_input = motion_input.reshape(b, l, 32, 3)
        motion_input = motion_input[:, :, joint_used_xyz].reshape(b, l, -1)
        outputs = []
        
        step = override_step
        num_step = math.ceil(25 / step) 
        
        for idx in range(num_step):
            with torch.no_grad():
                motion_input_ = torch.matmul(dct_m[:, :, :config.motion.input_length], motion_input.clone().cuda()) if getattr(config, 'deriv_input', False) else motion_input.clone()
                output = model(motion_input_)
                output = torch.matmul(idct_m[:, :config.motion.input_length, :], output)[:, :step, :]
                if getattr(config, 'deriv_output', False): output = output + motion_input[:, -1:, :].repeat(1, step, 1)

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

        err_abs = torch.norm(motion_pred - motion_gt, dim=3)
        err_core_sum += err_abs[:, :, CORE_JOINTS].mean(dim=2).sum(dim=0).cpu().numpy()
        err_mid_sum += err_abs[:, :, MIDDLE_JOINTS].mean(dim=2).sum(dim=0).cpu().numpy()
        err_term_sum += err_abs[:, :, TERMINAL_JOINTS].mean(dim=2).sum(dim=0).cpu().numpy()

    return {
        'core': err_core_sum / num_samples,
        'mid': err_mid_sum / num_samples,
        'term': err_term_sum / num_samples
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

    print("Loading Baseline Model...")
    config.ablation_mode = 'baseline'
    model_b = Model(config).cuda()
    model_b.load_state_dict(torch.load(args.baseline_pth), strict=True)
    
    print("Loading Centric Model...")
    config.ablation_mode = 'centric'
    model_c = Model(config).cuda()
    model_c.load_state_dict(torch.load(args.centric_pth), strict=True)

    test_steps = [8, 10, 12]
    all_results = {}

    for s in test_steps:
        print(f"Extracting data for Step Size = {s}...")
        all_results[f'Base_Step{s}'] = extract_comprehensive_data(model_b, dataloader, s)
        all_results[f'Centric_Step{s}'] = extract_comprehensive_data(model_c, dataloader, s)

    # ================= 构建终极 CSV 表格 =================
    df = pd.DataFrame(index=[f"{t}ms" for t in TIME_MS])
    
    for s in test_steps:
        for model_type in ['Base', 'Centric']:
            key = f"{model_type}_Step{s}"
            df[f'{key}_Core'] = np.round(all_results[key]['core'], 2)
            df[f'{key}_Mid'] = np.round(all_results[key]['mid'], 2)
            df[f'{key}_Term'] = np.round(all_results[key]['term'], 2)

    csv_name = "Comprehensive_Autoregressive_Data.csv"
    df.to_csv(csv_name)
    print(f"\n[Success] Data exported to {csv_name}")

    # ================= 绘图：四肢末端的崩溃证明 =================
    plt.figure(figsize=(14, 7))
    
    colors = {8: 'blue', 10: 'green', 12: 'red'}
    for s in test_steps:
        # 画 Baseline 的末端误差
        plt.plot(TIME_MS, all_results[f'Base_Step{s}']['term'], color=colors[s], linestyle='--', linewidth=2, alpha=0.6, label=f'Baseline Term (Step={s})')
        # 画 Centric 的末端误差
        plt.plot(TIME_MS, all_results[f'Centric_Step{s}']['term'], color=colors[s], linestyle='-', linewidth=2.5, marker='o', markersize=4, label=f'Centric Term (Step={s})')

    plt.title("The 'Step 12 Extrapolation Failure' on Terminal Joints", fontsize=16, fontweight='bold')
    plt.xlabel("Prediction Horizon (ms)", fontsize=14)
    plt.ylabel("Absolute Error of Extremities (mm)", fontsize=14)
    plt.grid(True, linestyle='-', alpha=0.3)
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig("Fig_Step12_Extrapolation_Failure.png", dpi=300)
    print("Graph saved to Fig_Step12_Extrapolation_Failure.png")
