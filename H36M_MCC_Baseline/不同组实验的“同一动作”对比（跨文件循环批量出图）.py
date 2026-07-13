import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def plot_final_with_baseline_values(file_dict, output_folder="comparison_with_raw_data"):
    """
    生成对比图，并在顶部数据表中包含 Baseline 的原始数据
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # 1. 读取并准备数据
    baseline_file = file_dict.get("Baseline")
    if not baseline_file or not os.path.exists(baseline_file):
        print("❌ 错误：找不到 Baseline 文件！")
        return
        
    df_base = pd.read_csv(baseline_file)
    df_base.rename(columns={df_base.columns[0]: 'Action'}, inplace=True)
    df_base['Action'] = df_base['Action'].astype(str).str.strip()
    df_base_val = df_base.set_index('Action')

    all_abs_data = []
    all_pct_data = []
    experiments = [k for k in file_dict.keys() if k != "Baseline"]
    time_frames = df_base_val.columns.tolist()

    # 2. 计算差值
    for exp_name in experiments:
        file_path = file_dict[exp_name]
        if not os.path.exists(file_path): continue
            
        df_exp = pd.read_csv(file_path)
        df_exp.rename(columns={df_exp.columns[0]: 'Action'}, inplace=True)
        df_exp['Action'] = df_exp['Action'].astype(str).str.strip()
        df_exp_val = df_exp.set_index('Action')
        
        # 绝对差值与百分比
        df_abs = (df_exp_val - df_base_val).reset_index()
        df_pct = ((df_exp_val - df_base_val) / df_base_val * 100).reset_index()
        
        df_long_abs = pd.melt(df_abs, id_vars=['Action'], var_name='Time', value_name='Value')
        df_long_abs['Experiment'] = exp_name
        all_abs_data.append(df_long_abs)
        
        df_long_pct = pd.melt(df_pct, id_vars=['Action'], var_name='Time', value_name='Value')
        df_long_pct['Experiment'] = exp_name
        all_pct_data.append(df_long_pct)

    df_combined_abs = pd.concat(all_abs_data, ignore_index=True)
    df_combined_pct = pd.concat(all_pct_data, ignore_index=True)
    
    sns.set_theme(style="whitegrid")

    def create_plot(df_data, action_name, metric_type, unit, folder):
        plt.figure(figsize=(13, 9))
        ax = plt.gca()
        
        df_action = df_data[df_data['Action'] == action_name]
        
        # 绘制差值折线
        sns.lineplot(data=df_action, x='Time', y='Value', hue='Experiment', 
                     style='Experiment', markers=True, dashes=True, 
                     linewidth=2.5, markersize=9, ax=ax)
        
        # 绘制零刻度线 (Baseline基准)
        ax.axhline(0, color='black', linestyle='--', linewidth=2, label='Baseline (Reference)')
        
        # 动态调整 Y 轴空间，给顶部表格留位置 (实验组越多，留白越多)
        y_min, y_max = ax.get_ylim()
        y_range = y_max - y_min if y_max != y_min else 1.0
        # 预留空间计算：(实验组数量 + 1个Baseline行) * 行高
        num_rows = len(experiments) + 1
        ax.set_ylim(y_min, y_max + y_range * (0.15 * num_rows)) 
        
        # ----- 核心：在顶部绘制包含 Baseline 的原始数据表 -----
        text_start_y = y_max + y_range * 0.05
        line_height = y_range * 0.12
        
        # 第一步：先写 Baseline 的原始数据 (用黑色标注)
        ax.text(-0.6, text_start_y + (num_rows - 1) * line_height, 
                "Baseline (Raw):", color='black', fontweight='bold', fontsize=11, ha='right')
        
        for j, t_frame in enumerate(time_frames):
            raw_val = df_base_val.loc[action_name, t_frame]
            ax.text(j, text_start_y + (num_rows - 1) * line_height, 
                    f"{raw_val:.2f}", color='black', fontweight='bold', fontsize=10, 
                    ha='center', va='bottom', bbox=dict(facecolor='lightgray', alpha=0.3, edgecolor='none'))

        # 第二步：写各实验组的差值数据
        colors = sns.color_palette()
        for i, exp in enumerate(experiments):
            exp_color = colors[i % len(colors)]
            ax.text(-0.6, text_start_y + (len(experiments) - 1 - i) * line_height, 
                    f"{exp} (Delta):", color=exp_color, fontweight='bold', fontsize=11, ha='right')
            
            for j, t_frame in enumerate(time_frames):
                val = df_action[(df_action['Experiment'] == exp) & (df_action['Time'] == t_frame)]['Value'].values[0]
                text_str = f"{val:+.2f}{unit}" 
                ax.text(j, text_start_y + (len(experiments) - 1 - i) * line_height, 
                        text_str, color=exp_color, fontweight='bold', fontsize=10, ha='center', va='bottom')

        # -----------------------------------------------
        
        plt.title(f'Action: {action_name.upper()} - Performance Analysis', fontsize=16, fontweight='bold', pad=30)
        plt.xlabel('Time Frame (ms)', fontsize=14, fontweight='bold')
        ylabel_text = 'Absolute Error Delta' if unit == '' else 'Improvement Percentage (%)'
        plt.ylabel(f'{ylabel_text}\n<-- Better (Negative) | Worse (Positive) -->', fontsize=12, fontweight='bold')
        
        plt.legend(title='Experiments', bbox_to_anchor=(1.02, 1), loc='upper left')
        plt.tight_layout()
        
        save_name = f"{action_name.replace(' ', '_')}_{'abs' if unit=='' else 'pct'}.png"
        plt.savefig(os.path.join(folder, save_name), dpi=300, bbox_inches='tight')
        plt.close()

    # 3. 执行生成
    actions = df_base_val.index.unique()
    for action in actions:
        create_plot(df_combined_abs, action, 'Abs', '', output_folder)
        create_plot(df_combined_pct, action, 'Pct', '%', output_folder)
        
    print(f"🎉 包含原始数据的图表已全部生成！请查看目录：'{output_folder}'")

# --- 配置与运行 ---
experiment_files = {
    "Baseline": "test_results_detailed_baseline.csv",
    "Centric": "test_results_detailed_centric.csv",
    "Mirror": "test_results_detailed_mirror.csv",
    "Cross": "test_results_detailed_cross.csv"
}

plot_final_with_baseline_values(experiment_files)
