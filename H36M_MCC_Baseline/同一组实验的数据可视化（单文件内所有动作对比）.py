import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def plot_single_experiment_distinct(csv_file, output_image_name):
    """
    可视化单个实验文件中的所有动作数据（高对比度颜色版）
    """
    # 1. 读取与数据清洗
    df = pd.read_csv(csv_file)
    df.rename(columns={df.columns[0]: 'Action'}, inplace=True)
    
    # 2. 宽表转长表
    df_long = pd.melt(df, id_vars=['Action'], var_name='Time', value_name='Error')
    
    # 3. 获取动作数量，设置高对比度调色板
    actions = df_long['Action'].unique()
    num_actions = len(actions)
    
    # 使用 'tab20' 调色板，专门针对 10-20 个类别的分类数据
    # 如果你的动作超过 20 个，可以使用 sns.color_palette("husl", num_actions)
    custom_palette = sns.color_palette("tab20", num_actions)
    
    # 4. 设置画图风格
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(14, 8)) # 稍微加宽一点画布，给图例留出更多空间
    
    # 5. 画折线图：加入自定义调色板，并开启 style 参数让每个动作有不同标记
    # style='Action' 会自动为不同动作分配不同的线型/标记
    sns.lineplot(data=df_long, x='Time', y='Error', hue='Action', 
                 palette=custom_palette, style='Action', 
                 markers=True, dashes=False, linewidth=2.5, markersize=8)
    
    # 6. 设置图表标题和标签
    plt.title(f'Pose Estimation Error Over Time ({csv_file})', fontsize=16, fontweight='bold')
    plt.xlabel('Time Frame', fontsize=14)
    plt.ylabel('Mean Per Joint Position Error (MPJPE)', fontsize=14)
    
    # 7. 优化图例：分成两列显示，防止太长超出屏幕
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0., 
               ncol=1, title="Actions", title_fontsize='13', fontsize='11')
    
    plt.tight_layout() 
    
    # 8. 保存与展示
    plt.savefig(output_image_name, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"高对比度图表已成功保存为: {output_image_name}")

# --- 运行代码 ---
plot_single_experiment_distinct('test_results_detailed_centric.csv', 'centric_all_actions_distinct.png')
