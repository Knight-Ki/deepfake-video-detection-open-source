#!/usr/bin/env python
"""
精简版可视化代码：论证α=0.2选择的合理性
可自由调整数据标签位置
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 实验数据
data = {
    'alpha': [0.1, 0.2, 0.4, 0.6, 0.8, 1.0],
    'test_acc_mean': [0.6876, 0.7148, 0.5125, 0.6388, 0.5759, 0.5531],
    'test_acc_std': [0.1871, 0.2592, 0.0161, 0.1917, 0.0629, 0.0107],
    'best_val_acc': [0.9174, 0.9234, 0.9163, 0.9141, 0.9168, 0.9168]
}

df = pd.DataFrame(data)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 创建图形（适当放大画布适配大字体）
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# ========== 子图1：准确率趋势图 ==========
ax1 = axes[0]

ax1.errorbar(df['alpha'], df['test_acc_mean'],
             yerr=df['test_acc_std'],
             marker='o', markersize=10, capsize=6, capthick=2,
             color='steelblue', ecolor='gray', linewidth=2.5,
             label='测试准确率')

ax1.axvline(x=0.2, color='red', linestyle='--', linewidth=2.5, alpha=0.7, label='α=0.2 (选择值)')
ax1.scatter([0.2], [0.7148], color='red', s=130, zorder=5, marker='D', edgecolors='black')

# ========== 修改子图1数据标签位置 ==========
# 修改 xytext 参数来调整标签位置
for i, row in df.iterrows():
    ax1.annotate(f'{row["test_acc_mean"]:.3f}',
                xy=(row['alpha'], row['test_acc_mean']),
                xytext=(0, 18),
                textcoords='offset points',
                ha='center', fontsize=12, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))

ax1.set_xlabel('α参数值', fontsize=15, fontweight='bold')
ax1.set_ylabel('测试准确率', fontsize=15, fontweight='bold')
ax1.set_title('MixUp α参数对测试准确率的影响', fontsize=17, fontweight='bold')
ax1.set_xlim([0, 1.1])
ax1.set_ylim([0.4, 1.0])
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.legend(loc='best', fontsize=13)

# ========== 子图2：验证准确率柱状图 ==========
ax2 = axes[1]

colors = ['steelblue' if x != 0.2 else 'red' for x in df['alpha']]
bars = ax2.bar(df['alpha'].astype(str), df['best_val_acc'],
               color=colors, alpha=0.7, edgecolor='black', linewidth=1.8)

# ========== 修改子图2数据标签位置 ==========
# 修改 height + 数值 来调整标签上下位置
for bar, val in zip(bars, df['best_val_acc']):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height + 0.0018,
             f'{val:.4f}', ha='center', va='bottom',
             fontsize=13, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))

baseline = df['best_val_acc'].mean()
ax2.axhline(y=baseline, color='gray', linestyle='--', linewidth=1.8, alpha=0.7,
            label=f'平均值: {baseline:.4f}')

ax2.set_xlabel('α参数值', fontsize=15, fontweight='bold')
ax2.set_ylabel('最佳验证准确率', fontsize=15, fontweight='bold')
ax2.set_title('不同α值的最佳验证准确率对比', fontsize=17, fontweight='bold')
ax2.set_ylim([0.91, 0.93])
ax2.legend(loc='best', fontsize=13)
ax2.grid(True, alpha=0.3, linestyle='--', axis='y')

# 注释
ax2.text(0.5, 0.95, '★ α=0.2 达到最佳验证准确率 0.9234',
         transform=ax2.transAxes, ha='center', fontsize=14,
         color='red', fontweight='bold', style='italic',
         bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.4))

plt.tight_layout()
plt.savefig('alpha_selection_analysis.png', dpi=150, bbox_inches='tight')
plt.show()

print("✅ 图表已保存为: alpha_selection_analysis.png")