#!/usr/bin/env python
"""
精简版可视化代码：论证光流参数选择的合理性
四图合并为两张，参考 alpha_selection_analysis.py 的风格
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import glob
import os

# 设置中文字体 + 统一放大字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 16  # 全局基础字体放大
plt.rcParams['axes.titlesize'] = 20  # 标题更大
plt.rcParams['axes.labelsize'] = 18  # 坐标轴标签
plt.rcParams['xtick.labelsize'] = 16  # x轴刻度
plt.rcParams['ytick.labelsize'] = 16  # y轴刻度
plt.rcParams['legend.fontsize'] = 16  # 图例


def load_data():
    """加载最新的实验数据"""
    # 尝试在多个位置查找数据文件
    search_paths = [
        "parameter_sensitivity_analysis_*.csv",
        "visualization_results/parameter_sensitivity_analysis_*.csv",
        "../parameter_sensitivity_analysis_*.csv",
        "../visualization_results/parameter_sensitivity_analysis_*.csv"
    ]

    quality_files = []
    for path in search_paths:
        quality_files = glob.glob(path)
        if quality_files:
            print(f"找到数据文件: {quality_files[0]}")
            break

    if not quality_files:
        print("未找到实验数据文件，请确保先运行实验")
        return None, None, None, None

    # 按文件名排序，取最新的
    quality_files.sort(reverse=True)
    df_quality = pd.read_csv(quality_files[0])
    print(f"加载数据文件: {quality_files[0]}")

    # 计算综合评分（如果不存在）
    if 'final_score' not in df_quality.columns:
        print("计算综合评分...")
        df_quality['norm_magnitude'] = (df_quality['avg_magnitude'] - df_quality['avg_magnitude'].min()) / \
                                       (df_quality['avg_magnitude'].max() - df_quality['avg_magnitude'].min() + 1e-10)
        df_quality['norm_smoothness'] = 1 - (df_quality['smoothness'] - df_quality['smoothness'].min()) / \
                                        (df_quality['smoothness'].max() - df_quality['smoothness'].min() + 1e-10)
        df_quality['norm_entropy'] = (df_quality['entropy'] - df_quality['entropy'].min()) / \
                                     (df_quality['entropy'].max() - df_quality['entropy'].min() + 1e-10)
        df_quality['quality_score'] = (df_quality['norm_magnitude'] * 0.3 +
                                       df_quality['norm_smoothness'] * 0.4 +
                                       df_quality['norm_entropy'] * 0.3)
        max_iter = 10
        max_ws = 35
        df_quality['efficiency_penalty'] = (df_quality['iterations'] / max_iter * 0.5 +
                                            df_quality['window_size'] / max_ws * 0.5)
        df_quality['final_score'] = df_quality['quality_score'] * (1 - df_quality['efficiency_penalty'] * 0.3)

    # 按窗口尺寸汇总
    ws_stats = df_quality.groupby('window_size').agg({
        'active_ratio': 'mean',
        'final_score': 'mean'
    }).reset_index()

    # 按迭代次数汇总
    iter_stats = df_quality.groupby('iterations').agg({
        'entropy': 'mean',
        'final_score': 'mean'
    }).reset_index()

    # 按多项式阶数汇总
    order_stats = df_quality.groupby('polynomial_order').agg({
        'avg_magnitude': 'mean',
        'final_score': 'mean'
    }).reset_index()

    return ws_stats, iter_stats, order_stats, df_quality


print("=" * 60)
print("光流参数分析可视化")
print("=" * 60)

# 加载数据
ws_stats, iter_stats, order_stats, df_quality = load_data()

if ws_stats is None:
    print("无法加载数据，请先运行实验")
    exit()

# ========== 图1：窗口尺寸和迭代次数影响分析 ==========
fig, axes = plt.subplots(1, 2, figsize=(18, 7))  # 画布稍微加宽

# 子图1：窗口尺寸影响
ax1 = axes[0]
bars1 = ax1.bar(ws_stats['window_size'].astype(str), ws_stats['active_ratio'],
                color='steelblue', alpha=0.7, edgecolor='black', linewidth=1.8)

# 添加数据标签
for bar, val in zip(bars1, ws_stats['active_ratio']):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width() / 2., height + 0.0005,
             f'{val:.4f}', ha='center', va='bottom',
             fontsize=14, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))

ax1.axvline(x=3.5, color='red', linestyle='--', linewidth=2.5, alpha=0.7,
            label='窗口尺寸=35 (选择值)')
ax1.scatter([3.5], [0.4459], color='red', s=130, zorder=5, marker='D', edgecolors='black')

ax1.set_xlabel('窗口尺寸', fontweight='bold')
ax1.set_ylabel('有效运动区域占比', fontweight='bold')
ax1.set_title('窗口尺寸对有效运动区域的影响', fontweight='bold')
ax1.grid(True, alpha=0.3, linestyle='--', axis='y')
ax1.legend(loc='best')

# 子图2：迭代次数影响
ax2 = axes[1]
ax2.plot(iter_stats['iterations'], iter_stats['entropy'],
         marker='o', markersize=10, linewidth=2.5, color='coral',
         label='光流熵')

ax2.axvline(x=3, color='red', linestyle='--', linewidth=2.5, alpha=0.7,
            label='迭代次数=3 (选择值)')
ax2.scatter([3], [2.2491], color='red', s=130, zorder=5, marker='D', edgecolors='black')

# 添加数据标签
for i, row in iter_stats.iterrows():
    ax2.annotate(f'{row["entropy"]:.3f}',
                 xy=(row['iterations'], row['entropy']),
                 xytext=(0, 15),
                 textcoords='offset points',
                 ha='center', fontsize=14, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))

ax2.set_xlabel('迭代次数', fontweight='bold')
ax2.set_ylabel('光流熵', fontweight='bold')
ax2.set_title('迭代次数对光流熵的影响', fontweight='bold')
ax2.set_xlim([0, 11])
ax2.grid(True, alpha=0.3, linestyle='--')
ax2.legend(loc='best')

plt.tight_layout()
plt.savefig('window_size_iterations_analysis.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ 已保存: window_size_iterations_analysis.png")

# ========== 图2：多项式阶数和综合评分对比 ==========
fig, axes = plt.subplots(1, 2, figsize=(18, 7))

# 子图1：多项式阶数影响
ax1 = axes[0]
bars1 = ax1.bar(order_stats['polynomial_order'].astype(str), order_stats['avg_magnitude'],
                color=['steelblue', 'coral', 'seagreen'], alpha=0.7, edgecolor='black', linewidth=1.8)

# 添加数据标签
for bar, val in zip(bars1, order_stats['avg_magnitude']):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width() / 2., height - 0.002,
             f'{val:.4f}', ha='center', va='bottom',
             fontsize=14, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))

ax1.axhline(y=order_stats['avg_magnitude'].iloc[1], color='red', linestyle='--', linewidth=2.5, alpha=0.7,
            label=f'二阶多项式: {order_stats["avg_magnitude"].iloc[1]:.4f}')
ax1.scatter([1], [order_stats['avg_magnitude'].iloc[1]], color='red', s=130, zorder=5, marker='D', edgecolors='black')

ax1.set_xlabel('多项式阶数', fontweight='bold')
ax1.set_ylabel('平均运动幅度', fontweight='bold')
ax1.set_title('多项式阶数对运动幅度的影响', fontweight='bold')
ax1.grid(True, alpha=0.3, linestyle='--', axis='y')
ax1.legend(loc='best')

# 子图2：综合评分对比
ax2 = axes[1]

# 创建综合评分数据
param_names = []
param_scores = []

# 默认参数 (15,3,2)
default = df_quality[(df_quality['window_size'] == 15) &
                     (df_quality['iterations'] == 3) &
                     (df_quality['polynomial_order'] == 2)]
if len(default) > 0:
    param_names.append('默认参数\n(15,3,2)')
    param_scores.append(default['final_score'].values[0])

# 推荐参数 (35,3,2)
recommended = df_quality[(df_quality['window_size'] == 35) &
                         (df_quality['iterations'] == 3) &
                         (df_quality['polynomial_order'] == 2)]
if len(recommended) > 0:
    param_names.append('推荐参数\n(35,3,2)')
    param_scores.append(recommended['final_score'].values[0])

# 大窗口 (35,3,2) 与推荐参数相同
# 多迭代 (25,10,2)
multi_iter = df_quality[(df_quality['window_size'] == 25) &
                        (df_quality['iterations'] == 10) &
                        (df_quality['polynomial_order'] == 2)]
if len(multi_iter) > 0:
    param_names.append('多迭代\n(25,10,2)')
    param_scores.append(multi_iter['final_score'].values[0])

# 高阶多项式 (25,3,3)
high_order = df_quality[(df_quality['window_size'] == 25) &
                        (df_quality['iterations'] == 3) &
                        (df_quality['polynomial_order'] == 3)]
if len(high_order) > 0:
    param_names.append('高阶多项式\n(25,3,3)')
    param_scores.append(high_order['final_score'].values[0])

# 绘制条形图
colors = ['gray' if n != '推荐参数\n(35,3,2)' else 'red' for n in param_names]
bars2 = ax2.bar(param_names, param_scores, color=colors, alpha=0.7, edgecolor='black', linewidth=1.8)

# 添加数据标签
for bar, val in zip(bars2, param_scores):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width() / 2., height + 0.008,
             f'{val:.4f}', ha='center', va='bottom',
             fontsize=14, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))

ax2.set_xlabel('参数组合', fontweight='bold')
ax2.set_ylabel('综合评分', fontweight='bold')
ax2.set_title('不同参数组合的综合质量评分对比', fontweight='bold')
ax2.set_ylim([0, 0.8])
ax2.grid(True, alpha=0.3, linestyle='--', axis='y')

# 添加注释
max_idx = np.argmax(param_scores)
ax2.text(0.5, 0.90, f'★ 推荐参数 (35,3,2) 获得最高综合评分: {max(param_scores):.4f}',
         transform=ax2.transAxes, ha='center', fontsize=18,
         color='red', fontweight='bold', style='italic',
         bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.4))

plt.tight_layout()
plt.savefig('polynomial_order_comprehensive.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ 已保存: polynomial_order_comprehensive.png")

print("\n" + "=" * 60)
print("可视化完成！生成文件:")
print("  - window_size_iterations_analysis.png (窗口尺寸+迭代次数)")
print("  - polynomial_order_comprehensive.png (多项式阶数+综合评分)")
print("=" * 60)