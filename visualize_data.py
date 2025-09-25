"""
visualize_data.py

数据可视化脚本：展示生成的时间序列异常检测数据和各种方法的效果

主要功能：
1. 可视化原始分数序列
2. 展示真实异常标签
3. 对比不同阈值方法的效果
4. 显示传播算法的改进效果
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from propagate_experiment import (
    generate_scores,
    baseline_predict,
    estimate_mu_sigma_from_unlabeled,
    map_z_to_sigma,
    threshold_predict,
)
from propagate_soft_experiment import (
    propagate_scores_soft,
    propagate_scores_rep_points,
)
from metrics import (
    point_metrics,
    affiliation_f1,
    point_metrics_pa_reward,
    comprehensive_metrics,
)

# 设置中文字体（如果系统支持）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def visualize_anomaly_detection_data():
    """可视化异常检测数据和方法对比"""
    
    # 设置随机种子确保结果可复现
    np.random.seed(42)
    
    # 生成数据（与evaluation_compare.py相同的参数）
    scores, gt = generate_scores(
        n=1000,
        normal_mu=0.30, normal_sigma=0.08,
        anomaly_mu=0.80, anomaly_sigma=0.10,
        anomaly_segments=None,
        num_segments_range=(2, 6),
        seg_len_range=(6, 40),
        min_gap=1,
        allow_close_segments=True,
        scattered_anomaly_ratio=0.02,
        seed=2025,
    )
    
    # 计算阈值
    mu, sigma_base = estimate_mu_sigma_from_unlabeled(scores)
    thr_3sigma = float(np.clip(mu + 3 * sigma_base, 0.0, 1.0))
    
    # 寻找最佳传统阈值
    traditional_thresholds = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]
    best_traditional_thr = 0.7
    best_traditional_f1 = 0.0
    
    for thr in traditional_thresholds:
        pred = baseline_predict(scores, thr)
        f1 = point_metrics(gt, pred)['f1']
        if f1 > best_traditional_f1:
            best_traditional_f1 = f1
            best_traditional_thr = thr
    
    # 计算各种方法的预测结果
    pred_traditional = baseline_predict(scores, best_traditional_thr)
    pred_3sigma = baseline_predict(scores, thr_3sigma)
    
    # 传播方法
    sigma_i = map_z_to_sigma(scores, mu, sigma_base, sigma0=1.0, alpha=0.5, sigma_max=6.0)
    soft_scores = propagate_scores_soft(
        scores, sigma_i,
        seed_thr=max(0.65, thr_3sigma), temperature=0.7,
        use_softmax=True, sigma_min=0.5, radius_scale=2.0,
    )
    pred_soft = threshold_predict(soft_scores, thr_3sigma)
    
    # 创建可视化
    fig, axes = plt.subplots(4, 1, figsize=(15, 12))
    fig.suptitle('时间序列异常检测方法对比可视化', fontsize=16, fontweight='bold')
    
    x = np.arange(len(scores))
    
    # 子图1：原始数据和真实标签
    ax1 = axes[0]
    ax1.plot(x, scores, 'b-', alpha=0.7, linewidth=1, label='原始分数')
    ax1.fill_between(x, 0, 1, where=(gt == 1), alpha=0.3, color='red', label='真实异常段')
    ax1.axhline(y=mu, color='green', linestyle='--', alpha=0.8, label=f'μ = {mu:.3f}')
    ax1.axhline(y=mu + 3*sigma_base, color='purple', linestyle='--', alpha=0.8, label=f'3σ阈值 = {thr_3sigma:.3f}')
    ax1.axhline(y=best_traditional_thr, color='orange', linestyle='--', alpha=0.8, label=f'最佳传统阈值 = {best_traditional_thr:.3f}')
    ax1.set_ylabel('分数值')
    ax1.set_title('原始数据分布与阈值对比')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(-0.05, 1.05)
    
    # 子图2：传统固定阈值方法
    ax2 = axes[1]
    ax2.plot(x, scores, 'b-', alpha=0.5, linewidth=1, label='原始分数')
    ax2.fill_between(x, 0, 1, where=(gt == 1), alpha=0.2, color='red', label='真实异常段')
    ax2.fill_between(x, 0, 1, where=(pred_traditional == 1), alpha=0.4, color='orange', label='传统方法预测')
    ax2.axhline(y=best_traditional_thr, color='orange', linestyle='--', alpha=0.8, label=f'传统阈值 = {best_traditional_thr:.3f}')
    
    trad_metrics = comprehensive_metrics(gt, pred_traditional, scores)
    ax2.set_title(f'传统固定阈值方法 (P={trad_metrics["precision"]:.3f}, R={trad_metrics["recall"]:.3f}, F1={trad_metrics["f1"]:.3f}, AP={trad_metrics["ap"]:.3f})')
    ax2.set_ylabel('分数值')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(-0.05, 1.05)
    
    # 子图3：3σ自适应阈值方法
    ax3 = axes[2]
    ax3.plot(x, scores, 'b-', alpha=0.5, linewidth=1, label='原始分数')
    ax3.fill_between(x, 0, 1, where=(gt == 1), alpha=0.2, color='red', label='真实异常段')
    ax3.fill_between(x, 0, 1, where=(pred_3sigma == 1), alpha=0.4, color='purple', label='3σ方法预测')
    ax3.axhline(y=thr_3sigma, color='purple', linestyle='--', alpha=0.8, label=f'3σ阈值 = {thr_3sigma:.3f}')
    
    sigma3_metrics = comprehensive_metrics(gt, pred_3sigma, scores)
    ax3.set_title(f'3σ自适应阈值方法 (P={sigma3_metrics["precision"]:.3f}, R={sigma3_metrics["recall"]:.3f}, F1={sigma3_metrics["f1"]:.3f}, AP={sigma3_metrics["ap"]:.3f})')
    ax3.set_ylabel('分数值')
    ax3.legend(loc='upper right')
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim(-0.05, 1.05)
    
    # 子图4：软合并传播方法
    ax4 = axes[3]
    ax4.plot(x, scores, 'b-', alpha=0.3, linewidth=1, label='原始分数')
    ax4.plot(x, soft_scores, 'g-', alpha=0.7, linewidth=1, label='传播后分数')
    ax4.fill_between(x, 0, 1, where=(gt == 1), alpha=0.2, color='red', label='真实异常段')
    ax4.fill_between(x, 0, 1, where=(pred_soft == 1), alpha=0.4, color='green', label='软合并传播预测')
    ax4.axhline(y=thr_3sigma, color='purple', linestyle='--', alpha=0.8, label=f'3σ阈值 = {thr_3sigma:.3f}')
    
    soft_metrics = comprehensive_metrics(gt, pred_soft, soft_scores)
    ax4.set_title(f'软合并传播+3σ方法 (P={soft_metrics["precision"]:.3f}, R={soft_metrics["recall"]:.3f}, F1={soft_metrics["f1"]:.3f}, AP={soft_metrics["ap"]:.3f})')
    ax4.set_ylabel('分数值')
    ax4.set_xlabel('时间点')
    ax4.legend(loc='upper right')
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim(-0.05, 1.05)
    
    plt.tight_layout()
    plt.savefig('anomaly_detection_visualization.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 打印统计信息
    print("=" * 80)
    print("数据统计信息：")
    print(f"序列长度: {len(scores)}")
    print(f"异常比例: {np.mean(gt):.1%}")
    print(f"分数统计: 均值={np.mean(scores):.3f}, 标准差={np.std(scores):.3f}")
    print(f"正常分数范围: [{np.min(scores[gt==0]):.3f}, {np.max(scores[gt==0]):.3f}]")
    print(f"异常分数范围: [{np.min(scores[gt==1]):.3f}, {np.max(scores[gt==1]):.3f}]")
    print(f"μ (稳健估计): {mu:.3f}")
    print(f"σ (MAD估计): {sigma_base:.3f}")
    print(f"3σ自适应阈值: {thr_3sigma:.3f}")
    print(f"最佳传统阈值: {best_traditional_thr:.3f}")
    print("=" * 80)

def plot_method_comparison():
    """绘制方法性能对比柱状图"""
    
    # 设置随机种子确保结果一致
    np.random.seed(42)
    
    # 生成相同的数据
    scores, gt = generate_scores(
        n=1000, normal_mu=0.30, normal_sigma=0.08,
        anomaly_mu=0.80, anomaly_sigma=0.10,
        anomaly_segments=None, num_segments_range=(2, 6),
        seg_len_range=(6, 40), min_gap=1,
        allow_close_segments=True, scattered_anomaly_ratio=0.02,
        seed=2025,
    )
    
    # 计算各方法的性能
    mu, sigma_base = estimate_mu_sigma_from_unlabeled(scores)
    thr_3sigma = float(np.clip(mu + 3 * sigma_base, 0.0, 1.0))
    
    # 寻找最佳传统阈值
    best_traditional_thr = 0.6  # 从之前的结果中得知
    
    # 各方法预测
    pred_trad = baseline_predict(scores, best_traditional_thr)
    pred_3sig = baseline_predict(scores, thr_3sigma)
    
    # 传播方法
    sigma_i = map_z_to_sigma(scores, mu, sigma_base, sigma0=1.0, alpha=0.5, sigma_max=6.0)
    soft_scores = propagate_scores_soft(scores, sigma_i, seed_thr=max(0.65, thr_3sigma), temperature=0.7, use_softmax=True, sigma_min=0.5, radius_scale=2.0)
    pred_soft = threshold_predict(soft_scores, thr_3sigma)
    
    rep_scores = propagate_scores_rep_points(scores, sigma_i, seed_thr=max(0.65, thr_3sigma), sigma_min=0.5, radius_scale=2.0, fuse_mode="mean")
    pred_rep = threshold_predict(rep_scores, thr_3sigma)
    
    # 计算所有指标
    methods = ['传统固定阈值', '3σ自适应阈值', '软合并传播', '代表点传播']
    predictions = [pred_trad, pred_3sig, pred_soft, pred_rep]
    score_arrays = [scores, scores, soft_scores, rep_scores]
    
    metrics_data = []
    for pred, score_arr in zip(predictions, score_arrays):
        metrics = comprehensive_metrics(gt, pred, score_arr)
        pa_metrics = point_metrics_pa_reward(gt, pred)
        aff_f1 = affiliation_f1(gt, pred)['f1']
        metrics_data.append({
            'precision': metrics['precision'],
            'recall': metrics['recall'],
            'f1': metrics['f1'],
            'ap': metrics['ap'],
            'pa_f1': pa_metrics['f1'],
            'aff_f1': aff_f1
        })
    
    # 创建对比图
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('异常检测方法性能对比', fontsize=16, fontweight='bold')
    
    metric_names = ['precision', 'recall', 'f1', 'ap', 'pa_f1', 'aff_f1']
    metric_titles = ['Precision', 'Recall', 'F1-Score', 'AP', 'PA F1', 'Affiliation F1']
    colors = ['skyblue', 'lightgreen', 'lightcoral', 'gold']
    
    for idx, (metric, title) in enumerate(zip(metric_names, metric_titles)):
        ax = axes[idx // 3, idx % 3]
        
        values = [data[metric] for data in metrics_data]
        bars = ax.bar(methods, values, color=colors)
        
        # 添加数值标签
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        ax.set_title(title, fontweight='bold')
        ax.set_ylabel('分数')
        ax.set_ylim(0, 1.1)
        ax.grid(True, alpha=0.3, axis='y')
        
        # 旋转x轴标签
        ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('method_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    print("正在生成可视化图表...")
    
    # 生成主要的数据可视化
    visualize_anomaly_detection_data()
    
    print("主要数据可视化完成，保存为 'anomaly_detection_visualization.png'")
    print()
    
    # 生成方法对比图
    plot_method_comparison()
    
    print("方法对比图完成，保存为 'method_comparison.png'")
    print()
    print("所有可视化图表已生成完成！")
