"""
visualize_improved.py

使用改进的数据生成器重新可视化异常检测效果
"""

import numpy as np
import matplotlib.pyplot as plt
from improved_data_generator import generate_scores_improved
from propagate_experiment import (
    baseline_predict,
    estimate_mu_sigma_from_unlabeled,
    map_z_to_sigma,
    threshold_predict,
)
from propagate_soft_experiment import (
    propagate_scores_soft,
)
from metrics import (
    comprehensive_metrics,
    point_metrics_pa_reward,
    affiliation_f1,
)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def visualize_uniform_distribution():
    """使用均匀分布的异常段进行可视化"""
    
    # 设置随机种子
    np.random.seed(42)
    
    # 使用改进的数据生成器 - 均匀分布模式
    scores, gt = generate_scores_improved(
        n=1000,
        normal_mu=0.30, normal_sigma=0.08,
        anomaly_mu=0.80, anomaly_sigma=0.10,
        anomaly_segments=None,
        num_segments_range=(4, 6),
        seg_len_range=(10, 30),
        min_gap=5,
        scattered_anomaly_ratio=0.02,
        seed=2025,
        distribution_mode="uniform"  # 关键：使用均匀分布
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
        f1 = comprehensive_metrics(gt, pred, scores)['f1']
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
    fig.suptitle('改进的时间序列异常检测方法对比（均匀分布异常段）', fontsize=16, fontweight='bold')
    
    x = np.arange(len(scores))
    
    # 子图1：原始数据和真实标签
    ax1 = axes[0]
    ax1.plot(x, scores, 'b-', alpha=0.7, linewidth=1, label='原始分数')
    ax1.fill_between(x, 0, 1, where=(gt == 1), alpha=0.3, color='red', label='真实异常段')
    ax1.axhline(y=mu, color='green', linestyle='--', alpha=0.8, label=f'μ = {mu:.3f}')
    ax1.axhline(y=mu + 3*sigma_base, color='purple', linestyle='--', alpha=0.8, label=f'3σ阈值 = {thr_3sigma:.3f}')
    ax1.axhline(y=best_traditional_thr, color='orange', linestyle='--', alpha=0.8, label=f'最佳传统阈值 = {best_traditional_thr:.3f}')
    ax1.set_ylabel('分数值')
    ax1.set_title(f'改进的数据分布与阈值对比（异常比例: {np.mean(gt):.1%}）')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(-0.05, 1.05)
    
    # 子图2：传统固定阈值方法
    ax2 = axes[1]
    ax2.plot(x, scores, 'b-', alpha=0.5, linewidth=1, label='原始分数')
    ax2.fill_between(x, 0, 1, where=(gt == 1), alpha=0.2, color='red', label='真实异常段')
    ax2.fill_between(x, 0, 1, where=(pred_traditional == 1), alpha=0.4, color='orange', label='传统方法预测')
    ax2.axhline(y=best_traditional_thr, color='orange', linestyle='--', alpha=0.8)
    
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
    ax3.axhline(y=thr_3sigma, color='purple', linestyle='--', alpha=0.8)
    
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
    ax4.axhline(y=thr_3sigma, color='purple', linestyle='--', alpha=0.8)
    
    soft_metrics = comprehensive_metrics(gt, pred_soft, soft_scores)
    ax4.set_title(f'软合并传播+3σ方法 (P={soft_metrics["precision"]:.3f}, R={soft_metrics["recall"]:.3f}, F1={soft_metrics["f1"]:.3f}, AP={soft_metrics["ap"]:.3f})')
    ax4.set_ylabel('分数值')
    ax4.set_xlabel('时间点')
    ax4.legend(loc='upper right')
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim(-0.05, 1.05)
    
    plt.tight_layout()
    plt.savefig('improved_anomaly_detection_uniform.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 打印统计信息
    print("=" * 80)
    print("改进数据生成器统计信息（均匀分布模式）：")
    print(f"序列长度: {len(scores)}")
    print(f"异常比例: {np.mean(gt):.1%}")
    print(f"异常段分布区间分析:")
    
    # 分析异常段在时间序列中的分布
    segments = []
    start = None
    for i, val in enumerate(gt):
        if val == 1 and start is None:
            start = i
        elif val == 0 and start is not None:
            segments.append((start, i-1))
            start = None
    if start is not None:
        segments.append((start, len(gt)-1))
    
    for i, (s, e) in enumerate(segments):
        position_ratio = s / len(gt)
        print(f"  异常段{i+1}: [{s}, {e}] (位置比例: {position_ratio:.1%}, 长度: {e-s+1})")
    
    print(f"分数统计: 均值={np.mean(scores):.3f}, 标准差={np.std(scores):.3f}")
    print(f"μ (稳健估计): {mu:.3f}")
    print(f"σ (MAD估计): {sigma_base:.3f}")
    print(f"3σ自适应阈值: {thr_3sigma:.3f}")
    print(f"最佳传统阈值: {best_traditional_thr:.3f}")
    print("=" * 80)


if __name__ == "__main__":
    print("正在生成改进的可视化图表（均匀分布异常段）...")
    visualize_uniform_distribution()
    print("可视化完成！")
