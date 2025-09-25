"""
improved_evaluation.py

改进的3sigma方法 vs 传统点调整方法对比脚本

核心改进：
1. 修改数据生成中的异常低分回落范围，使其更现实
2. 消除人为设定的"完美分界点"，创造更公平的对比环境
3. 验证3sigma自适应阈值方法在更现实数据上的表现

对比方法：
1. 传统固定阈值方法（扫描最佳阈值）
2. 3sigma自适应阈值方法  
3. 软合并传播方法（基于3sigma）
4. 代表点传播方法（基于3sigma）

对比指标：
- 常规F1：标准的点级F1分数
- 点调整F1：点调整后的F1分数（奖励整段）
- Affiliation F1：事件级重叠F1分数

"""

import numpy as np
from propagate_experiment import (
    baseline_predict,                   # baseline预测
    estimate_mu_sigma_from_unlabeled,   # 无监督参数估计
    map_z_to_sigma,                     # 分数到半径映射
    threshold_predict,                  # 阈值预测
)
from propagate_soft_experiment import (
    propagate_scores_soft,              # 软合并传播
    propagate_scores_rep_points,        # 代表点传播
)
from metrics import (
    point_metrics,                      # 点级指标（常规F1）
    affiliation_f1,                     # 事件级重叠F1（Affiliation F1）
    point_metrics_pa_reward,            # 点调整方法（奖励整段）
    merge_intervals,                    # 区间合并工具
)


def generate_improved_scores(
    n: int = 1000,
    normal_mu: float = 0.30,
    normal_sigma: float = 0.08,
    anomaly_mu: float = 0.80,
    anomaly_sigma: float = 0.10,
    anomaly_segments=None,
    num_segments_range=(2, 6),
    seg_len_range=(6, 40),
    min_gap: int = 1,
    allow_close_segments: bool = True,
    scattered_anomaly_ratio: float = 0.02,
    normal_high_score_noise_ratio: float = 0.02,
    anomaly_low_score_ratio: float = 0.20,
    seed: int = 2025,
):
    """
    改进的分数生成函数：修复异常低分回落范围，创造更现实的数据分布
    
    关键改进：
    - 异常低分回落范围从 [0.50, 0.70] 改为 [0.30, 0.60]
    - 消除人为的"完美分界点"，让正常分数和异常分数有更多重叠
    - 创造更公平的阈值对比环境
    
    参数说明：
    - n: 序列长度
    - normal_mu/sigma: 正常分数的均值和标准差
    - anomaly_mu/sigma: 异常分数的均值和标准差
    - anomaly_low_score_ratio: 异常点中被压低到边缘分数的比例
    - 其他参数与原generate_scores相同
    
    返回：
    - scores: 分数序列
    - gt: 真实标签序列
    """
    rng = np.random.default_rng(seed)
    
    # 1) 生成异常段
    if anomaly_segments is None:
        num_segments = rng.integers(*num_segments_range)
        segments = []
        for _ in range(num_segments):
            while True:
                seg_len = rng.integers(*seg_len_range)
                start = rng.integers(0, n - seg_len + 1)
                end = start + seg_len - 1
                
                # 检查与现有段的间隔
                valid = True
                for existing_start, existing_end in segments:
                    if allow_close_segments:
                        if not (end + min_gap < existing_start or start > existing_end + min_gap):
                            valid = False
                            break
                    else:
                        if start <= existing_end and end >= existing_start:
                            valid = False
                            break
                
                if valid:
                    segments.append((start, end))
                    break
        anomaly_segments = segments
    
    # 2) 初始化
    scores = np.zeros(n)
    gt = np.zeros(n, dtype=int)
    
    # 3) 标记异常段
    for start, end in anomaly_segments:
        gt[start:end+1] = 1
    
    # 4) 生成正常分数
    normal_idx = np.where(gt == 0)[0]
    scores[normal_idx] = rng.normal(normal_mu, normal_sigma, len(normal_idx))
    
    # 5) 生成异常分数
    anomaly_idx = np.where(gt == 1)[0]
    scores[anomaly_idx] = rng.normal(anomaly_mu, anomaly_sigma, len(anomaly_idx))
    
    # 6) 关键改进：异常低分回落 - 修改范围使其更现实
    if anomaly_low_score_ratio > 0 and len(anomaly_idx) > 0:
        num_low = int(len(anomaly_idx) * anomaly_low_score_ratio)
        if num_low > 0:
            idx = rng.choice(anomaly_idx, num_low, replace=False)
            # 关键修改：从 [0.50, 0.70] 改为 [0.30, 0.60]
            # 让异常低分与正常高分有更多重叠，消除"完美分界点"
            low_scores = rng.uniform(0.30, 0.60, len(idx))
            scores[idx] = low_scores
    
    # 7) 零散异常点
    if scattered_anomaly_ratio > 0:
        num_scattered = int(n * scattered_anomaly_ratio)
        if num_scattered > 0:
            available_idx = np.where(gt == 0)[0]
            if len(available_idx) >= num_scattered:
                idx = rng.choice(available_idx, num_scattered, replace=False)
                scores[idx] = rng.uniform(0.70, 0.95, len(idx))
                gt[idx] = 1
    
    # 8) 正常高分噪声
    if normal_high_score_noise_ratio > 0:
        num_noise = int(n * normal_high_score_noise_ratio)
        if num_noise > 0:
            available_idx = np.where(gt == 0)[0]
            if len(available_idx) >= num_noise:
                idx = rng.choice(available_idx, num_noise, replace=False)
                scores[idx] = rng.uniform(0.60, 0.85, len(idx))
    
    # 9) 截断到 [0, 1]
    scores = np.clip(scores, 0.0, 1.0)
    
    return scores, gt


def analyze_data_distribution(scores, gt):
    """分析数据分布特征"""
    normal_scores = scores[gt == 0]
    anomaly_scores = scores[gt == 1]
    
    print("=== 改进后的数据分布分析 ===")
    print(f"序列长度: {len(scores)}")
    print(f"异常比例: {np.mean(gt):.1%}")
    print()
    
    print("正常点分数分布:")
    print(f"  数量: {len(normal_scores)}")
    print(f"  均值: {np.mean(normal_scores):.3f}")
    print(f"  标准差: {np.std(normal_scores):.3f}")
    print(f"  范围: [{np.min(normal_scores):.3f}, {np.max(normal_scores):.3f}]")
    
    print("\n异常点分数分布:")
    print(f"  数量: {len(anomaly_scores)}")
    print(f"  均值: {np.mean(anomaly_scores):.3f}")
    print(f"  标准差: {np.std(anomaly_scores):.3f}")
    print(f"  范围: [{np.min(anomaly_scores):.3f}, {np.max(anomaly_scores):.3f}]")
    
    # 分析重叠情况
    overlap_start = max(np.min(normal_scores), np.min(anomaly_scores))
    overlap_end = min(np.max(normal_scores), np.max(anomaly_scores))
    print(f"\n重叠区间: [{overlap_start:.3f}, {overlap_end:.3f}]")
    
    # 3sigma阈值分析
    mu, sigma_base = estimate_mu_sigma_from_unlabeled(scores)
    thr_3sigma = mu + 3 * sigma_base
    print(f"\n3sigma阈值分析:")
    print(f"  中位数(μ): {mu:.3f}")
    print(f"  MAD标准差(σ): {sigma_base:.3f}")
    print(f"  3sigma阈值: {thr_3sigma:.3f}")
    
    return mu, sigma_base, thr_3sigma


if __name__ == "__main__":
    # 设置随机种子确保结果可复现
    np.random.seed(42)
    
    print("=" * 70)
    print("改进的3sigma方法 vs 传统点调整方法对比")
    print("=" * 70)
    
    # 生成改进的数据（关键：修改异常低分回落范围）
    scores, gt = generate_improved_scores(
        n=1000,                             # 序列长度
        normal_mu=0.30, normal_sigma=0.08,  # 正常分数分布
        anomaly_mu=0.80, anomaly_sigma=0.10, # 异常分数分布
        anomaly_segments=None,              # 随机生成异常段
        num_segments_range=(2, 6),          # 异常段数量范围
        seg_len_range=(6, 40),              # 异常段长度范围
        min_gap=1,                          # 段间最小间隔
        allow_close_segments=True,          # 允许段接近
        scattered_anomaly_ratio=0.02,      # 2%零散异常点
        normal_high_score_noise_ratio=0.02,# 2%正常高分噪声
        anomaly_low_score_ratio=0.20,      # 20%异常低分（关键改进）
        seed=2025,                          # 随机种子
    )
    
    # 分析数据分布
    mu, sigma_base, thr_3sigma = analyze_data_distribution(scores, gt)
    
    # ========== 寻找最佳传统固定阈值 ==========
    traditional_thresholds = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
    best_traditional_thr = 0.5
    best_traditional_f1 = 0.0
    
    print("\n传统固定阈值扫描:")
    for thr in traditional_thresholds:
        pred = baseline_predict(scores, thr)
        f1 = point_metrics(gt, pred)['f1']
        print(f"  阈值{thr:.2f}: F1={f1:.3f}")
        if f1 > best_traditional_f1:
            best_traditional_f1 = f1
            best_traditional_thr = thr
    
    print(f"\n最佳传统阈值: {best_traditional_thr:.2f} (F1={best_traditional_f1:.3f})")
    print("=" * 70)
    
    # ========== 方法1: 传统固定阈值方法（使用最佳阈值） ==========
    pred_traditional = baseline_predict(scores, best_traditional_thr)
    traditional_f1 = point_metrics(gt, pred_traditional)['f1']
    traditional_pa_f1 = point_metrics_pa_reward(gt, pred_traditional)['f1']
    traditional_aff_f1 = affiliation_f1(gt, pred_traditional)['f1']
    
    # ========== 方法2: 3sigma自适应阈值方法 ==========
    pred_3sigma = baseline_predict(scores, thr_3sigma)
    sigma3_f1 = point_metrics(gt, pred_3sigma)['f1']
    sigma3_pa_f1 = point_metrics_pa_reward(gt, pred_3sigma)['f1']
    sigma3_aff_f1 = affiliation_f1(gt, pred_3sigma)['f1']
    
    # ========== 方法3: 软合并传播（3sigma + 传播） ==========
    sigma_i = map_z_to_sigma(scores, mu, sigma_base, sigma0=1.0, alpha=0.5, sigma_max=6.0)
    soft_scores = propagate_scores_soft(
        scores, sigma_i,
        seed_thr=max(0.65, thr_3sigma), temperature=0.7,
        use_softmax=True, sigma_min=0.5, radius_scale=2.0,
    )
    pred_soft = threshold_predict(soft_scores, thr_3sigma)
    soft_f1 = point_metrics(gt, pred_soft)['f1']
    soft_pa_f1 = point_metrics_pa_reward(gt, pred_soft)['f1']
    soft_aff_f1 = affiliation_f1(gt, pred_soft)['f1']
    
    # ========== 方法4: 代表点传播（3sigma + 传播） ==========
    rep_scores = propagate_scores_rep_points(
        scores, sigma_i,
        seed_thr=max(0.65, thr_3sigma), sigma_min=0.5, radius_scale=2.0, fuse_mode="mean",
    )
    pred_rep = threshold_predict(rep_scores, thr_3sigma)
    rep_f1 = point_metrics(gt, pred_rep)['f1']
    rep_pa_f1 = point_metrics_pa_reward(gt, pred_rep)['f1']
    rep_aff_f1 = affiliation_f1(gt, pred_rep)['f1']
    
    # ========== 改进效果对比 ==========
    print("改进后的3sigma方法 vs 传统点调整方法 - 分数对比")
    print("=" * 70)
    
    # 表格标题
    print(f"{'方法':<25} {'常规F1':<10} {'点调整F1':<12} {'Affiliation F1':<15}")
    print("-" * 70)
    
    # 各方法结果
    print(f"{'传统最佳阈值(' + str(best_traditional_thr) + ')':<25} {traditional_f1:<10.3f} {traditional_pa_f1:<12.3f} {traditional_aff_f1:<15.3f}")
    print(f"{'3sigma自适应阈值':<25} {sigma3_f1:<10.3f} {sigma3_pa_f1:<12.3f} {sigma3_aff_f1:<15.3f}")
    print(f"{'软合并传播+3sigma':<25} {soft_f1:<10.3f} {soft_pa_f1:<12.3f} {soft_aff_f1:<15.3f}")
    print(f"{'代表点传播+3sigma':<25} {rep_f1:<10.3f} {rep_pa_f1:<12.3f} {rep_aff_f1:<15.3f}")
    
    print("=" * 70)
    
    # 核心改进分析
    print("核心改进分析:")
    print(f"3sigma vs 传统 - 常规F1改进:        {sigma3_f1 - traditional_f1:+.3f}")
    print(f"3sigma vs 传统 - 点调整F1改进:      {sigma3_pa_f1 - traditional_pa_f1:+.3f}")
    print(f"3sigma vs 传统 - Affiliation F1改进: {sigma3_aff_f1 - traditional_aff_f1:+.3f}")
    
    print()
    print("最佳方法排名（按常规F1）:")
    methods = [
        (f"传统最佳阈值({best_traditional_thr})", traditional_f1),
        ("3sigma自适应阈值", sigma3_f1), 
        ("软合并传播+3sigma", soft_f1),
        ("代表点传播+3sigma", rep_f1)
    ]
    methods.sort(key=lambda x: x[1], reverse=True)
    for i, (method, score) in enumerate(methods, 1):
        print(f"{i}. {method:<25} F1 = {score:.3f}")
    
    print()
    print("改进效果总结:")
    
    # 判断3sigma vs 传统的改进
    f1_gap = sigma3_f1 - traditional_f1
    if f1_gap >= 0.05:
        print("✓ 3sigma自适应阈值方法显著优于传统固定阈值方法")
    elif f1_gap >= -0.05:
        print("≈ 3sigma自适应阈值方法与传统固定阈值方法性能相当")
    else:
        print("✗ 3sigma自适应阈值方法仍低于传统固定阈值方法")
    
    # 判断传播算法的改进
    if max(soft_f1, rep_f1) > sigma3_f1:
        best_propagate = "软合并传播" if soft_f1 > rep_f1 else "代表点传播"
        improvement = max(soft_f1, rep_f1) - sigma3_f1
        print(f"✓ {best_propagate}进一步提升了3sigma方法性能 (+{improvement:.3f})")
    
    # 数据改进说明
    print()
    print("数据改进说明:")
    print("- 异常低分回落范围：从 [0.50, 0.70] 改为 [0.30, 0.60]")
    print("- 消除了人为的'完美分界点'，创造更公平的对比环境")
    print("- 正常分数和异常分数有更多重叠，更接近真实场景")
    print("=" * 70)
