"""
evaluation_compare.py

3sigma方法 vs 传统点调整方法对比脚本

核心任务：验证3sigma自适应阈值方法能否取代传统的时间序列异常检测点调整方法

对比方法：
1. 传统固定阈值方法
2. 3sigma自适应阈值方法  
3. 软合并传播方法（基于3sigma）
4. 代表点传播方法（基于3sigma）

对比指标：
- 常规F1：标准的点级F1分数
- 点调整F1：点调整后的F1分数  
- Affiliation F1：事件级重叠F1分数

"""

import numpy as np
from propagate_experiment import (
    generate_scores,                    # 数据生成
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
)


if __name__ == "__main__":
    # 设置随机种子确保结果可复现
    np.random.seed(42)

    # 生成一组标准测试数据（与实验一致的参数）
    scores, gt = generate_scores(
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
        anomaly_low_score_ratio=0.20,      # 20%异常低分
        seed=2025,                          # 随机种子
    )

    # ========== 阈值设置 ==========
    mu, sigma_base = estimate_mu_sigma_from_unlabeled(scores)
    thr_3sigma = float(np.clip(mu + 3 * sigma_base, 0.0, 1.0))  # 3sigma自适应阈值

    print(f"数据统计: 序列长度={len(scores)}, 异常比例={np.mean(gt):.1%}")
    print(f"3sigma自适应阈值: {thr_3sigma:.3f}")
    
    # ========== 寻找最佳传统固定阈值 ==========
    traditional_thresholds = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]
    best_traditional_thr = 0.7
    best_traditional_f1 = 0.0
    
    print("传统固定阈值扫描:")
    for thr in traditional_thresholds:
        pred = baseline_predict(scores, thr)
        f1 = point_metrics(gt, pred)['f1']
        print(f"  阈值{thr:.2f}: F1={f1:.3f}")
        if f1 > best_traditional_f1:
            best_traditional_f1 = f1
            best_traditional_thr = thr
    
    print(f"最佳传统阈值: {best_traditional_thr:.2f} (F1={best_traditional_f1:.3f})")
    print("=" * 60)

    # ========== 方法1: 传统固定阈值方法（使用最佳阈值） ==========
    pred_traditional = baseline_predict(scores, best_traditional_thr)
    traditional_f1 = point_metrics(gt, pred_traditional)['f1']
    traditional_pa_f1 = point_metrics_pa_reward(gt, pred_traditional)['f1']  # 使用奖励整段
    traditional_aff_f1 = affiliation_f1(gt, pred_traditional)['f1']

    # ========== 方法2: 3sigma自适应阈值方法 ==========
    pred_3sigma = baseline_predict(scores, thr_3sigma)
    sigma3_f1 = point_metrics(gt, pred_3sigma)['f1']
    sigma3_pa_f1 = point_metrics_pa_reward(gt, pred_3sigma)['f1']  # 使用奖励整段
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
    soft_pa_f1 = point_metrics_pa_reward(gt, pred_soft)['f1']  # 使用奖励整段
    soft_aff_f1 = affiliation_f1(gt, pred_soft)['f1']

    # ========== 方法4: 代表点传播（3sigma + 传播） ==========
    rep_scores = propagate_scores_rep_points(
        scores, sigma_i,
        seed_thr=max(0.65, thr_3sigma), sigma_min=0.5, radius_scale=2.0, fuse_mode="mean",
    )
    pred_rep = threshold_predict(rep_scores, thr_3sigma)
    rep_f1 = point_metrics(gt, pred_rep)['f1']
    rep_pa_f1 = point_metrics_pa_reward(gt, pred_rep)['f1']  # 使用奖励整段
    rep_aff_f1 = affiliation_f1(gt, pred_rep)['f1']

    # ========== 核心对比结果 ==========
    print("3sigma方法 vs 传统点调整方法 - 分数对比")
    print("=" * 60)
    
    # 表格标题
    print(f"{'方法':<20} {'常规F1':<10} {'点调整F1':<10} {'Affiliation F1':<12}")
    print("-" * 60)
    
    # 各方法结果
    print(f"{'传统最佳阈值(' + str(best_traditional_thr) + ')':<20} {traditional_f1:<10.3f} {traditional_pa_f1:<10.3f} {traditional_aff_f1:<12.3f}")
    print(f"{'3sigma自适应阈值':<20} {sigma3_f1:<10.3f} {sigma3_pa_f1:<10.3f} {sigma3_aff_f1:<12.3f}")
    print(f"{'软合并传播+3sigma':<20} {soft_f1:<10.3f} {soft_pa_f1:<10.3f} {soft_aff_f1:<12.3f}")
    print(f"{'代表点传播+3sigma':<20} {rep_f1:<10.3f} {rep_pa_f1:<10.3f} {rep_aff_f1:<12.3f}")
    
    print("=" * 60)
    
    # 核心改进分析
    print("核心改进分析:")
    print(f"3sigma vs 传统 - 常规F1改进:     {sigma3_f1 - traditional_f1:+.3f}")
    print(f"3sigma vs 传统 - 点调整F1改进:   {sigma3_pa_f1 - traditional_pa_f1:+.3f}")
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
        print(f"{i}. {method:<20} F1 = {score:.3f}")
        
    print()
    print("结论:")
    if sigma3_f1 > traditional_f1:
        print("✓ 3sigma自适应阈值方法优于传统固定阈值方法")
    else:
        print("✗ 3sigma自适应阈值方法未能超越传统固定阈值方法")
        
    if max(soft_f1, rep_f1) > sigma3_f1:
        best_propagate = "软合并传播" if soft_f1 > rep_f1 else "代表点传播"
        print(f"✓ {best_propagate}进一步提升了3sigma方法的性能")


