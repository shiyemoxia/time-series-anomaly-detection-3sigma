"""
evaluation_improved.py

使用改进的数据生成器重新评估所有方法的性能指标
"""

import numpy as np
from improved_data_generator import generate_scores_improved
from propagate_experiment import (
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
    compute_ap,
    compute_fpr,
)


if __name__ == "__main__":
    # 设置随机种子确保结果可复现
    np.random.seed(42)

    print("=" * 70)
    print("改进后的3sigma方法 vs 传统点调整方法对比")
    print("=" * 70)
    
    # 使用改进的数据生成器 - 均匀分布异常段
    scores, gt = generate_scores_improved(
        n=1000,                             # 序列长度
        normal_mu=0.30, normal_sigma=0.08,  # 正常分数分布
        anomaly_mu=0.80, anomaly_sigma=0.10, # 异常分数分布
        anomaly_segments=None,              # 随机生成异常段
        num_segments_range=(4, 6),          # 异常段数量范围
        seg_len_range=(8, 30),              # 异常段长度范围
        min_gap=5,                          # 段间最小间隔
        scattered_anomaly_ratio=0.02,      # 2%零散异常点
        seed=2025,                          # 随机种子
        distribution_mode="uniform"         # 关键：使用均匀分布
    )

    print(f"数据统计: 序列长度={len(scores)}, 异常比例={np.mean(gt):.1%}")
    
    # ========== 阈值设置 ==========
    mu, sigma_base = estimate_mu_sigma_from_unlabeled(scores)
    thr_3sigma = float(np.clip(mu + 3 * sigma_base, 0.0, 1.0))  # 3sigma自适应阈值
    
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
    print("=" * 70)

    # ========== 方法1: 传统固定阈值方法（使用最佳阈值） ==========
    pred_traditional = baseline_predict(scores, best_traditional_thr)
    traditional_metrics = comprehensive_metrics(gt, pred_traditional, scores)
    traditional_pa_metrics = point_metrics_pa_reward(gt, pred_traditional)
    traditional_aff_f1 = affiliation_f1(gt, pred_traditional)['f1']

    # ========== 方法2: 3sigma自适应阈值方法 ==========
    pred_3sigma = baseline_predict(scores, thr_3sigma)
    sigma3_metrics = comprehensive_metrics(gt, pred_3sigma, scores)
    sigma3_pa_metrics = point_metrics_pa_reward(gt, pred_3sigma)
    sigma3_aff_f1 = affiliation_f1(gt, pred_3sigma)['f1']

    # ========== 方法3: 软合并传播（3sigma + 传播） ==========
    sigma_i = map_z_to_sigma(scores, mu, sigma_base, sigma0=1.0, alpha=0.5, sigma_max=6.0)
    soft_scores = propagate_scores_soft(
        scores, sigma_i,
        seed_thr=max(0.65, thr_3sigma), temperature=0.7,
        use_softmax=True, sigma_min=0.5, radius_scale=2.0,
    )
    pred_soft = threshold_predict(soft_scores, thr_3sigma)
    soft_metrics = comprehensive_metrics(gt, pred_soft, soft_scores)
    soft_pa_metrics = point_metrics_pa_reward(gt, pred_soft)
    soft_aff_f1 = affiliation_f1(gt, pred_soft)['f1']

    # ========== 方法4: 代表点传播（3sigma + 传播） ==========
    rep_scores = propagate_scores_rep_points(
        scores, sigma_i,
        seed_thr=max(0.65, thr_3sigma), sigma_min=0.5, radius_scale=2.0, fuse_mode="mean",
    )
    pred_rep = threshold_predict(rep_scores, thr_3sigma)
    rep_metrics = comprehensive_metrics(gt, pred_rep, rep_scores)
    rep_pa_metrics = point_metrics_pa_reward(gt, pred_rep)
    rep_aff_f1 = affiliation_f1(gt, pred_rep)['f1']

    # ========== 完整评价指标输出 ==========
    print("改进后的3sigma方法 vs 传统点调整方法 - 完整评价指标对比")
    print("=" * 90)
    
    # 1. 常规点级指标表格（Precision、Recall、F1-Score、FPR、AP）
    print("【常规点级指标】")
    print(f"{'方法':<20} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'FPR':<10} {'AP':<10}")
    print("-" * 80)
    
    print(f"{'传统最佳阈值(' + str(best_traditional_thr) + ')':<20} "
          f"{traditional_metrics['precision']:<10.3f} "
          f"{traditional_metrics['recall']:<10.3f} "
          f"{traditional_metrics['f1']:<10.3f} "
          f"{traditional_metrics['fpr']:<10.3f} "
          f"{traditional_metrics['ap']:<10.3f}")
    
    print(f"{'3sigma自适应阈值':<20} "
          f"{sigma3_metrics['precision']:<10.3f} "
          f"{sigma3_metrics['recall']:<10.3f} "
          f"{sigma3_metrics['f1']:<10.3f} "
          f"{sigma3_metrics['fpr']:<10.3f} "
          f"{sigma3_metrics['ap']:<10.3f}")
    
    print(f"{'软合并传播+3sigma':<20} "
          f"{soft_metrics['precision']:<10.3f} "
          f"{soft_metrics['recall']:<10.3f} "
          f"{soft_metrics['f1']:<10.3f} "
          f"{soft_metrics['fpr']:<10.3f} "
          f"{soft_metrics['ap']:<10.3f}")
    
    print(f"{'代表点传播+3sigma':<20} "
          f"{rep_metrics['precision']:<10.3f} "
          f"{rep_metrics['recall']:<10.3f} "
          f"{rep_metrics['f1']:<10.3f} "
          f"{rep_metrics['fpr']:<10.3f} "
          f"{rep_metrics['ap']:<10.3f}")
    
    print()
    
    # 2. 点调整指标表格（PA Reward）
    print("【点调整指标（PA Reward）】")
    print(f"{'方法':<20} {'PA-Precision':<12} {'PA-Recall':<10} {'PA-F1':<10}")
    print("-" * 60)
    
    print(f"{'传统最佳阈值(' + str(best_traditional_thr) + ')':<20} "
          f"{traditional_pa_metrics['precision']:<12.3f} "
          f"{traditional_pa_metrics['recall']:<10.3f} "
          f"{traditional_pa_metrics['f1']:<10.3f}")
    
    print(f"{'3sigma自适应阈值':<20} "
          f"{sigma3_pa_metrics['precision']:<12.3f} "
          f"{sigma3_pa_metrics['recall']:<10.3f} "
          f"{sigma3_pa_metrics['f1']:<10.3f}")
    
    print(f"{'软合并传播+3sigma':<20} "
          f"{soft_pa_metrics['precision']:<12.3f} "
          f"{soft_pa_metrics['recall']:<10.3f} "
          f"{soft_pa_metrics['f1']:<10.3f}")
    
    print(f"{'代表点传播+3sigma':<20} "
          f"{rep_pa_metrics['precision']:<12.3f} "
          f"{rep_pa_metrics['recall']:<10.3f} "
          f"{rep_pa_metrics['f1']:<10.3f}")
    
    print()
    
    # 3. 事件级指标表格（Affiliation F1）
    print("【事件级指标】")
    print(f"{'方法':<20} {'Affiliation F1':<15}")
    print("-" * 40)
    
    print(f"{'传统最佳阈值(' + str(best_traditional_thr) + ')':<20} {traditional_aff_f1:<15.3f}")
    print(f"{'3sigma自适应阈值':<20} {sigma3_aff_f1:<15.3f}")
    print(f"{'软合并传播+3sigma':<20} {soft_aff_f1:<15.3f}")
    print(f"{'代表点传播+3sigma':<20} {rep_aff_f1:<15.3f}")
    
    print("=" * 90)
    
    # 核心改进分析
    print("核心改进分析:")
    print(f"3sigma vs 传统 - 常规F1改进:     {sigma3_metrics['f1'] - traditional_metrics['f1']:+.3f}")
    print(f"3sigma vs 传统 - 点调整F1改进:   {sigma3_pa_metrics['f1'] - traditional_pa_metrics['f1']:+.3f}")
    print(f"3sigma vs 传统 - Affiliation F1改进: {sigma3_aff_f1 - traditional_aff_f1:+.3f}")
    print(f"3sigma vs 传统 - FPR改进:        {traditional_metrics['fpr'] - sigma3_metrics['fpr']:+.3f} (负值表示FPR降低)")
    print(f"3sigma vs 传统 - AP改进:         {sigma3_metrics['ap'] - traditional_metrics['ap']:+.3f}")
    
    print()
    print("最佳方法排名（按常规F1）:")
    methods = [
        (f"传统最佳阈值({best_traditional_thr})", traditional_metrics['f1']),
        ("3sigma自适应阈值", sigma3_metrics['f1']), 
        ("软合并传播+3sigma", soft_metrics['f1']),
        ("代表点传播+3sigma", rep_metrics['f1'])
    ]
    methods.sort(key=lambda x: x[1], reverse=True)
    for i, (method, score) in enumerate(methods, 1):
        print(f"{i}. {method:<20} F1 = {score:.3f}")
    
    print()
    print("最佳方法排名（按AP值）:")
    ap_methods = [
        (f"传统最佳阈值({best_traditional_thr})", traditional_metrics['ap']),
        ("3sigma自适应阈值", sigma3_metrics['ap']), 
        ("软合并传播+3sigma", soft_metrics['ap']),
        ("代表点传播+3sigma", rep_metrics['ap'])
    ]
    ap_methods.sort(key=lambda x: x[1], reverse=True)
    for i, (method, score) in enumerate(ap_methods, 1):
        print(f"{i}. {method:<20} AP = {score:.3f}")
    
    print()
    print("最佳方法排名（按FPR值，越低越好）:")
    fpr_methods = [
        (f"传统最佳阈值({best_traditional_thr})", traditional_metrics['fpr']),
        ("3sigma自适应阈值", sigma3_metrics['fpr']), 
        ("软合并传播+3sigma", soft_metrics['fpr']),
        ("代表点传播+3sigma", rep_metrics['fpr'])
    ]
    fpr_methods.sort(key=lambda x: x[1])  # 升序排列，FPR越低越好
    
    # 处理并列排名的情况
    prev_score = None
    rank = 1
    for i, (method, score) in enumerate(fpr_methods):
        if prev_score is not None and score != prev_score:
            rank = i + 1
        print(f"{rank}. {method:<20} FPR = {score:.3f}")
        prev_score = score
        
    print()
    print("结论:")
    if sigma3_metrics['f1'] > traditional_metrics['f1']:
        print("✓ 3sigma自适应阈值方法在F1指标上优于传统固定阈值方法")
    else:
        print("✗ 3sigma自适应阈值方法在F1指标上未能超越传统固定阈值方法")
        
    if sigma3_metrics['ap'] > traditional_metrics['ap']:
        print("✓ 3sigma自适应阈值方法在AP指标上优于传统固定阈值方法")
    else:
        print("✗ 3sigma自适应阈值方法在AP指标上未能超越传统固定阈值方法")
        
    if max(soft_metrics['f1'], rep_metrics['f1']) > sigma3_metrics['f1']:
        best_propagate = "软合并传播" if soft_metrics['f1'] > rep_metrics['f1'] else "代表点传播"
        print(f"✓ {best_propagate}进一步提升了3sigma方法的F1性能")
        
    if max(soft_metrics['ap'], rep_metrics['ap']) > sigma3_metrics['ap']:
        best_propagate_ap = "软合并传播" if soft_metrics['ap'] > rep_metrics['ap'] else "代表点传播"
        print(f"✓ {best_propagate_ap}进一步提升了3sigma方法的AP性能")

    # 数据分布改进说明
    print()
    print("数据分布改进效果:")
    print("- 使用均匀分布模式，异常段均匀分散在整个时间序列中")
    print("- 消除了原始算法中'前挤后空'的分布缺陷")
    print("- 提供了更公平、更现实的异常检测方法对比环境")
    print("=" * 90)
