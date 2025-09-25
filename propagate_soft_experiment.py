"""
propagate_soft_experiment.py

目的：在更贴近真实的数据上评估三种策略（Baseline / 软合并传播 / 代表点传播），并支持小网格扫参。

参数说明（调参要点）：
1) 数据生成（generate_scores）：
   - n: 序列长度；
   - normal_mu, normal_sigma: 正常分数分布；
   - anomaly_mu, anomaly_sigma: 异常分数分布；
   - anomaly_segments: 固定异常段；
   - num_segments_range, seg_len_range: 段数量/长度范围（段更碎→传播更有利）；
   - min_gap, allow_close_segments: 段间距（靠近易连片→事件级↑、点级Precision风险↑）；
   - scattered_anomaly_ratio: 零散异常点比例（传播补全更有效，但可能带来FP）；
   - normal_high_score_noise_ratio: 正常高分噪声比例（Precision↓）；
   - anomaly_low_score_ratio: 异常低分比例（Recall↓，传播更有价值）；
   - seed: 随机种子；

2) 阈值与统计（estimate_mu_sigma, thr_mu3）：
   - mu, sigma_base: 基于正常点的MAD估计；
   - thr_mu3 = mu + 3*sigma_base: 自适应阈值，作为起点；传播后可再调整；

3) σ映射（map_z_to_sigma）：
   - sigma0: 基准半径；
   - alpha: 随z增长的斜率；↑→扩散更强（Recall↑，Precision↓）；
   - sigma_max: 半径上限；↓→更保守（Precision↑，事件级可能略降）。

4) 软合并传播（propagate_scores_soft）：
   - seed_thr: 仅 >= seed_thr 的高置信点参与扩散（核心控扩散参数）；
   - temperature: 源分数的温度；≈1即可，<1可弱化极端差异；
   - use_softmax: True=softmax权重，False=加权平均；
   - sigma_min: 半径下限，防止数值不稳；
   - radius_scale: 有效半径≈radius_scale*σ_i（建议2.0–3.0，越小越保守）。

5) 代表点传播（propagate_scores_rep_points）：
   - 先以seed_thr二值化得到候选段，每段仅最高分为代表点扩散；
   - 更克制：Precision更高，事件级略低于软合并。

6) 小网格扫描（脚本内置soft路径）：
   - grid_seed_thr, grid_radius, grid_alpha, grid_sigma_max, grid_temp；
   - 输出Top-5（事件级F1）与Top-5（几何均值），并写入CSV；
   - 用于寻找“点级可控、事件级提升”的保守配置（如seed_thr=0.65, radius=2.0, alpha=0.5, sigma_max=6）。
"""

import numpy as np
import numba
from sklearn.metrics import f1_score, precision_score, recall_score
from metrics import point_metrics, merge_intervals, affiliation_f1

# 复用现有数据与工具（若不可用，可改为复制函数实现）
from propagate_experiment import (
    generate_scores,
    baseline_predict,
    estimate_mu_sigma_from_unlabeled,
    map_z_to_sigma,
    threshold_predict,
)


# metrics 函数已集中至 metrics.py


@numba.jit(nopython=True)
def propagate_scores_soft(
    scores: np.ndarray,        # 原始分数序列
    sigma_i: np.ndarray,       # 每个点对应的传播半径
    seed_thr: float = 0.6,     # 种子阈值：只有分数>=此值的点才能作为传播源
    temperature: float = 1.0,  # 温度参数：控制源分数的影响强度
    use_softmax: bool = True,  # 是否使用softmax权重（True）还是加权平均（False）
    sigma_min: float = 0.5,    # 最小传播半径，防止数值不稳定
    radius_scale: float = 3.0, # 有效传播半径 = radius_scale * sigma_i
):
    """
    软合并传播算法：使用高斯核进行局部传播，采用软合并策略
    
    算法原理：
    1. 种子筛选：只有分数>=seed_thr的高置信点才能作为传播源
    2. 局部传播：每个源点在radius_scale*sigma_i半径内传播
    3. 权重计算：高斯核权重 * 源分数^temperature
    4. 软合并：使用softmax或加权平均融合多个源的贡献
    5. 最终输出：原分数与传播分数的最大值
    
    参数说明：
    - seed_thr: 种子阈值，控制传播源的筛选
    - temperature: 温度参数，控制源分数的影响强度
    - use_softmax: 融合方式，True=softmax权重，False=加权平均
    - sigma_min: 最小传播半径，防止数值不稳定
    - radius_scale: 有效传播半径倍数
    
    返回：
        传播后的分数序列
    """
    n = len(scores)
    out = np.copy(scores)
    # 预筛传播源
    if seed_thr is None:
        source_idx = np.arange(n)
    else:
        source_idx = np.where(scores >= seed_thr)[0]
        if source_idx.size == 0:
            return out  # 无高置信源，直接返回

    # 传播
    for j in range(n):
        contrib_vals = []
        weights = []
        # 仅考虑半径内的源
        # 预估局部窗口
        j_min = 0
        j_max = n - 1
        # 为提高效率，可只遍历 source_idx 的局部子集；此处简单实现
        for i in source_idx:
            sig = max(float(sigma_i[i]), sigma_min)
            r = int(np.ceil(radius_scale * sig))
            if i < j - r or i > j + r:
                continue
            d2 = float((j - i) * (j - i))
            k = -d2 / (2.0 * sig * sig)
            if use_softmax:
                # logits: 高斯核 + 源分数温度项
                logit = k + (scores[i] ** temperature)
                contrib_vals.append(scores[i])
                weights.append(logit)
            else:
                w = np.exp(k) * (scores[i] ** temperature)
                contrib_vals.append(scores[i])
                weights.append(w)

        if len(contrib_vals) == 0:
            continue

        contrib_vals = np.asarray(contrib_vals, dtype=np.float64)
        weights = np.asarray(weights, dtype=np.float64)

        if use_softmax:
            # 数值稳定 softmax
            m = np.max(weights)
            w = np.exp(weights - m)
        else:
            w = weights

        sw = np.sum(w)
        if sw <= 0:
            continue
        fused = float(np.sum(contrib_vals * w) / sw)
        out[j] = max(out[j], fused)
    return out


def find_segments_from_threshold(binary_seq: np.ndarray):
    """
    从二值序列中提取连续区间段
    
    算法原理：
    1. 遍历二值序列，找到连续的1值区间
    2. 记录每个区间的起始和结束位置
    3. 处理序列末尾的区间
    
    参数：
        binary_seq: 二值序列 (0或1)
    
    返回：
        区间列表，每个区间为(start, end)元组
    """
    intervals = []
    start = None
    for i, val in enumerate(binary_seq):
        if val == 1 and start is None:  # 区间开始
            start = i
        if val == 0 and start is not None:  # 区间结束
            intervals.append((start, i - 1))
            start = None
    if start is not None:  # 处理序列末尾的区间
        intervals.append((start, len(binary_seq) - 1))
    return intervals


def propagate_scores_rep_points(
    scores: np.ndarray,        # 原始分数序列
    sigma_i: np.ndarray,       # 每个点对应的传播半径
    seed_thr: float,           # 种子阈值：用于识别异常段
    sigma_min: float = 0.5,    # 最小传播半径
    radius_scale: float = 2.0, # 有效传播半径倍数
    fuse_mode: str = "mean",   # 融合模式："mean"或"max"
):
    """
    代表点传播算法：更保守的传播策略，Precision友好
    
    算法原理：
    1. 段识别：基于seed_thr将分数二值化，识别候选异常段
    2. 代表点选择：每个段内选择分数最高的点作为代表点
    3. 代表点传播：仅从代表点进行高斯核传播
    4. 融合策略：与原分数取max，保持保守性
    
    优势：
    - 更保守，Precision更高
    - 减少假阳性，避免过度传播
    - 适合对Precision要求较高的场景
    
    参数说明：
    - seed_thr: 种子阈值，用于识别异常段
    - sigma_min: 最小传播半径
    - radius_scale: 有效传播半径倍数
    - fuse_mode: 融合模式（当前实现中mean和max等价）
    
    返回：
        传播后的分数序列
    """
    n = len(scores)
    out = np.copy(scores)
    seeds = (scores >= seed_thr).astype(int)
    segs = find_segments_from_threshold(seeds)
    if not segs:
        return out
    rep_indices = []
    for l, r in segs:
        idx = l + int(np.argmax(scores[l : r + 1]))
        rep_indices.append(idx)

    for i in rep_indices:
        sig = max(float(sigma_i[i]), sigma_min)
        r = int(np.ceil(radius_scale * sig))
        j0 = max(0, i - r)
        j1 = min(n - 1, i + r)
        kernel = np.exp(-((np.arange(j0, j1 + 1) - i) ** 2) / (2.0 * sig * sig))
        contrib = scores[i] * kernel
        if fuse_mode == "max":
            out[j0 : j1 + 1] = np.maximum(out[j0 : j1 + 1], contrib)
        else:
            # 加权平均与原值取 max
            fused = contrib  # 单源等价于其贡献值
            out[j0 : j1 + 1] = np.maximum(out[j0 : j1 + 1], fused)
    return out


if __name__ == "__main__":
    np.random.seed(42)

    # 生成数据（与主脚本一致，便于对比）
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
        normal_high_score_noise_ratio=0.02,
        anomaly_low_score_ratio=0.20,
        seed=2025,
    )

    print("=" * 60)
    print("高级传播实验 - propagate_soft_experiment.py")
    print("=" * 60)
    
    # 3sigma自适应阈值
    mu, sigma_base = estimate_mu_sigma_from_unlabeled(scores)
    thr_mu3 = float(np.clip(mu + 3 * sigma_base, 0.0, 1.0))
    thr = thr_mu3
    
    print(f"数据统计:")
    print(f"  序列长度: {len(scores)}")
    print(f"  异常比例: {np.mean(gt):.1%}")
    print(f"  3sigma自适应阈值: {thr:.3f}")
    print()

    # baseline（对照）
    pred_base = baseline_predict(scores, thr)
    base_point = point_metrics(gt, pred_base)
    base_aff = affiliation_f1(gt, pred_base)

    # 预设最优参数组合
    seed_thr_A = 0.65
    radius_A = 2.0
    alpha_A = 0.5
    sigma_max_A = 6.0
    temp_A = 0.7
    
    print(f"传播参数设置:")
    print(f"  种子阈值: {max(seed_thr_A, thr):.3f}")
    print(f"  传播半径: {radius_A}")
    print(f"  半径增长率: {alpha_A}")
    print(f"  最大半径: {sigma_max_A}")
    print(f"  温度参数: {temp_A}")
    print()

    # 软合并传播：仅高置信源、softmax 融合（解A）
    sigma_i = map_z_to_sigma(scores, mu, sigma_base, sigma0=1.0, alpha=alpha_A, sigma_max=sigma_max_A)
    soft_scores = propagate_scores_soft(
        scores,
        sigma_i,
        seed_thr=max(seed_thr_A, thr),  # 高于阈值的点作为种子
        temperature=temp_A,
        use_softmax=True,
        sigma_min=0.5,
        radius_scale=radius_A,
    )
    pred_soft = threshold_predict(soft_scores, thr)
    soft_point = point_metrics(gt, pred_soft)
    soft_aff = affiliation_f1(gt, pred_soft)

    # 代表点传播（解A）
    rep_scores = propagate_scores_rep_points(
        scores,
        sigma_i,
        seed_thr=max(seed_thr_A, thr),
        sigma_min=0.5,
        radius_scale=radius_A,
        fuse_mode="mean",
    )
    pred_rep = threshold_predict(rep_scores, thr)
    rep_point = point_metrics(gt, pred_rep)
    rep_aff = affiliation_f1(gt, pred_rep)

    # 三种方法对比
    print("三种传播方法对比:")
    print(f"{'方法':<15} {'点级F1':<8} {'事件F1':<8} {'vs Baseline':<12}")
    print("-" * 48)
    print(f"{'Baseline':<15} {base_point['f1']:<8.3f} {base_aff['f1']:<8.3f} {'--':<12}")
    
    soft_improvement = soft_point['f1'] - base_point['f1']
    rep_improvement = rep_point['f1'] - base_point['f1']
    
    print(f"{'软合并传播':<15} {soft_point['f1']:<8.3f} {soft_aff['f1']:<8.3f} {soft_improvement:+8.3f}")
    print(f"{'代表点传播':<15} {rep_point['f1']:<8.3f} {rep_aff['f1']:<8.3f} {rep_improvement:+8.3f}")
    print()
    
    # 方法特点总结
    print("方法特点:")
    print("  软合并传播: 智能源点筛选 + softmax融合，平衡精确率和召回率")
    print("  代表点传播: 段级代表选择 + 保守传播，高精确率策略")
    print()
    
    # 简化的阈值扫描
    print("关键阈值对比:")
    key_thrs = [round(thr-0.05, 3), thr, round(thr+0.05, 3)]
    print(f"{'阈值':<6} {'Base':<8} {'软合并':<8} {'代表点':<8}")
    print("-" * 32)
    
    for t in key_thrs:
        if 0 <= t <= 1:  # 确保阈值在有效范围内
            pm_b = point_metrics(gt, baseline_predict(scores, t))['f1']
            pm_s = point_metrics(gt, threshold_predict(soft_scores, t))['f1']
            pm_r = point_metrics(gt, threshold_predict(rep_scores, t))['f1']
            print(f"{t:<6.3f} {pm_b:<8.3f} {pm_s:<8.3f} {pm_r:<8.3f}")
    
    print()
    print("实验结论:")
    if soft_improvement > 0:
        print("✓ 软合并传播相比baseline有改进")
    else:
        print("✗ 软合并传播未能改进baseline")
        
    if rep_improvement > 0:
        print("✓ 代表点传播相比baseline有改进")
    else:
        print("✗ 代表点传播未能改进baseline")
        
    print("=" * 60)


