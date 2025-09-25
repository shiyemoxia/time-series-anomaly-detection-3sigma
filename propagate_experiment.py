"""
propagate_experiment.py

基础点扩散传播实验脚本：实现简单的分数传播策略，用于验证传播算法的基本效果。

主要功能：
1. 生成贴近真实的模拟数据（包含异常段、零散异常点、噪声等）
2. 实现基础的点扩散传播算法（高斯核 + max合并）
3. 提供自适应阈值估计（基于MAD的稳健估计）
4. 进行baseline与传播后的对比实验
5. 支持小范围阈值扫描

"""

import numpy as np
import numba
from sklearn.metrics import f1_score, precision_score, recall_score
from metrics import point_metrics, merge_intervals, affiliation_f1

# ========== 1. 生成模拟数据 ==========
def generate_scores(
    n=500,                    # 序列总长度
    normal_mu=0.30,          # 正常分数均值
    normal_sigma=0.08,       # 正常分数标准差
    anomaly_mu=0.80,         # 异常分数均值
    anomaly_sigma=0.10,      # 异常分数标准差
    anomaly_segments=None,   # 预定义的异常段列表，None则随机生成
    # 真实场景增强参数
    num_segments_range=(2, 5),      # 异常段数量范围
    seg_len_range=(5, 30),          # 异常段长度范围
    min_gap=2,                      # 异常段间最小间隔
    allow_close_segments=True,      # 是否允许异常段接近
    scattered_anomaly_ratio=0.02,   # 零散异常点比例
    normal_high_score_noise_ratio=0.02,  # 正常高分噪声比例
    anomaly_low_score_ratio=0.20,   # 异常低分比例
    seed=None,                      # 随机种子
):
    """
    生成更贴近真实场景的分数与标签：
    - 异常段数量/长度随机
    - 正常分数/异常分数分布重叠
    - 正常高分污染 & 异常低分回落
    - 零散异常点

    若提供 anomaly_segments（[(l,r), ...]），则直接使用之。
    
    返回：
        scores: 生成的分数序列
        gt: 对应的真实标签序列
    """
    # 设置随机数生成器，确保结果可复现
    if seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random.default_rng()

    # 1) 初始化为正常分数：所有点都从正常分布开始
    scores = rng.normal(normal_mu, normal_sigma, n)
    scores = np.clip(scores, 0.0, 1.0)  # 限制分数在[0,1]范围内
    gt = np.zeros(n, dtype=int)  # 初始化标签为全0（正常）

    # 2) 生成或使用给定异常段
    segments = []
    if anomaly_segments is not None:
        # 使用预定义的异常段，并确保边界合法
        segments = [(max(0, l), min(n - 1, r)) for l, r in anomaly_segments if l <= r and l < n and r >= 0]
    else:
        # 随机生成异常段
        k = rng.integers(num_segments_range[0], num_segments_range[1] + 1)
        # 以"间隔+长度"的方式构造近似不重叠但可接近的段
        pos = 0
        for _ in range(int(k)):
            # 计算段间间隔：如果允许接近则间隔较小，否则间隔较大
            gap = rng.integers(min_gap, min(20, max(min_gap + 1, n // (k + 1)))) if allow_close_segments else rng.integers(5, max(6, n // (k + 1)))
            pos = min(n - 1, pos + gap)
            # 随机生成段长度
            seg_len = int(rng.integers(seg_len_range[0], seg_len_range[1] + 1))
            l = int(pos)
            r = int(min(n - 1, l + seg_len - 1))
            if l <= r:
                segments.append((l, r))
            pos = r + 1

    # 3) 写入异常段分数：将异常段内的分数替换为异常分布
    for l, r in segments:
        length = r - l + 1
        scores[l : r + 1] = rng.normal(anomaly_mu, anomaly_sigma, length)
        gt[l : r + 1] = 1  # 标记为异常

    # 4) 零散异常点：在非异常区域随机撒点，模拟孤立的异常点
    if scattered_anomaly_ratio > 0:
        num_scattered = int(max(0, round(scattered_anomaly_ratio * n)))
        candidates = np.where(gt == 0)[0]  # 找到所有正常点位置
        if candidates.size > 0 and num_scattered > 0:
            # 随机选择一些正常点作为零散异常点
            idx = rng.choice(candidates, size=min(num_scattered, candidates.size), replace=False)
            scores[idx] = rng.normal(anomaly_mu, anomaly_sigma, len(idx))
            gt[idx] = 1  # 标记为异常

    # 5) 正常高分污染：提升一部分正常点至高分带（模拟假阳性）
    if normal_high_score_noise_ratio > 0:
        num_noisy = int(max(0, round(normal_high_score_noise_ratio * n)))
        candidates = np.where(gt == 0)[0]  # 找到所有正常点位置
        if candidates.size > 0 and num_noisy > 0:
            # 随机选择一些正常点，将其分数提升到高分区间
            idx = rng.choice(candidates, size=min(num_noisy, candidates.size), replace=False)
            noisy = rng.uniform(0.65, 0.90, len(idx))  # 高分区间
            scores[idx] = noisy

    # 6) 异常低分回落：压低一部分异常点到边缘分数（模拟漏检/模型不自信）
    if anomaly_low_score_ratio > 0:
        num_low = int(max(0, round(anomaly_low_score_ratio * n)))
        candidates = np.where(gt == 1)[0]  # 找到所有异常点位置
        if candidates.size > 0 and num_low > 0:
            # 随机选择一些异常点，将其分数压低到边缘区间
            idx = rng.choice(candidates, size=min(num_low, candidates.size), replace=False)
            low_scores = rng.uniform(0.50, 0.70, len(idx))  # 边缘分数区间
            scores[idx] = low_scores

    # 最终确保所有分数都在[0,1]范围内
    scores = np.clip(scores, 0.0, 1.0)
    return scores, gt

# ========== 2. baseline 阈值预测 ==========
def baseline_predict(scores, thr=0.7):
    """
    基础的阈值二值化预测：分数大于等于阈值则为异常(1)，否则为正常(0)
    
    参数：
        scores: 分数序列
        thr: 阈值，默认0.7
    
    返回：
        二值化预测结果 (0或1)
    """
    return (scores >= thr).astype(int)

# ========== 3. 估计 mu / sigma (MAD) ==========
def estimate_mu_sigma_from_unlabeled(scores):
    """
    从无标签数据中稳健地估计 mu 和 sigma（无监督方法）
    使用 Median 和 MAD 来抵抗异常值的干扰，适用于无标签场景
    
    参数：
        scores: 分数序列（无标签）
    
    返回：
        mu: 估计的均值
        sigma: 估计的标准差
    """
    # 直接在全部数据上计算，而不是在 gt==0 的子集上
    mu = np.median(scores)  # 中位数作为均值估计
    mad = np.median(np.abs(scores - mu))  # 中位数绝对偏差
    
    # 1.4826 是将 MAD 转换为等效于正态分布标准差的常数
    sigma = 1.4826 * mad
    
    # 如果 sigma 极小（例如，数据大部分是常数），则使用标准差作为备用
    if sigma < 1e-6:
        sigma = np.std(scores) + 1e-6
    return mu, sigma

# ========== 4. 映射 z->σ_i ==========
def map_z_to_sigma(scores, mu, sigma_base, sigma0=1.0, alpha=1.0, sigma_max=10):
    """
    将分数偏离度映射为传播半径σ_i
    
    参数：
        scores: 分数序列
        mu: 基准均值
        sigma_base: 基准标准差
        sigma0: 基准半径
        alpha: 半径随偏离度增长的斜率
        sigma_max: 半径上限
    
    返回：
        sigma_i: 每个点对应的传播半径
    """
    z = np.abs(scores - mu) / sigma_base  # 计算标准化偏离度
    sigma_i = np.minimum(sigma_max, sigma0 * (1 + alpha * z))  # 映射为半径，有上限
    return sigma_i

# ========== 5. 传播分数（max合并） ==========
@numba.jit(nopython=True)
def propagate_scores(scores, sigma_i):
    """
    基础的点扩散传播算法：使用高斯核进行局部传播，采用max合并策略
    
    算法原理：
    1. 对每个源点i，计算其传播半径r = 3*σ_i
    2. 在半径内对每个目标点j，计算高斯权重
    3. 将源点分数乘以权重后，与目标点原分数取max
    
    参数：
        scores: 原始分数序列
        sigma_i: 每个点对应的传播半径
    
    返回：
        传播后的分数序列
    """
    n = len(scores)
    out = np.copy(scores)  # 复制原分数作为输出
    
    # 对每个点作为源点进行传播
    for i in range(n):
        r = int(np.ceil(3*sigma_i[i]))  # 传播半径
        # 在半径范围内传播
        for j in range(max(0,i-r), min(n,i+r+1)):
            # 计算高斯权重：距离越近权重越大
            weight = np.exp(- (j-i)**2 / (2*sigma_i[i]**2))
            # max合并：取原分数和传播分数的最大值
            out[j] = max(out[j], scores[i]*weight)
    return out

# ========== 6. 二值化预测 ==========
def threshold_predict(scores, thr=0.7):
    """
    阈值二值化预测（与baseline_predict功能相同，提供别名）
    
    参数：
        scores: 分数序列
        thr: 阈值
    
    返回：
        二值化预测结果
    """
    return (scores >= thr).astype(int)

# ========== 7/8. 评估：移至 metrics.py ==========

# ========== 9. 主流程 ==========
if __name__ == "__main__":
    # 设置随机种子确保结果可复现
    np.random.seed(42)

    # 生成更真实的模拟数据（可调参数示例）
    scores, gt = generate_scores(
        n=1000,                             # 序列长度
        normal_mu=0.30, normal_sigma=0.08,  # 正常分数分布
        anomaly_mu=0.80, anomaly_sigma=0.10, # 异常分数分布
        anomaly_segments=None,              # 若提供则使用固定段，否则随机生成
        num_segments_range=(2, 6),          # 异常段数量范围
        seg_len_range=(6, 40),              # 异常段长度范围
        min_gap=1,                          # 段间最小间隔
        allow_close_segments=True,          # 允许段接近
        scattered_anomaly_ratio=0.02,      # 2% 零散异常点
        normal_high_score_noise_ratio=0.02,# 2% 正常高分污染
        anomaly_low_score_ratio=0.20,      # 20% 异常被压到边缘分数
        seed=2025,                          # 随机种子
    )
    
    # 阈值策略：固定或自适应（mu+3*sigma_MAD）
    use_adaptive_thr = True  # 是否使用自适应阈值
    thr_fixed = 0.7         # 固定阈值
    thr = thr_fixed

    # 3sigma自适应阈值计算
    mu, sigma_base = estimate_mu_sigma_from_unlabeled(scores)
    thr_mu3 = float(np.clip(mu + 3 * sigma_base, 0.0, 1.0))  # 自适应阈值
    
    print("=" * 60)
    print("基础传播实验 - propagate_experiment.py")
    print("=" * 60)
    
    # 数据统计信息
    print(f"数据统计:")
    print(f"  序列长度: {len(scores)}")
    print(f"  异常比例: {np.mean(gt):.1%}")
    print(f"  分数范围: [{np.min(scores):.3f}, {np.max(scores):.3f}]")
    print(f"  中位数(μ): {mu:.3f}")
    print(f"  MAD标准差(σ): {sigma_base:.3f}")
    print(f"  3sigma自适应阈值: {thr_mu3:.3f}")
    print()

    # baseline：使用自适应阈值
    if use_adaptive_thr:
        thr = thr_mu3
    pred_base = baseline_predict(scores, float(thr))
    base_point = point_metrics(gt, pred_base)
    base_aff = affiliation_f1(gt, pred_base)

    # 简化的阈值对比
    print(f"阈值对比:")
    key_thrs = [0.5, 0.6, 0.7, round(thr_mu3, 3)]
    print(f"{'阈值':<6} {'预测率':<8} {'点级F1':<8} {'事件F1':<8}")
    print("-" * 32)
    for t in key_thrs:
        pb = baseline_predict(scores, t)
        pm = point_metrics(gt, pb)
        af = affiliation_f1(gt, pb)
        pred_rate = np.mean(scores >= t) * 100
        print(f"{t:<6.3f} {pred_rate:<8.1f}% {pm['f1']:<8.3f} {af['f1']:<8.3f}")
    print()

    # 点调整传播：计算传播半径并执行传播
    sigma_i = map_z_to_sigma(scores, mu, sigma_base)  # 计算传播半径
    prop_scores = propagate_scores(scores, sigma_i)   # 执行传播
    pred_prop = threshold_predict(prop_scores, float(thr))  # 传播后预测
    prop_point = point_metrics(gt, pred_prop)         # 传播后点级指标
    prop_aff = affiliation_f1(gt, pred_prop)          # 传播后事件级指标

    # 核心对比结果
    print("核心方法对比:")
    print(f"{'方法':<15} {'点级F1':<8} {'事件F1':<8}")
    print("-" * 32)
    print(f"{'Baseline':<15} {base_point['f1']:<8.3f} {base_aff['f1']:<8.3f}")
    print(f"{'基础传播':<15} {prop_point['f1']:<8.3f} {prop_aff['f1']:<8.3f}")
    print()
    
    # 改进效果
    point_improvement = prop_point['f1'] - base_point['f1']
    event_improvement = prop_aff['f1'] - base_aff['f1']
    print(f"传播算法改进效果:")
    print(f"  点级F1改进: {point_improvement:+.3f}")
    print(f"  事件F1改进: {event_improvement:+.3f}")
    print()
    
    # 简化的局部阈值扫描
    print("局部阈值扫描 (±0.05):")
    scan_range = np.round(np.clip(np.linspace(float(thr)-0.05, float(thr)+0.05, 5), 0.0, 1.0), 3)
    print(f"{'阈值':<6} {'Base F1':<8} {'传播F1':<8} {'改进':<8}")
    print("-" * 32)
    
    best_improvement = -1
    best_thr = thr
    
    for t in scan_range:
        pm_b = point_metrics(gt, baseline_predict(scores, t))
        pm_p = point_metrics(gt, threshold_predict(prop_scores, t))
        improvement = pm_p["f1"] - pm_b["f1"]
        
        if improvement > best_improvement:
            best_improvement = improvement
            best_thr = t
            
        print(f"{t:<6.3f} {pm_b['f1']:<8.3f} {pm_p['f1']:<8.3f} {improvement:+8.3f}")
    
    print(f"\n最佳改进: 阈值{best_thr:.3f}时改进{best_improvement:+.3f}")
    print("=" * 60)
