"""
improved_data_generator.py

改进的数据生成器：解决异常段分布不均的问题
"""

import numpy as np
from propagate_experiment import generate_scores

def generate_scores_improved(
    n=1000,
    normal_mu=0.30, normal_sigma=0.08,
    anomaly_mu=0.80, anomaly_sigma=0.10,
    anomaly_segments=None,
    num_segments_range=(2, 6),
    seg_len_range=(6, 40),
    min_gap=2,
    scattered_anomaly_ratio=0.02,
    seed=None,
    distribution_mode="uniform"  # "uniform", "clustered", "random"
):
    """
    改进的异常数据生成器，支持多种分布模式
    
    参数：
        distribution_mode: 异常段分布模式
            - "uniform": 均匀分布在整个时间序列
            - "clustered": 聚集分布（原始行为）  
            - "random": 完全随机分布
    """
    
    # 设置随机数生成器
    if seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random.default_rng()
    
    # 1) 初始化为正常分数
    scores = rng.normal(normal_mu, normal_sigma, n)
    scores = np.clip(scores, 0.0, 1.0)
    gt = np.zeros(n, dtype=int)
    
    # 2) 生成异常段
    segments = []
    if anomaly_segments is not None:
        segments = [(max(0, l), min(n - 1, r)) for l, r in anomaly_segments if l <= r and l < n and r >= 0]
    else:
        k = rng.integers(num_segments_range[0], num_segments_range[1] + 1)
        
        if distribution_mode == "uniform":
            # 均匀分布模式：将时间序列划分为k+1个区域，每个区域放置一个异常段
            segments = generate_uniform_segments(n, k, seg_len_range, min_gap, rng)
            
        elif distribution_mode == "random":
            # 随机分布模式：完全随机选择异常段位置
            segments = generate_random_segments(n, k, seg_len_range, min_gap, rng)
            
        else:  # "clustered" - 保持原始的聚集行为
            segments = generate_clustered_segments(n, k, seg_len_range, min_gap, rng)
    
    # 3) 写入异常段标签和分数
    for l, r in segments:
        gt[l:r+1] = 1
        length = r - l + 1
        scores[l:r+1] = rng.normal(anomaly_mu, anomaly_sigma, length)
    
    # 4) 零散异常点
    if scattered_anomaly_ratio > 0:
        num_scattered = int(max(0, round(scattered_anomaly_ratio * n)))
        candidates = np.where(gt == 0)[0]
        if candidates.size > 0 and num_scattered > 0:
            idx = rng.choice(candidates, size=min(num_scattered, candidates.size), replace=False)
            scores[idx] = rng.normal(anomaly_mu, anomaly_sigma, len(idx))
            gt[idx] = 1
    
    # 5) 确保分数在[0,1]范围内
    scores = np.clip(scores, 0.0, 1.0)
    return scores, gt


def generate_uniform_segments(n, k, seg_len_range, min_gap, rng):
    """均匀分布异常段生成"""
    segments = []
    
    # 将时间序列分为k个大致相等的区域
    region_size = n // k
    
    for i in range(k):
        # 每个区域的边界
        region_start = i * region_size
        region_end = (i + 1) * region_size if i < k - 1 else n
        
        # 在区域内随机选择异常段长度
        max_seg_len = min(seg_len_range[1], region_end - region_start - min_gap)
        if max_seg_len < seg_len_range[0]:
            max_seg_len = seg_len_range[0]
            
        seg_len = rng.integers(seg_len_range[0], max_seg_len + 1)
        
        # 在区域内随机选择起始位置
        latest_start = region_end - seg_len
        if latest_start <= region_start:
            start_pos = region_start
        else:
            start_pos = rng.integers(region_start, latest_start + 1)
            
        end_pos = min(n - 1, start_pos + seg_len - 1)
        
        if start_pos <= end_pos:
            segments.append((start_pos, end_pos))
    
    return segments


def generate_random_segments(n, k, seg_len_range, min_gap, rng):
    """随机分布异常段生成"""
    segments = []
    max_attempts = 100  # 避免无限循环
    
    for _ in range(k):
        attempts = 0
        while attempts < max_attempts:
            # 随机选择段长度
            seg_len = rng.integers(seg_len_range[0], seg_len_range[1] + 1)
            
            # 随机选择起始位置
            max_start = n - seg_len
            if max_start < 0:
                break
                
            start_pos = rng.integers(0, max_start + 1)
            end_pos = start_pos + seg_len - 1
            
            # 检查与已有段的冲突
            conflict = False
            for existing_start, existing_end in segments:
                if not (end_pos + min_gap < existing_start or start_pos > existing_end + min_gap):
                    conflict = True
                    break
            
            if not conflict:
                segments.append((start_pos, end_pos))
                break
                
            attempts += 1
    
    return segments


def generate_clustered_segments(n, k, seg_len_range, min_gap, rng):
    """聚集分布异常段生成（原始行为）"""
    segments = []
    pos = 0
    
    for _ in range(int(k)):
        gap = rng.integers(min_gap, min(20, max(min_gap + 1, n // (k + 1))))
        pos = min(n - 1, pos + gap)
        seg_len = int(rng.integers(seg_len_range[0], seg_len_range[1] + 1))
        l = int(pos)
        r = int(min(n - 1, l + seg_len - 1))
        if l <= r:
            segments.append((l, r))
        pos = r + 1
    
    return segments


def test_distribution_modes():
    """测试不同分布模式的效果"""
    import matplotlib.pyplot as plt
    
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    modes = ["uniform", "random", "clustered"]
    fig, axes = plt.subplots(3, 1, figsize=(15, 10))
    
    for i, mode in enumerate(modes):
        scores, gt = generate_scores_improved(
            n=1000, seed=42, distribution_mode=mode,
            num_segments_range=(4, 6)
        )
        
        x = np.arange(len(scores))
        axes[i].plot(x, scores, 'b-', alpha=0.7, linewidth=1)
        axes[i].fill_between(x, 0, 1, where=(gt == 1), alpha=0.3, color='red')
        axes[i].set_title(f'{mode.title()} Distribution Mode (异常比例: {np.mean(gt):.1%})')
        axes[i].set_ylabel('分数值')
        axes[i].grid(True, alpha=0.3)
        
        if i == 2:
            axes[i].set_xlabel('时间点')
    
    plt.tight_layout()
    plt.savefig('distribution_mode_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("分布模式对比图已保存为 'distribution_mode_comparison.png'")


if __name__ == "__main__":
    print("测试改进的数据生成器...")
    test_distribution_modes()
