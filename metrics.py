"""
metrics.py

评估指标模块：提供点级和事件级的各种评估指标，用于评估异常检测算法的性能。

主要功能：
1. 点级指标：Precision、Recall、F1
2. 事件级指标：基于重叠的affiliation F1、基于IoU的事件F1
3. 点调整指标：PA相关的评估方法
4. 区间处理：将二值序列转换为区间段

"""

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score, confusion_matrix


def point_metrics(gt, pred):
    """
    计算点级评估指标：Precision、Recall、F1
    
    参数：
        gt: 真实标签序列 (0或1)
        pred: 预测标签序列 (0或1)
    
    返回：
        包含precision、recall、f1的字典
    """
    return {
        "precision": precision_score(gt, pred, zero_division=0),
        "recall": recall_score(gt, pred, zero_division=0),
        "f1": f1_score(gt, pred, zero_division=0),
    }


def merge_intervals(binary_seq):
    """
    将二值序列转换为连续区间列表
    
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


def affiliation_f1(gt, pred):
    """
    计算基于重叠的事件级F1指标（affiliation F1）
    
    算法原理：
    1. 将真实和预测序列转换为区间段
    2. 如果预测段与真实段有任何重叠，则认为该真实段被正确检测
    3. 计算事件级的Precision、Recall、F1
    
    参数：
        gt: 真实标签序列
        pred: 预测标签序列
    
    返回：
        包含precision、recall、f1的字典
    """
    true_intervals = merge_intervals(gt)   # 真实区间段
    pred_intervals = merge_intervals(pred) # 预测区间段
    matched = [False] * len(true_intervals)  # 记录真实段是否被匹配
    TP = 0  # 真正例：被正确检测的真实段数量
    
    # 对每个预测段，寻找第一个未匹配的重叠真实段
    for p in pred_intervals:
        for i, t in enumerate(true_intervals):
            if not matched[i] and not (p[1] < t[0] or p[0] > t[1]):  # 有重叠且未匹配
                matched[i] = True
                TP += 1
                break
    
    # 计算指标
    FP = len(pred_intervals) - TP  # 假正例：预测段数量 - 真正例
    FN = len(true_intervals) - TP  # 假负例：真实段数量 - 真正例
    P = TP / (TP + FP) if TP + FP > 0 else 0  # Precision
    R = TP / (TP + FN) if TP + FN > 0 else 0  # Recall
    F1 = 2 * P * R / (P + R) if P + R > 0 else 0  # F1
    return {"precision": P, "recall": R, "f1": F1}



def point_adjust_pred_to_gt(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """
    PA-奖励整段：若预测在任一真实段内命中任一点，则将该真实段在预测中整段置为1
    
    算法原理：
    1. 遍历所有真实段
    2. 如果预测在该段内命中任何一点，则将整个真实段在预测中标记为1
    3. 体现了"命中整段即算命中"的业务语义
    
    参数：
        gt: 真实标签序列
        pred: 预测标签序列
    
    返回：
        调整后的预测序列，用于点级指标的PA近似评估
    """
    pred_adj = pred.copy()
    intervals = merge_intervals(gt)  # 获取真实区间段
    
    # 对每个真实段，检查预测是否命中其中任何一点
    for l, r in intervals:
        if np.any(pred[l : r + 1] == 1):  # 如果段内有任何预测为1的点
            pred_adj[l : r + 1] = 1       # 将整个段在预测中标记为1
    return pred_adj


def point_metrics_pa_reward(gt: np.ndarray, pred: np.ndarray):
    """
    基于"命中整段奖励"的PA点级指标：先按整段奖励规则调整预测，再计算点级P/R/F1
    
    算法原理：
    1. 使用point_adjust_pred_to_gt调整预测序列
    2. 在调整后的预测上计算点级指标
    3. 通常显著高于常规点级F1，体现PA的优势
    
    参数：
        gt: 真实标签序列
        pred: 预测标签序列
    
    返回：
        包含precision、recall、f1的字典
    """
    return point_metrics(gt, point_adjust_pred_to_gt(gt, pred))


def compute_ap(gt: np.ndarray, scores: np.ndarray):
    """
    计算AP值（Average Precision）
    
    算法原理：
    1. 基于连续分数计算Precision-Recall曲线
    2. 计算曲线下面积（AUC-PR）
    3. 无需选择特定阈值，综合评估所有可能阈值的性能
    
    参数：
        gt: 真实标签序列 (0或1)
        scores: 预测分数序列 (连续值，通常0-1之间)
    
    返回：
        AP值 (float)
    """
    if len(np.unique(gt)) == 1:
        # 如果标签只有一个类别，返回默认值
        return 1.0 if gt[0] == 1 else 0.0
    return average_precision_score(gt, scores)


def compute_fpr(gt: np.ndarray, pred: np.ndarray):
    """
    计算假阳率（False Positive Rate）
    
    算法原理：
    FPR = FP / (FP + TN)
    - FP: 假正例，被错误识别为异常的正常点
    - TN: 真负例，被正确识别为正常的正常点
    
    假阳率衡量模型在正常样本上的错误率，越低越好
    
    参数：
        gt: 真实标签序列 (0或1)
        pred: 预测标签序列 (0或1)
    
    返回：
        FPR值 (float)
    """
    # 使用confusion_matrix获取混淆矩阵
    # [[TN, FP],
    #  [FN, TP]]
    cm = confusion_matrix(gt, pred, labels=[0, 1])
    
    if cm.shape == (2, 2):
        tn, fp = cm[0, 0], cm[0, 1]
        # 计算假阳率 FPR = FP / (FP + TN)
        if fp + tn > 0:
            fpr = fp / (fp + tn)
        else:
            fpr = 0.0
    else:
        # 处理边缘情况：只有一个类别
        if len(np.unique(gt)) == 1 and len(np.unique(pred)) == 1:
            if gt[0] == pred[0] == 0:
                fpr = 0.0  # 全部为正常且预测正确
            elif gt[0] == 0 and pred[0] == 1:
                fpr = 1.0  # 全部为正常但预测为异常
            else:
                fpr = 0.0  # 其他情况
        else:
            fpr = 0.0
    
    return fpr


def comprehensive_metrics(gt: np.ndarray, pred: np.ndarray, scores: np.ndarray = None):
    """
    计算全面的评估指标：Precision、Recall、F1-Score、FPR和AP
    
    参数：
        gt: 真实标签序列 (0或1)
        pred: 预测标签序列 (0或1)
        scores: 预测分数序列 (可选，用于计算AP)
    
    返回：
        包含precision、recall、f1、fpr、ap的字典
    """
    result = point_metrics(gt, pred)
    
    # 添加假阳率
    result['fpr'] = compute_fpr(gt, pred)
    
    # 添加AP值（如果提供分数）
    if scores is not None:
        result['ap'] = compute_ap(gt, scores)
    else:
        result['ap'] = None
        
    return result


