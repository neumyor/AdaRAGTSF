"""
时间序列预测评估指标模块

该模块提供了常用的时间序列预测评估指标，用于衡量模型的预测性能。
包含了绝对误差、相对误差、相关性等多种评估维度。

主要指标：
- MAE: 平均绝对误差
- MSE: 均方误差  
- RMSE: 均方根误差
- MAPE: 平均绝对百分比误差
- MSPE: 均方百分比误差
- RSE: 相对平方误差
- CORR: 相关系数
"""

import numpy as np


def RSE(pred, true):
    """
    相对平方误差 (Relative Squared Error)
    
    参数:
        pred: 预测值
        true: 真实值
        
    返回:
        float: RSE值，越小越好
    """
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))


def CORR(pred, true):
    """
    相关系数 (Correlation Coefficient)
    
    参数:
        pred: 预测值
        true: 真实值
        
    返回:
        float: 相关系数，越接近1越好
    """
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))
    return (u / d).mean(-1)


def MAE(pred, true):
    """
    平均绝对误差 (Mean Absolute Error)
    
    参数:
        pred: 预测值
        true: 真实值
        
    返回:
        float: MAE值，越小越好
    """
    return np.mean(np.abs(true - pred))


def MSE(pred, true):
    """
    均方误差 (Mean Squared Error)
    
    参数:
        pred: 预测值
        true: 真实值
        
    返回:
        float: MSE值，越小越好
    """
    return np.mean((true - pred) ** 2)


def RMSE(pred, true):
    """
    均方根误差 (Root Mean Squared Error)
    
    参数:
        pred: 预测值
        true: 真实值
        
    返回:
        float: RMSE值，越小越好
    """
    return np.sqrt(MSE(pred, true))


def MAPE(pred, true):
    """
    平均绝对百分比误差 (Mean Absolute Percentage Error)
    
    参数:
        pred: 预测值
        true: 真实值
        
    返回:
        float: MAPE值，越小越好
    """
    return np.mean(np.abs((true - pred) / true))


def MSPE(pred, true):
    """
    均方百分比误差 (Mean Squared Percentage Error)
    
    参数:
        pred: 预测值
        true: 真实值
        
    返回:
        float: MSPE值，越小越好
    """
    return np.mean(np.square((true - pred) / true))


def metric(pred, true):
    """
    计算所有主要评估指标
    
    参数:
        pred: 预测值
        true: 真实值
        
    返回:
        tuple: (mae, mse, rmse, mape, mspe) 各项指标值
    """
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)

    return mae, mse, rmse, mape, mspe
