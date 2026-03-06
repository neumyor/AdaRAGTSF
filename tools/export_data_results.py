# -*- coding: utf-8 -*-
import sys
import os
PROJECT_ROOT = os.getcwd()
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
print(PROJECT_ROOT)
from tools.analyze_neighbor_future_error import (
    build_weather_args,
    build_traffic_top30_args,
    build_electricity_top30_args,
    build_ettm1_args,
)
from data_provider.data_factory import data_provider
from easydict import EasyDict


import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import StandardScaler
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf


def mi_vs_lag(
    ts_data: np.ndarray,
    max_lag: int = 200,
    channel: int = 0,
    n_neighbors: int = 8,
    standardize: bool = True,
    random_state: int = 0,
):
    """
    计算自互信息 I(x_t ; x_{t+lag}) 随 lag 的变化曲线（连续变量，KNN估计）。
    ts_data: np.ndarray, shape [L, C] 或 [L, ...]（会取 ts_data[:, channel]）
    """
    x = ts_data[:, channel].astype(float)
    L = len(x)
    max_lag = min(max_lag, L - 2)
    if max_lag < 1:
        raise ValueError(f"Series too short (L={L}) for max_lag={max_lag}.")

    if standardize:
        x = StandardScaler().fit_transform(x.reshape(-1, 1)).ravel()

    mi_vals = np.zeros(max_lag, dtype=float)
    for lag in range(1, max_lag + 1):
        X = x[:-lag].reshape(-1, 1)
        y = x[lag:]
        mi_vals[lag - 1] = mutual_info_regression(
            X,
            y,
            discrete_features=False,
            n_neighbors=n_neighbors,
            random_state=random_state,
        )[0]

    lags = np.arange(1, max_lag + 1)
    return lags, mi_vals


def plot_three_in_one_and_save(
    ts_data: np.ndarray,
    dataset_name: str,
    save_path: str = None,
    max_lag: int = 200,
    channel: int = 0,
    mi_neighbors: int = 8,
    pacf_method: str = "ywm",
    demean_for_acf: bool = True,
):
    """
    生成 1x3 子图：互信息、ACF、PACF，并保存为 {dataset_name}_analysis.png
    """
    if save_path is None:
        save_path = f"{dataset_name}_analysis.png"

    x = ts_data[:, channel].astype(float)
    if demean_for_acf:
        x_acf = x - np.mean(x)
    else:
        x_acf = x

    # MI
    lags_mi, mi_vals = mi_vs_lag(
        ts_data, max_lag=max_lag, channel=channel, n_neighbors=mi_neighbors
    )

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=150)

    # --- (1) Mutual Information ---
    axes[0].plot(lags_mi, mi_vals)
    axes[0].set_xlabel("Lag")
    axes[0].set_ylabel("Mutual Information I(x_t ; x_{t+lag})")
    axes[0].set_title(f"{dataset_name} | Auto Mutual Information (ch={channel})")
    axes[0].grid(True, alpha=0.3)

    # --- (2) ACF ---
    plot_acf(x_acf, lags=max_lag, ax=axes[1])
    axes[1].set_title(f"{dataset_name} | ACF (ch={channel})")

    # --- (3) PACF ---
    plot_pacf(x_acf, lags=max_lag, ax=axes[2], method=pacf_method)
    axes[2].set_title(f"{dataset_name} | PACF (ch={channel}, method={pacf_method})")

    fig.suptitle(f"{dataset_name} analysis (max_lag={max_lag})", y=1.02, fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)

    print(f"[Saved] {save_path}")


def load_ts_data(args_builder, batch_size: int = 16, pred_len: int = 4):
    """
    用你现有的 data_provider 读取 dataset.data_x
    """
    dataset, dataloader = data_provider(EasyDict(args_builder(batch_size, pred_len)), flag="train")
    return dataset.data_x


if __name__ == "__main__":
    builders = {
        "weather": build_weather_args,
        "traffic": build_traffic_top30_args,
        "electricity": build_electricity_top30_args,
        "ettm1": build_ettm1_args,
    }

    # 统一配置
    MAX_LAG = 200
    CHANNEL = 0
    MI_NEIGHBORS = 8
    PACF_METHOD = "ywm"

    for name, builder in builders.items():
        ts_data = load_ts_data(builder, batch_size=16, pred_len=4)
        plot_three_in_one_and_save(
            ts_data=ts_data,
            dataset_name=name,
            save_path=f"{name}_analysis.png",
            max_lag=MAX_LAG,
            channel=CHANNEL,
            mi_neighbors=MI_NEIGHBORS,
            pacf_method=PACF_METHOD,
            demean_for_acf=True,
        )