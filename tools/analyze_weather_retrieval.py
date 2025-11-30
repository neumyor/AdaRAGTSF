#!/usr/bin/env python3
"""
分析weather_retrieval_192_96日志中normalize embedding对各指标的影响
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Tuple


def load_report_json(file_path: str) -> Dict:
    """加载report.json文件"""
    with open(file_path, 'r') as f:
        return json.load(f)


def extract_key_metrics(report: Dict) -> Dict:
    """提取关键指标"""
    return {
        'history_mse_all_mean': report.get('history_mse_all_mean', 0),
        'future_mse_all_mean': report.get('future_mse_all_mean', 0),
        'history_mse_top3_mean': report.get('history_mse_top3_mean', 0),
        'future_mse_top3_mean': report.get('future_mse_top3_mean', 0),
        'prop_better_than_baseline': report.get('prop_better_than_baseline', 0),
        'channel_reports': report.get('channel_reports', {})
    }


def collect_prop_better(channel_reports: Dict) -> List[float]:
    """收集所有通道的prop_better值"""
    prop_better_values = []
    for channel, data in channel_reports.items():
        if 'prop_better' in data and not np.isnan(data['prop_better']):
            prop_better_values.append(data['prop_better'])
    return prop_better_values


def analyze_metrics_comparison(reports: Dict) -> None:
    """分析四个关键指标的比较"""
    print("=" * 80)
    print("normalize embedding对关键指标的影响分析")
    print("=" * 80)
    print()

    metrics = ['history_mse_all_mean', 'future_mse_all_mean',
               'history_mse_top3_mean', 'future_mse_top3_mean']

    for metric in metrics:
        print(f"\n{metric}:")
        print("-" * 60)

        # 比较valid set
        print("Valid Set:")
        val_with = reports['with_normalize']['valid'][metric]
        val_without = reports['without_normalize']['valid'][metric]
        val_diff = val_with - val_without
        val_pct = (val_diff / val_without) * 100 if val_without != 0 else 0
        print(f"  With normalize:    {val_with:.6f}")
        print(f"  Without normalize: {val_without:.6f}")
        print(f"  Difference:        {val_diff:.6f}")
        print(f"  Percent change:    {val_pct:+.2f}%")

        # 比较test set
        print("Test Set:")
        test_with = reports['with_normalize']['test'][metric]
        test_without = reports['without_normalize']['test'][metric]
        test_diff = test_with - test_without
        test_pct = (test_diff / test_without) * 100 if test_without != 0 else 0
        print(f"  With normalize:    {test_with:.6f}")
        print(f"  Without normalize: {test_without:.6f}")
        print(f"  Difference:        {test_diff:.6f}")
        print(f"  Percent change:    {test_pct:+.2f}%")

        # 判断是否有改善（lower is better for MSE）
        print("Interpretation:")
        if metric.startswith('history') or metric.startswith('future'):
            if val_diff < 0:
                print(f"  ✓ Valid: With normalize BETTER (lower MSE)")
            elif val_diff > 0:
                print(f"  ✗ Valid: With normalize WORSE (higher MSE)")
            else:
                print(f"  = Valid: No difference")

            if test_diff < 0:
                print(f"  ✓ Test: With normalize BETTER (lower MSE)")
            elif test_diff > 0:
                print(f"  ✗ Test: With normalize WORSE (higher MSE)")
            else:
                print(f"  = Test: No difference")
        print()


def analyze_prop_better_distribution(reports: Dict) -> None:
    """分析prop_better的概率分布"""
    print("=" * 80)
    print("prop_better概率分布分析")
    print("=" * 80)
    print()

    # 收集所有prop_better值
    prop_better_with_valid = collect_prop_better(
        reports['with_normalize']['valid']['channel_reports']
    )
    prop_better_without_valid = collect_prop_better(
        reports['without_normalize']['valid']['channel_reports']
    )
    prop_better_with_test = collect_prop_better(
        reports['with_normalize']['test']['channel_reports']
    )
    prop_better_without_test = collect_prop_better(
        reports['without_normalize']['test']['channel_reports']
    )

    # 打印统计信息
    print("Valid Set Statistics:")
    print("-" * 60)
    print("With normalize:")
    print(f"  Mean:     {np.mean(prop_better_with_valid):.4f}")
    print(f"  Std:      {np.std(prop_better_with_valid):.4f}")
    print(f"  Min:      {np.min(prop_better_with_valid):.4f}")
    print(f"  Max:      {np.max(prop_better_with_valid):.4f}")
    print(f"  Median:   {np.median(prop_better_with_valid):.4f}")

    print("Without normalize:")
    print(f"  Mean:     {np.mean(prop_better_without_valid):.4f}")
    print(f"  Std:      {np.std(prop_better_without_valid):.4f}")
    print(f"  Min:      {np.min(prop_better_without_valid):.4f}")
    print(f"  Max:      {np.max(prop_better_without_valid):.4f}")
    print(f"  Median:   {np.median(prop_better_without_valid):.4f}")

    print("\nTest Set Statistics:")
    print("-" * 60)
    print("With normalize:")
    print(f"  Mean:     {np.mean(prop_better_with_test):.4f}")
    print(f"  Std:      {np.std(prop_better_with_test):.4f}")
    print(f"  Min:      {np.min(prop_better_with_test):.4f}")
    print(f"  Max:      {np.max(prop_better_with_test):.4f}")
    print(f"  Median:   {np.median(prop_better_with_test):.4f}")

    print("Without normalize:")
    print(f"  Mean:     {np.mean(prop_better_without_test):.4f}")
    print(f"  Std:      {np.std(prop_better_without_test):.4f}")
    print(f"  Min:      {np.min(prop_better_without_test):.4f}")
    print(f"  Max:      {np.max(prop_better_without_test):.4f}")
    print(f"  Median:   {np.median(prop_better_without_test):.4f}")

    # 绘制分布图
    create_prop_better_plots(
        prop_better_with_valid, prop_better_without_valid,
        prop_better_with_test, prop_better_without_test
    )


def create_prop_better_plots(with_valid, without_valid, with_test, without_test):
    """创建prop_better分布图"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('prop_better Probability Distribution', fontsize=16, fontweight='bold')

    # Valid set - With normalize
    axes[0, 0].hist(with_valid, bins=20, alpha=0.7, color='blue', edgecolor='black')
    axes[0, 0].set_title('Valid Set - With Normalize')
    axes[0, 0].set_xlabel('prop_better')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].axvline(np.mean(with_valid), color='red', linestyle='--',
                       label=f'Mean: {np.mean(with_valid):.3f}')
    axes[0, 0].legend()

    # Valid set - Without normalize
    axes[0, 1].hist(without_valid, bins=20, alpha=0.7, color='green', edgecolor='black')
    axes[0, 1].set_title('Valid Set - Without Normalize')
    axes[0, 1].set_xlabel('prop_better')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].axvline(np.mean(without_valid), color='red', linestyle='--',
                       label=f'Mean: {np.mean(without_valid):.3f}')
    axes[0, 1].legend()

    # Test set - With normalize
    axes[1, 0].hist(with_test, bins=20, alpha=0.7, color='blue', edgecolor='black')
    axes[1, 0].set_title('Test Set - With Normalize')
    axes[1, 0].set_xlabel('prop_better')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].axvline(np.mean(with_test), color='red', linestyle='--',
                       label=f'Mean: {np.mean(with_test):.3f}')
    axes[1, 0].legend()

    # Test set - Without normalize
    axes[1, 1].hist(without_test, bins=20, alpha=0.7, color='green', edgecolor='black')
    axes[1, 1].set_title('Test Set - Without Normalize')
    axes[1, 1].set_xlabel('prop_better')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].axvline(np.mean(without_test), color='red', linestyle='--',
                       label=f'Mean: {np.mean(without_test):.3f}')
    axes[1, 1].legend()

    plt.tight_layout()

    # 保存图片
    output_path = '/home/wangjing/RAFLib/logs/weather_retrieval_192_96/prop_better_distribution.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nDistribution plots saved to: {output_path}")
    plt.show()

    # 创建对比图
    create_prop_better_comparison_plots(with_valid, without_valid, with_test, without_test)


def create_prop_better_comparison_plots(with_valid, without_valid, with_test, without_test):
    """创建prop_better对比图"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle('prop_better Comparison: With vs Without Normalize', fontsize=16, fontweight='bold')

    # Valid set comparison
    axes[0].boxplot([with_valid, without_valid], labels=['With Normalize', 'Without Normalize'])
    axes[0].set_title('Valid Set')
    axes[0].set_ylabel('prop_better')
    axes[0].grid(True, alpha=0.3)

    # Test set comparison
    axes[1].boxplot([with_test, without_test], labels=['With Normalize', 'Without Normalize'])
    axes[1].set_title('Test Set')
    axes[1].set_ylabel('prop_better')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    # 保存图片
    output_path = '/home/wangjing/RAFLib/logs/weather_retrieval_192_96/prop_better_comparison.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Comparison plots saved to: {output_path}")
    plt.show()


def analyze_channel_wise_comparison(reports: Dict) -> None:
    """逐通道分析prop_better的改善情况"""
    print("\n" + "=" * 80)
    print("逐通道prop_better分析")
    print("=" * 80)
    print()

    # 获取通道列表
    channels = list(reports['with_normalize']['valid']['channel_reports'].keys())

    improvements_valid = []
    improvements_test = []

    print("Channel-wise prop_better comparison (Valid Set):")
    print("-" * 80)
    print(f"{'Channel':<12} {'With Norm':<12} {'Without Norm':<12} {'Improvement':<12} {'% Change':<10}")
    print("-" * 80)

    for channel in channels:
        with_norm = reports['with_normalize']['valid']['channel_reports'][channel].get('prop_better', 0)
        without_norm = reports['without_normalize']['valid']['channel_reports'][channel].get('prop_better', 0)

        if not (np.isnan(with_norm) or np.isnan(without_norm)):
            improvement = with_norm - without_norm
            pct_change = (improvement / without_norm) * 100 if without_norm != 0 else 0
            improvements_valid.append(improvement)

            print(f"{channel:<12} {with_norm:<12.4f} {without_norm:<12.4f} {improvement:<12.4f} {pct_change:<10.2f}%")

    print(f"\nOverall Valid Set Improvement: {np.mean(improvements_valid):.4f} ± {np.std(improvements_valid):.4f}")

    print("\nChannel-wise prop_better comparison (Test Set):")
    print("-" * 80)
    print(f"{'Channel':<12} {'With Norm':<12} {'Without Norm':<12} {'Improvement':<12} {'% Change':<10}")
    print("-" * 80)

    for channel in channels:
        with_norm = reports['with_normalize']['test']['channel_reports'][channel].get('prop_better', 0)
        without_norm = reports['without_normalize']['test']['channel_reports'][channel].get('prop_better', 0)

        if not (np.isnan(with_norm) or np.isnan(without_norm)):
            improvement = with_norm - without_norm
            pct_change = (improvement / without_norm) * 100 if without_norm != 0 else 0
            improvements_test.append(improvement)

            print(f"{channel:<12} {with_norm:<12.4f} {without_norm:<12.4f} {improvement:<12.4f} {pct_change:<10.2f}%")

    print(f"\nOverall Test Set Improvement: {np.mean(improvements_test):.4f} ± {np.std(improvements_test):.4f}")

    # 统计有多少通道得到了改善
    better_valid = sum(1 for x in improvements_valid if x > 0)
    worse_valid = sum(1 for x in improvements_valid if x < 0)
    equal_valid = sum(1 for x in improvements_valid if x == 0)

    better_test = sum(1 for x in improvements_test if x > 0)
    worse_test = sum(1 for x in improvements_test if x < 0)
    equal_test = sum(1 for x in improvements_test if x == 0)

    print(f"\n\nValid Set Summary:")
    print(f"  Channels improved: {better_valid}/{len(improvements_valid)} ({better_valid/len(improvements_valid)*100:.1f}%)")
    print(f"  Channels worsened: {worse_valid}/{len(improvements_valid)} ({worse_valid/len(improvements_valid)*100:.1f}%)")
    print(f"  Channels unchanged: {equal_valid}/{len(improvements_valid)} ({equal_valid/len(improvements_valid)*100:.1f}%)")

    print(f"\nTest Set Summary:")
    print(f"  Channels improved: {better_test}/{len(improvements_test)} ({better_test/len(improvements_test)*100:.1f}%)")
    print(f"  Channels worsened: {worse_test}/{len(improvements_test)} ({worse_test/len(improvements_test)*100:.1f}%)")
    print(f"  Channels unchanged: {equal_test}/{len(improvements_test)} ({equal_test/len(improvements_test)*100:.1f}%)")


def save_summary_report(reports: Dict, output_path: str):
    """保存分析报告到文件"""
    with open(output_path, 'w') as f:
        f.write("Weather Retrieval 192x96 Normalize Embedding Analysis Report\n")
        f.write("=" * 80 + "\n\n")

        # 写入关键指标比较
        f.write("Key Metrics Comparison:\n")
        f.write("-" * 80 + "\n")
        metrics = ['history_mse_all_mean', 'future_mse_all_mean',
                   'history_mse_top3_mean', 'future_mse_top3_mean']

        for metric in metrics:
            f.write(f"\n{metric}:\n")
            val_with = reports['with_normalize']['valid'][metric]
            val_without = reports['without_normalize']['valid'][metric]
            val_diff = val_with - val_without
            val_pct = (val_diff / val_without) * 100 if val_without != 0 else 0

            f.write(f"  Valid Set:\n")
            f.write(f"    With normalize:    {val_with:.6f}\n")
            f.write(f"    Without normalize: {val_without:.6f}\n")
            f.write(f"    Difference:        {val_diff:.6f}\n")
            f.write(f"    Percent change:    {val_pct:+.2f}%\n")

            test_with = reports['with_normalize']['test'][metric]
            test_without = reports['without_normalize']['test'][metric]
            test_diff = test_with - test_without
            test_pct = (test_diff / test_without) * 100 if test_without != 0 else 0

            f.write(f"  Test Set:\n")
            f.write(f"    With normalize:    {test_with:.6f}\n")
            f.write(f"    Without normalize: {test_without:.6f}\n")
            f.write(f"    Difference:        {test_diff:.6f}\n")
            f.write(f"    Percent change:    {test_pct:+.2f}%\n")

        # 写入prop_better统计
        prop_better_with_valid = collect_prop_better(
            reports['with_normalize']['valid']['channel_reports']
        )
        prop_better_without_valid = collect_prop_better(
            reports['without_normalize']['valid']['channel_reports']
        )

        f.write("\n\nprop_better Statistics (Valid Set):\n")
        f.write("-" * 80 + "\n")
        f.write(f"With normalize:    Mean={np.mean(prop_better_with_valid):.4f}, "
                f"Std={np.std(prop_better_with_valid):.4f}\n")
        f.write(f"Without normalize: Mean={np.mean(prop_better_without_valid):.4f}, "
                f"Std={np.std(prop_better_without_valid):.4f}\n")

    print(f"\nSummary report saved to: {output_path}")


def main():
    """主函数"""
    # 定义路径
    base_path = "/home/wangjing/RAFLib/logs/weather_retrieval_192_96"

    # 加载所有report.json文件
    print("Loading report files...")
    reports = {
        'with_normalize': {
            'valid': extract_key_metrics(
                load_report_json(f"{base_path}/with_normalize/seq_len_192/valid/report.json")
            ),
            'test': extract_key_metrics(
                load_report_json(f"{base_path}/with_normalize/seq_len_192/test/report.json")
            )
        },
        'without_normalize': {
            'valid': extract_key_metrics(
                load_report_json(f"{base_path}/without_normalize/seq_len_192/valid/report.json")
            ),
            'test': extract_key_metrics(
                load_report_json(f"{base_path}/without_normalize/seq_len_192/test/report.json")
            )
        }
    }

    print("Report files loaded successfully!\n")

    # 分析关键指标
    analyze_metrics_comparison(reports)

    # 分析prop_better分布
    analyze_prop_better_distribution(reports)

    # 逐通道分析
    analyze_channel_wise_comparison(reports)

    # 保存总结报告
    save_summary_report(reports, f"{base_path}/analysis_summary.txt")

    print("\n" + "=" * 80)
    print("Analysis complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
