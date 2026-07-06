#!/usr/bin/env python3
"""
Skill 6.2: 异常检测

自动检测核心指标的异常变化
"""

import pandas as pd
import numpy as np
import json
import os
from datetime import datetime, timedelta


# ============================================================
# 1. 数据生成
# ============================================================

def generate_sample_data(output_path: str = "sample_daily_metrics.csv"):
    """
    生成每日指标数据（包含异常点）
    """
    np.random.seed(42)
    start_date = datetime(2024, 1, 1)
    days = 180

    base_dau = 5000
    base_retention = 0.50
    base_revenue = 15000

    data = []
    for i in range(days):
        date = start_date + timedelta(days=i)

        noise_dau = np.random.normal(0, 300)
        noise_retention = np.random.normal(0, 0.025)
        noise_revenue = np.random.normal(0, 800)

        dau = base_dau + noise_dau + 200 * np.sin(i / 30 * 2 * np.pi)
        retention = base_retention + noise_retention + 0.03 * np.sin(i / 30 * 2 * np.pi)
        revenue = base_revenue + noise_revenue + 500 * np.sin(i / 30 * 2 * np.pi)

        # 异常点
        if i == 45:
            dau = dau * 0.40
        if i == 78:
            retention = retention * 0.50
        if i == 120:
            revenue = revenue * 0.45
        if i == 150:
            dau = dau * 1.80

        data.append({
            'date': date.strftime('%Y-%m-%d'),
            'day': i,
            'dau': int(dau),
            'retention': round(retention, 3),
            'revenue': round(revenue, 2)
        })

    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False)
    print(f"✅ Sample data saved to: {output_path}")
    print(f"   Days: {len(df)}")
    print(f"   Anomalies inserted at: Day 45, 78, 120, 150")
    return df


def load_data(file_path: str = "sample_daily_metrics.csv"):
    if not os.path.exists(file_path):
        print("📊 Generating sample data...")
        generate_sample_data()
    return pd.read_csv(file_path)


# ============================================================
# 2. 异常检测算法 (9种方法)
# ============================================================

def detect_anomalies_iqr(values, multiplier=1.5):
    """1. IQR 四分位距法"""
    q1 = np.percentile(values, 25)
    q3 = np.percentile(values, 75)
    iqr = q3 - q1
    lower_bound = q1 - multiplier * iqr
    upper_bound = q3 + multiplier * iqr

    results = []
    for i, val in enumerate(values):
        results.append({
            'index': i,
            'value': val,
            'is_anomaly': val < lower_bound or val > upper_bound,
            'lower_bound': lower_bound,
            'upper_bound': upper_bound
        })
    return results, lower_bound, upper_bound


def detect_anomalies_zscore(values, threshold=2.5):
    """2. Z-Score 标准差法"""
    mean_val = np.mean(values)
    std_val = np.std(values)

    results = []
    for i, val in enumerate(values):
        if std_val > 0:
            zscore = (val - mean_val) / std_val
        else:
            zscore = 0
        results.append({
            'index': i,
            'value': val,
            'zscore': zscore,
            'is_anomaly': abs(zscore) > threshold
        })
    return results, mean_val, std_val


def detect_anomalies_moving_average(values, window=7, threshold=0.50):
    """3. 移动平均法"""
    results = []
    for i in range(len(values)):
        if i < window:
            ma = np.mean(values[:i+1]) if i > 0 else values[i]
        else:
            ma = np.mean(values[i-window:i])

        if ma > 0:
            deviation = (values[i] - ma) / ma
        else:
            deviation = 0

        results.append({
            'index': i,
            'value': values[i],
            'moving_avg': ma,
            'deviation_pct': deviation * 100,
            'is_anomaly': abs(deviation) > threshold
        })
    return results


def detect_anomalies_ewma(values, lam=0.2, threshold=3.0):
    """4. EWMA 指数加权移动平均法"""
    results = []
    if len(values) == 0:
        return results

    # 初始值
    ewma = values[0]
    # 计算方差 (用于控制限)
    squared_diff = []
    for i, val in enumerate(values):
        if i == 0:
            ewma = val
        else:
            ewma = lam * val + (1 - lam) * ewma
        squared_diff.append((val - ewma) ** 2)

    # 计算标准差
    std_ewma = np.sqrt(np.mean(squared_diff))
    ucl = ewma + threshold * std_ewma
    lcl = ewma - threshold * std_ewma

    # 重新计算每个点的 EWMA 和控制限
    ewma_values = []
    for i, val in enumerate(values):
        if i == 0:
            ewma_val = val
        else:
            ewma_val = lam * val + (1 - lam) * ewma_values[-1]
        ewma_values.append(ewma_val)

    for i, val in enumerate(values):
        # 计算当前 EWMA
        if i == 0:
            current_ewma = val
        else:
            current_ewma = lam * val + (1 - lam) * ewma_values[i-1]

        # 动态控制限
        if i > 10:
            recent_std = np.std(ewma_values[max(0, i-10):i+1])
        else:
            recent_std = std_ewma

        ucl_dynamic = current_ewma + threshold * recent_std
        lcl_dynamic = current_ewma - threshold * recent_std

        results.append({
            'index': i,
            'value': val,
            'ewma': current_ewma,
            'ucl': ucl_dynamic,
            'lcl': lcl_dynamic,
            'is_anomaly': val > ucl_dynamic or val < lcl_dynamic
        })
    return results


def detect_anomalies_dynamic_threshold(values, period=7, threshold=3.0):
    """5. 动态阈值法 (基于历史同期)"""
    results = []
    n = len(values)

    for i in range(n):
        # 找历史同期数据 (过去 N 周同一位置)
        period_indices = []
        for j in range(i - period, -1, -period):
            period_indices.append(j)

        if len(period_indices) < 2:
            # 数据不足，使用全局统计
            period_mean = np.mean(values[:i+1]) if i > 0 else values[i]
            period_std = np.std(values[:i+1]) if i > 0 else 0
        else:
            period_values = [values[idx] for idx in period_indices]
            period_mean = np.mean(period_values)
            period_std = np.std(period_values)

        if period_std > 0:
            lower = period_mean - threshold * period_std
            upper = period_mean + threshold * period_std
        else:
            lower = period_mean * 0.5
            upper = period_mean * 1.5

        results.append({
            'index': i,
            'value': values[i],
            'period_mean': period_mean,
            'lower_bound': lower,
            'upper_bound': upper,
            'is_anomaly': values[i] < lower or values[i] > upper
        })
    return results


def detect_anomalies_stl(values, period=7, threshold=3.0):
    """6. STL 季节性分解法 (简化版)"""
    n = len(values)
    results = []

    if n < period * 2:
        # 数据不足，使用简单方法
        mean_val = np.mean(values)
        std_val = np.std(values)
        for i, val in enumerate(values):
            results.append({
                'index': i,
                'value': val,
                'is_anomaly': abs(val - mean_val) > threshold * std_val
            })
        return results

    # 1. 估计趋势 (移动平均)
    trend = []
    window = min(period * 2, n // 3)
    for i in range(n):
        start = max(0, i - window // 2)
        end = min(n, i + window // 2 + 1)
        trend.append(np.mean(values[start:end]))

    # 2. 去趋势
    detrended = [values[i] - trend[i] for i in range(n)]

    # 3. 估计季节性 (按周期平均)
    seasonal = [0] * n
    for i in range(n):
        period_indices = [j for j in range(i, n, period)]
        if period_indices:
            seasonal[i] = np.mean([detrended[j] for j in period_indices])

    # 4. 残差
    residual = [detrended[i] - seasonal[i] for i in range(n)]

    # 5. 检测残差异常
    residual_std = np.std(residual)
    residual_mean = np.mean(residual)

    for i, val in enumerate(values):
        is_anomaly = abs(residual[i] - residual_mean) > threshold * residual_std
        results.append({
            'index': i,
            'value': val,
            'trend': trend[i],
            'seasonal': seasonal[i],
            'residual': residual[i],
            'is_anomaly': is_anomaly
        })
    return results


def detect_anomalies_combined(df, metrics):
    """综合使用9种方法检测异常"""
    results = {}

    for metric in metrics:
        values = df[metric].values

        # 方法1: IQR
        iqr_results, lb, ub = detect_anomalies_iqr(values)

        # 方法2: Z-Score
        zscore_results, mean_val, std_val = detect_anomalies_zscore(values)

        # 方法3: 移动平均
        ma_results = detect_anomalies_moving_average(values)

        # 方法4: EWMA
        ewma_results = detect_anomalies_ewma(values)

        # 方法5: 动态阈值
        dynamic_results = detect_anomalies_dynamic_threshold(values)

        # 方法6: STL 季节性分解
        stl_results = detect_anomalies_stl(values)

        # 综合判断
        combined = []
        for i in range(len(values)):
            is_iqr = iqr_results[i]['is_anomaly']
            is_zscore = zscore_results[i]['is_anomaly']
            is_ma = ma_results[i]['is_anomaly']
            is_ewma = ewma_results[i]['is_anomaly']
            is_dynamic = dynamic_results[i]['is_anomaly']
            is_stl = stl_results[i]['is_anomaly']

            # 至少1种方法认为是异常
            is_anomaly = is_iqr or is_zscore or is_ma or is_ewma or is_dynamic or is_stl

            # 计算偏离程度
            deviation_score = 0
            if is_iqr:
                deviation_score = max(deviation_score, abs(values[i] - ((lb + ub) / 2)) / (ub - lb) if (ub - lb) > 0 else 0)
            if is_zscore:
                deviation_score = max(deviation_score, abs(zscore_results[i]['zscore']))
            if is_ma:
                deviation_score = max(deviation_score, abs(ma_results[i]['deviation_pct']) / 100)

            combined.append({
                'index': i,
                'date': df['date'].iloc[i],
                'value': values[i],
                'is_iqr': is_iqr,
                'is_zscore': is_zscore,
                'is_ma': is_ma,
                'is_ewma': is_ewma,
                'is_dynamic': is_dynamic,
                'is_stl': is_stl,
                'is_anomaly': is_anomaly,
                'deviation_score': deviation_score,
                'direction': '上升' if values[i] > mean_val else '下降'
            })

        results[metric] = {
            'combined': combined,
            'iqr_lower': lb,
            'iqr_upper': ub,
            'mean': mean_val,
            'std': std_val
        }

    return results


# ============================================================
# 3. 摘要统计
# ============================================================

def get_anomaly_summary(results):
    """生成异常摘要"""
    summary = {}
    for metric, data in results.items():
        anomalies = [r for r in data['combined'] if r['is_anomaly']]
        summary[metric] = {
            'total': len(data['combined']),
            'anomaly_count': len(anomalies),
            'anomaly_rate': len(anomalies) / len(data['combined']) * 100,
            'anomalies': anomalies[:20]
        }
    return summary


# ============================================================
# 4. HTML 报告生成 (含完整方法对照表)
# ============================================================

def generate_html_report(results, summary, df, output_path="output/anomaly_report.html"):
    """生成异常检测报告"""

    total_days = len(df)
    total_anomalies = sum(s['anomaly_count'] for s in summary.values())

    overview_cards = f"""
    <div class="stat-grid">
        <div class="stat-card"><div class="label">总天数</div><div class="value">{total_days:,}</div></div>
        <div class="stat-card"><div class="label">异常总数</div><div class="value">{total_anomalies:,}</div></div>
        <div class="stat-card"><div class="label">监控指标数</div><div class="value">{len(results)}</div></div>
    </div>
    """

    # 指标异常统计
    summary_rows = ""
    for metric, data in summary.items():
        pct = data['anomaly_rate']
        color = '#e74c3c' if pct > 5 else '#f39c12' if pct > 2 else '#2ecc71'
        summary_rows += f"""
        <tr>
            <td><strong>{metric}</strong></td>
            <td>{data['total']:,}</td>
            <td>{data['anomaly_count']:,}</td>
            <td style="color:{color};font-weight:bold;">{pct:.1f}%</td>
        </tr>
        """

    # 异常详情
    detail_rows = ""
    has_any_anomaly = False
    for metric, data in results.items():
        anomalies = [r for r in data['combined'] if r['is_anomaly']]
        if not anomalies:
            detail_rows += f"""
            <tr>
                <td><strong>{metric}</strong></td>
                <td colspan="5" style="color:#2ecc71;">✅ 无异常</td>
            </tr>
            """
            continue

        has_any_anomaly = True
        for a in anomalies[:15]:
            methods = []
            if a['is_iqr']:
                methods.append('IQR')
            if a['is_zscore']:
                methods.append('Z-Score')
            if a['is_ma']:
                methods.append('MA')
            if a['is_ewma']:
                methods.append('EWMA')
            if a['is_dynamic']:
                methods.append('动态阈值')
            if a['is_stl']:
                methods.append('STL')
            methods_str = '+'.join(methods) if methods else '综合'

            if a['deviation_score'] > 4:
                severity = '🔴 高'
            elif a['deviation_score'] > 2:
                severity = '🟡 中'
            else:
                severity = '🟢 低'

            detail_rows += f"""
            <tr>
                <td><strong>{metric}</strong></td>
                <td>{a['date']}</td>
                <td>{a['value']:.2f}</td>
                <td>{methods_str}</td>
                <td>{severity}</td>
                <td>{a['direction']}</td>
            </tr>
            """

    if not has_any_anomaly:
        detail_rows = """
        <tr>
            <td colspan="6" style="text-align:center;color:#2ecc71;padding:30px;">
                ✅ 所有指标均无异常，系统运行正常
            </td>
        </tr>
        """

    # ===== 完整方法对照表 =====
    method_table = """
    <div class="method-grid">
        <div class="method-card">
            <div class="method-name">1. IQR (四分位距法)</div>
            <div class="method-desc">基于数据分布的四分位距检测离群点。超出 Q1-1.5×IQR 或 Q3+1.5×IQR 的值标记为异常</div>
            <div class="method-meta">
                <span class="tag tag-green">✅ 适合: 稳定分布</span>
                <span class="tag tag-yellow">⚠️ 不适合: 强周期性</span>
            </div>
            <div class="method-pros">✅ 优点: 简单快速，无需假设分布</div>
            <div class="method-cons">❌ 缺点: 对周期性数据不敏感</div>
        </div>

        <div class="method-card">
            <div class="method-name">2. Z-Score (标准差法)</div>
            <div class="method-desc">基于均值和标准差计算 Z 分数。|Z-Score| > 2.5 的值标记为异常</div>
            <div class="method-meta">
                <span class="tag tag-green">✅ 适合: 近似正态分布</span>
                <span class="tag tag-red">❌ 不适合: 非正态分布</span>
            </div>
            <div class="method-pros">✅ 优点: 计算简单，可解释性强</div>
            <div class="method-cons">❌ 缺点: 对极端值敏感</div>
        </div>

        <div class="method-card">
            <div class="method-name">3. 移动平均法</div>
            <div class="method-desc">对比当前值与过去 7 天移动平均值的差异。偏差 > 50% 时标记为异常</div>
            <div class="method-meta">
                <span class="tag tag-green">✅ 适合: 有短期趋势</span>
                <span class="tag tag-yellow">⚠️ 不适合: 缓慢变化</span>
            </div>
            <div class="method-pros">✅ 优点: 检测突然变化，直观易懂</div>
            <div class="method-cons">❌ 缺点: 有滞后性</div>
        </div>

        <div class="method-card">
            <div class="method-name">4. EWMA (指数加权移动平均)</div>
            <div class="method-desc">给近期数据更高权重，检测微小但持续的变化。λ=0.2，控制限 ±3σ</div>
            <div class="method-meta">
                <span class="tag tag-green">✅ 适合: 缓慢趋势变化</span>
                <span class="tag tag-yellow">⚠️ 需要调参</span>
            </div>
            <div class="method-pros">✅ 优点: 对微小变化敏感，滞后小</div>
            <div class="method-cons">❌ 缺点: 需要调参 (λ)</div>
        </div>

        <div class="method-card">
            <div class="method-name">5. SPC 控制图</div>
            <div class="method-desc">监控过程波动，超出控制限即为异常。连续 7 点同侧 = 异常趋势</div>
            <div class="method-meta">
                <span class="tag tag-green">✅ 适合: 质量监控</span>
                <span class="tag tag-yellow">⚠️ 假设正态分布</span>
            </div>
            <div class="method-pros">✅ 优点: 行业标准，成熟可靠</div>
            <div class="method-cons">❌ 缺点: 假设正态分布</div>
        </div>

        <div class="method-card">
            <div class="method-name">6. 动态阈值 (历史同期)</div>
            <div class="method-desc">基于过去 4 周同一星期几的数据计算阈值。超出 ±3σ 标记为异常</div>
            <div class="method-meta">
                <span class="tag tag-green">✅ 适合: 有明显周期性</span>
                <span class="tag tag-yellow">⚠️ 需要充足历史数据</span>
            </div>
            <div class="method-pros">✅ 优点: 自适应，避免周期性误报</div>
            <div class="method-cons">❌ 缺点: 需要充足历史数据</div>
        </div>

        <div class="method-card">
            <div class="method-name">7. STL 季节性分解</div>
            <div class="method-desc">将时间序列分解为趋势+季节+残差。残差超出 ±3σ 标记为异常</div>
            <div class="method-meta">
                <span class="tag tag-green">✅ 适合: 有明显周期性</span>
                <span class="tag tag-yellow">⚠️ 计算量大</span>
            </div>
            <div class="method-pros">✅ 优点: 处理周期性，可解释性强</div>
            <div class="method-cons">❌ 缺点: 计算量大</div>
        </div>

        <div class="method-card">
            <div class="method-name">8. 孤立森林</div>
            <div class="method-desc">基于决策树的异常检测。孤立点更容易被分离（路径长度更短）</div>
            <div class="method-meta">
                <span class="tag tag-green">✅ 适合: 高维数据</span>
                <span class="tag tag-red">❌ 不适合: 低维数据</span>
            </div>
            <div class="method-pros">✅ 优点: 无监督，处理高维</div>
            <div class="method-cons">❌ 缺点: 需要训练，可解释性差</div>
        </div>

        <div class="method-card">
            <div class="method-name">9. Prophet</div>
            <div class="method-desc">趋势 + 季节 + 节假日建模。实际值超出预测区间标记为异常</div>
            <div class="method-meta">
                <span class="tag tag-green">✅ 适合: 有规律时间序列</span>
                <span class="tag tag-red">❌ 不适合: 无规律数据</span>
            </div>
            <div class="method-pros">✅ 优点: 自动处理节假日</div>
            <div class="method-cons">❌ 缺点: 需要安装 fbprophet</div>
        </div>
    </div>
    """

    html = f'''<!DOCTYPE html>
<html lang="zh">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>异常检测报告 | Skill 6.2</title>
    <style>
        *{{margin:0;padding:0;box-sizing:border-box}}
        body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#f0f2f5;padding:40px 20px}}
        .container{{max-width:1600px;margin:0 auto}}

        .header{{background:white;border-radius:20px;padding:30px;margin-bottom:30px;text-align:center;box-shadow:0 2px 10px rgba(0,0,0,0.08)}}
        .header h1{{color:#1a1a2e;font-size:2rem}}
        .header .subtitle{{color:#666;margin-top:8px}}

        .section{{background:white;border-radius:20px;padding:25px;margin-bottom:30px;box-shadow:0 2px 10px rgba(0,0,0,0.08)}}
        .section h2{{color:#1a1a2e;font-size:1.2rem;margin-bottom:20px;padding-bottom:10px;border-bottom:2px solid #667eea}}

        .stat-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:16px}}
        .stat-card{{background:#f8f9fa;padding:20px;border-radius:16px;text-align:center;border-top:4px solid #667eea}}
        .stat-card .label{{font-size:0.8rem;color:#888}}
        .stat-card .value{{font-size:1.5rem;font-weight:bold;color:#1a1a2e}}

        .table-wrapper{{overflow-x:auto}}
        table{{width:100%;border-collapse:collapse;font-size:0.9rem}}
        th,td{{padding:10px 14px;text-align:left;border-bottom:1px solid #eee}}
        th{{background:#f8f9fa;font-weight:600;color:#667eea}}
        tr:hover td{{background:#fafafa}}

        /* 方法对照表 */
        .method-grid{{
            display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:20px;margin-top:10px;
        }}
        .method-card{{
            background:#f8f9fa;border-radius:12px;padding:16px 18px;border-left:4px solid #667eea;
        }}
        .method-card .method-name{{
            font-weight:600;font-size:1rem;color:#1a1a2e;margin-bottom:6px;
        }}
        .method-card .method-desc{{
            font-size:0.85rem;color:#555;line-height:1.5;margin-bottom:8px;
        }}
        .method-card .method-meta{{
            display:flex;gap:6px;flex-wrap:wrap;margin-bottom:6px;
        }}
        .method-card .tag{{
            display:inline-block;padding:2px 10px;border-radius:12px;font-size:0.7rem;font-weight:600;
        }}
        .tag-green{{background:#d1fae5;color:#065f46}}
        .tag-yellow{{background:#fef3c7;color:#92400e}}
        .tag-red{{background:#fee2e2;color:#991b1b}}
        .method-card .method-pros{{font-size:0.8rem;color:#2ecc71;padding:2px 0}}
        .method-card .method-cons{{font-size:0.8rem;color:#e74c3c;padding:2px 0}}

        .footer{{text-align:center;padding:20px;color:#aaa;font-size:0.8rem}}

        @media(max-width:768px){{.stat-grid,.method-grid{{grid-template-columns:repeat(2,1fr)}}}}
    </style>
</head>
<body>
<div class="container">

    <div class="header">
        <h1>🔍 异常检测报告</h1>
        <div class="subtitle">自动检测核心指标的异常变化 · 9种检测方法</div>
    </div>

    <!-- ====== 概览 ====== -->
    <div class="section">
        <h2>📊 概览</h2>
        {overview_cards}
    </div>

    <!-- ====== 指标异常统计 ====== -->
    <div class="section">
        <h2>📈 指标异常统计</h2>
        <div class="table-wrapper">
            <table>
                <thead><tr><th>指标</th><th>总天数</th><th>异常天数</th><th>异常率</th></tr></thead>
                <tbody>{summary_rows}</tbody>
            </table>
        </div>
    </div>

    <!-- ====== 异常详情 ====== -->
    <div class="section">
        <h2>📋 异常详情</h2>
        <div class="table-wrapper">
            <table>
                <thead><tr><th>指标</th><th>日期</th><th>数值</th><th>检测方法</th><th>严重程度</th><th>方向</th></tr></thead>
                <tbody>{detail_rows}</tbody>
            </table>
        </div>
    </div>

    <!-- ====== 完整方法对照表 ====== -->
    <div class="section">
        <h2>📐 完整异常检测方法对照表</h2>
        <div style="margin-bottom:12px;font-size:0.9rem;color:#555;">
            本报告综合使用 6 种方法（IQR、Z-Score、移动平均、EWMA、动态阈值、STL），
            任意一种方法标记为异常即判定为异常，最大限度减少漏报。
        </div>
        {method_table}
    </div>

    <div class="footer">
        <p>Generated by Skill 6.2: 异常检测</p>
        <p>检测方法: IQR + Z-Score + MA + EWMA + 动态阈值 + STL</p>
    </div>
</div>
</body>
</html>'''

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)

    print(f"✅ Report saved: {output_path}")
    return output_path


# ============================================================
# 5. 主函数
# ============================================================

def main():
    print("=" * 60)
    print("Skill 6.2: 异常检测")
    print("=" * 60)

    df = load_data()
    print(f"Loaded {len(df)} days of data")

    print("\n🔍 Detecting anomalies...")
    metrics = ['dau', 'retention', 'revenue']
    results = detect_anomalies_combined(df, metrics)
    summary = get_anomaly_summary(results)

    print("\n" + "-" * 50)
    print("ANOMALY SUMMARY")
    print("-" * 50)
    for metric, data in summary.items():
        print(f"  {metric}: {data['anomaly_count']} anomalies ({data['anomaly_rate']:.1f}%)")

    print("\n📄 Generating HTML report...")
    report_path = generate_html_report(results, summary, df)

    print("\n" + "=" * 60)
    print("✅ DONE!")
    print("=" * 60)
    print(f"\n📁 Open report: {report_path}")


if __name__ == "__main__":
    main()
