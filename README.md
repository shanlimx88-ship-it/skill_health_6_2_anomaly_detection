# Skill 6.2: 异常检测

## Overview
Automatically detect anomalies in core metrics using multiple detection methods.

## Detection Methods

| Method | Description | Threshold |
|--------|-------------|-----------|
| IQR | Based on quartile range | 1.5 × IQR |
| Z-Score | Based on mean and std | |Z| > 3 |
| Moving Average | Compare with 7-day MA | Deviation > 200% |
| Combined | At least 2 methods agree | Reduces false positives |

## Quick Start

```bash
pip install pandas numpy jinja2
python3 anomaly_detection.py
open output/anomaly_report.html
