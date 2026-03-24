# AI Trading MVP

一个可运行的 AI 量化交易最小实现（MVP），目标是展示完整链路：

1. 价格数据读取（CSV 或模拟数据）
2. 多因子特征构建（收益率、动量、波动率）
3. 监督学习模型训练（随机森林）
4. 阈值与仓位优化（训练集验证窗口网格搜索）
5. 交易信号生成（多空/空仓）
6. 含真实成本假设的回测评估（开平仓成本 + 随波动变化的滑点）
7. 基准对比与显著性检验（Buy&Hold + Bootstrap）
8. Walk-forward 滚动验证（稳定性）

## 快速开始

```bash
cd /home/ubuntu/PythonSpace/ai-learning/ai-trading
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

## 使用你自己的数据

默认使用模拟数据。如果你有 CSV（至少包含 `date` 和 `close` 两列），可以这样运行：

```bash
python main.py --csv /path/to/your.csv
```

## 下载真实市场数据（Yahoo Finance）

```bash
python fetch_real_data.py --symbol SPY --start 2018-01-01 --out data/spy_daily.csv
python main.py --csv data/spy_daily.csv
```

## 输出说明

运行后会输出：

- 样本数、训练集大小、测试集大小
- 测试集准确率（方向分类）
- 回测指标：
  - 总收益率
  - 年化收益率
  - 年化波动率
  - 夏普比率
  - 最大回撤
  - 交易次数
- Buy&Hold 对比与 Alpha
- Bootstrap 显著性（策略超额收益是否显著）
- Walk-forward 稳定性（多折均值和方差）

## 进阶参数

```bash
python main.py \
  --cost-open-bps 3 \
  --cost-close-bps 3 \
  --slippage-bps 2 \
  --slippage-vol-mult 120 \
  --bootstrap 1000 \
  --wf-train-size 400 \
  --wf-test-size 120 \
  --wf-step-size 60
```

## 说明

- 这是教学型基线，不构成投资建议。
- 下一步可扩展：Walk-forward、组合优化、风控约束、多资产。
