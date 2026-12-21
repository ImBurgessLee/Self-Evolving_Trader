# A 股主板自进化交易系统使用手册（Self-Evolving_Trader）

本仓库已原地改造支持 **A 股沪深主板（600/601/603/605*.SH、000/001/002/003*.SZ）** 中短波段 **`60m` 主周期 + `1d` 日线大周期** 回测与经验卡自进化，同时完整保留原有加密/外汇引擎兼容性。

---

## 一、核心架构与防作弊设计（方案 A）

1. **双层无偏选股平台**（`ashare/selector.py`）
   - 程序硬剔除：非主板（剔除科创板/创业板/北交所）、ST/*ST、停牌、上市不足 120 交易日、20 日均额不足（小池子自动放宽并保留硬规则）、当日一字涨停。
   - 多切片抽样：行业强势、EMA20 回踩、放量突破、全市场随机探索 → 打乱顺序并重命名为 `S01..S20`。
   - AI 在脱敏后的候选中**精挑 1 只或整轮跳过**。
2. **方案 A 脱敏 + 零泄露自动审计**（`ashare/anonymizer.py`）
   - 保留：真实申万一级行业名称、板块强弱、相对交易日与盘中时段标签（如 `D-3 10:30`、`D+1 10:30 跳空+1.4%`）。
   - 隐藏：真实股票代码/名称、真实日历日期（2015–2029 年份与日期格式）。
   - 价格锚定：以决策起点收盘价为 `100.00` 缩放全部 OHLC、EMA20、ATR、涨跌停价与挂单状态；决策返回后再按比例还原为真实元价（精确到 `0.01`）送入撮合引擎。
   - 每一次 `select` / `plan` / `decide` prompt 都经过 `audit_no_leak` 自动扫描，结果写入 `meta.audit`。
3. **A 股现货撮合约束**（`sim/ashare_rules.py` + `sim/engine.py`）
   - **纯做多（Long-only）**：空仓禁止做空开仓；下跌周期仅观望或跳过。
   - **T+1 锁仓**：买入当日不触发止损、TP1、TP2 及反向平仓；最早次一交易日开盘解锁。
   - **隔夜跳空**：次日开盘越过止损或止盈价，严格按**真实开盘价**成交。
   - **±10% 涨跌停与停牌**：一字涨停/超涨停价不可买；一字跌停/停牌无法卖出，止损与超时平仓顺延至可成交 K 线。
   - **真实非对称成本**：买方佣金 `2.5bp` + 过户费 `0.1bp` + 滑点 `5bp`；卖方另加印花税 `5bp`。
4. **双轨经验卡与时间切分**
   - **训练集（攒经验）**：`2021-01-01` ~ `2024-12-31`
   - **样本外测试集（考核）**：`2025-01-01` ~ `2026-12-31`
   - 交易经验卡：`knowledge/cards_ashare/{五周期}.jsonl`（脱敏价格）
   - 选股经验卡：`knowledge/selection_cards/{市场环境}.jsonl`（严格 `end_trade_date < as_of_date` 且 `<= 20241231`，防未来函数）
5. **动态当日视角前复权缓存**（`ashare/cache.py`）
   - 存于 `data/ashare_cache.sqlite`（已加入 `.gitignore`），除权因子按决策当日 `as_of_date` 锚定，后续分红送转不会篡改历史价格。
   - 缓存元信息读取失败时 API 会保留真实 `path` 并返回明确 `error`，不再回退到不存在的 `data/ashare` 目录。

6. **只读压缩审计**
   - 交易卡：`knowledge/cards_ashare/compressed_out/*.jsonl` 与 `knowledge/cards_ashare/_compress_log.jsonl`
   - 选股卡：`knowledge/selection_cards/compressed_out/*.jsonl` 与 `knowledge/selection_cards/_compress_log.jsonl`
   - 对应只读 API：`GET /api/ashare/cards/archive?kind=trading|selection`、`GET /api/ashare/cards/compress-log?kind=trading|selection`

---

## 二、常用命令（PowerShell）

> 环境说明：使用 `F:\投资分析\venv\Scripts\python.exe`（Python 3.12），Web 依赖位于 `F:\量化思考学习和测试\galaxy_ui_lib`。银河凭据自动从环境变量 `AD_USERNAME` / `AD_PASSWORD` / `AD_HOST` / `AD_PORT` 读取。

### 1. 同步银河证券历史数据（单会话）

```powershell
Set-Location -LiteralPath 'F:\量化思考学习和测试\Self-Evolving_Trader'
$env:PYTHONPATH = 'F:\量化思考学习和测试\galaxy_ui_lib'

# 试点模式（默认 80 只跨申万行业活跃主板股 + 上证/沪深300/申万行业指数，约 3 分钟）
& 'F:\投资分析\venv\Scripts\python.exe' -m ashare.galaxy_data --mode pilot --start 20210101 --end 20261221 --n-pilot 80

# 全市场主板模式（耗时较长，可断点重跑）
& 'F:\投资分析\venv\Scripts\python.exe' -m ashare.galaxy_data --mode full --start 20210101 --end 20261221
```

### 2. 运行历史回测与经验卡收集

```powershell
$env:PYTHONPATH = 'F:\量化思考学习和测试\galaxy_ui_lib'

# 规则基线自检（不消耗模型 Token；自动按需拉取并缓存 60m K 线）
& 'F:\投资分析\venv\Scripts\python.exe' -m ashare.backtest --split train --episodes 12 --decider dummy --seed 42
& 'F:\投资分析\venv\Scripts\python.exe' -m ashare.backtest --split test  --episodes 6  --decider dummy --seed 99

# 真 AI 训练集回测（先在工作台「模型配置」或 web/.model_cfg.json / 环境变量配置 API Key）
& 'F:\投资分析\venv\Scripts\python.exe' -m ashare.backtest --split train --episodes 30 --decider ai --seed 42

# 真 AI 样本外测试集检验（2025-2026，加载训练集沉淀的经验卡）
& 'F:\投资分析\venv\Scripts\python.exe' -m ashare.backtest --split test  --episodes 20 --decider ai --seed 99

# 离线模式（仅使用本地 SQLite 已有 60m 缓存，不连银河）
& 'F:\投资分析\venv\Scripts\python.exe' -m ashare.backtest --split train --episodes 10 --decider dummy --no-sync
```

### 3. 启动 A 股回测与经验进化工作台（推荐）

双击运行 `start_ashare.bat`，或在终端执行：

```powershell
$env:PYTHONPATH = 'F:\量化思考学习和测试\galaxy_ui_lib'
& 'F:\投资分析\venv\Scripts\python.exe' -m ashare.server
```

然后访问 **http://127.0.0.1:8877/ashare**（可用环境变量 `ASHARE_PORT` 覆盖端口；非数字或越界 `1..65535` 会记录 warning 并安全回退 `8877`）。`start_ashare.bat` 支持用环境变量 `ASHARE_PYTHON` 覆盖 Python 解释器路径，并会先 `cd /d` 到仓库根目录再启动。

界面功能：
- **红涨绿跌 / 绿涨红跌** 一键切换
- **真实股价 (¥) / AI 脱敏视角 (100 基准)** 一键切换（主图、均线、支撑阻力带、挂单线、TP2 与右侧数值全图层联动；1d 副图价格轴同步 `¥`）
- **60m 主图 + 1d 日线/成交量副图**（因果模式下严格隐藏未来 K 线/EMA/成交量，并按当前决策棒自动跟随视口；用户拖动/缩放后暂停抢回，切局重置）
- **因果防剧透**：页面初始化与每次切局都强制回到「逐步因果」，全路径绝不写入 localStorage。局下拉默认只展示 `episode_id / 日期 / 别名 / 名称 / 周期`，工具栏「显示结果」开关（默认关闭）显式控制局列表 `net_R` 与 KPI 收益遮罩；手动切「全路径」才会展示醒目的「复盘模式 · 含未来信息」横幅。
- **选股**：市场环境、申万行业强弱、20 只脱敏候选池对比、AI 选股理由与 5/10/20 日超额收益（事后收益仅在末步/全路径/显式查看时揭示）
- **决策 / 持仓 / 时间线**：T+1 锁仓、涨跌停、成交价 `filled_at`、出场价 `exit`、`outcome`、`realized_R`、`half_closed`、挂单期「挂单触发价」、毛 R / 成本 R（印花税+佣金+过户+滑点）/ 净 R、三重障碍 MFE/MAE、反事实 `ΔR` 与 reaction；可按步显式查看当前已到达步骤的事后信息，无需切换全路径
- **经验与审计**：交易卡 / 选股卡分组（含「全部」）与来源筛选（全部 / AI / Dummy），统一 W/L 口径（`fmt>=3` 无动作归因不误计胜负）；「归档卡」只读浏览 `compressed_out/*.jsonl`，「压缩日志」只读浏览 `_compress_log.jsonl`；概览合并 `summary.json` 的 `by_decider`、`ashare_environment_stats`、`entry_rate`、`traded`、`unsellable_deferred`、`avg_excess_5d`；Prompt 审计渲染 `cards_text`、`attempts` 与 `meta.rezone_traces`
- **运行回测 & 模型配置**：可直接在界面里发起回测并实时查看进度，以及配置 LLM API URL / 模型名 / Key；`web/.model_cfg.json` 与运行时 override 隔离，Key 仅脱敏显示

### 4. 运行自动化测试

```powershell
$env:PYTHONPATH = 'F:\量化思考学习和测试\galaxy_ui_lib'

# A 股全部测试
& 'F:\投资分析\venv\Scripts\python.exe' -m unittest discover -s tests -p "test_ashare_*.py" -v

# 原引擎回归测试
& 'F:\投资分析\venv\Scripts\python.exe' -m unittest tests/test_card_environment.py tests/test_dynamic_profile.py tests/test_entry_bar.py tests/test_execution_review.py tests/test_feishu_notifications.py tests/test_reverse_exit.py -v
```

---

## 三、目录一览（新增/改造）

```text
ashare/                 A 股核心包（config / calendar / cache / galaxy_data / anonymizer / prompts / selector / selection_cards / backtest / server）
sim/ashare_rules.py     A 股现货规则与非对称成本（AShareRules / AShareCosts）
sim/engine.py           兼容注入 market_rules（默认 None 不改变原有行为）
sim/labels.py           支持 A 股 T+1 三重障碍标签
sim/ai_decider.py       支持注入自定义 prompt_builder / daily_provider / state_formatter
knowledge/seed_ashare/  8 份 A 股价格行为种子资料
web/ashare_routes.py    A 股 API 路由与 /ashare 页面入口
web/static/ashare.*     A 股量化研究工作台前端
start_ashare.bat        一键启动脚本
tests/test_ashare_*.py  A 股数据/引擎/选股/API 单元测试
```
