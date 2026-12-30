# Changelog

## 0.1.0 — 首个完整开源版本

### 核心功能
- **核心计算包 `power_market`（10 个模块，与 Streamlit/Plotly 完全解耦）**：
  - 机理合成演示数据生成（支持 15/30/60 分钟步长、可调装机与价格上下限、固定 seed 复现）与 CSV 闭环解析清洗（UTF-8/UTF-8 BOM/GB18030 编码回退、智能列名识别、无效/重复时间戳处理、负电价与尖峰原样保留、负功率置缺失、内部短缺失线性插值、逐列缺失守恒断言）；
  - 算术均价、负荷加权均价、新能源捕获电价/捕获率/折溢价（双非缺失严格配对掩码）、日均峰谷价差、晚峰−午谷半开窗口价差（重叠互斥校验）、价格持续曲线、典型日分位数包络、月度/季节统计与等宽净负荷 Merit-order 分箱；
  - Pearson/Spearman 相关矩阵（成对非缺失 `min_periods`）与纯 NumPy SVD 多元 OLS（listwise 剔除、近常数剔除、贪心 SVD 数值秩共线剔除、标准化系数与标准化设计矩阵条件数）；
  - 11 项日特征稳健 Z-score（`mad` / `std_fallback` / `constant_zero_z` 三级尺度回退）、RMS 多维异常得分、可解释驱动因素标签与异常日分时 P25/P50/P75 基线回放；
  - 安全可复现导出：防公式注入 UTF-8 BOM CSV、多表原生数值 Excel（含口径说明首页）、`allow_nan=False` 严格 JSON、无外部 CDN 依赖且同输入字节可复现的离线 HTML 报告；
  - 4 张中文高清 Matplotlib 图（顶部独立图例带、双轴 0 点像素对齐、负电价 0 等值线、几何防重叠自动测试、`plot_style()` 不污染全局 `rcParams`）。

### 交互界面与体验
- 5 个 Tab（时序总览与价差 / 峰谷规律与热力图 / 新能源捕获与相关性 / 异常日识别与回放 / 报告导出与方法说明），全部参数实时驱动核心计算，默认 KPI 与 README 基准逐字一致。
- **自测修复记录（真实缺陷驱动改进）**：
  1. 修复上传列映射下拉框预选 off-by-one：必填下拉框曾误用带占位首项偏移 `+1` 的索引函数导致右移错列；已拆分为 `_col_index`（无偏移）与 `_opt_index`（+1 偏移），并加入精确选中值 AppTest 回归断言。
  2. 列映射与插值控件引入按文件 SHA-256 签名的稳定 `key`：更换文件自动重置为新文件智能预选，同一文件内手动调整在后续交互重跑中保留。
  3. 修复非演示输入口径标签不一致表述：所有用户上传数据统一标注“用户上传数据（本地解析计算，真实性以原始数据源为准）”。
  4. 离线 HTML 报告性能优化（懒加载 + 参数指纹防陈旧）：默认即时生成纯统计表离线 HTML（避免每次拖动滑块重绘 4 张 Matplotlib 静态大图造成约 12–20 秒卡顿）；点击按钮后按需生成内嵌 4 张高清静态图的完整版并缓存；参数变更后自动退回当前参数的即时版，绝不误发旧参数报告。实测默认演示下修改异常阈值触发全页重跑耗时约 1.8 秒。
  5. 修复 Excel 导出 zip 封口与 JSON NaN 序列化问题，保证 `openpyxl.load_workbook` 可读且严格 JSON 解析通过。
  6. **干净环境（未安装 scipy）全量验收抓出隐性依赖并根除**：原 `merit_order_curve` 与 Spearman 相关矩阵调用 pandas `corr(method="spearman")`，pandas 内部 `nanops.get_corr_func` 硬编码 `from scipy.stats import spearmanr`，导致仅安装 `requirements.txt`（6 个依赖、无 scipy）时抛出 `ModuleNotFoundError: No module named 'scipy'`。已改为纯 NumPy `average_ranks`（并列值平均秩）+ `pearson_corr` 自实现（数学定义与 `spearmanr` 完全一致），并加入精确手算 `5/6` 并列秩用例、与 pandas `rank().corr("pearson")` 交叉核对及 AST 级 `.corr()` 方法白名单测试，保证无 scipy 环境 168 项测试全部实测通过。

### 测试与工程化
- 当前全量 **168 项** pytest 测试（过期历史计数已校准为实跑收集数）：覆盖核心公式手算对账、守恒/恒等式残差、退化输入、4 图渲染几何与警告零容忍、Streamlit AppTest 端到端交互（11 项）以及 README/JSON/代码实跑三方一致性锁、依赖 AST 反向核对、Python 3.10 语法兼容与隐私卫生扫描。
- 附带 GitHub Actions CI（Python 3.10/3.11/3.12 矩阵，ruff + pytest + 示例 + 离线一致性 `--check` + 真实 Streamlit HTTP 冒烟），MIT License，无 `git remote`、无落盘原始 CSV 数据文件。

## 2026-12-30 偏差考核 L1 规则模型与 8760 许可边界入库

- 新增 `power_market/deviation_rules.py` 与单元测试：落地山西 1 号 L1 数值全集、山东 27 号科目与返还机制（f=0.50 暂取值、负价取 0）、广东曲线外现货结算机制、甘肃第 89 条申报约束与国家/江苏/辽宁版本框架；山东 R/W/h 与跨省未核数值拒绝给默认值。
- 入仓偏差规则与 8760 许可 66 条来源（偏差可用 14 + 山西补核子项 3 + 待核验留痕 32；8760 许可 7+10），README 自动生成偏差 L1 表与 17 源许可边界表，补真实数据校验节（链接辽宁逐日表与 9 号披露框架，保留合成 8760 声明）。
- 修正基线测试分布表原有 1 项计数偏差并同步全量收集数为 175，测试与 README 锁定一致；复现命令补充 `verify_data_sources.py --check`。
