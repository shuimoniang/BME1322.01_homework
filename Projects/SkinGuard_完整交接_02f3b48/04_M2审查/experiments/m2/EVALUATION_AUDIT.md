# M2 评估审计

## 已核对与修改

- `evaluate.py:19-29` 平均两个方向的恶性相对良性 logit，`evaluate.py:41` 每折 C=1 逻辑回归校准；`evaluate.py:56-57,67` 调用 `evaluation_validation.py:48-63` 的固定融合、灰区、跨界、二次补查及交接函数。上述协议未改。
- `evaluation_validation.py:12-40` 检查输入与数值表键集合、唯一性、1051 行、五折 C/E 计数、E 全局唯一性和有限概率；外连接核对后恢复输入顺序。`evaluate.py:14,25,30-31` 显式检查指纹、缓存及方向数。
- `evaluation_validation.py:43-46` 检查配对病例、折及标签顺序；`evaluate.py:91-105` 维持按折配对重采样及 seed，初始阶段全部纳入，去除 ID 必须大于零的隐含假设。
- `check.py:54-56` 对 AUC Bootstrap 单类别样本显式报错；无效样本未被丢弃或重采样。
- 固定权重、校准、路由及 Bootstrap 定义未改变；新增数据有效性门槛，ID 为零时修正初始配对纳入范围。

## 验证

- `python -B -m pytest -q test_evaluation_validation.py --basetemp=.runtime\pytest_tmp`：7 passed。合成数据覆盖输入顺序、缺键、重复键、非有限值、非法折、配对错序、融合和路由边界；另只读检查既有 initial.csv、routes.csv、paired.csv 的计数不变量。既有汇总检查不等于重新运行真实汇总。
- 在 `experiments` 下执行 `python -B m2/evaluate.py`：失败，`protocol.py:4` 导入 `v6_mm_input` 时 `ModuleNotFoundError`。README 指定需将 m2 放到 dmy_final，使用相邻 architecture-replay 和私有数据。当前目录没有 `inputs.json`、`manifest.json`、`numeric.csv`、`cache`。未获得完整逐例数据，真实汇总集成测试尚未运行，未生成新结果。
- `check.py` 的既有独立核对仍含 `assert`，未逐项改为显式异常。此审计未验证真实模型输出、真实汇总或全部独立核对路径。
- 已修复初版校验回归：数值脚本的 C 行不提供 p1、p2、cut1、cut2；仅 E 行要求这些列有限且处于概率范围。测试使用对应的结构性缺失。
