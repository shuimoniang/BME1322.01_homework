# 数值协议审查

- `numeric.py:52-55` 对五点网格用 Brier 损失选权重，并以 C=0.1 拟合 Platt；历史 `scale_trial.py:35-40,99-100,118-121` 使用带惩罚的 log-loss 选权重及 C=1 标定。两者不是同一数值协议。现有输出继续保留原实现，不可称为历史 V6 重现。
- 历史 `scale_private.json` 的 651 条、651 个唯一 ID 使用所保存的 w、res、vit 重算 vraw，最大绝对误差 0。使用相应折 chosen Platt、Q、分组 delta 重算 chosen_5，最大绝对误差 2.220446049250313e-16，分类不一致 0。计算为 Python 标准库逐条直接计算。
- 此核对只证明封存内部一致，不能证明当前输入、分折和历史一致，也未对真值进行验证。当前机器的期末项目目录下不存在 README 指定的相邻 architecture-replay 与 dmy_final，无法执行真实数值重算。需要先准备依赖并核对身份；不得直接把封存参数套用到不同输入。

- 新增显式 `--mode archived-v6 --archive-root <历史 .runtime>`，输出 `m2/numeric_v6.csv`；默认 original 保留原 B 输出。封存文件、特征和 vision 摘要，F/C/D/E ID 顺序，实际近邻，E 的双头、分组、差距、Q 及最终概率均核验。
- 本机命令 `python -B test_numeric_v6_replay.py "<本机路径已省略>"` 输出 `archived E replay passed: 651`。使用历史 features 和 vision 重算相似度差；该脚本的参照 ID 取自封存 study，不能代替当前工程端到端输入核验，也未计算真值指标。
