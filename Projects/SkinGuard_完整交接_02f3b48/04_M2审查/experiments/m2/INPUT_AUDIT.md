# 输入与启动脚本审计

- `infer.py:28-35`：限制 stage 为 pilot/full/verify，检查 size 为正且 rank 在有效范围，并创建 cache 目录。原 explain 分支引用未定义的 `short_message` 和 `card`，暂不作为可执行入口；不改变三组推理协议。
- `run.sh:15-17`：等待所有 GPU 子进程并在任一失败时退出，避免提前退出后仍有子进程运行；不改变模型或分片。
- `prepare.py` 检查元数据摘要、历史分区集合、参考病例来自 F 且标签顺序为恶良恶良；`protocol.py` 定义 C、two、M2 输入，`gate.py` 检查 pilot 输出。
- 验证：`python -B -c "import ast; ast.parse(open('infer.py',encoding='utf-8').read()); print('infer syntax OK')"` 输出 `infer syntax OK`。`bash -n run.sh` 因本机未找到 bash 未执行。模型推理、数据核验及缓存复用未运行。
- 后续检查：删除不可达 explain 实现；`infer.py` 检查四参照、五图，缓存命中也核验原图摘要和有限分数。`protocol.py` 检查卡片 ID、数量及历史文本前缀。输入构造通过模拟历史协议的 3 个 unittest（有效卡片、无效数量与 ID、前缀不匹配）；`infer.py` 和 `protocol.py` 的 AST 解析通过。测试使用模拟历史协议，未验证真实历史输入或模型。
- `<本机路径已省略> Files\Git\bin\bash.exe -n run.sh`：该路径未找到，未完成 Bash 语法检查。
- `<本机路径已省略> -n run.sh all.sh finish.sh` 退出 0。使用真实 Guide、知识库与仓库快照 `scripts/v6_mm_input.py` 合成四参考输入，C、two、M2 均有 5 个图像占位符，M2 卡片文本匹配检索结果；本例检索到 G01。仓库快照的历史 M2 仅选一张卡，实际运行使用相邻 architecture-replay 脚本，其两卡规则仍需核实。