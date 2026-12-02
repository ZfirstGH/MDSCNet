# DIS

教师和学生各训练 100 轮，每轮无放回遍历两个源域，每个源域每次取 32 条样本，分别丢弃尾批。

训练种子和最终权重选择遵循 [现行训练协议](../README.md)。

测试时 `forward(x, context=None)` 仅执行 student extractor、student bottleneck 和基于前128维不变特征的分类头。Teacher 仅在传入训练 context 时用于知识蒸馏，保留原 teacher-before-student 计算顺序。Teacher 和训练辅助模块仍注册于完整模型，旧检查点可严格加载；论文推理时间、MACs 和实际调用参数量使用 student 路径，完整参数量仍包含全部模块。
