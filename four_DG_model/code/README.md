# 四个领域泛化对比模型

DIS、DARM、Lifeisgood 和 SCRL 各自提供 `model.py`、`train.py`、`data.py` 和 `config.yaml`。现行协议见 [工作区说明](../../README.md)。

每个模型的 Python 入口运行一个域组合和一个种子。`--seed` 同时用于数据划分与模型初始化。`--split-seed` 是兼容参数，两者同时传入时须一致。训练参数默认从模型本地的 `config.yaml` 读取。

从工作区根目录运行以下命令可批量训练 DIS 的 CWRU、HUST 和原有加噪任务，每个条件运行五个种子。其他三个模型有各自的同名格式脚本。可用 `DATA_ROOT` 指定包含 CWRU 和 HUST 的目录。

```bash
bash four_DG_model/run_DIS_full.sh worker
```

验证命令覆盖配置、无放回采样、实际参数更新、最优权重回载和真实数据划分对照。

```powershell
python ./four_DG_model/code/verify_consistency.py --synthetic-data --smoke-train --real-data-root ./data
```

[此前的训练说明](四个对比模型训练说明.md)、[训练随机数设置变更说明](训练随机数设置变更说明.md)和各轮复核报告记录的是旧实验协议。
