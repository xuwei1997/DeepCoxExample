# DeepCoxExample - PyCox 实施案例

本项目提供了一个基于 [pycox](https://github.com/havakv/pycox) 库的深度学习生存分析实施案例。通过使用 PyTorch 构建神经网络模型（CoxPH），对生存时间数据进行建模和预测。

## 项目简介

该示例展示了如何从数据预处理到模型训练、评估及可视化的完整流程。主要基于 `pycox` 中的 `CoxPH` (DeepSurv) 模型。

## 主要特性

1.  **PyCox 实施案例**: 基于 `https://github.com/havakv/pycox` 的官方文档和示例进行封装和扩展。
2.  **数据平衡 (Data Balancing)**: 针对结局变量（Outcome）的类别不平衡问题，在训练集中实施了重采样（Upsampling）策略，以提升模型对少数类样本的学习能力。
3.  **5折交叉验证 (5-Fold Cross-Validation)**: 采用 5 折交叉验证方法评估模型性能，输出每一折的 CI (Concordance Index), IBS (Integrated Brier Score) 等指标，并计算平均值和标准差，确保结果的可靠性。
4.  **可视化 (Plotting)**: 自动绘制并保存测试集样本的生存曲线，直观展示预测结果。
5.  **综合评估指标**: 除了标准的生存分析指标 (CI, IBS, INBLL) 外，还计算了 MSE (均方误差) 和 MAE (平均绝对误差) 用于评估预测时间的准确性。

## 文件结构

- **`coxtrain_example.py`**: 核心代码文件。包含 `TrainCoxExample` 类，负责数据加载、预处理、模型构建、训练循环和结果输出。
- **`eICU-CRD.csv`**: 示例数据集文件（需确保该文件存在于项目根目录下，或修改代码中的路径）。
- **`wpath/`**: 输出目录（自动创建）。用于存放：
    - 训练日志文件
    - 归一化 Scaler (`.pkl`)
    - 绘图结果 (`plots_*/`)
- **`README.md`**: 项目说明文档。

## 快速开始

### 1. 环境准备

本项目推荐使用 [uv](https://github.com/astral-sh/uv) 进行环境管理和依赖安装。

```bash
uv sync
```

### 2. 数据准备

确保项目目录下存在 `eICU-CRD.csv` 文件。如果使用其他数据集，请在 `coxtrain_example.py` 的 `if __name__ == '__main__':` 部分修改以下配置：

```python
csv_file = 'eICU-CRD.csv'       # 数据集路径
outcome_Y = 'hospital_expire_flag' # 结局变量名 (0/1)
duration_col = 'los'            # 生存时间变量名
intervention_T = 'bicarbonate'  # 干预变量名 
```

### 3. 运行代码

使用 `uv` 运行脚本：

```bash
uv run python coxtrain_example.py
```

### 4. 查看结果

运行完成后，可以在 `wpath` 文件夹中查看：
- **日志文件**: 记录了每一折的训练指标及最终汇总结果。
- **生存曲线图**: 在 `wpath/plots_<filename>/` 目录下查看生存曲线的可视化结果。
