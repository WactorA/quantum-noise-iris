# -*- coding: utf-8 -*-
"""
Iris 混合量子-经典模型的量子噪声实验
====================================

在不修改 `hybrid_quantum_deep_learning` 模块的前提下，向其内部的量子电路注入
真实的量子噪声信道（去极化 / 振幅阻尼 / 相位阻尼），并观察噪声强度对分类性能的影响。

核心做法（相比最初版本的两处关键修正）：
  1. 噪声此前从未真正生效：原代码把 `noise_model` 建好后，连接它的那行
     `model.set_quantum_device(...)` 是注释掉的，导致所有“噪声”配置与基准完全相同。
  2. `qml.device('default.mixed', ..., noise_model=...)` 这种写法不存在：
     `qml.device()` 并不接受 `noise_model` 参数。`NoiseModel` 要通过
     `qml.add_noise` 这个变换作用到电路/设备上。

本文件用一个上下文管理器 `inject_noise(...)`，在模型构建期间临时替换 `qml.device`：
  - 把纯态模拟器 `default.qubit` 换成混合态模拟器 `default.mixed`（噪声信道必须用密度矩阵模拟）；
  - 用 `qml.add_noise(dev, noise_model)` 给设备包一层噪声。
这样即便不改模型源码，模型内部 `qml.device(...)` 建出来的设备也会自动带噪声。

注意事项见文件末尾的 README / 本仓库 README.md。
"""

import contextlib
import random

import numpy as np
import torch
import pennylane as qml
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from hybrid_quantum_deep_learning import (
    QuantumCircuitConfig,
    ClassicalNetworkConfig,
    TrainingConfig,
    HybridQuantumClassicalModel,
    HybridTrainer,
)

# ================== 固定随机种子 ==================
seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)


# ================== 数据加载与预处理 ==================
def load_and_prepare_data():
    iris = load_iris()
    X, y = iris.data, iris.target

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.2, random_state=seed, stratify=y_temp
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
    val_dataset = TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val))
    test_dataset = TensorDataset(torch.FloatTensor(X_test), torch.LongTensor(y_test))

    return {
        'train_loader': DataLoader(train_dataset, batch_size=8, shuffle=True),
        'val_loader': DataLoader(val_dataset, batch_size=8, shuffle=False),
        'test_loader': DataLoader(test_dataset, batch_size=8, shuffle=False),
        'X_test': X_test, 'y_test': y_test,
    }


# ================== 噪声模型构建 ==================
def build_noise_model(noise_type, noise_prob, target_gates=(qml.RY, qml.RZ)):
    """
    构建 PennyLane 噪声模型：对指定类型的门，在其作用后插入一个噪声信道。

    参数:
        noise_type: 'depolarizing' | 'amplitude_damping' | 'phase_damping'
        noise_prob: 噪声参数 p（去极化为去极化概率；阻尼类为阻尼率 gamma）
        target_gates: 触发噪声的目标门类型（默认对每个 RY / RZ 旋转门后加噪声）

    返回:
        qml.NoiseModel
    """
    if noise_type == 'depolarizing':
        def noise_fn(op, **metadata):
            qml.DepolarizingChannel(noise_prob, wires=op.wires)
    elif noise_type == 'amplitude_damping':
        def noise_fn(op, **metadata):
            qml.AmplitudeDamping(noise_prob, wires=op.wires)
    elif noise_type == 'phase_damping':
        def noise_fn(op, **metadata):
            qml.PhaseDamping(noise_prob, wires=op.wires)
    else:
        raise ValueError(f"Unknown noise type: {noise_type}")

    # 条件 op_eq(gate) 命中某类门时，调用 noise_fn 在该门所在比特上插入噪声信道
    noise_pairs = {qml.noise.op_eq(gate): noise_fn for gate in target_gates}
    return qml.NoiseModel(noise_pairs)


# ================== 噪声注入（不改模型源码的黑盒注入） ==================
@contextlib.contextmanager
def inject_noise(noise_model):
    """
    临时替换 qml.device，使模型内部创建的量子设备：
      - 用混合态模拟器 default.mixed（噪声信道必须密度矩阵模拟）；
      - 经 qml.add_noise(dev, noise_model) 包一层噪声。

    用法:
        with inject_noise(noise_model):
            model = HybridQuantumClassicalModel(qc_config, nn_config)
            # 在 with 块内完成训练 / 评估，保证模型若惰性重建设备时也带噪声

    传入 noise_model=None 时只把设备切到 default.mixed（等价于“无噪声但用密度矩阵模拟”），
    便于在完全相同的模拟后端上做公平的基准对比。
    """
    original_device = qml.device

    def patched_device(name, *args, **kwargs):
        # 纯态模拟器无法表示噪声 -> 切换到混合态模拟器
        if name in ("default.qubit", "lightning.qubit"):
            name = "default.mixed"
        # default.mixed 不接受 noise_model 等 default.qubit 专有参数
        kwargs.pop("noise_model", None)
        dev = original_device(name, *args, **kwargs)
        if noise_model is not None:
            dev = qml.add_noise(dev, noise_model)
        return dev

    qml.device = patched_device
    try:
        yield
    finally:
        qml.device = original_device  # 务必恢复，避免污染其它代码


def evaluate(model, loader):
    """在给定 DataLoader 上计算分类准确率。"""
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in loader:
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    return correct / total


# ================== 噪声管线自检（强烈建议先跑一次） ==================
def sanity_check_noise(noise_prob=0.2):
    """
    用一个与模型无关的极小电路，验证当前环境里噪声管线确实生效。
    若 'clean' 与 'depolarizing' 的输出明显不同，说明噪声注入成功。
    （相位阻尼对 <Z> 不改变是正确物理：它只破坏相干性，不改变 Z 基布居数。）
    """
    print(f"\n[自检] PennyLane 版本: {qml.__version__}")

    def make_qnode(dev):
        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(x):
            qml.RY(x[0], wires=0)
            qml.RZ(x[1], wires=0)
            qml.RY(x[2], wires=1)
            qml.CNOT(wires=[0, 1])
            return qml.expval(qml.PauliZ(0))
        return circuit

    x = torch.tensor([0.8, 0.5, 1.2])
    clean = float(make_qnode(qml.device("default.mixed", wires=2))(x))
    print(f"[自检] 无噪声 <Z> = {clean:.6f}")
    for nt in ("depolarizing", "amplitude_damping", "phase_damping"):
        nm = build_noise_model(nt, noise_prob)
        noisy_dev = qml.add_noise(qml.device("default.mixed", wires=2), nm)
        val = float(make_qnode(noisy_dev)(x))
        flag = "✓ 生效" if abs(val - clean) > 1e-6 else "≈不变(可能符合物理)"
        print(f"[自检] {nt:18s} p={noise_prob}: <Z> = {val:.6f}  {flag}")
    print("[自检] 完成。\n")


# ================== 无噪声基准实验 ==================
def run_baseline_experiment(data_loaders, qc_config, nn_config, train_config):
    """无噪声基准。默认仍用模型自带的设备（default.qubit）。"""
    print(f"\n{'='*60}\n基准实验: 无噪声\n{'='*60}")

    model = HybridQuantumClassicalModel(qc_config, nn_config)
    trainer = HybridTrainer(model, train_config, device=torch.device('cpu'))
    history = trainer.train(
        data_loaders['train_loader'], data_loaders['val_loader'], verbose=True
    )
    test_acc = evaluate(model, data_loaders['test_loader'])
    print(f"\n>>> 无噪声 测试准确率: {test_acc:.4f}")

    return {
        'train_history': history,
        'test_accuracy': test_acc,
        'best_val_acc': max(history['val_acc']) if history else 0,
    }


# ================== 噪声实验主函数 ==================
def run_noise_experiment(data_loaders, noise_configs, qc_config, nn_config, train_config):
    """
    对每个噪声配置：在 inject_noise 上下文内构建模型、训练、评估，
    保证模型内部的量子设备带上对应噪声。

    参数:
        noise_configs: 列表，元素为 (noise_type, noise_prob, label)
    """
    results = {}

    for noise_type, noise_prob, label in noise_configs:
        print(f"\n{'='*60}\n实验: {label} (p={noise_prob})\n{'='*60}")

        noise_model = build_noise_model(noise_type, noise_prob) if noise_type else None

        # 关键：整个 构建 + 训练 + 评估 都在噪声注入上下文内进行
        with inject_noise(noise_model):
            model = HybridQuantumClassicalModel(qc_config, nn_config)
            trainer = HybridTrainer(model, train_config, device=torch.device('cpu'))
            history = trainer.train(
                data_loaders['train_loader'], data_loaders['val_loader'], verbose=True
            )
            test_acc = evaluate(model, data_loaders['test_loader'])

        results[label] = {
            'train_history': history,
            'test_accuracy': test_acc,
            'best_val_acc': max(history['val_acc']) if history else 0,
            'noise_type': noise_type,
            'noise_prob': noise_prob,
        }
        print(f"\n>>> {label} 测试准确率: {test_acc:.4f}")

    return results


# ================== 主程序入口 ==================
if __name__ == "__main__":
    # 先做噪声管线自检：确认当前环境噪声真的生效
    sanity_check_noise(noise_prob=0.2)

    qc_config = QuantumCircuitConfig(
        n_qubits=4, n_layers=3, n_measurement_qubits=3,
        rotation_gates=('RY', 'RZ'), use_data_reuploading=True,
    )

    nn_config = ClassicalNetworkConfig(
        input_dim=4, encoder_hidden_dims=(6,), decoder_hidden_dims=(6,),
        output_dim=3, dropout_rate=0.1,
    )

    train_config = TrainingConfig(
        n_epochs=90, batch_size=8, learning_rate_quantum=0.01,
        learning_rate_classical=0.001, scheduler_patience=20, early_stopping_patience=40,
    )

    data = load_and_prepare_data()

    # 噪声实验配置: (noise_type, noise_prob, label)
    noise_configs = [
        # 去极化噪声
        ('depolarizing', 0.01, 'Depolarizing_p0.01'),
        ('depolarizing', 0.05, 'Depolarizing_p0.05'),
        ('depolarizing', 0.10, 'Depolarizing_p0.10'),
        ('depolarizing', 0.20, 'Depolarizing_p0.20'),
        # 振幅阻尼
        ('amplitude_damping', 0.05, 'AmplitudeDamping_p0.05'),
        ('amplitude_damping', 0.10, 'AmplitudeDamping_p0.10'),
        ('amplitude_damping', 0.20, 'AmplitudeDamping_p0.20'),
        ('amplitude_damping', 0.30, 'AmplitudeDamping_p0.30'),
        # 相位阻尼
        ('phase_damping', 0.05, 'PhaseDamping_p0.05'),
        ('phase_damping', 0.10, 'PhaseDamping_p0.10'),
        ('phase_damping', 0.20, 'PhaseDamping_p0.20'),
        ('phase_damping', 0.30, 'PhaseDamping_p0.30'),
    ]

    baseline = run_baseline_experiment(data, qc_config, nn_config, train_config)
    noise_results = run_noise_experiment(data, noise_configs, qc_config, nn_config, train_config)

    # 汇总
    print(f"\n{'='*60}\n实验结果汇总\n{'='*60}")
    print(f"无噪声基准: 测试准确率 = {baseline['test_accuracy']:.4f}")
    print(f"\n{'噪声类型':<20}{'强度p':<10}{'测试准确率':<14}{'最佳验证准确率':<14}")
    print("-" * 60)
    for label, result in noise_results.items():
        print(f"{result['noise_type']:<20}{result['noise_prob']:<10.2f}"
              f"{result['test_accuracy']:<14.4f}{result['best_val_acc']:<14.4f}")
