# Iris 混合量子-经典模型的量子噪声实验

在 Iris 数据集上训练的混合量子-经典分类模型（变分量子电路 VQC + 经典编/解码网络）中，
注入真实的**量子噪声信道**，研究噪声类型与强度对分类性能的影响。

本仓库不重写模型、不另造数据集，而是直接复用现有的 `hybrid_quantum_deep_learning`
模块与 Iris 流程（参见 `main_iris.py` 的训练方式），仅在量子电路里嵌入噪声。

---

## 目录

- [1. 噪声是什么：开放量子系统](#1-噪声是什么开放量子系统)
- [2. 三种噪声信道的数学描述](#2-三种噪声信道的数学描述)
- [3. 噪声对电路 / 模型的影响](#3-噪声对电路--模型的影响)
- [4. PennyLane 提供的噪声模拟方式](#4-pennylane-提供的噪声模拟方式)
- [5. 我们如何在程序中嵌入噪声](#5-我们如何在程序中嵌入噪声)
- [6. 如何运行](#6-如何运行)
- [7. 实验配置与结果](#7-实验配置与结果)
- [8. 注意事项与已知限制](#8-注意事项与已知限制)

---

## 1. 噪声是什么：开放量子系统

理想量子电路是一个**封闭系统**：纯态 $|\psi\rangle$ 在酉门 $U$ 作用下演化为 $U|\psi\rangle$，
信息完全保留。但真实量子硬件无法与环境隔离，量子比特会与环境发生纠缠，发生**退相干**
（decoherence）。这类系统称为**开放量子系统**（参见 *Lec 9 Open Quantum Systems and Quantum Errors*）。

开放系统不能再用纯态向量描述，需要用**密度矩阵** $\rho$：

$$\rho = \sum_i p_i\,|\psi_i\rangle\langle\psi_i|, \qquad \rho \succeq 0,\quad \mathrm{Tr}(\rho)=1.$$

- 纯态：$\rho = |\psi\rangle\langle\psi|$，且 $\mathrm{Tr}(\rho^2)=1$；
- 混合态（退相干后）：$\mathrm{Tr}(\rho^2)<1$。

噪声 = 一个作用在密度矩阵上的**量子信道**（quantum channel）$\mathcal{E}$，
它必须是**完全正定且保迹的**（CPTP）。任何 CPTP 映射都能写成 **Kraus（算符和）表示**：

$$\mathcal{E}(\rho) = \sum_k K_k\,\rho\,K_k^{\dagger}, \qquad \sum_k K_k^{\dagger}K_k = I.$$

其中 $\{K_k\}$ 称为 Kraus 算符。当只有一个 $K_0=U$ 时，$\mathcal{E}(\rho)=U\rho U^\dagger$ 退化为理想酉演化；
多个 Kraus 算符则刻画了与环境耦合带来的随机化与信息损失。

---

## 2. 三种噪声信道的数学描述

本实验用到 PennyLane 内置的三种单比特信道，参数均记为 $p$（去极化概率 / 阻尼率 $\gamma$）。

### 2.1 去极化信道 Depolarizing Channel

以概率 $p$ 把量子态替换为最大混合态，等价于以 $p/3$ 概率分别施加 $X,Y,Z$ 错误：

$$\mathcal{E}_{\text{dep}}(\rho) = (1-p)\,\rho + \frac{p}{3}\left(X\rho X + Y\rho Y + Z\rho Z\right).$$

Kraus 算符：

$$K_0=\sqrt{1-p}\,I,\quad K_1=\sqrt{\tfrac{p}{3}}\,X,\quad K_2=\sqrt{\tfrac{p}{3}}\,Y,\quad K_3=\sqrt{\tfrac{p}{3}}\,Z.$$

直观：**各向同性**地把 Bloch 球向球心收缩。是最“全面”的噪声，同时损害布居数与相干性。

### 2.2 振幅阻尼 Amplitude Damping

刻画能量耗散（如自发辐射 $|1\rangle \to |0\rangle$），阻尼率 $\gamma=p$：

$$K_0=\begin{pmatrix}1 & 0\\ 0 & \sqrt{1-\gamma}\end{pmatrix},\qquad
K_1=\begin{pmatrix}0 & \sqrt{\gamma}\\ 0 & 0\end{pmatrix}.$$

作用：

$$\mathcal{E}_{\text{AD}}(\rho)=\begin{pmatrix}\rho_{00}+\gamma\rho_{11} & \sqrt{1-\gamma}\,\rho_{01}\\
\sqrt{1-\gamma}\,\rho_{10} & (1-\gamma)\rho_{11}\end{pmatrix}.$$

直观：**非对称**地把布居数推向 $|0\rangle$（基态），同时削弱相干性。$\langle Z\rangle$ 会被系统性抬高。

### 2.3 相位阻尼 Phase Damping（纯退相位）

刻画相位信息丢失但**不损失能量**，$\gamma=p$：

$$K_0=\begin{pmatrix}1 & 0\\ 0 & \sqrt{1-\gamma}\end{pmatrix},\qquad
K_1=\begin{pmatrix}0 & 0\\ 0 & \sqrt{\gamma}\end{pmatrix}.$$

作用：

$$\mathcal{E}_{\text{PD}}(\rho)=\begin{pmatrix}\rho_{00} & \sqrt{1-\gamma}\,\rho_{01}\\
\sqrt{1-\gamma}\,\rho_{10} & \rho_{11}\end{pmatrix}.$$

直观：**只衰减非对角项**（相干性），对角布居数完全不变。因此**纯 $Z$ 基测量 $\langle Z\rangle$ 不受相位阻尼影响** —— 这一点在本仓库的自检里能直接观察到（见 §5、§8）。

---

## 3. 噪声对电路 / 模型的影响

- **状态层面**：每个噪声门把纯态推向混合态，$\mathrm{Tr}(\rho^2)$ 下降，Bloch 矢量收缩。
- **测量层面**：VQC 的输出是泡利期望值 $\langle Z_i\rangle = \mathrm{Tr}(\rho\,Z_i)$。
  噪声使期望值向噪声不动点收缩（去极化趋于 0，振幅阻尼趋于 $+1$），削弱不同类别样本在特征空间的可分性。
- **训练层面**：噪声深度越深、$p$ 越大，量子特征越“糊”，可分性下降；
  数据重上传（data reuploading）会让每层旋转门都附带噪声，**累积效应**随层数放大。
- **梯度层面**：噪声让损失曲面变平（贫瘠高原效应加剧），可能拖慢收敛。

实验目标即量化：随 $p$ 增大，测试准确率如何退化；三种噪声谁更“伤”模型。

---

## 4. PennyLane 提供的噪声模拟方式

| 组件 | 作用 |
| --- | --- |
| `qml.device('default.mixed', wires=n)` | **混合态（密度矩阵）模拟器**。噪声信道必须用它，纯态的 `default.qubit` 无法表示混合态。 |
| `qml.DepolarizingChannel(p, wires)` | 去极化信道 |
| `qml.AmplitudeDamping(gamma, wires)` | 振幅阻尼信道 |
| `qml.PhaseDamping(gamma, wires)` | 相位阻尼信道 |
| `qml.noise.op_eq(gate)` | 噪声触发**条件**：匹配某类门（如 `qml.RY`） |
| `qml.NoiseModel({cond: noise_fn})` | 把“条件 → 插入哪种噪声”打包成噪声模型 |
| `qml.add_noise(target, noise_model)` | **变换**：把噪声模型作用到 QNode **或设备**上 |

关键点（也是最初代码的两个 bug）：

1. `qml.device(...)` **不接受** `noise_model` 参数；噪声要靠 `qml.add_noise` 变换施加。
2. `qml.add_noise` 既可作用于 QNode，也可**直接作用于 device**：
   `noisy_dev = qml.add_noise(qml.device('default.mixed', wires=n), noise_model)`，
   返回的设备执行任何电路时都会自动插入噪声。本仓库正是用后者实现“黑盒注入”。

最小可运行示例（已在 PennyLane 0.38 实测通过）：

```python
import pennylane as qml, torch

def noise_fn(op, **m):
    qml.DepolarizingChannel(0.2, wires=op.wires)
nm = qml.NoiseModel({qml.noise.op_eq(qml.RY): noise_fn})

dev = qml.add_noise(qml.device("default.mixed", wires=2), nm)

@qml.qnode(dev, interface="torch", diff_method="backprop")
def circuit(x):
    qml.RY(x, wires=0)
    return qml.expval(qml.PauliZ(0))

print(circuit(torch.tensor(0.8)))   # 输出已包含噪声效应
```

---

## 5. 我们如何在程序中嵌入噪声

难点：`HybridQuantumClassicalModel` 在内部自己创建量子设备，外部拿不到它的 QNode。
为了**不修改模型源码**就注入噪声，`iris_quantum_noise_experiment.py` 用一个上下文管理器
临时替换 `qml.device`：

```python
@contextlib.contextmanager
def inject_noise(noise_model):
    original_device = qml.device
    def patched_device(name, *args, **kwargs):
        if name in ("default.qubit", "lightning.qubit"):
            name = "default.mixed"          # 噪声需要密度矩阵模拟器
        kwargs.pop("noise_model", None)
        dev = original_device(name, *args, **kwargs)
        if noise_model is not None:
            dev = qml.add_noise(dev, noise_model)   # 给设备包一层噪声
        return dev
    qml.device = patched_device
    try:
        yield
    finally:
        qml.device = original_device        # 退出后恢复，避免污染
```

使用时把**模型构建 + 训练 + 评估**整体放进 `with inject_noise(noise_model):` 块即可，
模型内部 `qml.device(...)` 建出来的设备就自动带上了噪声。

**先跑自检**：脚本入口会调用 `sanity_check_noise()`，用一个与模型无关的极小电路打印
“无噪声 vs 三种噪声”的 $\langle Z\rangle$，确认当前环境噪声确实生效。预期类似：

```
[自检] 无噪声 <Z>            = 0.696707
[自检] depolarizing  p=0.2: <Z> = 0.374673  ✓ 生效
[自检] amplitude_damping p=0.2: <Z> = 0.805892  ✓ 生效
[自检] phase_damping p=0.2: <Z> = 0.696707  ≈不变(可能符合物理)
```

> 相位阻尼对 $\langle Z\rangle$ 不变是**正确物理**（§2.3）：它只衰减相干性，不改变 $Z$ 基布居数。
> 在含纠缠门与多层重上传的完整 VQC 中，相干性会通过后续门反馈到布居数，故相位阻尼对最终分类仍可能产生影响。

---

## 6. 如何运行

### 环境

```bash
pip install -r requirements.txt
```

并确保 `hybrid_quantum_deep_learning.py`（你的模型模块）在 Python 路径中。
若在 Google Colab：将模块上传到 `/content/`，或 `sys.path.append('/content/hybrid_quantum_deep_learning')`。

### 运行

```bash
python iris_quantum_noise_experiment.py
```

脚本会依次：① 噪声管线自检 → ② 无噪声基准训练 → ③ 12 组噪声配置训练 → ④ 打印汇总表。

> **提示**：`default.mixed` 是密度矩阵模拟（$2^{2n}$ 复杂度），比纯态慢很多。
> 12 组 × 90 epoch 在 CPU 上较耗时。想快速验证可先把 `n_epochs` 调小、或先跑前几组配置。

---

## 7. 实验配置与结果

**模型配置**（与 `main_iris.py` 一致）：4 qubits / 3 layers / 数据重上传，旋转门 `RY, RZ`；
经典编/解码各 1 个隐藏层 (6)；`n_epochs=90, batch=8`。
**噪声**：在每个 `RY`/`RZ` 门后插入对应信道。

> 下表为结果模板。请在装好 `hybrid_quantum_deep_learning` 的环境（本地或 Colab）运行后，
> 把脚本汇总表里的数字填入（`test_accuracy` / `best_val_acc`）。

| 噪声类型 | 强度 p | 测试准确率 | 最佳验证准确率 |
| --- | --- | --- | --- |
| 无噪声基准 | – | _待填_ | _待填_ |
| Depolarizing | 0.01 | _待填_ | _待填_ |
| Depolarizing | 0.05 | _待填_ | _待填_ |
| Depolarizing | 0.10 | _待填_ | _待填_ |
| Depolarizing | 0.20 | _待填_ | _待填_ |
| AmplitudeDamping | 0.05 | _待填_ | _待填_ |
| AmplitudeDamping | 0.10 | _待填_ | _待填_ |
| AmplitudeDamping | 0.20 | _待填_ | _待填_ |
| AmplitudeDamping | 0.30 | _待填_ | _待填_ |
| PhaseDamping | 0.05 | _待填_ | _待填_ |
| PhaseDamping | 0.10 | _待填_ | _待填_ |
| PhaseDamping | 0.20 | _待填_ | _待填_ |
| PhaseDamping | 0.30 | _待填_ | _待填_ |

**预期趋势**（供对照）：去极化随 $p$ 上升退化最快、最“伤”模型；振幅阻尼次之；
相位阻尼在以 $Z$ 测量为主的电路里通常退化最慢。

---

## 8. 注意事项与已知限制

1. **`diff_method` 兼容性**：`default.mixed` 支持 `backprop`（torch/autograd）、`parameter-shift`、
   `finite-diff`，但**不支持 `adjoint`**。如果 `hybrid_quantum_deep_learning` 内部把 QNode
   写死成 `diff_method="adjoint"`，切到 `default.mixed` 会报错——需在模型里把它改成
   `"backprop"` 或 `"parameter-shift"`。其余情况无需改模型。
2. **设备创建时机**：`inject_noise` 依赖模型在 `__init__`（或前向）时通过 `qml.device(...)`
   创建设备。若模型在**模块导入时**就用模块级设备建好了 QNode，则需把模型构建放在 patch
   生效之后（本仓库已把整段训练放进 `with` 块内以最大化兼容）。
3. **性能**：密度矩阵模拟内存/时间随比特数指数增长。Iris 仅 4 qubit（$256\times256$ 密度矩阵）可跑，
   但比纯态慢，配置多时建议先小规模验证。
4. **相位阻尼对 $\langle Z\rangle$ 无直接影响**：见 §2.3 与 §5，属正确物理而非 bug。
5. **参数范围**：去极化 $p\in[0,1]$、阻尼率 $\gamma\in[0,1]$，本实验取值均在合法范围内。

---

## 文件说明

| 文件 | 说明 |
| --- | --- |
| `iris_quantum_noise_experiment.py` | 修正后的噪声实验脚本（含噪声自检、黑盒注入、基准 + 12 组噪声扫描） |
| `requirements.txt` | 依赖 |
| `README.md` | 本文档 |
