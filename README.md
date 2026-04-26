# MCP Bayesian Optimization Tool

## 快速启动

本项目使用 uv 管理 Python 环境和依赖。当前本地 Python 版本为 `3.12`，项目声明支持 `>=3.10`。

### 安装依赖

```bash
uv sync
```

安装当前项目到 uv 环境，便于使用 `python -m mcp_bo_tool.mcp_server` 启动：

```bash
uv pip install -e .
```

### 启动 MCP Server

默认使用 `stdio` transport：

```bash
uv run python -m mcp_bo_tool.mcp_server
```

也可以显式指定 transport：

```bash
uv run python -m mcp_bo_tool.mcp_server stdio
uv run python -m mcp_bo_tool.mcp_server sse
uv run python -m mcp_bo_tool.mcp_server streamable-http
```

如果未执行可编辑安装，也可以临时使用 `PYTHONPATH=src` 启动。

仓库根目录的 `main.py` 当前为占位入口：

```bash
uv run python main.py
```

完整环境说明和当前缺失依赖说明见 [REQUIREMENTS.md](REQUIREMENTS.md)。

## 最近更新

### 高斯过程预测引擎适配 (Latest)
预测引擎已更新以完全支持高斯过程回归模型：

**🔧 重大修复: GP模型加载问题 (Critical Fix)**
- **问题**: GP模型只保存state_dict导致加载时出现 `'OrderedDict' object has no attribute 'predict'` 错误
- **解决**: 修复GPWrapper的save_model和load_model方法，现在保存完整模型状态
- **向下兼容**: 自动检测旧格式并提供清晰的错误提示和重建指导

**主要改进:**
- **智能模型检测**: 自动识别GP模型 (具有 `predict` 和 `posterior` 方法)
- **原生不确定性支持**: 利用GP模型的 `return_std=True` 参数获取预测不确定性
- **优化置信度计算**: 
  - GP模型: 使用预测标准差直接计算置信度 `confidence = 1/(1+std)`
  - 随机森林: 保持原有的树方差计算方法
  - 其他模型: 使用预测幅度的逆作为置信度
- **向后兼容**: 完全保持与随机森林和其他模型的兼容性
- **改进的报告**: 学术报告中正确描述GP的贝叶斯不确定性量化
- **完整模型保存**: GP模型现在保存完整状态(model + likelihood + mll + metadata)

**技术特点:**
- 🎯 贝叶斯不确定性量化
- 📊 多目标回归支持
- 🔄 自动模型类型检测
- 📝 详细的置信度分析报告
- ⚡ 高效的批量预测
- 🛡️ 健壮的错误处理和格式兼容

**文件修改:**
- `src/mcp_bo_tool/gp_wrapper.py` - 修复save_model/load_model方法
- `src/mcp_bo_tool/model_manager.py` - 增强多格式模型加载支持
- `src/mcp_bo_tool/prediction.py` - GP预测引擎适配

使用示例见 `src/mcp_bo_tool/prediction.py` 中的 `PredictionEngine` 类。

---

## Features

## GP模型支持和安全性改进

### 安全的模型保存和加载

为了解决PyTorch模型加载的安全性问题，本项目实现了改进的安全保存和加载机制：

#### 安全保存（v2.1格式）
```python
gp_wrapper = GPWrapper()
gp_wrapper.fit(X_train, y_train)

# 安全保存：只保存参数和架构信息，不保存完整模型对象
gp_wrapper.save_model("path/to/safe_model.pt")
```

**保存内容：**
- 模型参数（state_dict）
- 似然函数参数
- 边际似然参数
- 详细的架构信息
- 训练数据（GP模型重建所需）
- 训练配置和版本信息

#### 安全加载
```python
gp_wrapper = GPWrapper()
gp_wrapper.load_model("path/to/safe_model.pt")

# 加载后可直接使用，无需额外初始化
predictions = gp_wrapper.predict(X_test)
```

**加载过程：**
1. 首先尝试使用`weights_only=True`进行最安全的加载
2. 如果失败，回退到标准加载但添加安全验证
3. 从保存的架构信息重建模型结构
4. 恢复原始训练数据
5. 加载保存的参数

#### 安全性特性
- **参数安全**：只保存模型参数，避免任意代码执行风险
- **数据完整性**：保存训练数据确保GP模型预测准确性
- **向后兼容**：支持旧格式模型，提供适当的迁移指导
- **验证机制**：加载时验证数据格式和安全标记

#### 迁移到安全格式
如果您有使用旧格式保存的模型：

```python
# 加载旧模型
gp_wrapper = GPWrapper()
gp_wrapper.load_model("old_model.pt")  # 可能需要训练数据初始化

# 重新保存为安全格式
gp_wrapper.save_model("new_safe_model.pt")
```

### GP回归核心特性
