# 种子选择模块使用说明

## 概述

种子选择模块（`seed_selection.py`）实现了从庞大候选空间中筛选初始迭代数据种子的功能。该模块使用K-means聚类和手肘法/轮廓系数法来确定最优聚类数，然后从每个聚类中选择代表性的种子点。

这个功能对于贝叶斯优化的初始种子选择非常有用，可以确保种子点在整个候选空间中分布均匀，从而提高优化的效率和效果。

## 主要功能

1. **自动确定最优聚类数**：通过手肘法或轮廓系数法智能确定最适合的聚类数量
2. **多种数据输入格式**：支持文件路径、二维列表、DataFrame等多种输入格式
3. **灵活的种子选择策略**：提供多种从聚类中选择代表点的方法
4. **完整的结果输出**：生成CSV文件、JSON报告和可视化图表
5. **数据标准化**：支持标准化和最小最大缩放等预处理方法
6. **SSE分析图表**：生成SSE（Sum of Squared Errors）随聚类数变化的可视化图表
7. **综合HTML报告**：生成包含统计信息、可视化图表和分析结果的英文HTML报告
8. **结果归档打包**：自动将所有结果文件打包成ZIP文件，便于下载和分发

## 核心算法流程

1. **数据加载和预处理**
   - 支持从CSV、Excel文件或数组加载数据
   - 对特征进行标准化处理

2. **确定最优聚类数**
   - **手肘法（Elbow Method）**：计算不同K值下的惯性值，找到"手肘点"
   - **轮廓系数法（Silhouette Analysis）**：选择轮廓系数最高的K值
   - **收集SSE数据**：记录所有K值对应的SSE值用于后续分析

3. **K-means聚类**
   - 使用确定的最优K值进行聚类
   - 生成聚类标签和质心

4. **种子点选择**
   - **距质心最近**：选择每个聚类中距离质心最近的点
   - **距质心最远**：选择每个聚类中距离质心最远的点  
   - **随机选择**：从每个聚类中随机选择一个点

5. **结果输出和可视化**
   - 保存选择的种子点为CSV文件
   - 生成详细的JSON分析报告
   - 创建聚类结果的可视化图表（支持PCA降维）
   - **生成SSE分析图表**：显示SSE随聚类数变化的趋势，标记最优K值
   - **生成综合HTML报告**：包含候选空间统计、聚类分析、种子点信息和所有可视化图表
   - **创建结果归档**：将所有输出文件打包成ZIP文件，便于下载和分发

## MCP工具使用方法

通过MCP服务器调用种子选择功能：

```python
# 示例：从文件选择种子
result = await select_initial_seeds(
    candidate_space="candidate_data.csv",
    k_range=[2, 10],
    optimization_method="elbow",
    scaling_method="standard",
    selection_method="random",  # 默认为随机选择
    save_results=True,
    generate_visualization=True
)

# 示例：从数组选择种子
candidate_data = [
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    # ... 更多数据
]
result = await select_initial_seeds(
    candidate_space=candidate_data,
    feature_names=["x1", "x2", "x3", "x4"],
    k_range=[3, 8],
    optimization_method="silhouette",
    selection_method="closest_to_centroid"
)
```

## 参数说明

### 输入参数

- **candidate_space**: 候选空间数据
  - 类型：`str`（文件路径）、`List[List[float]]`（二维数组）
  - 支持CSV、Excel文件或数值数组

- **feature_names**: 特征名称列表
  - 类型：`Optional[List[str]]`
  - 当输入为数组时需要提供

- **k_range**: K值搜索范围
  - 类型：`List[int]` = `[min_k, max_k]`
  - 默认：`[2, 20]`（已更新）

- **optimization_method**: 最优K确定方法
  - 类型：`str`
  - 选项：`"elbow"`（手肘法）、`"silhouette"`（轮廓系数法）
  - 默认：`"elbow"`

- **scaling_method**: 数据标准化方法
  - 类型：`str`
  - 选项：`"standard"`（标准化）、`"minmax"`（最小最大缩放）
  - 默认：`"standard"`

- **selection_method**: 种子选择方法
  - 类型：`str`
  - 选项：
    - `"closest_to_centroid"`：选择距质心最近的点
    - `"farthest_from_centroid"`：选择距质心最远的点
    - `"random"`：随机选择（默认）
  - 默认：`"random"`（已更新）

- **save_results**: 是否保存结果文件
  - 类型：`bool`
  - 默认：`True`

- **output_dir**: 自定义输出目录
  - 类型：`Optional[str]`
  - 默认：`None`（使用默认路径）

- **generate_visualization**: 是否生成可视化图表
  - 类型：`bool`
  - 默认：`True`

### 输出结果

返回字典包含以下字段：

```python
{
    "session_id": "唯一会话ID",
    "timestamp": "时间戳",
    "optimal_k": "最优聚类数",
    "total_candidates": "总候选点数",
    "selected_seeds_count": "选择的种子数",
    "seeds": [
        {
            "x1": 特征值1,
            "x2": 特征值2,
            # ... 其他特征
            "cluster_id": "所属聚类ID",
            "distance_to_centroid": "到质心的距离"
        }
    ],
    "clustering_info": {
        "k_range": "搜索范围",
        "optimization_method": "优化方法",
        "scaling_method": "标准化方法",
        "selection_method": "选择方法"
    },
    "cluster_distribution": {
        "聚类ID": "聚类中的点数"
    },
    "seeds_csv_path": "种子点CSV文件路径",
    "results_json_path": "详细结果JSON文件路径",
    "candidates_with_clusters_path": "带聚类标签的候选空间CSV路径",
    "visualization_path": "聚类可视化图表路径",
    "sse_plot_path": "SSE分析图表路径",
    "html_report_path": "综合HTML报告路径",
    "archive_path": "结果归档ZIP文件路径",
    "download_url": "结果下载链接",
    "archive_info": {
        "archive_filename": "归档文件名",
        "archive_size_mb": "归档文件大小(MB)",
        "created_at": "归档创建时间",
        "download_url_by_session": "按会话ID下载链接",
        "download_url_by_path": "按文件路径下载链接"
    }
}
```

## 输出文件说明

### 1. 种子点文件 (selected_seeds_*.csv)
包含最终选择的种子点，只包含原始特征值，不包含聚类信息。

### 2. 详细结果文件 (seed_selection_results_*.json)
包含完整的分析结果，包括聚类信息、参数设置和统计数据。

### 3. 带聚类标签的候选空间 (candidates_with_clusters_*.csv)
原始候选空间数据加上聚类标签和种子标记。

### 4. 聚类可视化图表 (clustering_visualization_*.png)
聚类结果的散点图，高亮显示选择的种子点。对于高维数据，使用PCA降维到2D进行可视化。

### 5. SSE分析图表 (sse_plot_*.png) 🆕
显示SSE（Sum of Squared Errors）随聚类数变化的趋势图，包括：
- 所有K值对应的SSE值点线图
- 突出显示最优K值的红色标记
- 每个数据点的坐标标注
- 网格线和图例说明

### 6. 综合HTML报告 (seed_selection_report_*.html) 🆕
完整的英文分析报告，包含：
- **概览统计**：候选点数量、特征数、最优聚类数、种子数
- **方法信息**：聚类方法、K值搜索范围、参数设置
- **SSE分析图表**：嵌入的SSE变化趋势图
- **聚类可视化**：嵌入的聚类散点图
- **聚类分布**：各聚类的点数和占比
- **特征统计表**：每个特征的详细统计信息
- **种子点表格**：选择的种子点详细信息
- **时间戳**：报告生成时间

### 7. 结果归档文件 (seed_selection_*.zip) 🆕
包含所有种子选择结果的ZIP压缩包，便于下载和分发：
- 包含上述所有文件（CSV、JSON、PNG、HTML）
- 按会话ID组织的完整目录结构
- 文件大小信息和创建时间戳
- 提供多种下载链接方式
- 适合长期存储和结果分享

## 应用场景

1. **贝叶斯优化初始化**：为GP模型提供均匀分布的初始观测点
2. **实验设计**：在大型候选空间中选择代表性的实验点
3. **数据采样**：从大数据集中选择有代表性的样本子集
4. **主动学习**：为机器学习模型选择最有信息量的训练样本

## 最佳实践

1. **选择合适的K值范围**：根据候选空间大小合理设置搜索范围
2. **数据预处理**：确保特征尺度相近，选择合适的标准化方法
3. **验证聚类结果**：查看生成的可视化图表和SSE图表验证聚类效果
4. **种子选择策略**：
   - 探索性任务：使用`"random"`或`"farthest_from_centroid"`增加多样性
   - 保守性任务：使用`"closest_to_centroid"`选择典型代表
   - 均衡需求：使用`"random"`（默认）在代表性和多样性间平衡
5. **分析SSE图表**：通过SSE曲线的"手肘点"验证最优K值的合理性
6. **查看HTML报告**：使用综合报告进行深入分析和结果展示

## 注意事项

1. **数据量要求**：候选空间应该包含足够的数据点（建议 > 50个点）
2. **特征相关性**：高度相关的特征可能影响聚类效果
3. **维度诅咒**：高维数据建议先进行特征选择或降维
4. **可视化限制**：超过2维的数据会通过PCA降维可视化，可能丢失部分信息
5. **HTML报告大小**：对于大型数据集，HTML报告可能较大，建议在浏览器中打开查看

## 示例工作流

```python
# 1. 准备候选空间数据
candidate_data = load_candidate_space("large_candidate_space.csv")

# 2. 选择种子点
seeds_result = await select_initial_seeds(
    candidate_space=candidate_data,
    k_range=[5, 15],
    optimization_method="elbow",
    selection_method="random"
)

# 3. 分析结果
print(f"选择了 {seeds_result['selected_seeds_count']} 个种子点")
print(f"聚类分布: {seeds_result['cluster_distribution']}")
print(f"查看HTML报告: {seeds_result['html_report_path']}")
print(f"查看SSE分析: {seeds_result['sse_plot_path']}")

# 4. 获取归档文件信息
if 'archive_info' in seeds_result:
    archive_info = seeds_result['archive_info']
    print(f"结果已打包: {archive_info['archive_filename']}")
    print(f"文件大小: {archive_info['archive_size_mb']} MB")
    print(f"下载链接: {seeds_result['download_url']}")

# 5. 使用种子点进行贝叶斯优化
initial_X = seeds_result["seeds"]
# 开始BO迭代...
```

这个增强版种子选择模块为贝叶斯优化和主动学习提供了更强大和全面的初始化工具，通过SSE分析、综合报告和自动归档功能，帮助用户更好地理解和验证种子选择的效果，同时提供便捷的结果分发和存储方案。