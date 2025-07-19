import numpy as np
import pandas as pd

def multi_objective_test_function(X):
    """
    多目标测试函数，用于高斯过程回归或多目标优化。
    
    参数:
    X : np.ndarray, shape = (n_samples, 3)
        每行是一个输入点 [x1, x2, x3]，每个变量取值范围 [0, 100]
    
    返回:
    y : np.ndarray, shape = (n_samples, 2)
        两个输出目标 y1 和 y2，存在拮抗关系
    """
    X = np.atleast_2d(X)
    x1, x2, x3 = X[:, 0], X[:, 1], X[:, 2]

    # 归一化输入到 [0, 1] 区间，便于构造函数
    x1_norm = x1 / 100.0
    x2_norm = x2 / 100.0
    x3_norm = x3 / 100.0

    # 构造两个拮抗目标
    y1 = np.sin(2 * np.pi * x1_norm) + np.cos(2 * np.pi * x2_norm) - x3_norm
    y2 = np.cos(2 * np.pi * x1_norm) - np.sin(2 * np.pi * x2_norm) + x3_norm

    # 合并输出
    return np.column_stack([y1*20, y2*10])

import matplotlib.pyplot as plt
np.random.seed(42)
# 生成多个样本点
X_samples = np.random.uniform(0, 100, (1000, 3))
y_samples = multi_objective_test_function(X_samples)

un_point_df = pd.read_csv("/Users/ysl/Desktop/Code/MCP_BO_Tool/trained_models/b5be4803-e5c0-4c80-a02e-22ce03f2064a/active_learning/f0006f24-54a1-4007-b3e5-70912562bb4b/ranked_candidates_f0006f24-54a1-4007-b3e5-70912562bb4b.csv")
un_point_x = un_point_df[["feature_x1","feature_x2","feature_x3"]].values
un_point_y = multi_objective_test_function(un_point_x)

know_df = pd.read_csv("//Users/ysl/Documents/Data/multi_objective_train_data.csv")
know_x = know_df[["x1","x2","x3"]].values
know_y = know_df[["y1","y2"]].values

# can_space = np.random.uniform(0, 100, (300, 3))
# can_df = pd.DataFrame(can_space, columns=['x1', 'x2', 'x3'])
# can_df.to_csv('multi_objective_candidate_space.csv', index=False)
# X_train = np.random.uniform(0, 100, (10, 3))
# y_train = multi_objective_test_function(X_train)

# # 合并为 DataFrame
# df = pd.DataFrame(np.hstack([X_train, y_train]),
#                   columns=['x1', 'x2', 'x3', 'y1', 'y2'])

# # 保存为 CSV 文件
# df.to_csv('multi_objective_train_data.csv', index=False)
# 绘制散点图
plt.scatter(y_samples[:, 0], y_samples[:, 1], c='red', alpha=0.6,s=3)
plt.scatter(know_y[:, 0], know_y[:, 1], c='blue', alpha=0.6,s=10)
plt.scatter(un_point_y[:, 0], un_point_y[:, 1], c='green', alpha=0.6,s=20)
plt.xlabel('Objective 1 (y1)')
plt.ylabel('Objective 2 (y2)')
plt.title('Pareto Front Approximation')
plt.grid(True)
plt.show()