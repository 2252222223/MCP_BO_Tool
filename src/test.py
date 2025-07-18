# import numpy as np
# import pandas as pd

# def test_function(x):
#     """
#     多极值点的测试函数，适用于主动学习任务。
    
#     参数:
#         x (float or np.ndarray): 输入值或数组，范围 [0, 1000]
    
#     返回:
#         y (float or np.ndarray): 函数值
#     """
#     term1 = np.sin((np.pi * x) / 100)
#     term2 = 1 * np.cos((2 * np.pi * x) / 50)
#     term3 = 0.3 * np.sin((3 * np.pi * x) / 130)
#     term4 = 0.2 * np.cos((5 * np.pi * x) / 70)
    
#     return (term1 + term2 + term3 + term4) * 100


# import matplotlib.pyplot as plt

# x = np.linspace(0, 1000, 10000)
# y = test_function(x)

# # 设置随机种子以保证结果可复现
# np.random.seed(42)

# # 采样 6 个训练点
# X_train = np.random.uniform(0, 1000, size=6).reshape(-1, 1)
# y_train = test_function(X_train).reshape(-1, 1)

# # 采样 200 个候选点
# X_candidate = np.random.uniform(0, 1000, size=200).reshape(-1, 1)
# y_candidate = test_function(X_candidate).reshape(-1, 1)

# # 合并为 DataFrame 并保存为 CSV
# train_df = pd.DataFrame(np.hstack((X_train, y_train)), columns=['x', 'y'])
# candidate_df = pd.DataFrame(np.hstack((X_candidate, y_candidate)), columns=['x', 'y'])

# # train_df.to_csv('train_data.csv', index=False)
# del candidate_df['y']
# candidate_df.to_csv('candidate_data.csv', index=False)

# plt.plot(x, y)
# plt.title("Test Function for Active Learning")
# plt.xlabel("x")
# plt.ylabel("f(x)")
# plt.grid(True)
# plt.show()

import pandas as pd

df = pd.read_csv('/Users/ysl/Documents/Data/candidate_data.csv')
print(df.head())
