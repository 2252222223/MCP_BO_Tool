#!/usr/bin/env python3
"""
简化的并发测试

直接使用原有的MCP服务器测试并发行为，模拟两个长任务同时运行的情况。

测试方法：
1. 使用原有的 mcp_server.py (通过训练一个大数据集来模拟长任务)
2. 创建测试数据文件
3. 在两个终端中同时启动训练任务
4. 观察是否真的存在冲突
"""

import pandas as pd
import numpy as np
import asyncio
import logging
import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

from fastmcp import FastMCP

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_test_data():
    """创建测试数据文件"""
    logger.info("🔧 创建测试数据...")
    
    # 创建一个相对较大的数据集来模拟长时间训练
    np.random.seed(42)
    n_samples = 10000  # 增加样本数量
    n_features = 10
    
    # 生成特征数据
    X = np.random.randn(n_samples, n_features)
    
    # 生成目标数据（单目标）
    noise = np.random.randn(n_samples) * 0.1
    y = (X[:, 0] * X[:, 1] + X[:, 2]**2 - X[:, 3] * X[:, 4] + noise)
    
    # 组合数据
    data = np.column_stack([X, y])
    
    # 创建DataFrame
    columns = [f'feature_{i+1}' for i in range(n_features)] + ['target']
    df = pd.DataFrame(data, columns=columns)
    
    # 保存到文件
    test_data_path = project_root / "test_data_large.csv"
    df.to_csv(test_data_path, index=False)
    
    logger.info(f"✅ 测试数据已创建: {test_data_path}")
    logger.info(f"   样本数量: {n_samples}")
    logger.info(f"   特征数量: {n_features}")
    
    return str(test_data_path)

# 创建简化的FastMCP实例用于测试
mcp = FastMCP(
    name="Simple-Concurrent-Test",
    instructions="简单的并发测试MCP服务器"
)

@mcp.tool()
async def simulate_long_training(
    data_path: str,
    model_name: str = "test_model",
    duration: int = 30
) -> dict:
    """模拟长时间训练任务"""
    logger.info(f"🚀 [{model_name}] 开始模拟训练任务...")
    logger.info(f"   数据路径: {data_path}")
    logger.info(f"   预计时长: {duration}秒")
    
    start_time = asyncio.get_event_loop().time()
    
    try:
        # 模拟数据加载
        logger.info(f"📊 [{model_name}] 加载数据...")
        await asyncio.sleep(120)
        
        # 模拟训练过程
        for epoch in range(10):
            logger.info(f"🔄 [{model_name}] 训练轮次 {epoch+1}/10...")
            await asyncio.sleep(duration / 10)  # 分阶段休眠
            
        end_time = asyncio.get_event_loop().time()
        actual_duration = end_time - start_time
        
        logger.info(f"✅ [{model_name}] 训练完成! 实际耗时: {actual_duration:.2f}秒")
        
        return {
            "model_name": model_name,
            "status": "completed",
            "actual_duration": actual_duration,
            "requested_duration": duration,
            "success": True
        }
        
    except Exception as e:
        logger.error(f"❌ [{model_name}] 训练失败: {str(e)}")
        return {
            "model_name": model_name,
            "status": "failed", 
            "error": str(e),
            "success": False
        }

@mcp.tool()
async def quick_status_check() -> dict:
    """快速状态检查"""
    import time
    timestamp = time.time()
    logger.info(f"📊 快速状态检查 - 时间戳: {timestamp}")
    
    # 模拟一些快速操作
    await asyncio.sleep(0.5)
    
    return {
        "timestamp": timestamp,
        "status": "healthy",
        "message": "Quick status check completed",
        "response_time": 0.5
    }

@mcp.tool()
async def ping_test(message: str = "ping") -> dict:
    """Ping测试"""
    import time
    timestamp = time.time()
    logger.info(f"🏓 Ping: {message} - {timestamp}")
    
    return {
        "message": message,
        "response": "pong",
        "timestamp": timestamp,
        "server_status": "running"
    }

def main():
    """主函数"""
    logger.info("🎯 简化并发测试服务器")
    logger.info("="*50)
    
    # 创建测试数据
    try:
        test_data_path = create_test_data()
        logger.info(f"📁 测试数据路径: {test_data_path}")
    except Exception as e:
        logger.error(f"❌ 创建测试数据失败: {e}")
        sys.exit(1)
    
    print()
    logger.info("🧪 测试说明:")
    logger.info("1. 启动此服务器")
    logger.info("2. 在终端A中调用长任务: simulate_long_training")
    logger.info("3. 在终端B中调用短任务: ping_test 或 quick_status_check")
    logger.info("4. 观察两个任务是否能同时执行")
    print()
    logger.info("如果MCP支持真正的并发:")
    logger.info("  ✅ 长任务运行时，短任务应该能立即响应")
    logger.info("  ✅ 两个任务不应该互相阻塞")
    print()
    logger.info("如果存在并发问题:")
    logger.info("  ❌ 长任务运行时，短任务会被阻塞")
    logger.info("  ❌ 第二个请求需要等待第一个完成")
    print()
    
    # 选择传输方式
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--transport', default='streamable-http', choices=['stdio', 'streamable-http'])
    args = parser.parse_args()
    
    logger.info(f"📡 使用传输方式: {args.transport}")
    
    if args.transport == 'streamable-http':
        logger.info("🌐 HTTP服务器将在端口8000启动")
    
    logger.info("="*50)
    
    try:
        mcp.run(transport=args.transport)
    except KeyboardInterrupt:
        logger.info("\n🛑 服务器已停止")
    except Exception as e:
        logger.error(f"❌ 服务器启动失败: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()