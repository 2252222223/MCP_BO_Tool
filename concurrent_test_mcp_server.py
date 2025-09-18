#!/usr/bin/env python3
"""
并发测试MCP服务器

用来测试MCP服务器在并发请求下的真实行为：
1. 模拟长时间运行的任务（sleep 100s）
2. 使用共享的全局状态
3. 验证一个任务运行时，另一个任务是否能正常连接和执行

测试场景：
- 任务A：开始长时间任务（sleep 100s）
- 任务B：在任务A运行期间尝试连接和执行
- 验证：任务B是否能正常响应
"""

import asyncio
import time
import logging
from typing import Dict, Any
from pathlib import Path
import sys

# 添加项目路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

from fastmcp import FastMCP

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 模拟一个共享的全局状态类
class SharedTaskManager:
    """共享任务管理器 - 模拟真实场景中的全局状态"""
    
    def __init__(self):
        self.current_task_id = 0
        self.running_tasks = {}
        self.task_results = {}
        self.total_tasks_started = 0
        self.total_tasks_completed = 0
        logger.info("📋 SharedTaskManager 初始化完成")
    
    def start_long_task(self, duration: int = 100) -> str:
        """开始一个长时间任务"""
        self.current_task_id += 1
        task_id = f"task_{self.current_task_id}"
        self.running_tasks[task_id] = {
            'start_time': time.time(),
            'duration': duration,
            'status': 'running'
        }
        self.total_tasks_started += 1
        logger.info(f"🚀 开始长时间任务: {task_id}, 预计运行 {duration} 秒")
        return task_id
    
    def complete_task(self, task_id: str, result: str):
        """完成任务"""
        if task_id in self.running_tasks:
            self.running_tasks[task_id]['status'] = 'completed'
            self.task_results[task_id] = result
            self.total_tasks_completed += 1
            logger.info(f"✅ 任务完成: {task_id}")
    
    def get_status(self) -> Dict[str, Any]:
        """获取当前状态"""
        return {
            'total_started': self.total_tasks_started,
            'total_completed': self.total_tasks_completed,
            'currently_running': len([t for t in self.running_tasks.values() if t['status'] == 'running']),
            'running_tasks': list(self.running_tasks.keys())
        }

# 创建全局共享实例（这就是原代码的问题所在）
shared_manager = SharedTaskManager()

# 创建FastMCP实例
mcp = FastMCP(
    name="Concurrent-Test-MCP-Server",
    instructions="""
    这是一个并发测试MCP服务器，用来验证共享状态下的并发行为。
    
    可用工具：
    1. start_long_task - 开始一个长时间运行的任务（默认100秒）
    2. quick_task - 执行一个快速任务（1秒）
    3. get_status - 获取当前任务状态
    4. ping - 简单ping测试
    
    测试目的：
    - 验证一个长任务运行时，其他任务是否能正常执行
    - 确认MCP服务器的并发处理能力
    """
)

@mcp.tool()
async def start_long_task(
    duration: int = 100,
    task_name: str = "long_task"
) -> Dict[str, Any]:
    """
    开始一个长时间运行的任务，用来测试并发性能
    
    Args:
        duration: 任务运行时间（秒）
        task_name: 任务名称标识
        
    Returns:
        任务开始信息
    """
    try:
        # 使用共享管理器开始任务
        task_id = shared_manager.start_long_task(duration)
        
        logger.info(f"⏰ [{task_name}] 开始休眠 {duration} 秒...")
        start_time = time.time()
        
        # 这里使用asyncio.sleep来模拟长时间任务
        # 这是异步的，不会阻塞其他请求
        await asyncio.sleep(duration)
        
        end_time = time.time()
        actual_duration = end_time - start_time
        
        # 完成任务
        result = f"Task completed after {actual_duration:.2f} seconds"
        shared_manager.complete_task(task_id, result)
        
        logger.info(f"✅ [{task_name}] 长任务完成！实际耗时: {actual_duration:.2f}s")
        
        return {
            "task_id": task_id,
            "task_name": task_name,
            "requested_duration": duration,
            "actual_duration": actual_duration,
            "status": "completed",
            "result": result,
            "shared_state": shared_manager.get_status()
        }
        
    except Exception as e:
        logger.error(f"❌ [{task_name}] 长任务执行失败: {str(e)}")
        return {
            "error": str(e),
            "task_name": task_name,
            "status": "failed"
        }

@mcp.tool()
async def quick_task(task_name: str = "quick_task") -> Dict[str, Any]:
    """
    执行一个快速任务，用来测试在长任务运行期间的响应性
    
    Args:
        task_name: 任务名称标识
        
    Returns:
        任务执行结果
    """
    try:
        logger.info(f"⚡ [{task_name}] 开始执行快速任务...")
        start_time = time.time()
        
        # 模拟一些快速操作
        await asyncio.sleep(1)  # 1秒的快速任务
        
        end_time = time.time()
        duration = end_time - start_time
        
        # 访问共享状态
        current_status = shared_manager.get_status()
        
        logger.info(f"⚡ [{task_name}] 快速任务完成！耗时: {duration:.2f}s")
        
        return {
            "task_name": task_name,
            "duration": duration,
            "status": "completed",
            "timestamp": time.time(),
            "shared_state_when_executed": current_status,
            "message": "Quick task completed successfully while accessing shared state"
        }
        
    except Exception as e:
        logger.error(f"❌ [{task_name}] 快速任务执行失败: {str(e)}")
        return {
            "error": str(e),
            "task_name": task_name,
            "status": "failed"
        }

@mcp.tool()
async def get_status() -> Dict[str, Any]:
    """
    获取当前服务器和任务状态
    
    Returns:
        服务器状态信息
    """
    try:
        current_time = time.time()
        status = shared_manager.get_status()
        
        logger.info(f"📊 状态查询 - 运行中任务: {status['currently_running']}")
        
        return {
            "timestamp": current_time,
            "server_status": "running",
            "task_manager_status": status,
            "message": "Status retrieved successfully"
        }
        
    except Exception as e:
        logger.error(f"❌ 状态查询失败: {str(e)}")
        return {
            "error": str(e),
            "timestamp": time.time(),
            "status": "failed"
        }

@mcp.tool()
async def ping(message: str = "ping") -> Dict[str, Any]:
    """
    简单的ping测试，验证服务器响应性
    
    Args:
        message: 要回显的消息
        
    Returns:
        Ping响应
    """
    response_time = time.time()
    shared_status = shared_manager.get_status()
    
    logger.info(f"🏓 Ping收到: {message}")
    
    return {
        "message": message,
        "response": "pong",
        "timestamp": response_time,
        "server_healthy": True,
        "shared_state": shared_status
    }

def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="并发测试MCP服务器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
测试说明：
1. 启动服务器：python concurrent_test_mcp_server.py
2. 在一个客户端中调用：start_long_task(duration=100)
3. 在另一个客户端中调用：quick_task() 或 ping()
4. 观察是否两个任务都能正常执行

预期结果：
- 如果MCP支持真正的并发，两个任务应该都能正常执行
- 长任务不应该阻塞短任务的执行
- 共享状态应该能被两个任务同时访问

测试工具：
- start_long_task: 模拟长时间任务
- quick_task: 模拟短时间任务  
- get_status: 查看状态
- ping: 简单连通性测试
        """
    )
    
    parser.add_argument(
        'transport', 
        nargs='?', 
        default='streamable-http',
        choices=['stdio', 'sse', 'streamable-http'],
        help='传输类型'
    )
    
    args = parser.parse_args()
    
    logger.info("🎯 启动并发测试MCP服务器")
    logger.info(f"📡 传输方式: {args.transport}")
    logger.info("="*50)
    
    if args.transport == 'streamable-http':
        logger.info("🌐 使用 streamable-http 传输")
        logger.info("📍 服务地址: http://localhost:8080")
        logger.info("")
        logger.info("测试步骤:")
        logger.info("1. 客户端A调用: start_long_task(duration=100)")
        logger.info("2. 客户端B立即调用: quick_task() 或 ping()")
        logger.info("3. 观察两个任务是否都能正常执行")
    
    try:
        # 运行MCP服务器
        mcp.run(transport=args.transport)
    except KeyboardInterrupt:
        logger.info("\n🛑 服务器已停止")
    except Exception as e:
        logger.error(f"❌ 服务器启动失败: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()