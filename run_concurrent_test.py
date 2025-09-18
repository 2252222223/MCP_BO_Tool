#!/usr/bin/env python3
"""
并发测试启动脚本

这个脚本会：
1. 启动测试MCP服务器
2. 等待服务器准备就绪
3. 运行并发测试客户端
4. 显示测试结果

使用方法：
python run_concurrent_test.py
"""

import subprocess
import asyncio
import time
import signal
import sys
import logging
from pathlib import Path

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ConcurrentTestRunner:
    """并发测试运行器"""
    
    def __init__(self):
        self.server_process = None
        self.project_root = Path(__file__).parent
    
    async def start_server(self):
        """启动测试服务器"""
        server_script = self.project_root / "concurrent_test_mcp_server.py"
        
        if not server_script.exists():
            raise FileNotFoundError(f"找不到服务器脚本: {server_script}")
        
        logger.info("🚀 启动MCP测试服务器...")
        
        try:
            self.server_process = subprocess.Popen(
                [sys.executable, str(server_script), "streamable-http"],
                cwd=str(self.project_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            
            logger.info(f"📡 服务器进程已启动 (PID: {self.server_process.pid})")
            
            # 等待服务器启动
            await self.wait_for_server()
            
        except Exception as e:
            logger.error(f"❌ 启动服务器失败: {str(e)}")
            raise
    
    async def wait_for_server(self, timeout: int = 30):
        """等待服务器启动完成"""
        import aiohttp
        
        server_url = "http://localhost:8080"
        logger.info("⏳ 等待服务器启动完成...")
        
        start_time = time.time()
        while time.time() - start_time < timeout:
            try:
                async with aiohttp.ClientSession() as session:
                    # 尝试ping服务器
                    request_data = {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {
                            "name": "ping",
                            "arguments": {"message": "startup_test"}
                        }
                    }
                    
                    async with session.post(
                        server_url,
                        json=request_data,
                        timeout=aiohttp.ClientTimeout(total=5)
                    ) as response:
                        if response.status == 200:
                            logger.info("✅ 服务器启动完成!")
                            return
                            
            except Exception:
                # 服务器还没准备好，继续等待
                await asyncio.sleep(1)
                continue
        
        raise TimeoutError(f"服务器在 {timeout} 秒内未能启动")
    
    async def run_test(self):
        """运行测试客户端"""
        client_script = self.project_root / "test_concurrent_client.py"
        
        if not client_script.exists():
            raise FileNotFoundError(f"找不到客户端脚本: {client_script}")
        
        logger.info("🧪 启动并发测试客户端...")
        
        try:
            # 运行测试客户端
            process = await asyncio.create_subprocess_exec(
                sys.executable, str(client_script),
                cwd=str(self.project_root),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            
            stdout, stderr = await process.communicate()
            
            if process.returncode == 0:
                logger.info("✅ 测试客户端执行完成")
                print()
                print("="*80)
                print("📊 测试客户端输出:")
                print("="*80)
                print(stdout.decode())
                
                if stderr.decode().strip():
                    print("⚠️  错误输出:")
                    print(stderr.decode())
            else:
                logger.error(f"❌ 测试客户端执行失败 (返回码: {process.returncode})")
                print("错误输出:")
                print(stderr.decode())
                
        except Exception as e:
            logger.error(f"❌ 运行测试客户端失败: {str(e)}")
            raise
    
    def stop_server(self):
        """停止服务器"""
        if self.server_process:
            logger.info("🛑 停止MCP测试服务器...")
            try:
                self.server_process.terminate()
                self.server_process.wait(timeout=10)
                logger.info("✅ 服务器已停止")
            except subprocess.TimeoutExpired:
                logger.warning("⚠️  服务器未能正常停止，强制终止...")
                self.server_process.kill()
                self.server_process.wait()
            except Exception as e:
                logger.error(f"❌ 停止服务器时出错: {str(e)}")
    
    async def run_full_test(self):
        """运行完整的测试流程"""
        try:
            # 1. 启动服务器
            await self.start_server()
            
            # 2. 运行测试
            await self.run_test()
            
        finally:
            # 3. 清理资源
            self.stop_server()


async def manual_test_sequence():
    """手动测试序列 - 演示如何手动测试"""
    logger.info("📋 手动测试序列演示")
    print()
    print("如果你想手动测试，按以下步骤操作:")
    print()
    print("1. 终端1 - 启动服务器:")
    print("   python concurrent_test_mcp_server.py")
    print()
    print("2. 终端2 - 启动长任务:")
    print("   # 使用你的MCP客户端调用:")
    print('   {"method": "start_long_task", "params": {"duration": 100, "task_name": "manual_long_task"}}')
    print()
    print("3. 终端3 - 立即测试短任务:")
    print("   # 在长任务运行期间调用:")
    print('   {"method": "quick_task", "params": {"task_name": "manual_quick_task"}}')
    print('   {"method": "ping", "params": {"message": "test_during_long_task"}}')
    print('   {"method": "get_status", "params": {}}')
    print()
    print("4. 观察结果:")
    print("   - 如果短任务能立即响应 → MCP支持真正的并发")
    print("   - 如果短任务被阻塞 → 存在并发问题")
    print()


def main():
    """主函数"""
    logger.info("🎯 MCP并发测试启动器")
    print()
    
    # 检查依赖
    try:
        import aiohttp
    except ImportError:
        logger.error("❌ 缺少依赖: pip install aiohttp")
        sys.exit(1)
    
    # 设置信号处理器
    def signal_handler(signum, frame):
        logger.info("\n🛑 收到中断信号，正在清理...")
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    try:
        # 运行完整测试
        test_runner = ConcurrentTestRunner()
        asyncio.run(test_runner.run_full_test())
        
        logger.info("🏁 所有测试完成!")
        
    except KeyboardInterrupt:
        logger.info("\n🛑 测试被用户中断")
    except Exception as e:
        logger.error(f"❌ 测试执行失败: {str(e)}")
        print()
        
        # 显示手动测试说明
        asyncio.run(manual_test_sequence())
        
        sys.exit(1)


if __name__ == "__main__":
    main()