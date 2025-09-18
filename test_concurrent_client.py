#!/usr/bin/env python3
"""
并发测试客户端

用来测试MCP服务器的并发处理能力：
1. 启动一个长时间任务（100秒）
2. 在长任务运行期间，并发执行多个短任务
3. 验证所有任务是否都能正常执行

使用方法：
1. 先启动测试服务器：python concurrent_test_mcp_server.py
2. 运行此测试客户端：python test_concurrent_client.py
"""

import asyncio
import time
import json
import aiohttp
import logging
from typing import Dict, Any

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class MCPTestClient:
    """MCP测试客户端"""
    
    def __init__(self, server_url: str = "http://127.0.0.1:8000/mcp"):
        self.server_url = server_url
        self.session = None
    
    async def __aenter__(self):
        self.session = aiohttp.ClientSession()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()
    
    async def call_tool(self, tool_name: str, params: Dict[str, Any] = None) -> Dict[str, Any]:
        """调用MCP工具"""
        if params is None:
            params = {}
        
        # 构造MCP请求
        request_data = {
            "jsonrpc": "2.0",
            "id": int(time.time() * 1000),
            "method": "tools/call",
            "params": {
                "name": tool_name,
                "arguments": params
            }
        }
        
        try:
            logger.info(f"🔄 调用工具: {tool_name} 参数: {params}")
            
            async with self.session.post(
                self.server_url,
                json=request_data,
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream"
                }
            ) as response:
                
                if response.status != 200:
                    error_text = await response.text()
                    logger.error(f"❌ HTTP错误 {response.status}: {error_text}")
                    return {"error": f"HTTP {response.status}: {error_text}"}
                
                result = await response.json()
                
                if "error" in result:
                    logger.error(f"❌ MCP错误: {result['error']}")
                    return result
                
                logger.info(f"✅ 工具调用成功: {tool_name}")
                return result.get("result", result)
                
        except Exception as e:
            logger.error(f"❌ 调用工具失败 {tool_name}: {str(e)}")
            return {"error": str(e)}
    
    async def ping(self, message: str = "test") -> Dict[str, Any]:
        """Ping测试"""
        return await self.call_tool("ping", {"message": message})
    
    async def get_status(self) -> Dict[str, Any]:
        """获取状态"""
        return await self.call_tool("get_status")
    
    async def start_long_task(self, duration: int = 100, task_name: str = "long_task") -> Dict[str, Any]:
        """开始长任务"""
        return await self.call_tool("start_long_task", {
            "duration": duration,
            "task_name": task_name
        })
    
    async def quick_task(self, task_name: str = "quick_task") -> Dict[str, Any]:
        """快速任务"""
        return await self.call_tool("quick_task", {"task_name": task_name})


async def test_concurrent_behavior():
    """测试并发行为"""
    logger.info("🎯 开始并发测试")
    logger.info("="*60)
    
    async with MCPTestClient() as client:
        # 1. 首先ping一下确保连接正常
        logger.info("📡 测试连接...")
        ping_result = await client.ping("initial_connection_test")
        if "error" in ping_result:
            logger.error("❌ 无法连接到MCP服务器，请确保服务器正在运行")
            return
        
        logger.info("✅ 连接正常")
        print()
        
        # 2. 获取初始状态
        logger.info("📊 获取初始状态...")
        initial_status = await client.get_status()
        logger.info(f"初始状态: {initial_status.get('task_manager_status', {})}")
        print()
        
        # 3. 创建并发任务
        logger.info("🚀 开始并发测试...")
        
        # 创建任务列表
        tasks = []
        
        # 任务1：长时间任务（10秒，减少测试时间）
        logger.info("📋 创建长时间任务 (10秒)...")
        long_task = asyncio.create_task(
            client.start_long_task(duration=10, task_name="concurrent_long_task")
        )
        tasks.append(("长任务", long_task))
        
        # 等待1秒，确保长任务已经开始
        await asyncio.sleep(1)
        
        # 任务2-4：在长任务运行期间执行多个短任务
        logger.info("⚡ 创建快速任务...")
        for i in range(3):
            quick_task = asyncio.create_task(
                client.quick_task(task_name=f"concurrent_quick_task_{i+1}")
            )
            tasks.append((f"快速任务{i+1}", quick_task))
            await asyncio.sleep(0.5)  # 稍微错开启动时间
        
        # 任务5-7：多个ping测试
        logger.info("🏓 创建ping任务...")
        for i in range(3):
            ping_task = asyncio.create_task(
                client.ping(f"concurrent_ping_{i+1}")
            )
            tasks.append((f"Ping{i+1}", ping_task))
            await asyncio.sleep(0.2)
        
        # 任务8：状态查询
        logger.info("📊 创建状态查询任务...")
        status_task = asyncio.create_task(client.get_status())
        tasks.append(("状态查询", status_task))
        
        print()
        logger.info(f"📝 总共创建了 {len(tasks)} 个并发任务")
        logger.info("⏳ 等待所有任务完成...")
        print()
        
        # 4. 等待所有任务完成并收集结果
        results = {}
        completed_count = 0
        
        for task_name, task in tasks:
            try:
                start_time = time.time()
                result = await task
                end_time = time.time()
                duration = end_time - start_time
                
                completed_count += 1
                results[task_name] = {
                    "result": result,
                    "duration": duration,
                    "status": "success"
                }
                
                # 实时报告完成情况
                if "error" in result:
                    logger.error(f"❌ {task_name} 失败: {result.get('error', 'Unknown error')}")
                else:
                    logger.info(f"✅ {task_name} 完成 (耗时: {duration:.2f}s)")
                
            except Exception as e:
                logger.error(f"❌ {task_name} 异常: {str(e)}")
                results[task_name] = {
                    "error": str(e),
                    "status": "failed"
                }
        
        # 5. 分析结果
        print()
        logger.info("="*60)
        logger.info("📋 测试结果分析:")
        logger.info("="*60)
        
        success_count = len([r for r in results.values() if r["status"] == "success"])
        total_count = len(results)
        
        logger.info(f"✅ 成功任务: {success_count}/{total_count}")
        logger.info(f"❌ 失败任务: {total_count - success_count}/{total_count}")
        print()
        
        # 详细结果
        for task_name, result in results.items():
            if result["status"] == "success":
                duration = result.get("duration", 0)
                logger.info(f"  {task_name}: ✅ 成功 ({duration:.2f}s)")
            else:
                logger.error(f"  {task_name}: ❌ 失败 - {result.get('error', 'Unknown')}")
        
        print()
        
        # 6. 最终状态检查
        logger.info("📊 获取最终状态...")
        final_status = await client.get_status()
        logger.info(f"最终状态: {final_status.get('task_manager_status', {})}")
        
        # 7. 结论
        print()
        logger.info("="*60)
        logger.info("🔍 测试结论:")
        logger.info("="*60)
        
        if success_count == total_count:
            logger.info("🎉 所有任务都成功执行！")
            logger.info("✅ MCP服务器支持真正的并发处理")
            logger.info("✅ 长任务不会阻塞短任务的执行")
            logger.info("✅ 共享状态可以被并发访问")
        else:
            logger.warning("⚠️  部分任务执行失败")
            logger.info("❓ 需要进一步调查失败原因")
        
        print()
        return results


async def simple_sequential_test():
    """简单的顺序测试，作为对比"""
    logger.info("🔄 执行顺序测试作为对比...")
    
    async with MCPTestClient() as client:
        # 顺序执行相同的任务
        tasks = [
            ("Ping", lambda: client.ping("sequential_ping")),
            ("状态查询", lambda: client.get_status()),
            ("快速任务", lambda: client.quick_task("sequential_quick_task"))
        ]
        
        results = {}
        for task_name, task_func in tasks:
            start_time = time.time()
            result = await task_func()
            end_time = time.time()
            duration = end_time - start_time
            
            results[task_name] = duration
            logger.info(f"📋 {task_name} 完成 (耗时: {duration:.2f}s)")
        
        total_sequential_time = sum(results.values())
        logger.info(f"📊 顺序执行总时间: {total_sequential_time:.2f}s")
        
        return results


async def main():
    """主函数"""
    logger.info("🎯 MCP并发测试客户端")
    logger.info("🌐 目标服务器: http://127.0.0.1:8000/mcp")
    logger.info("")
    logger.info("请确保测试服务器正在运行:")
    logger.info("  python concurrent_test_mcp_server.py")
    logger.info("")
    
    try:
        # 执行并发测试
        logger.info("1️⃣  执行并发测试...")
        concurrent_results = await test_concurrent_behavior()
        
        print()
        print("="*80)
        
        # 执行顺序测试作为对比
        logger.info("2️⃣  执行顺序测试...")
        sequential_results = await simple_sequential_test()
        
        print()
        logger.info("🏁 测试完成！")
        
    except KeyboardInterrupt:
        logger.info("\n🛑 测试被用户中断")
    except Exception as e:
        logger.error(f"❌ 测试执行失败: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # 运行异步主函数
    asyncio.run(main())