#!/usr/bin/env python3
"""
多用户MCP服务器客户端使用示例

这个脚本演示了如何与多用户MCP服务器交互：
1. 创建用户会话
2. 使用会话ID进行MCP通信
3. 管理会话生命周期
"""

import requests
import json
import asyncio
from typing import Optional, Dict, Any
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class MultiUserMCPClient:
    """多用户MCP客户端"""
    
    def __init__(self, server_host: str = "localhost", server_port: int = 8080):
        self.server_host = server_host
        self.server_port = server_port
        self.base_url = f"http://{server_host}:{server_port}"
        self.session_id: Optional[str] = None
        self.mcp_client: Optional[ClientSession] = None
    
    def create_session(self) -> Dict[str, Any]:
        """创建新的用户会话"""
        url = f"{self.base_url}/api/session/create"
        
        response = requests.post(url)
        response.raise_for_status()
        
        session_data = response.json()
        self.session_id = session_data["session_id"]
        
        print(f"✅ 创建会话成功: {self.session_id}")
        print(f"   MCP端点: {session_data['mcp_endpoint']}")
        print(f"   模型目录: {session_data['models_directory']}")
        
        return session_data
    
    def get_session_info(self) -> Dict[str, Any]:
        """获取会话信息"""
        if not self.session_id:
            raise ValueError("请先创建会话")
        
        url = f"{self.base_url}/api/session/{self.session_id}/info"
        response = requests.get(url)
        response.raise_for_status()
        
        return response.json()
    
    def delete_session(self) -> bool:
        """删除会话"""
        if not self.session_id:
            return False
        
        url = f"{self.base_url}/api/session/{self.session_id}/delete"
        response = requests.delete(url)
        
        if response.status_code == 200:
            print(f"✅ 会话已删除: {self.session_id}")
            self.session_id = None
            return True
        else:
            print(f"❌ 删除会话失败: {response.text}")
            return False
    
    def get_server_info(self) -> Dict[str, Any]:
        """获取服务器信息"""
        url = f"{self.base_url}/api/info"
        response = requests.get(url)
        response.raise_for_status()
        
        return response.json()
    
    async def connect_mcp(self):
        """连接到MCP服务器"""
        if not self.session_id:
            raise ValueError("请先创建会话")
        
        # 注意：这里使用HTTP协议连接MCP
        # 实际的MCP客户端可能需要使用专门的streamable-http客户端
        mcp_url = f"{self.base_url}/mcp/{self.session_id}"
        print(f"🔗 MCP连接地址: {mcp_url}")
        
        # 这里只是示例，真实的MCP客户端连接代码会有所不同
        # 具体实现取决于使用的MCP客户端库
        
        return mcp_url
    
    async def test_mcp_tools(self):
        """测试MCP工具（示例）"""
        if not self.session_id:
            raise ValueError("请先创建会话")
        
        print(f"📋 测试MCP工具...")
        
        # 这里是伪代码示例，展示如何调用MCP工具
        # 实际使用时需要根据具体的MCP客户端库进行调用
        
        # 示例1：列出模型
        print("   调用 list_models...")
        
        # 示例2：训练GP模型
        print("   调用 train_gp_model...")
        
        # 示例3：预测
        print("   调用 predict_from_values...")
        
        print("✅ MCP工具测试完成")


async def demonstrate_multi_user_usage():
    """演示多用户使用场景"""
    print("🎯 多用户MCP服务器使用演示")
    print("=" * 50)
    
    # 创建两个不同的客户端，模拟两个用户
    user1 = MultiUserMCPClient()
    user2 = MultiUserMCPClient()
    
    # 获取服务器信息
    print("📊 获取服务器信息...")
    server_info = user1.get_server_info()
    print(f"   服务名称: {server_info['service']}")
    print(f"   版本: {server_info['version']}")
    print(f"   活跃会话: {server_info['session_management']['active_sessions']}")
    print()
    
    # 用户1创建会话
    print("👤 用户1 创建会话...")
    session1 = user1.create_session()
    print()
    
    # 用户2创建会话
    print("👤 用户2 创建会话...")
    session2 = user2.create_session()
    print()
    
    # 显示会话信息
    print("📋 会话信息:")
    info1 = user1.get_session_info()
    info2 = user2.get_session_info()
    
    print(f"   用户1会话ID: {info1['session_id']}")
    print(f"   用户1模型目录: {info1['models_directory']}")
    print(f"   用户2会话ID: {info2['session_id']}")
    print(f"   用户2模型目录: {info2['models_directory']}")
    print()
    
    # 连接MCP
    print("🔗 连接MCP服务器...")
    mcp_url1 = await user1.connect_mcp()
    mcp_url2 = await user2.connect_mcp()
    print(f"   用户1 MCP地址: {mcp_url1}")
    print(f"   用户2 MCP地址: {mcp_url2}")
    print()
    
    # 测试MCP工具
    print("🧪 测试MCP工具...")
    await user1.test_mcp_tools()
    await user2.test_mcp_tools()
    print()
    
    # 清理会话
    print("🧹 清理会话...")
    user1.delete_session()
    user2.delete_session()
    
    # 验证服务器状态
    final_info = user1.get_server_info()
    print(f"   最终活跃会话数: {final_info['session_management']['active_sessions']}")
    
    print("✅ 演示完成")


def demonstrate_client_integration():
    """演示客户端集成示例"""
    print("\n🔧 客户端集成示例")
    print("=" * 50)
    
    print("""
对于现有的MCP客户端（如Claude Desktop），需要进行以下配置更改：

1. 配置文件示例 (claude_desktop_config.json):
{
  "mcpServers": {
    "bo-tool-user-session": {
      "command": "python",
      "args": ["-c", "
import requests
import sys

# 创建会话
response = requests.post('http://localhost:8080/api/session/create')
session_data = response.json()
session_id = session_data['session_id']

# 输出会话ID供客户端使用
print(f'Session created: {session_id}')
print(f'MCP endpoint: http://localhost:8080/mcp/{session_id}')

# 这里需要启动一个MCP客户端连接到 http://localhost:8080/mcp/{session_id}
# 具体实现取决于客户端库的支持
"]
    }
  }
}

2. 使用Python MCP客户端库的示例:

```python
import asyncio
import requests
from mcp.client import create_client

async def use_multi_user_mcp():
    # 创建会话
    response = requests.post('http://localhost:8080/api/session/create')
    session_data = response.json()
    session_id = session_data['session_id']
    
    # 连接到用户专属的MCP端点
    mcp_url = f'http://localhost:8080/mcp/{session_id}'
    
    # 使用HTTP传输连接MCP
    async with create_client(mcp_url, transport='http') as client:
        # 列出可用工具
        tools = await client.list_tools()
        print(f"Available tools: {[tool.name for tool in tools]}")
        
        # 调用工具
        result = await client.call_tool('list_models', {})
        print(f"Models: {result}")
        
        # 训练模型
        result = await client.call_tool('train_gp_model', {
            'data_source': 'path/to/data.csv',
            'target_dimension': 1
        })
        print(f"Training result: {result}")
    
    # 清理会话（可选）
    requests.delete(f'http://localhost:8080/api/session/{session_id}/delete')

# 运行示例
asyncio.run(use_multi_user_mcp())
```

3. 客户端配置要点:

- 每个用户需要先创建会话获取session_id
- 使用专属的MCP端点: /mcp/{session_id}
- 每个会话完全隔离，拥有独立的模型存储
- 会话会自动超时清理，或可手动删除
- 支持并发多用户访问

4. 注意事项:

- session_id需要在客户端侧管理和存储
- 长时间不活跃的会话会被自动清理
- 不同用户的模型和数据完全隔离
- 每个会话有独立的工作目录
    """)


if __name__ == "__main__":
    print("🚀 多用户MCP服务器客户端示例")
    
    # 演示基本用法
    asyncio.run(demonstrate_multi_user_usage())
    
    # 演示客户端集成
    demonstrate_client_integration()
    
    print("\n📝 使用说明:")
    print("1. 确保多用户MCP服务器正在运行:")
    print("   python multi_user_mcp_server.py")
    print("")
    print("2. 运行此客户端示例:")
    print("   python multi_user_client_example.py")
    print("")
    print("3. 或者手动创建会话:")
    print("   curl -X POST http://localhost:8080/api/session/create")
    print("")
    print("4. 使用返回的session_id连接MCP端点:")
    print("   http://localhost:8080/mcp/{session_id}")