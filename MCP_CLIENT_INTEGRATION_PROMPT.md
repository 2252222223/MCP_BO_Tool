# MCP客户端集成多用户服务器的操作指南

## 背景说明
我们有一个多用户MCP服务器(`multi_user_mcp_server.py`)，解决了原有单实例MCP服务器多用户并发冲突的问题。现在需要在MCP客户端侧实现对接功能。

## 服务器架构
- **多用户服务器地址**: `http://localhost:8080`
- **会话管理**: 每个用户需要独立的会话ID
- **MCP端点格式**: `http://localhost:8080/mcp/{session_id}`
- **会话隔离**: 每个会话有独立的模型存储和工作空间

## 需要实现的功能

### 1. 会话管理功能
```python
# 创建用户会话
POST http://localhost:8080/api/session/create
# 返回: {"session_id": "uuid", "mcp_endpoint": "http://localhost:8080/mcp/{session_id}"}

# 获取会话信息
GET http://localhost:8080/api/session/{session_id}/info

# 删除会话
DELETE http://localhost:8080/api/session/{session_id}/delete
```

### 2. MCP客户端连接逻辑
客户端需要实现以下流程：

1. **初始化时创建会话**
   - 调用会话创建API
   - 保存session_id
   - 构造专属MCP端点

2. **MCP连接管理**
   - 使用HTTP传输连接到 `http://localhost:8080/mcp/{session_id}`
   - 处理会话超时和重连
   - 维护会话生命周期

3. **会话清理**
   - 应用关闭时删除会话
   - 异常处理和资源清理

## 实现要求

### 必须实现的类/函数：
1. `MCPSessionManager` - 管理用户会话生命周期
2. `create_user_session()` - 创建新用户会话
3. `connect_to_mcp_session()` - 连接到指定会话的MCP端点
4. `cleanup_session()` - 清理会话资源

### 关键配置参数：
- `server_host`: 多用户服务器地址 (默认: localhost)
- `server_port`: 服务器端口 (默认: 8080)
- `session_timeout`: 客户端会话超时时间
- `auto_cleanup`: 是否自动清理会话

## 代码示例结构

```python
class MCPSessionManager:
    def __init__(self, server_host="localhost", server_port=8080):
        self.server_host = server_host
        self.server_port = server_port
        self.session_id = None
        self.mcp_client = None
    
    async def create_session(self):
        """创建新用户会话"""
        # 调用 POST /api/session/create
        # 保存 session_id
        # 返回会话信息
    
    async def connect_mcp(self):
        """连接到MCP服务器"""
        # 使用 http://localhost:8080/mcp/{session_id}
        # 建立MCP连接
        # 返回MCP客户端实例
    
    async def cleanup(self):
        """清理会话资源"""
        # 调用 DELETE /api/session/{session_id}/delete
        # 关闭MCP连接
        # 清理本地资源

# 使用示例
async def main():
    session_manager = MCPSessionManager()
    
    # 创建会话
    await session_manager.create_session()
    
    # 连接MCP
    mcp_client = await session_manager.connect_mcp()
    
    # 使用MCP工具
    tools = await mcp_client.list_tools()
    result = await mcp_client.call_tool('train_gp_model', {...})
    
    # 清理
    await session_manager.cleanup()
```

## 重要注意事项

1. **会话持久化**: 考虑将session_id保存到本地文件，支持应用重启后恢复会话
2. **错误处理**: 处理网络异常、会话过期、服务器重启等场景
3. **并发安全**: 如果客户端支持多线程，需要确保会话管理的线程安全
4. **资源清理**: 确保异常情况下也能正确清理会话资源
5. **用户体验**: 提供会话状态指示，让用户了解连接状态

## 测试验证

实现完成后，请验证以下场景：
1. 正常创建会话并使用MCP工具
2. 多个客户端实例同时使用（会话隔离）
3. 会话超时自动清理
4. 客户端异常退出后的资源清理
5. 服务器重启后的会话恢复处理

## 参考文件

- `multi_user_mcp_server.py` - 多用户服务器实现
- `multi_user_client_example.py` - 客户端使用示例
- `single_port_server.py` - 原有单实例服务器（参考对比）

请基于以上需求在MCP客户端侧实现对应的会话管理和连接功能。