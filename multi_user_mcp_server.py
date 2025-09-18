#!/usr/bin/env python3
"""
多用户MCP服务器 - 为每个用户创建独立的MCP实例

这个服务器解决了单端口服务器中多用户共享同一个MCP实例的问题：
1. 为每个用户会话创建独立的MCP实例
2. 会话管理和自动清理
3. 完全隔离的用户工作空间
4. 支持并发用户访问

架构特点：
- 每个用户会话拥有独立的FastMCP实例
- 独立的训练引擎和预测引擎
- 基于会话ID的路径隔离
- 自动会话超时清理机制
"""

import logging
from pathlib import Path
import sys
import uuid
import time
import asyncio
import threading
from typing import Dict, Any, Optional

# FastAPI和Starlette相关
from starlette.applications import Starlette
from starlette.routing import Route, Mount
from starlette.responses import JSONResponse
from starlette.requests import Request
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
import uvicorn

# 添加项目路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

# 导入FastMCP相关模块
from fastmcp import FastMCP
from fastmcp.server.http import create_streamable_http_app
from src.mcp_bo_tool.config import MCP_PORT
from src.mcp_bo_tool.training import TrainingEngine
from src.mcp_bo_tool.prediction import PredictionEngine
from src.mcp_bo_tool.model_manager import ModelManager
from src.mcp_bo_tool.active_learning import ActiveLearningEngine
from src.mcp_bo_tool.seed_selection import SeedSelector

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MCPUserSession:
    """用户MCP会话类，封装独立的MCP实例和相关引擎"""
    
    def __init__(self, session_id: str, base_models_dir: str = "trained_models"):
        self.session_id = session_id
        self.created_at = time.time()
        self.last_accessed = time.time()
        
        # 为每个会话创建独立的模型目录
        self.session_models_dir = Path(base_models_dir) / f"user_{session_id}"
        self.session_models_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建独立的MCP实例
        self._create_mcp_instance()
        
        # 创建独立的引擎实例
        self._create_engines()
        
        logger.info(f"创建用户会话: {session_id}, 模型目录: {self.session_models_dir}")
    
    def _create_mcp_instance(self):
        """为该会话创建独立的FastMCP实例"""
        self.mcp = FastMCP(
            name=f"BO-MCP-Tool-User-{self.session_id[:8]}",
            instructions=f"""
            This is a Bayesian Optimization MCP Tool for user session {self.session_id[:8]}.
            
            This is an isolated instance providing Gaussian Process Regression and Active Learning functionality.
            All models and data are stored separately from other user sessions.
            
            Available tools:
            1. train_gp_model - Train a Gaussian Process regression model (single or multi-objective)
            2. active_learning_evaluation - Active Learning Evaluation based on trained GP model
            3. select_initial_seeds - Select initial seeds from a large candidate space
            4. predict_from_file - Batch prediction from data file
            5. predict_from_values - Real-time prediction from feature values
            6. analyze_feature_importance - Analyze feature importance of trained models
            7. list_models - List all available trained models
            8. get_model_info - Get detailed information of a specific model
            9. delete_model - Delete trained model
            """
        )
    
    def _create_engines(self):
        """为该会话创建独立的引擎实例"""
        models_dir_str = str(self.session_models_dir)
        
        self.training_engine = TrainingEngine(models_dir_str)
        self.prediction_engine = PredictionEngine(models_dir_str)
        self.model_manager = ModelManager(models_dir_str)
        self.active_learning_engine = ActiveLearningEngine(models_dir_str)
        self.seed_selector = SeedSelector(models_dir_str)
        
        # 注册工具到MCP实例
        self._register_tools()
    
    def _register_tools(self):
        """注册工具到MCP实例"""
        # 训练GP模型
        @self.mcp.tool()
        async def train_gp_model(
            data_source: str,
            target_dimension: int = 1,
            validate_data: bool = True,
            save_model: bool = True,
            scaling_method: str = "standard",
        ) -> Dict[str, Any]:
            """Train a Gaussian-Process regression model (single/multi-objective)."""
            try:
                logger.info(f"[{self.session_id[:8]}] Training GP model from: {data_source}")
                
                result = await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda: self.training_engine.train_gp_model(
                        data_source=data_source,
                        target_dimension=target_dimension,
                        validate_data=validate_data,
                        save_model=save_model,
                        scaling_method=scaling_method,
                    )
                )
                
                logger.info(f"[{self.session_id[:8]}] GP model training completed")
                return result
                
            except Exception as e:
                error_msg = f"GP training failed: {str(e)}"
                logger.error(f"[{self.session_id[:8]}] {error_msg}")
                return {"error": error_msg}
        
        # 文件预测
        @self.mcp.tool()
        async def predict_from_file(
            model_id: str,
            data_source: str,
            output_path: Optional[str] = None,
            include_confidence: bool = True,
            generate_report: bool = True
        ) -> Dict[str, Any]:
            """Make batch predictions from a data file."""
            try:
                logger.info(f"[{self.session_id[:8]}] Batch prediction with model {model_id}")
                
                result = await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda: self.prediction_engine.predict_from_file(
                        model_id=model_id,
                        data_source=data_source,
                        output_path=output_path,
                        include_confidence=include_confidence,
                        generate_report=generate_report
                    )
                )
                
                logger.info(f"[{self.session_id[:8]}] Batch prediction completed")
                return result
                
            except Exception as e:
                error_msg = f"Batch prediction failed: {str(e)}"
                logger.error(f"[{self.session_id[:8]}] {error_msg}")
                return {"error": error_msg}
        
        # 值预测
        @self.mcp.tool()
        async def predict_from_values(
            model_id: str,
            feature_values,
            feature_names: Optional[list] = None,
            include_confidence: bool = True,
            save_intermediate_files: bool = True,
            generate_report: bool = True,
            output_path: Optional[str] = None
        ) -> Dict[str, Any]:
            """Make real-time predictions from feature values."""
            try:
                logger.info(f"[{self.session_id[:8]}] Real-time prediction with model {model_id}")
                
                result = await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda: self.prediction_engine.predict_from_values(
                        model_id=model_id,
                        feature_values=feature_values,
                        feature_names=feature_names,
                        include_confidence=include_confidence,
                        save_intermediate_files=save_intermediate_files,
                        generate_report=generate_report,
                        output_path=output_path
                    )
                )
                
                logger.info(f"[{self.session_id[:8]}] Real-time prediction completed")
                return result
                
            except Exception as e:
                error_msg = f"Real-time prediction failed: {str(e)}"
                logger.error(f"[{self.session_id[:8]}] {error_msg}")
                return {"error": error_msg}
        
        # 模型列表
        @self.mcp.tool()
        async def list_models() -> list:
            """List all available trained models."""
            try:
                logger.info(f"[{self.session_id[:8]}] Listing models")
                
                models = await asyncio.get_event_loop().run_in_executor(
                    None, self.model_manager.list_models
                )
                
                logger.info(f"[{self.session_id[:8]}] Found {len(models)} models")
                return models
                
            except Exception as e:
                error_msg = f"Failed to list models: {str(e)}"
                logger.error(f"[{self.session_id[:8]}] {error_msg}")
                return {"error": error_msg}
        
        # 模型信息
        @self.mcp.tool()
        async def get_model_info(model_id: str) -> Dict[str, Any]:
            """Get detailed information about a specific model."""
            try:
                logger.info(f"[{self.session_id[:8]}] Getting model info: {model_id}")
                
                model_info = await asyncio.get_event_loop().run_in_executor(
                    None, self.model_manager.get_model_info, model_id
                )
                
                logger.info(f"[{self.session_id[:8]}] Model info retrieved")
                return model_info
                
            except Exception as e:
                error_msg = f"Failed to get model info: {str(e)}"
                logger.error(f"[{self.session_id[:8]}] {error_msg}")
                return {"error": error_msg}
        
        # 删除模型
        @self.mcp.tool()
        async def delete_model(model_id: str) -> Dict[str, Any]:
            """Delete a trained model."""
            try:
                logger.info(f"[{self.session_id[:8]}] Deleting model: {model_id}")
                
                result = await asyncio.get_event_loop().run_in_executor(
                    None, self.model_manager.delete_model, model_id
                )
                
                logger.info(f"[{self.session_id[:8]}] Model deletion completed")
                return result
                
            except Exception as e:
                error_msg = f"Failed to delete model: {str(e)}"
                logger.error(f"[{self.session_id[:8]}] {error_msg}")
                return {"error": error_msg}
        
        # 主动学习评估
        @self.mcp.tool()
        async def active_learning_evaluation(
            model_id: str,
            acquisition_function: str,
            candidate_space,
            feature_names: Optional[list] = None,
            optimization_direction: str = "max",
            beta: float = 0.1,
            reference_point: Optional[list] = None,
            top_k: Optional[int] = 10,
            random_selection_ratio: Optional[float] = 0.3,
            random_selection_count: Optional[int] = None,
            enable_random_selection: Optional[bool] = None,
            save_results: bool = True,
            output_dir: Optional[str] = None,
            knowledge_enhanced_reasoning: bool = False,
            background_description: Optional[str] = None
        ) -> Dict[str, Any]:
            """Active learning evaluation based on trained GP model."""
            try:
                logger.info(f"[{self.session_id[:8]}] Active learning evaluation: {acquisition_function}")
                
                result = await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda: self.active_learning_engine.active_learning_evaluation(
                        model_id=model_id,
                        acquisition_function=acquisition_function,
                        candidate_space=candidate_space,
                        feature_names=feature_names,
                        optimization_direction=optimization_direction,
                        beta=beta,
                        reference_point=reference_point,
                        top_k=top_k,
                        random_selection_ratio=random_selection_ratio,
                        random_selection_count=random_selection_count,
                        enable_random_selection=enable_random_selection,
                        save_results=save_results,
                        output_dir=output_dir,
                        knowledge_enhanced_reasoning=knowledge_enhanced_reasoning,
                        background_description=background_description
                    )
                )
                
                logger.info(f"[{self.session_id[:8]}] Active learning evaluation completed")
                return result
                
            except Exception as e:
                error_msg = f"Active learning evaluation failed: {str(e)}"
                logger.error(f"[{self.session_id[:8]}] {error_msg}")
                return {"error": error_msg}
        
        # 种子选择
        @self.mcp.tool()
        async def select_initial_seeds(
            candidate_space,
            feature_names: Optional[list] = None,
            k_range: Optional[list] = None,
            optimization_method: str = "elbow",
            scaling_method: str = "standard",
            selection_method: str = "random",
            save_results: bool = True,
            output_dir: Optional[str] = None,
            generate_visualization: bool = True
        ) -> Dict[str, Any]:
            """Select initial seeds from a large candidate space."""
            try:
                logger.info(f"[{self.session_id[:8]}] Seed selection starting")
                
                if k_range is None:
                    k_range = (2, 20)
                else:
                    if len(k_range) != 2:
                        raise ValueError("k_range must contain two elements: [min_k, max_k]")
                    k_range = tuple(k_range)
                
                result = await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda: self.seed_selector.select_seeds(
                        candidate_space=candidate_space,
                        feature_names=feature_names,
                        k_range=k_range,
                        optimization_method=optimization_method,
                        scaling_method=scaling_method,
                        selection_method=selection_method,
                        save_results=save_results,
                        output_dir=output_dir,
                        generate_visualization=generate_visualization
                    )
                )
                
                logger.info(f"[{self.session_id[:8]}] Seed selection completed")
                return result
                
            except Exception as e:
                error_msg = f"Seed selection failed: {str(e)}"
                logger.error(f"[{self.session_id[:8]}] {error_msg}")
                return {"error": error_msg}
    
    def update_last_accessed(self):
        """更新最后访问时间"""
        self.last_accessed = time.time()
    
    def is_expired(self, timeout_seconds: int = 3600) -> bool:
        """检查会话是否已过期（默认1小时）"""
        return (time.time() - self.last_accessed) > timeout_seconds
    
    def cleanup(self):
        """清理会话资源"""
        logger.info(f"清理会话资源: {self.session_id}")
        # 这里可以添加更多清理逻辑，如关闭数据库连接等


class MCPSessionManager:
    """MCP会话管理器"""
    
    def __init__(self, session_timeout: int = 3600):
        self.sessions: Dict[str, MCPUserSession] = {}
        self.session_timeout = session_timeout
        self._lock = threading.RLock()
        
        # 启动清理线程
        self._cleanup_thread = threading.Thread(target=self._cleanup_expired_sessions, daemon=True)
        self._cleanup_thread.start()
        
        logger.info(f"会话管理器初始化完成，超时时间: {session_timeout}秒")
    
    def get_or_create_session(self, session_id: Optional[str] = None) -> MCPUserSession:
        """获取或创建用户会话"""
        with self._lock:
            if session_id is None:
                session_id = str(uuid.uuid4())
            
            if session_id not in self.sessions:
                self.sessions[session_id] = MCPUserSession(session_id)
                logger.info(f"创建新会话: {session_id}")
            else:
                self.sessions[session_id].update_last_accessed()
            
            return self.sessions[session_id]
    
    def get_session(self, session_id: str) -> Optional[MCPUserSession]:
        """获取指定会话"""
        with self._lock:
            session = self.sessions.get(session_id)
            if session:
                session.update_last_accessed()
            return session
    
    def remove_session(self, session_id: str) -> bool:
        """删除指定会话"""
        with self._lock:
            if session_id in self.sessions:
                session = self.sessions.pop(session_id)
                session.cleanup()
                logger.info(f"删除会话: {session_id}")
                return True
            return False
    
    def get_active_sessions_count(self) -> int:
        """获取活跃会话数量"""
        with self._lock:
            return len(self.sessions)
    
    def _cleanup_expired_sessions(self):
        """清理过期会话的后台线程"""
        while True:
            try:
                time.sleep(300)  # 每5分钟检查一次
                
                with self._lock:
                    expired_sessions = [
                        session_id for session_id, session in self.sessions.items()
                        if session.is_expired(self.session_timeout)
                    ]
                    
                    for session_id in expired_sessions:
                        self.remove_session(session_id)
                    
                    if expired_sessions:
                        logger.info(f"清理了 {len(expired_sessions)} 个过期会话")
                        
            except Exception as e:
                logger.error(f"清理过期会话时发生错误: {e}")


class MultiUserMCPServer:
    """多用户MCP服务器类"""
    
    def __init__(self, port: int = MCP_PORT, host: str = "0.0.0.0", session_timeout: int = 3600):
        self.port = port
        self.host = host
        self.session_manager = MCPSessionManager(session_timeout)
        
        # 确保基础目录存在
        self.base_models_dir = Path("./trained_models")
        self.reports_dir = Path("./reports")
        self.base_models_dir.mkdir(exist_ok=True)
        self.reports_dir.mkdir(exist_ok=True)
    
    def _extract_session_id(self, request: Request) -> Optional[str]:
        """从请求中提取会话ID"""
        # 尝试从查询参数获取
        session_id = request.query_params.get('session_id')
        if session_id:
            return session_id
        
        # 尝试从请求头获取
        session_id = request.headers.get('X-Session-ID')
        if session_id:
            return session_id
        
        # 尝试从路径参数获取
        session_id = request.path_params.get('session_id')
        return session_id
    
    def create_app(self) -> Starlette:
        """创建多用户MCP应用"""
        
        async def create_session_endpoint(request: Request):
            """创建新会话端点"""
            session = self.session_manager.get_or_create_session()
            return JSONResponse({
                "session_id": session.session_id,
                "created_at": session.created_at,
                "models_directory": str(session.session_models_dir),
                "mcp_endpoint": f"http://{self.host}:{self.port}/mcp/{session.session_id}",
                "status": "created"
            })
        
        async def get_session_info(request: Request):
            """获取会话信息"""
            session_id = request.path_params.get('session_id')
            if not session_id:
                raise HTTPException(status_code=400, detail="Session ID required")
            
            session = self.session_manager.get_session(session_id)
            if not session:
                raise HTTPException(status_code=404, detail="Session not found")
            
            return JSONResponse({
                "session_id": session.session_id,
                "created_at": session.created_at,
                "last_accessed": session.last_accessed,
                "models_directory": str(session.session_models_dir),
                "active": not session.is_expired(self.session_manager.session_timeout),
                "models_count": len(session.model_manager.list_models() or [])
            })
        
        async def delete_session_endpoint(request: Request):
            """删除会话端点"""
            session_id = request.path_params.get('session_id')
            if not session_id:
                raise HTTPException(status_code=400, detail="Session ID required")
            
            success = self.session_manager.remove_session(session_id)
            if not success:
                raise HTTPException(status_code=404, detail="Session not found")
            
            return JSONResponse({"message": "Session deleted successfully"})
        
        async def server_info_endpoint(request: Request):
            """服务器信息端点"""
            return JSONResponse({
                "service": "Multi-User MCP BO Tool Server",
                "version": "4.0.0",
                "transport": "streamable-http",
                "port": self.port,
                "session_management": {
                    "active_sessions": self.session_manager.get_active_sessions_count(),
                    "session_timeout": self.session_manager.session_timeout
                },
                "endpoints": {
                    "create_session": f"http://{self.host}:{self.port}/api/session/create",
                    "session_info": f"http://{self.host}:{self.port}/api/session/{{session_id}}/info",
                    "delete_session": f"http://{self.host}:{self.port}/api/session/{{session_id}}/delete",
                    "mcp_endpoint": f"http://{self.host}:{self.port}/mcp/{{session_id}}",
                    "server_info": f"http://{self.host}:{self.port}/api/info"
                }
            })
        
        async def health_check_endpoint(request: Request):
            """健康检查端点"""
            return JSONResponse({
                "status": "healthy",
                "active_sessions": self.session_manager.get_active_sessions_count(),
                "uptime": time.time(),
                "directories": {
                    "base_models_exists": self.base_models_dir.exists(),
                    "reports_exists": self.reports_dir.exists()
                }
            })
        
        class MCPMount:
            """MCP挂载应用处理器"""
            def __init__(self, session_manager):
                self.session_manager = session_manager
            
            async def __call__(self, scope, receive, send):
                # 从路径中提取session_id
                path = scope['path']
                path_parts = path.strip('/').split('/')
                if len(path_parts) < 1:
                    await send({
                        'type': 'http.response.start',
                        'status': 400,
                        'headers': [(b'content-type', b'application/json')],
                    })
                    await send({
                        'type': 'http.response.body',
                        'body': b'{"error": "Session ID required"}',
                    })
                    return
                
                session_id = path_parts[0]
                
                # 获取或创建会话
                session = self.session_manager.get_session(session_id)
                if not session:
                    session = self.session_manager.get_or_create_session(session_id)
                
                # 创建该会话的streamable-http应用
                session_app = create_streamable_http_app(
                    server=session.mcp,
                    streamable_http_path="/",
                    debug=False
                )
                
                # 修改路径，移除session_id前缀
                modified_scope = scope.copy()
                remaining_path = '/' + '/'.join(path_parts[1:]) if len(path_parts) > 1 else '/'
                modified_scope['path'] = remaining_path
                
                # 转发到会话应用
                await session_app(modified_scope, receive, send)
        
        mcp_mount = MCPMount(self.session_manager)
        
        # 定义路由
        routes = [
            # 会话管理API
            Route("/api/session/create", endpoint=create_session_endpoint, methods=["POST"]),
            Route("/api/session/{session_id}/info", endpoint=get_session_info, methods=["GET"]),
            Route("/api/session/{session_id}/delete", endpoint=delete_session_endpoint, methods=["DELETE"]),
            
            # 服务器信息API
            Route("/api/info", endpoint=server_info_endpoint, methods=["GET"]),
            Route("/api/health", endpoint=health_check_endpoint, methods=["GET"]),
            
            # MCP协议处理
            Mount("/mcp", app=mcp_mount),
        ]
        
        # 中间件
        middleware = [
            Middleware(CORSMiddleware, 
                      allow_origins=["*"], 
                      allow_credentials=True,
                      allow_methods=["*"], 
                      allow_headers=["*"])
        ]
        
        # 创建应用
        app = Starlette(routes=routes, middleware=middleware)
        
        return app
    
    def start(self):
        """启动多用户MCP服务器"""
        logger.info("="*80)
        logger.info("启动多用户MCP服务器...")
        logger.info(f"服务地址: http://{self.host}:{self.port}")
        logger.info(f"会话超时时间: {self.session_manager.session_timeout}秒")
        logger.info("")
        logger.info("API端点:")
        logger.info(f"  创建会话:     POST http://{self.host}:{self.port}/api/session/create")
        logger.info(f"  会话信息:     GET  http://{self.host}:{self.port}/api/session/{{session_id}}/info")
        logger.info(f"  删除会话:     DEL  http://{self.host}:{self.port}/api/session/{{session_id}}/delete")
        logger.info(f"  服务器信息:   GET  http://{self.host}:{self.port}/api/info")
        logger.info(f"  健康检查:     GET  http://{self.host}:{self.port}/api/health")
        logger.info("")
        logger.info("MCP协议端点:")
        logger.info(f"  用户MCP:      http://{self.host}:{self.port}/mcp/{{session_id}}")
        logger.info("")
        logger.info("使用说明:")
        logger.info("  1. 首先调用 POST /api/session/create 创建会话")
        logger.info("  2. 使用返回的 session_id 访问 /mcp/{session_id} 进行MCP通信")
        logger.info("  3. 每个会话拥有独立的模型存储和工作空间")
        logger.info("="*80)
        
        app = self.create_app()
        
        uvicorn.run(
            app=app,
            host=self.host,
            port=self.port,
            log_level="info",
            access_log=True
        )


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="多用户MCP服务器 - 每个用户独立的MCP实例",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  %(prog)s                                    # 默认配置（localhost:8080）
  %(prog)s --host 0.0.0.0                    # 绑定所有接口
  %(prog)s --port 9000                       # 自定义端口
  %(prog)s --timeout 7200                    # 自定义会话超时时间（2小时）

使用流程:
  1. 创建会话:
     curl -X POST http://localhost:8080/api/session/create
     
  2. 获取session_id后使用MCP端点:
     http://localhost:8080/mcp/{session_id}
     
  3. 查看会话信息:
     curl http://localhost:8080/api/session/{session_id}/info
     
  4. 删除会话:
     curl -X DELETE http://localhost:8080/api/session/{session_id}/delete

特性:
  - 每个用户会话完全隔离
  - 自动会话清理机制
  - 并发用户支持
  - 独立的模型存储空间
        """
    )
    
    parser.add_argument(
        "--host",
        default="localhost",
        help="绑定主机地址（默认: localhost）"
    )
    
    parser.add_argument(
        "--port",
        type=int,
        default=MCP_PORT,
        help=f"端口号（默认: {MCP_PORT}）"
    )
    
    parser.add_argument(
        "--timeout",
        type=int,
        default=3600,
        help="会话超时时间，单位秒（默认: 3600 = 1小时）"
    )
    
    parser.add_argument(
        "--debug",
        action="store_true",
        help="启用调试模式"
    )
    
    args = parser.parse_args()
    
    # 设置日志级别
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.info("调试模式已启用")
    
    try:
        # 创建并启动服务器
        server = MultiUserMCPServer(
            port=args.port, 
            host=args.host, 
            session_timeout=args.timeout
        )
        server.start()
        
    except KeyboardInterrupt:
        logger.info("\n服务器已停止")
    except Exception as e:
        logger.error(f"服务器启动失败: {e}")
        if args.debug:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()