#!/usr/bin/env python3
"""
上下文隔离的MCP服务器 - 更轻量级的多用户解决方案

这个方案不需要为每个用户创建完全独立的MCP实例，
而是在原有架构基础上增加用户上下文管理：

1. 保持单一MCP实例（支持原生并发）
2. 通过用户标识动态创建独立的工作空间
3. 在每个工具调用中注入用户上下文
4. 动态管理用户相关的引擎实例

优势：
- 更少的资源消耗
- 保持原有API兼容性  
- 利用HTTP传输的原生并发能力
- 更简单的实现和维护
"""

import logging
from pathlib import Path
import sys
import uuid
import time
import asyncio
import threading
from typing import Dict, Any, Optional

# 添加项目路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

# FastMCP相关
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


class UserContextManager:
    """用户上下文管理器 - 轻量级的用户隔离"""
    
    def __init__(self, base_models_dir: str = "trained_models", session_timeout: int = 3600):
        self.base_models_dir = Path(base_models_dir)
        self.session_timeout = session_timeout
        self.user_engines: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.RLock()
        
        # 启动清理线程
        self._cleanup_thread = threading.Thread(target=self._cleanup_expired_users, daemon=True)
        self._cleanup_thread.start()
        
        logger.info("用户上下文管理器初始化完成")
    
    def _get_user_dir(self, user_id: str) -> Path:
        """获取用户专属目录"""
        user_dir = self.base_models_dir / f"user_{user_id}"
        user_dir.mkdir(parents=True, exist_ok=True)
        return user_dir
    
    def get_user_engines(self, user_id: str) -> Dict[str, Any]:
        """获取或创建用户专属的引擎实例"""
        with self._lock:
            if user_id not in self.user_engines:
                user_dir = self._get_user_dir(user_id)
                user_dir_str = str(user_dir)
                
                # 为该用户创建独立的引擎实例
                self.user_engines[user_id] = {
                    'training_engine': TrainingEngine(user_dir_str),
                    'prediction_engine': PredictionEngine(user_dir_str),
                    'model_manager': ModelManager(user_dir_str),
                    'active_learning_engine': ActiveLearningEngine(user_dir_str),
                    'seed_selector': SeedSelector(user_dir_str),
                    'last_accessed': time.time(),
                    'user_dir': user_dir
                }
                logger.info(f"为用户 {user_id[:8]} 创建独立引擎实例")
            else:
                # 更新最后访问时间
                self.user_engines[user_id]['last_accessed'] = time.time()
            
            return self.user_engines[user_id]
    
    def cleanup_user(self, user_id: str) -> bool:
        """清理指定用户的资源"""
        with self._lock:
            if user_id in self.user_engines:
                user_info = self.user_engines.pop(user_id)
                logger.info(f"清理用户资源: {user_id[:8]}")
                return True
            return False
    
    def _cleanup_expired_users(self):
        """清理过期用户的后台线程"""
        while True:
            try:
                time.sleep(300)  # 每5分钟检查一次
                
                with self._lock:
                    current_time = time.time()
                    expired_users = [
                        user_id for user_id, engines in self.user_engines.items()
                        if (current_time - engines['last_accessed']) > self.session_timeout
                    ]
                    
                    for user_id in expired_users:
                        self.cleanup_user(user_id)
                    
                    if expired_users:
                        logger.info(f"清理了 {len(expired_users)} 个过期用户")
                        
            except Exception as e:
                logger.error(f"清理过期用户时发生错误: {e}")
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        with self._lock:
            return {
                'active_users': len(self.user_engines),
                'total_cleanup_sessions': 0,  # 可以添加计数器
                'session_timeout': self.session_timeout
            }


# 创建全局用户上下文管理器
user_context = UserContextManager()

# 创建FastMCP实例
mcp = FastMCP(
    name="BO-MCP-Tool-Context-Isolated",
    instructions="""
    This is a Context-Isolated Bayesian Optimization MCP Tool.
    
    This server supports multiple concurrent users through user context isolation.
    Each user gets their own workspace and model storage, but shares the same MCP instance.
    
    Usage: Include 'user_id' parameter in all tool calls to ensure proper isolation.
    If no user_id is provided, a temporary user context will be created.
    
    Available tools (all require user_id parameter):
    1. train_gp_model - Train a Gaussian Process regression model
    2. active_learning_evaluation - Active Learning Evaluation  
    3. select_initial_seeds - Select initial seeds from candidate space
    4. predict_from_file - Batch prediction from data file
    5. predict_from_values - Real-time prediction from feature values
    6. list_models - List user's trained models
    7. get_model_info - Get detailed model information
    8. delete_model - Delete user's trained model
    9. get_user_info - Get user context information
    """
)


def _extract_user_id(kwargs: dict) -> str:
    """从参数中提取或生成用户ID"""
    user_id = kwargs.get('user_id')
    if not user_id:
        # 如果没有提供user_id，生成一个临时ID
        user_id = f"temp_{str(uuid.uuid4())[:8]}"
        logger.warning(f"未提供user_id，使用临时ID: {user_id}")
    return user_id


@mcp.tool()
async def train_gp_model(
    data_source: str,
    target_dimension: int = 1,
    validate_data: bool = True,
    save_model: bool = True,
    scaling_method: str = "standard",
    user_id: Optional[str] = None  # 新增用户ID参数
) -> Dict[str, Any]:
    """Train a Gaussian-Process regression model with user context isolation."""
    try:
        # 提取用户ID并获取用户专属引擎
        actual_user_id = user_id or f"temp_{str(uuid.uuid4())[:8]}"
        user_engines = user_context.get_user_engines(actual_user_id)
        
        logger.info(f"[{actual_user_id[:8]}] Training GP model from: {data_source}")
        
        # 使用用户专属的训练引擎
        result = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: user_engines['training_engine'].train_gp_model(
                data_source=data_source,
                target_dimension=target_dimension,
                validate_data=validate_data,
                save_model=save_model,
                scaling_method=scaling_method,
            )
        )
        
        # 在结果中包含用户信息
        result['user_id'] = actual_user_id
        result['user_workspace'] = str(user_engines['user_dir'])
        
        logger.info(f"[{actual_user_id[:8]}] GP model training completed")
        return result
        
    except Exception as e:
        error_msg = f"GP training failed: {str(e)}"
        logger.error(f"[{actual_user_id[:8]}] {error_msg}")
        return {"error": error_msg, "user_id": actual_user_id}


@mcp.tool() 
async def list_models(user_id: Optional[str] = None) -> Dict[str, Any]:
    """List user's trained models with context isolation."""
    try:
        actual_user_id = user_id or f"temp_{str(uuid.uuid4())[:8]}"
        user_engines = user_context.get_user_engines(actual_user_id)
        
        logger.info(f"[{actual_user_id[:8]}] Listing models")
        
        models = await asyncio.get_event_loop().run_in_executor(
            None, user_engines['model_manager'].list_models
        )
        
        return {
            "models": models or [],
            "user_id": actual_user_id,
            "models_count": len(models or []),
            "user_workspace": str(user_engines['user_dir'])
        }
        
    except Exception as e:
        error_msg = f"Failed to list models: {str(e)}"
        logger.error(f"[{actual_user_id[:8]}] {error_msg}")
        return {"error": error_msg, "user_id": actual_user_id}


@mcp.tool()
async def get_user_info(user_id: Optional[str] = None) -> Dict[str, Any]:
    """Get user context information and statistics."""
    try:
        actual_user_id = user_id or f"temp_{str(uuid.uuid4())[:8]}"
        user_engines = user_context.get_user_engines(actual_user_id)
        
        # 获取用户模型统计
        models = user_engines['model_manager'].list_models() or []
        
        return {
            "user_id": actual_user_id,
            "user_workspace": str(user_engines['user_dir']),
            "models_count": len(models),
            "last_accessed": user_engines['last_accessed'],
            "workspace_exists": user_engines['user_dir'].exists(),
            "server_stats": user_context.get_stats()
        }
        
    except Exception as e:
        error_msg = f"Failed to get user info: {str(e)}"
        logger.error(error_msg)
        return {"error": error_msg}


@mcp.tool()
async def predict_from_values(
    model_id: str,
    feature_values,
    feature_names: Optional[list] = None,
    include_confidence: bool = True,
    save_intermediate_files: bool = True,
    generate_report: bool = True,
    output_path: Optional[str] = None,
    user_id: Optional[str] = None
) -> Dict[str, Any]:
    """Make real-time predictions with user context isolation."""
    try:
        actual_user_id = user_id or f"temp_{str(uuid.uuid4())[:8]}"
        user_engines = user_context.get_user_engines(actual_user_id)
        
        logger.info(f"[{actual_user_id[:8]}] Real-time prediction with model {model_id}")
        
        result = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: user_engines['prediction_engine'].predict_from_values(
                model_id=model_id,
                feature_values=feature_values,
                feature_names=feature_names,
                include_confidence=include_confidence,
                save_intermediate_files=save_intermediate_files,
                generate_report=generate_report,
                output_path=output_path
            )
        )
        
        result['user_id'] = actual_user_id
        logger.info(f"[{actual_user_id[:8]}] Real-time prediction completed")
        return result
        
    except Exception as e:
        error_msg = f"Real-time prediction failed: {str(e)}"
        logger.error(f"[{actual_user_id[:8]}] {error_msg}")
        return {"error": error_msg, "user_id": actual_user_id}


# 为其他工具函数也添加类似的用户上下文支持...
# (这里为了简洁只展示几个关键函数)


class ContextIsolatedServer:
    """上下文隔离的MCP服务器"""
    
    def __init__(self, port: int = MCP_PORT, host: str = "0.0.0.0"):
        self.port = port
        self.host = host
    
    def create_app(self):
        """创建Starlette应用"""
        # 直接使用FastMCP的streamable-http应用
        # 不需要复杂的会话管理，因为用户上下文是通过参数传递的
        app = create_streamable_http_app(
            server=mcp,
            streamable_http_path="/",
            debug=False
        )
        return app
    
    def start(self):
        """启动服务器"""
        logger.info("="*60)
        logger.info("启动上下文隔离MCP服务器...")
        logger.info(f"服务地址: http://{self.host}:{self.port}")
        logger.info(f"传输协议: Streamable HTTP (原生并发支持)")
        logger.info("")
        logger.info("使用说明:")
        logger.info("  1. 所有工具调用都需要包含 'user_id' 参数")
        logger.info("  2. 相同 user_id 的调用共享同一工作空间")
        logger.info("  3. 不同 user_id 完全隔离")
        logger.info("  4. 支持原生HTTP并发，无需额外会话管理")
        logger.info("")
        logger.info("示例调用:")
        logger.info('  {"method": "train_gp_model", "params": {')
        logger.info('    "data_source": "data.csv",')
        logger.info('    "user_id": "user123"')
        logger.info('  }}')
        logger.info("="*60)
        
        app = self.create_app()
        
        import uvicorn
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
        description="上下文隔离MCP服务器 - 轻量级多用户支持",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
特点:
  - 利用Streamable HTTP的原生并发能力
  - 通过user_id参数实现用户隔离
  - 动态创建和管理用户工作空间
  - 无需复杂的会话管理
  - 保持原有API兼容性
  
使用方式:
  - 在所有MCP工具调用中包含 'user_id' 参数
  - 相同user_id的调用共享工作空间
  - 不同user_id完全隔离
        """
    )
    
    parser.add_argument("--host", default="localhost", help="绑定主机地址")
    parser.add_argument("--port", type=int, default=MCP_PORT, help="端口号")
    parser.add_argument("--debug", action="store_true", help="启用调试模式")
    
    args = parser.parse_args()
    
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
    
    try:
        server = ContextIsolatedServer(port=args.port, host=args.host)
        server.start()
    except KeyboardInterrupt:
        logger.info("\n服务器已停止")
    except Exception as e:
        logger.error(f"服务器启动失败: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()