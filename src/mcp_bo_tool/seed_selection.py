"""
Seed selection module

This module implements the function of selecting initial data seeds from a large candidate space for Bayesian optimization:
1. Use K-means clustering to group the candidate space
2. Determine the optimal number of clusters through the elbow method
3. Select representative seed points from each cluster

Main classes:
- SeedSelector: The main implementation class for seed selection
"""

from copyreg import add_extension
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Optional, Union, Tuple
import json
from datetime import datetime
import uuid
import zipfile
import os
from .config import BASE_URL,get_static_url,get_download_url
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SeedSelector:
    """
    Seed selector, used to select initial data seeds from a large candidate space for Bayesian optimization
    """
    
    def __init__(self, output_dir: str = "trained_models"):
        """
        Initialize the seed selector
        
        Args:
            output_dir: Output directory
        """
        self.output_dir = Path(output_dir)
        self.scaler = None
        self.optimal_k = None
        self.kmeans_model = None
        
    def load_candidate_space(
        self, 
        candidate_space: Union[str, List[List[float]], pd.DataFrame],
        feature_names: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Load candidate space data
        
        Args:
            candidate_space: Candidate space data, can be a file path, a 2D list, or a DataFrame
            feature_names: List of feature names
            
        Returns:
            DataFrame of the candidate space
        """
        if isinstance(candidate_space, str):
            # 从文件加载
            if candidate_space.endswith('.csv'):
                df = pd.read_csv(candidate_space)
            elif candidate_space.endswith(('.xlsx', '.xls')):
                df = pd.read_excel(candidate_space)
            else:
                raise ValueError(f"Unsupported file format: {candidate_space}")
                
        elif isinstance(candidate_space, list):
            # 从列表创建DataFrame
            df = pd.DataFrame(candidate_space, columns=feature_names)
            
        elif isinstance(candidate_space, pd.DataFrame):
            df = candidate_space.copy()
            
        else:
            raise ValueError("Unsupported candidate space data format")
            
        logger.info(f"Loaded candidate space data: {df.shape[0]} candidate points, {df.shape[1]} features")
        return df
        
    def determine_optimal_k(
        self, 
        data: np.ndarray, 
        k_range: Tuple[int, int] = (2, 15),
        method: str = "elbow"
    ) -> Tuple[int, Dict[str, Any]]:
        """
        Determine the optimal number of clusters through the elbow method or silhouette method
        
        Args:
            data: Standardized data
            k_range: K value search range (min_k, max_k)
            method: Method for determining the optimal K ("elbow" or "silhouette")
            
        Returns:
            Tuple of (optimal K value, clustering analysis data)
        """
        min_k, max_k = k_range
        max_k = min(max_k, len(data) - 1)  # 确保K不超过数据点数量
        
        if max_k <= min_k:
            logger.warning(f"Too few data points, cannot perform effective clustering. Using default K={min_k}")
            return min_k, {"k_values": [min_k], "sse_values": [0], "method": method}
            
        k_values = list(range(min_k, max_k + 1))
        sse_values = []
        
        # Calculate SSE for all K values (needed for both methods)
        for k in k_values:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(data)
            sse_values.append(kmeans.inertia_)
        
        if method == "elbow":
            # 计算手肘点
            optimal_k = self._find_elbow_point(k_values, sse_values)
            analysis_data = {
                "k_values": k_values,
                "sse_values": sse_values,
                "method": method,
                "optimal_k": optimal_k
            }
            
        elif method == "silhouette":
            silhouette_scores = []
            for k in k_values:
                if k >= len(data):  # 确保K不超过数据点数量
                    break
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                cluster_labels = kmeans.fit_predict(data)
                silhouette_avg = silhouette_score(data, cluster_labels)
                silhouette_scores.append(silhouette_avg)
            
            # 选择轮廓系数最高的K
            if silhouette_scores:
                optimal_k = k_values[np.argmax(silhouette_scores)]
            else:
                optimal_k = min_k
                
            analysis_data = {
                "k_values": k_values[:len(silhouette_scores)],
                "sse_values": sse_values[:len(silhouette_scores)],
                "silhouette_scores": silhouette_scores,
                "method": method,
                "optimal_k": optimal_k
            }
            
        else:
            raise ValueError(f"Unsupported method: {method}")
            
        logger.info(f"Determined optimal number of clusters: K={optimal_k}")
        return optimal_k, analysis_data
        
    def _find_elbow_point(self, k_values: range, inertias: List[float]) -> int:
        """
        Find the optimal K value using the elbow method
        
        Args:
            k_values: List of K values
            inertias: List of inertia values
            
        Returns:
            The optimal K value
        """
        # 计算每个点到第一个和最后一个点连线的距离
        k_array = np.array(list(k_values))
        inertia_array = np.array(inertias)
        
        # 标准化数据以便计算距离
        k_norm = (k_array - k_array[0]) / (k_array[-1] - k_array[0])
        inertia_norm = (inertia_array - inertia_array[-1]) / (inertia_array[0] - inertia_array[-1])
        
        # 计算每个点到连线的距离
        distances = []
        for i in range(len(k_norm)):
            # 点到直线的距离公式
            distance = abs(k_norm[i] + inertia_norm[i] - 1) / np.sqrt(2)
            distances.append(distance)
        
        # 找到距离最大的点
        elbow_index = np.argmax(distances)
        optimal_k = k_values[elbow_index]
        
        return optimal_k
        
    def perform_clustering(
        self, 
        data: np.ndarray, 
        k: int
    ) -> Tuple[np.ndarray, KMeans]:
        """
        Perform K-means clustering
        
        Args:
            data: Standardized data
            k: Number of clusters
            
        Returns:
            Cluster labels and cluster model
        """
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(data)
        
        logger.info(f"K-means clustering completed, {k} clusters")
        return cluster_labels, kmeans
        
    def select_representative_seeds(
        self, 
        original_data: pd.DataFrame,
        scaled_data: np.ndarray,
        cluster_labels: np.ndarray,
        kmeans_model: KMeans,
        selection_method: str = "closest_to_centroid"
    ) -> Tuple[pd.DataFrame, List[int]]:
        """
        Select representative seed points from each cluster
        
        Args:
            original_data: Original data DataFrame
            scaled_data: Standardized data
            cluster_labels: Cluster labels
            kmeans_model: Trained K-means model
            selection_method: Selection method ("closest_to_centroid", "random", "farthest_from_centroid")
            
        Returns:
            Selected seed points DataFrame
        """
        seeds = []
        seed_indices = []
        
        n_clusters = len(np.unique(cluster_labels))
        
        for cluster_id in range(n_clusters):
            cluster_mask = cluster_labels == cluster_id
            cluster_data = scaled_data[cluster_mask]
            cluster_original_data = original_data[cluster_mask].reset_index(drop=True)
            cluster_indices = np.where(cluster_mask)[0]
            
            if len(cluster_data) == 0:
                continue
                
            centroid = kmeans_model.cluster_centers_[cluster_id]
            
            if selection_method == "closest_to_centroid":
                # 选择距离质心最近的点
                distances = np.linalg.norm(cluster_data - centroid, axis=1)
                selected_idx = np.argmin(distances)
                
            elif selection_method == "farthest_from_centroid":
                # 选择距离质心最远的点
                distances = np.linalg.norm(cluster_data - centroid, axis=1)
                selected_idx = np.argmax(distances)
                
            elif selection_method == "random":
                # 随机选择一个点
                selected_idx = np.random.randint(0, len(cluster_data))
                
            else:
                raise ValueError(f"不支持的选择方法: {selection_method}")
            
            selected_seed = cluster_original_data.iloc[selected_idx].copy()
            selected_seed['cluster_id'] = cluster_id
            selected_seed['distance_to_centroid'] = np.linalg.norm(
                cluster_data[selected_idx] - centroid
            )
            
            seeds.append(selected_seed)
            seed_indices.append(cluster_indices[selected_idx])
            
        seeds_df = pd.DataFrame(seeds).reset_index(drop=True)
        
        logger.info(f"Selected {len(seeds_df)} seed points from {n_clusters} clusters")
        return seeds_df, seed_indices
        
    def visualize_clustering_results(
        self, 
        data: np.ndarray, 
        cluster_labels: np.ndarray,
        seed_indices: List[int],
        output_path: Path,
        feature_names: Optional[List[str]] = None
    ):
        """
        Visualize clustering results
        
        Args:
            data: Original data
            cluster_labels: Cluster labels
            seed_indices: Seed point indices
            output_path: Output path
            feature_names: Feature names
        """
        try:
            # 如果特征数量 > 2，使用PCA降维进行可视化
            if data.shape[1] > 2:
                from sklearn.decomposition import PCA
                pca = PCA(n_components=2)
                data_2d = pca.fit_transform(data)
                explained_variance = pca.explained_variance_ratio_
                xlabel = f'PC1 ({explained_variance[0]:.2%} variance)'
                ylabel = f'PC2 ({explained_variance[1]:.2%} variance)'
            else:
                data_2d = data
                xlabel = feature_names[0] if feature_names else 'Feature 1'
                ylabel = feature_names[1] if feature_names else 'Feature 2'
            
            plt.figure(figsize=(12, 8))
            
            # 绘制所有点
            scatter = plt.scatter(
                data_2d[:, 0], 
                data_2d[:, 1], 
                c=cluster_labels, 
                cmap='tab10', 
                alpha=0.6,
                s=50
            )
            
            # 高亮种子点
            seed_data_2d = data_2d[seed_indices]
            plt.scatter(
                seed_data_2d[:, 0], 
                seed_data_2d[:, 1], 
                c='red', 
                marker='*', 
                s=200, 
                edgecolors='black',
                linewidth=2,
                label='Selected Seeds'
            )
            
            plt.xlabel(xlabel)
            plt.ylabel(ylabel)
            plt.title('K-means clustering results and selected seed points')
            plt.colorbar(scatter, label='Cluster')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"Clustering results visualization saved to: {output_path}")
            
        except Exception as e:
            logger.warning(f"Failed to visualize clustering results: {str(e)}")
    
    def generate_sse_plot(
        self,
        clustering_analysis: Dict[str, Any],
        output_path: Path
    ):
        """
        Generate SSE plot showing the relationship between number of clusters and SSE
        
        Args:
            clustering_analysis: Analysis data from determine_optimal_k
            output_path: Output path for the plot
        """
        try:
            plt.figure(figsize=(10, 6))
            
            k_values = clustering_analysis["k_values"]
            sse_values = clustering_analysis["sse_values"]
            optimal_k = clustering_analysis["optimal_k"]
            
            # Plot SSE values
            plt.plot(k_values, sse_values, 'bo-', linewidth=2, markersize=8, label='SSE')
            
            # Highlight the optimal K
            optimal_idx = k_values.index(optimal_k) if optimal_k in k_values else 0
            plt.plot(optimal_k, sse_values[optimal_idx], 'ro', markersize=12, 
                    label=f'Optimal K = {optimal_k}')
            
            plt.xlabel('Number of Clusters (K)')
            plt.ylabel('Sum of Squared Errors (SSE)')
            plt.title('Elbow Method for Optimal Number of Clusters')
            plt.grid(True, alpha=0.3)
            plt.legend()
            
            # Add annotations
            for i, (k, sse) in enumerate(zip(k_values, sse_values)):
                if i % 2 == 0 or k == optimal_k:  # Show every other point or optimal point
                    plt.annotate(f'({k}, {sse:.0f})', 
                               (k, sse), 
                               textcoords="offset points", 
                               xytext=(0,10), 
                               ha='center',
                               fontsize=9)
            
            plt.tight_layout()
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"SSE plot saved to: {output_path}")
            
        except Exception as e:
            logger.warning(f"Failed to generate SSE plot: {str(e)}")
            
    def generate_html_report(
        self,
        candidate_df: pd.DataFrame,
        seeds_df: pd.DataFrame,
        cluster_labels: np.ndarray,
        clustering_analysis: Dict[str, Any],
        output_path: Path,
        sse_plot_path: Optional[Path] = None,
        clustering_viz_path: Optional[Path] = None
    ):
        """
        Generate a comprehensive HTML report for seed selection results
        
        Args:
            candidate_df: Original candidate space DataFrame
            seeds_df: Selected seeds DataFrame
            cluster_labels: Cluster labels for all candidates
            clustering_analysis: Analysis data from determine_optimal_k
            output_path: Output path for the HTML report
            sse_plot_path: Path to SSE plot image (optional)
            clustering_viz_path: Path to clustering visualization image (optional)
        """
        try:
            # Calculate statistics
            n_candidates = len(candidate_df)
            n_features = len(candidate_df.columns)
            n_clusters = clustering_analysis["optimal_k"]
            n_seeds = len(seeds_df)
            
            # Feature statistics
            feature_stats = candidate_df.describe()
            
            # Cluster distribution
            unique_clusters, cluster_counts = np.unique(cluster_labels, return_counts=True)
            cluster_distribution = dict(zip(unique_clusters, cluster_counts))
            
            # HTML template
            html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Seed Selection Report</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 40px;
            background-color: #f5f5f5;
            color: #333;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 0 20px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #2c3e50;
            text-align: center;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #34495e;
            border-left: 4px solid #3498db;
            padding-left: 10px;
            margin-top: 30px;
        }}
        h3 {{
            color: #5a6c7d;
            margin-top: 20px;
        }}
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }}
        .stat-card {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 8px;
            text-align: center;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }}
        .stat-value {{
            font-size: 2em;
            font-weight: bold;
            margin-bottom: 5px;
        }}
        .stat-label {{
            font-size: 0.9em;
            opacity: 0.9;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
            background-color: white;
        }}
        th, td {{
            border: 1px solid #ddd;
            padding: 12px;
            text-align: left;
        }}
        th {{
            background-color: #3498db;
            color: white;
            font-weight: bold;
        }}
        tr:nth-child(even) {{
            background-color: #f2f2f2;
        }}
        tr:hover {{
            background-color: #e8f4f8;
        }}
        .image-container {{
            text-align: center;
            margin: 30px 0;
        }}
        .image-container img {{
            max-width: 100%;
            height: auto;
            border: 1px solid #ddd;
            border-radius: 8px;
            box-shadow: 0 4px 8px rgba(0,0,0,0.1);
        }}
        .method-info {{
            background-color: #e8f6ff;
            border: 1px solid #b8daff;
            border-radius: 5px;
            padding: 15px;
            margin: 15px 0;
        }}
        .cluster-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
            gap: 10px;
            margin: 20px 0;
        }}
        .cluster-card {{
            background-color: #f8f9fa;
            border: 1px solid #dee2e6;
            border-radius: 5px;
            padding: 10px;
            text-align: center;
        }}
        .seed-table {{
            font-size: 0.9em;
        }}
        .timestamp {{
            color: #666;
            font-style: italic;
            text-align: center;
            margin-top: 30px;
            padding-top: 20px;
            border-top: 1px solid #eee;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🎯 Seed Selection Analysis Report</h1>
        
        <h2>📊 Overview</h2>
        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-value">{n_candidates:,}</div>
                <div class="stat-label">Total Candidates</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{n_features}</div>
                <div class="stat-label">Features</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{n_clusters}</div>
                <div class="stat-label">Optimal Clusters</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{n_seeds}</div>
                <div class="stat-label">Selected Seeds</div>
            </div>
        </div>
        
        <div class="method-info">
            <strong>Clustering Method:</strong> {clustering_analysis['method'].title()} Method<br>
            <strong>K Range Searched:</strong> {clustering_analysis['k_values'][0]} - {clustering_analysis['k_values'][-1]}<br>
            <strong>Optimal K Found:</strong> {clustering_analysis['optimal_k']}
        </div>
"""
            
            # Add SSE plot if available
            if sse_plot_path and sse_plot_path.exists():
                html_content += f"""
        <h2>📈 SSE Analysis</h2>
        <div class="image-container">
            <img src="{sse_plot_path.name}" alt="SSE Plot" />
            <p><em>Sum of Squared Errors (SSE) vs Number of Clusters</em></p>
        </div>
"""
            
            # Add clustering visualization if available
            if clustering_viz_path and clustering_viz_path.exists():
                html_content += f"""
        <h2>🎨 Clustering Visualization</h2>
        <div class="image-container">
            <img src="{clustering_viz_path.name}" alt="Clustering Visualization" />
            <p><em>Candidate space clustering with selected seed points highlighted</em></p>
        </div>
"""
            
            # Cluster distribution
            html_content += f"""
        <h2>📊 Cluster Distribution</h2>
        <div class="cluster-grid">
"""
            for cluster_id, count in cluster_distribution.items():
                percentage = (count / n_candidates) * 100
                html_content += f"""
            <div class="cluster-card">
                <strong>Cluster {int(cluster_id)}</strong><br>
                {count} points<br>
                <small>({percentage:.1f}%)</small>
            </div>
"""
            html_content += """
        </div>
"""
            
            # Feature statistics
            html_content += """
        <h2>📋 Feature Statistics</h2>
        <table>
            <thead>
                <tr>
                    <th>Feature</th>
                    <th>Mean</th>
                    <th>Std</th>
                    <th>Min</th>
                    <th>25%</th>
                    <th>50%</th>
                    <th>75%</th>
                    <th>Max</th>
                </tr>
            </thead>
            <tbody>
"""
            
            for feature in feature_stats.columns:
                stats = feature_stats[feature]
                html_content += f"""
                <tr>
                    <td><strong>{feature}</strong></td>
                    <td>{stats['mean']:.2f}</td>
                    <td>{stats['std']:.2f}</td>
                    <td>{stats['min']:.2f}</td>
                    <td>{stats['25%']:.2f}</td>
                    <td>{stats['50%']:.2f}</td>
                    <td>{stats['75%']:.2f}</td>
                    <td>{stats['max']:.2f}</td>
                </tr>
"""
            
            html_content += """
            </tbody>
        </table>
"""
            
            # Selected seeds
            html_content += """
        <h2>🌱 Selected Seed Points</h2>
        <table class="seed-table">
            <thead>
                <tr>
"""
            
            # Add headers for features
            for col in candidate_df.columns:
                html_content += f"<th>{col}</th>"
            html_content += "<th>Cluster</th><th>Distance to Centroid</th>"
            
            html_content += """
                </tr>
            </thead>
            <tbody>
"""
            
            # Add seed data
            for _, seed in seeds_df.iterrows():
                html_content += "<tr>"
                for col in candidate_df.columns:
                    if col in seed:
                        html_content += f"<td>{seed[col]:.3f}</td>"
                    else:
                        html_content += "<td>-</td>"
                
                # Add cluster and distance info if available
                cluster_id = seed.get('cluster_id', '-')
                distance = seed.get('distance_to_centroid', '-')
                html_content += f"<td>{cluster_id}</td>"
                if distance != '-' and isinstance(distance, (int, float)):
                    html_content += f"<td>{distance:.4f}</td>"
                else:
                    html_content += "<td>-</td>"
                html_content += "</tr>"
            
            html_content += """
            </tbody>
        </table>
"""
            
            # Add timestamp
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            html_content += f"""
        <div class="timestamp">
            Report generated on {timestamp}
        </div>
    </div>
</body>
</html>
"""
            
            # Save HTML file
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(html_content)
            
            logger.info(f"HTML report saved to: {output_path}")
            
        except Exception as e:
            logger.warning(f"Failed to generate HTML report: {str(e)}")
            import traceback
            logger.warning(traceback.format_exc())
            
    def _create_results_archive(self, results_directory: Path, session_id: str) -> Dict[str, Any]:
        """
        Create a ZIP archive of the complete seed selection results directory.
        
        Args:
            results_directory: Path to the results directory to archive
            session_id: Session identifier for naming the archive
            
        Returns:
            Dictionary with archive information
        """
        try:
            # Create archives directory in the parent of results directory
            archives_dir = results_directory.parent / "archives"
            archives_dir.mkdir(exist_ok=True)
            
            # Create ZIP file path with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            zip_filename = f"seed_selection_{session_id}_{timestamp}.zip"
            zip_path = archives_dir / zip_filename
            
            # Create ZIP archive
            with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                # Walk through all files in the results directory
                for root, dirs, files in os.walk(results_directory):
                    for file in files:
                        file_path = Path(root) / file
                        # Calculate relative path from results directory
                        arcname = file_path.relative_to(results_directory)
                        zipf.write(file_path, arcname)
                        
            # Calculate file size
            file_size = zip_path.stat().st_size
            file_size_mb = file_size / (1024 * 1024)
            
            logger.info(f"Seed selection results archive created: {zip_path} ({file_size_mb:.2f} MB)")
            
            # Calculate relative path for download URLs
            try:
                # Get relative path from the models/output base directory
                relative_path = zip_path.relative_to(self.output_dir.parent if self.output_dir.parent.name != 'trained_models' else self.output_dir)
            except ValueError:
                # Fallback to just the filename if relative path calculation fails
                relative_path = Path(zip_filename)
            
            archive_info = {
                'archive_path': str(zip_path),
                'archive_filename': zip_filename,
                'archive_size_bytes': file_size,
                'archive_size_mb': round(file_size_mb, 2),
                'created_at': datetime.now().isoformat(),
                'session_id': session_id,
                'download_url_by_session': f"/download/seed_selection/{session_id}",
                'download_url_by_path': f"/download/file/{relative_path.as_posix()}",
                'relative_path': str(relative_path.as_posix())
            }
            
            logger.info(f"Archive information prepared for session {session_id}")
            
            return archive_info
            
        except Exception as e:
            logger.error(f"Failed to create seed selection results archive: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return {
                'error': f"Failed to create archive: {str(e)}",
                'archive_path': None
            }
            
    def select_seeds(
        self,
        candidate_space: Union[str, List[List[float]], pd.DataFrame],
        feature_names: Optional[List[str]] = None,
        k_range: Tuple[int, int] = (2, 15),
        optimization_method: str = "elbow",
        scaling_method: str = "standard",
        selection_method: str = "closest_to_centroid",
        save_results: bool = True,
        output_dir: Optional[str] = None,
        generate_visualization: bool = True
    ) -> Dict[str, Any]:
        """
        Main method for selecting seeds from the candidate space
        
        Args:
            candidate_space: Candidate space data
            feature_names: List of feature names
            k_range: K value search range
            optimization_method: Method for determining the optimal K ("elbow" or "silhouette")
            scaling_method: Data scaling method ("standard" or "minmax")
            selection_method: Seed selection method
            save_results: Whether to save results
            output_dir: Custom output directory
            generate_visualization: Whether to generate visualization charts
            
        Returns:
            A dictionary containing selected seed points and analysis results
        """
        try:
            # 1. 加载数据
            candidate_df = self.load_candidate_space(candidate_space, feature_names)
            
            # 2. 数据预处理和标准化
            if scaling_method == "standard":
                self.scaler = StandardScaler()
            elif scaling_method == "minmax":
                self.scaler = MinMaxScaler()
            else:
                raise ValueError(f"Unsupported scaling method: {scaling_method}")
                
            scaled_data = self.scaler.fit_transform(candidate_df.values)
            
            # 3. 确定最优聚类数
            self.optimal_k, self.clustering_analysis = self.determine_optimal_k(
                scaled_data, 
                k_range=k_range, 
                method=optimization_method
            )
            
            # 4. 执行聚类
            cluster_labels, self.kmeans_model = self.perform_clustering(
                scaled_data, 
                self.optimal_k
            )
            
            # 5. 选择代表性种子点
            seeds_df, seed_indices = self.select_representative_seeds(
                candidate_df,
                scaled_data,
                cluster_labels,
                self.kmeans_model,
                selection_method=selection_method
            )
            
            # 7. 生成唯一ID和时间戳
            session_id = str(uuid.uuid4())
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            # 6. 准备输出目录
            if output_dir is None:
                output_dir = self.output_dir / "seed_selection" / session_id
            else:
                output_dir = Path(output_dir) / session_id
            output_dir.mkdir(parents=True, exist_ok=True)
            print(f"output_dir: {output_dir}")
            # 8. 保存结果
            results = {
                "session_id": session_id,
                "timestamp": timestamp,
                "optimal_k": self.optimal_k,
                "total_candidates": len(candidate_df),
                "selected_seeds_count": len(seeds_df),
                "seeds": seeds_df.to_dict('records'),
                "clustering_info": {
                    "k_range": k_range,
                    "optimization_method": optimization_method,
                    "scaling_method": scaling_method,
                    "selection_method": selection_method
                },
                "cluster_distribution": {
                    int(cluster_id): int(count) 
                    for cluster_id, count in zip(
                        *np.unique(cluster_labels, return_counts=True)
                    )
                }
            }
            
            if save_results:
                # 保存种子点CSV
                seeds_csv_path = output_dir / f"selected_seeds.csv"
                seeds_df_export = seeds_df.drop(['cluster_id', 'distance_to_centroid'], axis=1, errors='ignore')
                seeds_df_export.to_csv(seeds_csv_path, index=False)
                results["seeds_csv_path"] = str(seeds_csv_path)
                
                # 保存详细结果JSON
                results_json_path = output_dir / f"seed_selection_results.json"
                with open(results_json_path, 'w', encoding='utf-8') as f:
                    json.dump(results, f, ensure_ascii=False, indent=2)
                results["results_json_path"] = str(results_json_path)
                
                # 保存原始候选空间（带聚类标签）
                candidate_with_clusters = candidate_df.copy()
                candidate_with_clusters['cluster_id'] = cluster_labels
                candidate_with_clusters['is_seed'] = False
                candidate_with_clusters.loc[seed_indices, 'is_seed'] = True
                
                candidates_csv_path = output_dir / f"candidates_with_clusters.csv"
                candidate_with_clusters.to_csv(candidates_csv_path, index=False)
                results["candidates_with_clusters_path"] = str(candidates_csv_path)
                
            # 9. 生成可视化
            viz_path = None
            if generate_visualization:
                viz_path = output_dir / f"clustering_visualization.png"
                self.visualize_clustering_results(
                    candidate_df.values,
                    cluster_labels,
                    seed_indices,
                    viz_path,
                    feature_names=list(candidate_df.columns)
                )
                results["visualization_path"] = str(viz_path)
            
            # 10. 生成SSE图表
            sse_plot_path = None
            if generate_visualization:
                sse_plot_path = output_dir / f"sse_plot.png"
                self.generate_sse_plot(self.clustering_analysis, sse_plot_path)
                results["sse_plot_path"] = str(sse_plot_path)
            
            # 11. 生成HTML报告
            if save_results:
                html_report_path = output_dir / f"seed_selection_report.html"
                self.generate_html_report(
                    candidate_df,
                    seeds_df,
                    cluster_labels,
                    self.clustering_analysis,
                    html_report_path,
                    sse_plot_path=sse_plot_path,
                    clustering_viz_path=viz_path
                )
                html_relative_path = get_static_url(html_report_path)
                results["seed_selection_report_summary_html_path"] = f"{html_relative_path}"
            
            # 12. 创建结果归档文件
            if save_results:
                archive_info = self._create_results_archive(output_dir, session_id)
                archive_relative_path = get_download_url(archive_info['archive_path'])
                results["archive_details_zip_path"] = f"{archive_relative_path}"
                if "error" not in archive_info:
                    results["archive_path"] = archive_info["archive_path"]
                    results["download_url"] = archive_info["download_url_by_session"]
                    logger.info(f"Results archive created: {archive_info['archive_filename']} ({archive_info['archive_size_mb']} MB)")
                
            logger.info(f"种子选择完成，共选择了{len(seeds_df)}个种子点")
            return results
            
        except Exception as e:
            error_msg = f"种子选择失败: {str(e)}"
            logger.error(error_msg)
            import traceback
            logger.error(traceback.format_exc())
            return {"error": error_msg, "traceback": traceback.format_exc()} 