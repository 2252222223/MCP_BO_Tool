"""
Active Learning HTML Report Generator

This module provides HTML report generation functionality for active learning evaluation processes,
including candidate space statistics, acquisition function information, sampling strategies,
sorted tables, and knowledge-enhanced reasoning result visualization.

Features:
- Candidate space statistical analysis
- Acquisition function and sampling strategy display
- Sortable candidate material tables
- Knowledge-enhanced reasoning result display
- JSON data-based report generation
"""

import logging
from typing import Dict, Any, List, Optional
import json
from datetime import datetime
from pathlib import Path
import pandas as pd

logger = logging.getLogger(__name__)


class ActiveLearningReportGenerator:
    """
    Active Learning Evaluation Report Generator
    
    Generates detailed HTML reports from JSON data, including candidate space analysis,
    acquisition function information, sorted tables, and knowledge-enhanced reasoning results
    """
    
    def __init__(self, models_dir: str = "trained_models"):
        """
        Initialize report generator
        
        Args:
            models_dir: Model storage directory
        """
        self.models_dir = Path(models_dir)
        logger.info("Active learning report generator initialized")
    
    def generate_report(self, model_id: str, evaluation_id: str) -> str:
        """
        Generate HTML report for active learning evaluation
        
        Args:
            model_id: Model ID
            evaluation_id: Evaluation ID
            
        Returns:
            Path to generated HTML report file
        """
        try:
            # Load evaluation data
            evaluation_data = self._load_evaluation_data(model_id, evaluation_id)
            
            # Generate HTML report
            html_content = self._create_html_report(evaluation_data)
            
            # Save report file
            report_path = self._save_html_report(html_content, model_id, evaluation_id)
            
            logger.info(f"Active learning report generated: {report_path}")
            return str(report_path)
            
        except Exception as e:
            logger.error(f"Failed to generate active learning report: {e}")
            raise
    
    def _load_evaluation_data(self, model_id: str, evaluation_id: str) -> Dict[str, Any]:
        """
        Load evaluation data JSON file
        
        Args:
            model_id: Model ID
            evaluation_id: Evaluation ID
            
        Returns:
            Evaluation data dictionary
        """
        # Find evaluation data file
        evaluation_dir = self.models_dir / model_id / "active_learning"/ evaluation_id
        json_pattern = f"evaluation.json"
        
        json_files = list(evaluation_dir.glob(json_pattern))
        if not json_files:
            # Try to find latest evaluation file
            json_files = list(evaluation_dir.glob("evaluation_*.json"))
            if json_files:
                json_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
                logger.warning(f"Specified evaluation ID file not found, using latest evaluation file: {json_files[0]}")
            else:
                raise FileNotFoundError(f"Evaluation data file not found: {evaluation_dir}/{json_pattern}")
        
        json_file = json_files[0]
        logger.info(f"Loading evaluation data: {json_file}")
        
        with open(json_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def _create_html_report(self, data: Dict[str, Any]) -> str:
        """
        Create HTML report content
        
        Args:
            data: Evaluation data
            
        Returns:
            HTML content string
        """
        # Extract basic information
        evaluation_metadata = data.get("evaluation_metadata", {})
        model_info = data.get("model_information", {})
        acquisition_params = data.get("acquisition_function_parameters", {})
        ranked_candidates = data.get("ranked_candidates", [])
        
        # Check for knowledge-enhanced reasoning results
        llm_results = data.get("llm_ranked_candidates", [])
        
        html = self._get_html_header(data)
        html += self._create_summary_section(data, evaluation_metadata, model_info, acquisition_params)
        html += self._create_candidate_space_statistics(evaluation_metadata, ranked_candidates)
        html += self._create_acquisition_function_info(acquisition_params)
        html += self._create_sampling_strategy_info(data)
        html += self._create_candidates_table(ranked_candidates, limit=30)
        
        if llm_results:
            html += self._create_llm_results_section(ranked_candidates, llm_results)
        
        html += self._get_html_footer()
        
        return html
    
    def _get_html_header(self, data: Dict[str, Any]) -> str:
        """Get HTML header and styles"""
        model_id = data.get("model_id", "Unknown")
        evaluation_id = data.get("evaluation_id", "Unknown")
        timestamp = data.get("evaluation_metadata", {}).get("timestamp", "Unknown")
        
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Active Learning Evaluation Report - {model_id}</title>
    <style>
        {self._get_css_styles()}
    </style>
    <script>
        {self._get_javascript_functions()}
    </script>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🎯 Active Learning Evaluation Report</h1>
            <div class="header-info">
                <span><strong>Model ID:</strong> {model_id}</span>
                <span><strong>Evaluation ID:</strong> {evaluation_id}</span>
                <span><strong>Generated Time:</strong> {timestamp}</span>
            </div>
        </div>
"""
    
    def _get_css_styles(self) -> str:
        """获取CSS样式"""
        return """
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            color: #333;
            background-color: #f5f5f5;
        }
        
        .container {
            max-width: 1400px;
            margin: 0 auto;
            padding: 20px;
        }
        
        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin-bottom: 30px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }
        
        .header h1 {
            font-size: 2.5em;
            margin-bottom: 15px;
            text-align: center;
        }
        
        .header-info {
            display: flex;
            justify-content: space-around;
            flex-wrap: wrap;
            gap: 15px;
            font-size: 1.1em;
        }
        
        .section {
            background: white;
            margin-bottom: 30px;
            padding: 25px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        
        .section h2 {
            color: #4a5568;
            margin-bottom: 20px;
            padding-bottom: 10px;
            border-bottom: 2px solid #e2e8f0;
            font-size: 1.5em;
        }
        
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin-bottom: 20px;
        }
        
        .stat-card {
            background: #f8fafc;
            padding: 20px;
            border-radius: 8px;
            text-align: center;
            border-left: 4px solid #4299e1;
        }
        
        .stat-value {
            font-size: 2em;
            font-weight: bold;
            color: #2d3748;
            display: block;
        }
        
        .stat-label {
            color: #718096;
            font-size: 0.9em;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        
        .table-container {
            overflow-x: auto;
            margin-top: 20px;
        }
        
        table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 15px;
            background: white;
        }
        
        th, td {
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #e2e8f0;
        }
        
        th {
            background: #f7fafc;
            font-weight: 600;
            color: #4a5568;
            cursor: pointer;
            user-select: none;
            position: relative;
        }
        
        th:hover {
            background: #edf2f7;
        }
        
        th.sortable::after {
            content: " ↕";
            color: #a0aec0;
        }
        
        th.sort-asc::after {
            content: " ↑";
            color: #4299e1;
        }
        
        th.sort-desc::after {
            content: " ↓";
            color: #4299e1;
        }
        
        tr:nth-child(even) {
            background-color: #f8fafc;
        }
        
        tr:hover {
            background-color: #e6fffa;
        }
        
        .rank-badge {
            background: #4299e1;
            color: white;
            padding: 4px 8px;
            border-radius: 12px;
            font-size: 0.8em;
            font-weight: bold;
        }
        
        .llm-rank-badge {
            background: #ed8936;
            color: white;
            padding: 4px 8px;
            border-radius: 12px;
            font-size: 0.8em;
            font-weight: bold;
        }
        
        .confidence-high {
            color: #38a169;
            font-weight: bold;
        }
        
        .confidence-medium {
            color: #d69e2e;
            font-weight: bold;
        }
        
        .confidence-low {
            color: #e53e3e;
            font-weight: bold;
        }
        
        .feature-value {
            font-family: 'Courier New', monospace;
            background: #f7fafc;
            padding: 2px 6px;
            border-radius: 4px;
        }
        
        .acquisition-score {
            font-family: 'Courier New', monospace;
            font-weight: bold;
        }
        
        .info-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
        }
        
        .info-card {
            background: #f8fafc;
            padding: 20px;
            border-radius: 8px;
            border-left: 4px solid #4299e1;
        }
        
        .info-card h3 {
            color: #2d3748;
            margin-bottom: 10px;
        }
        
        .info-card ul {
            list-style: none;
            padding: 0;
        }
        
        .info-card li {
            padding: 5px 0;
            border-bottom: 1px solid #e2e8f0;
        }
        
        .info-card li:last-child {
            border-bottom: none;
        }
        
        .reasoning-text {
            background: #fffbeb;
            padding: 10px;
            border-radius: 6px;
            border-left: 3px solid #f6ad55;
            font-style: italic;
            color: #744210;
        }
        
        .toggle-button {
            background: #4299e1;
            color: white;
            border: none;
            padding: 8px 16px;
            border-radius: 6px;
            cursor: pointer;
            margin-bottom: 15px;
        }
        
        .toggle-button:hover {
            background: #3182ce;
        }
        
        .hidden {
            display: none;
        }
        
        @media (max-width: 768px) {
            .container {
                padding: 10px;
            }
            
            .header-info {
                flex-direction: column;
                text-align: center;
            }
            
            .stats-grid {
                grid-template-columns: 1fr;
            }
            
            table {
                font-size: 0.9em;
            }
            
            th, td {
                padding: 8px;
            }
        }
        """
    
    def _get_javascript_functions(self) -> str:
        """Get JavaScript functions"""
        return """
        function sortTable(tableId, columnIndex, dataType = 'string') {
            const table = document.getElementById(tableId);
            const tbody = table.querySelector('tbody');
            const rows = Array.from(tbody.querySelectorAll('tr'));
            const header = table.querySelector(`th:nth-child(${columnIndex + 1})`);
            
            // Get current sort state
            const currentSort = header.classList.contains('sort-asc') ? 'asc' : 
                               header.classList.contains('sort-desc') ? 'desc' : 'none';
            
            // Clear all sort markers
            table.querySelectorAll('th').forEach(th => {
                th.classList.remove('sort-asc', 'sort-desc');
            });
            
            // Determine new sort direction
            let newSort = 'asc';
            if (currentSort === 'asc') {
                newSort = 'desc';
            }
            
            // Apply new sort marker
            header.classList.add(newSort === 'asc' ? 'sort-asc' : 'sort-desc');
            
            // Sort rows
            rows.sort((a, b) => {
                let aVal = a.cells[columnIndex].textContent.trim();
                let bVal = b.cells[columnIndex].textContent.trim();
                
                if (dataType === 'number') {
                    aVal = parseFloat(aVal) || 0;
                    bVal = parseFloat(bVal) || 0;
                } else if (dataType === 'rank') {
                    // Handle rank badges
                    aVal = parseInt(aVal.replace(/[^0-9]/g, '')) || 999999;
                    bVal = parseInt(bVal.replace(/[^0-9]/g, '')) || 999999;
                }
                
                if (newSort === 'asc') {
                    return aVal > bVal ? 1 : aVal < bVal ? -1 : 0;
                } else {
                    return aVal < bVal ? 1 : aVal > bVal ? -1 : 0;
                }
            });
            
            // Re-insert sorted rows
            rows.forEach(row => tbody.appendChild(row));
        }
        
        function toggleSection(sectionId) {
            const section = document.getElementById(sectionId);
            const button = section.previousElementSibling;
            
            if (section.classList.contains('hidden')) {
                section.classList.remove('hidden');
                button.textContent = button.textContent.replace('Show', 'Hide');
            } else {
                section.classList.add('hidden');
                button.textContent = button.textContent.replace('Hide', 'Show');
            }
        }
        
        document.addEventListener('DOMContentLoaded', function() {
            // Add table sorting functionality
            document.querySelectorAll('th.sortable').forEach((header, index) => {
                header.addEventListener('click', function() {
                    const table = this.closest('table');
                    const tableId = table.id;
                    const dataType = this.getAttribute('data-type') || 'string';
                    sortTable(tableId, index, dataType);
                });
            });
        });
        """
    
    def _create_summary_section(self, data: Dict[str, Any], metadata: Dict[str, Any], 
                              model_info: Dict[str, Any], acquisition_params: Dict[str, Any]) -> str:
        """Create summary information section"""
        total_candidates = metadata.get("total_candidates", 0)
        selected_candidates = metadata.get("selected_candidates", 0)
        feature_dims = metadata.get("feature_dimensions", 0)
        target_dims = metadata.get("target_dimensions", 1)
        eval_time = metadata.get("evaluation_time_seconds", 0)
        
        acquisition_function = acquisition_params.get("function_name", "Unknown")
        optimization_direction = acquisition_params.get("optimization_direction", "Unknown")
        
        return f"""
        <div class="section">
            <h2>📊 Evaluation Summary</h2>
            <div class="stats-grid">
                <div class="stat-card">
                    <span class="stat-value">{total_candidates:,}</span>
                    <span class="stat-label">Candidate Space Size</span>
                </div>
                <div class="stat-card">
                    <span class="stat-value">{selected_candidates}</span>
                    <span class="stat-label">Selected Candidates</span>
                </div>
                <div class="stat-card">
                    <span class="stat-value">{feature_dims}</span>
                    <span class="stat-label">Feature Dimensions</span>
                </div>
                <div class="stat-card">
                    <span class="stat-value">{target_dims}</span>
                    <span class="stat-label">Target Dimensions</span>
                </div>
                <div class="stat-card">
                    <span class="stat-value">{eval_time:.2f}s</span>
                    <span class="stat-label">Evaluation Time</span>
                </div>
                <div class="stat-card">
                    <span class="stat-value">{acquisition_function}</span>
                    <span class="stat-label">Acquisition Function</span>
                </div>
            </div>
        </div>
        """
    
    def _create_candidate_space_statistics(self, metadata: Dict[str, Any], candidates: List[Dict]) -> str:
        """Create candidate space statistics section"""
        if not candidates:
            return ""
        
        # Calculate statistics
        acquisition_scores = [c.get("acquisition_score", 0) for c in candidates if c.get("acquisition_score") is not None]
        
        stats_html = f"""
        <div class="section">
            <h2>🏹 Candidate Space Statistics</h2>
            <div class="info-grid">
                <div class="info-card">
                    <h3>Data Distribution</h3>
                    <ul>
                        <li><strong>Total Candidate Materials:</strong> {len(candidates):,}</li>
                        <li><strong>Valid Acquisition Scores:</strong> {len(acquisition_scores)}</li>
        """
        
        if acquisition_scores:
            stats_html += f"""
                        <li><strong>Highest Acquisition Score:</strong> {max(acquisition_scores):.6f}</li>
                        <li><strong>Lowest Acquisition Score:</strong> {min(acquisition_scores):.6f}</li>
                        <li><strong>Average Acquisition Score:</strong> {sum(acquisition_scores)/len(acquisition_scores):.6f}</li>
            """
        
        stats_html += """
                    </ul>
                </div>
        """
        
        # Feature statistics
        if candidates and "features" in candidates[0]:
            feature_stats = self._calculate_feature_statistics(candidates)
            stats_html += f"""
                <div class="info-card">
                    <h3>Feature Statistics</h3>
                    <ul>
            """
            for feature_name, stats in feature_stats.items():
                stats_html += f"""
                        <li><strong>{feature_name}:</strong> [{stats['min']:.3f}, {stats['max']:.3f}] (μ={stats['mean']:.3f})</li>
                """
            stats_html += """
                    </ul>
                </div>
            """
        
        stats_html += """
            </div>
        </div>
        """
        
        return stats_html
    
    def _calculate_feature_statistics(self, candidates: List[Dict]) -> Dict[str, Dict[str, float]]:
        """Calculate feature statistics"""
        feature_stats = {}
        
        for candidate in candidates:
            features = candidate.get("features", {})
            for feature_name, value in features.items():
                if feature_name not in feature_stats:
                    feature_stats[feature_name] = []
                if isinstance(value, (int, float)):
                    feature_stats[feature_name].append(float(value))
        
        # Calculate statistical values
        for feature_name, values in feature_stats.items():
            if values:
                feature_stats[feature_name] = {
                    'min': min(values),
                    'max': max(values),
                    'mean': sum(values) / len(values)
                }
            else:
                feature_stats[feature_name] = {'min': 0, 'max': 0, 'mean': 0}
        
        return feature_stats
    
    def _create_acquisition_function_info(self, params: Dict[str, Any]) -> str:
        """Create acquisition function information section"""
        function_name = params.get("function_name", "Unknown")
        optimization_direction = params.get("optimization_direction", "Unknown")
        beta = params.get("beta")
        reference_point = params.get("reference_point")
        
        function_descriptions = {
            "EI": "Expected Improvement - Expected improvement value, balancing exploration and exploitation",
            "UCB": "Upper Confidence Bound - Upper confidence bound, exploration based on uncertainty",
            "PI": "Probability of Improvement - Probability of improvement, conservative exploration strategy",
            "qEHVI": "q-Expected Hypervolume Improvement - Multi-objective expected hypervolume improvement",
            "qNEHVI": "q-Noisy Expected Hypervolume Improvement - Multi-objective expected hypervolume improvement with noise",
            "qLogNEHVI": "q-Log Noisy Expected Hypervolume Improvement - Log-space multi-objective expected hypervolume improvement with noise",
            "qLogEHVI": "q-Log Expected Hypervolume Improvement - Log-space multi-objective expected hypervolume improvement"
        }
        
        description = function_descriptions.get(function_name, "Unknown acquisition function")
        
        html = f"""
        <div class="section">
            <h2>🎯 Acquisition Function Information</h2>
            <div class="info-grid">
                <div class="info-card">
                    <h3>Function Configuration</h3>
                    <ul>
                        <li><strong>Function Name:</strong> {function_name}</li>
                        <li><strong>Function Description:</strong> {description}</li>
                        <li><strong>Optimization Direction:</strong> {"Maximize" if optimization_direction == "max" else "Minimize" if optimization_direction == "min" else optimization_direction}</li>
        """
        
        if beta is not None:
            html += f"<li><strong>UCB Beta Parameter:</strong> {beta}</li>"
        
        if reference_point is not None:
            ref_point_str = ", ".join([f"{x:.3f}" for x in reference_point]) if isinstance(reference_point, list) else str(reference_point)
            html += f"<li><strong>Reference Point:</strong> [{ref_point_str}]</li>"
        
        html += """
                    </ul>
                </div>
            </div>
        </div>
        """
        
        return html
    
    def _create_sampling_strategy_info(self, data: Dict[str, Any]) -> str:
        """Create sampling strategy information section"""
        selection_strategy = data.get("selection_strategy", "Unknown")
        
        # Handle different types of selection_strategy
        if isinstance(selection_strategy, dict):
            # Dictionary format: extract method name and detailed information
            method = selection_strategy.get("method", "Unknown")
            strategy_descriptions = {
                "top_k": "Top-K Sampling - Select the top K candidates with highest acquisition scores",
                "random_selection": "Random Sampling - Randomly select from the top N% candidates with highest acquisition scores",
                "knowledge_enhanced_reasoning": "Knowledge Enhanced Reasoning - Re-rank based on domain knowledge and then select",
                "mixed_strategy": "Mixed Strategy - Combine multiple sampling methods"
            }
            description = strategy_descriptions.get(method, f"Sampling strategy: {method}")
            
            # Build detailed information
            details_html = f"""
                <div class="info-card">
                    <h3>Strategy Details</h3>
                    <ul>
                        <li><strong>Strategy Type:</strong> {method}</li>
                        <li><strong>Strategy Description:</strong> {description}</li>
                        <li><strong>Total Candidates:</strong> {selection_strategy.get('total_candidates', 'N/A'):,}</li>
                        <li><strong>Selected Count:</strong> {selection_strategy.get('selected_count', 'N/A')}</li>
            """
            
            # Add specific information for random sampling
            if method == "random_selection":
                top_ratio = selection_strategy.get('top_ratio', 'N/A')
                top_ratio_count = selection_strategy.get('top_ratio_count', 'N/A')
                random_seed = selection_strategy.get('random_seed', 'N/A')
                details_html += f"""
                        <li><strong>Top X% Ratio:</strong> {top_ratio}</li>
                        <li><strong>Top X% Count:</strong> {top_ratio_count}</li>
                        <li><strong>Random Seed:</strong> {random_seed}</li>
                """
            
            details_html += """
                    </ul>
                </div>
            """
            
        elif isinstance(selection_strategy, str):
            # String format: use description directly
            strategy_descriptions = {
                "top_k": "Top-K Sampling - Select the top K candidates with highest acquisition scores",
                "random_from_top": "Random from Top Sampling - Randomly select from the top N% candidates with highest acquisition scores",
                "knowledge_enhanced_reasoning": "Knowledge Enhanced Reasoning - Re-rank based on domain knowledge and then select",
                "mixed_strategy": "Mixed Strategy - Combine multiple sampling methods"
            }
            description = strategy_descriptions.get(selection_strategy, f"Sampling strategy: {selection_strategy}")
            
            details_html = f"""
                <div class="info-card">
                    <h3>Strategy Details</h3>
                    <ul>
                        <li><strong>Strategy Type:</strong> {selection_strategy}</li>
                        <li><strong>Strategy Description:</strong> {description}</li>
                    </ul>
                </div>
            """
        else:
            # Unknown format
            details_html = f"""
                <div class="info-card">
                    <h3>Strategy Details</h3>
                    <ul>
                        <li><strong>Strategy Type:</strong> Unknown</li>
                        <li><strong>Strategy Description:</strong> Unknown sampling strategy</li>
                    </ul>
                </div>
            """
        
        return f"""
        <div class="section">
            <h2>🎲 Sampling Strategy</h2>
            {details_html}
        </div>
        """
    
    def _create_candidates_table(self, candidates: List[Dict], limit: int = 30) -> str:
        """Create candidate materials table"""
        if not candidates:
            return ""
        
        # Limit display count
        display_candidates = candidates[:limit]
        
        # Get feature column names
        feature_columns = []
        if display_candidates and "features" in display_candidates[0]:
            feature_columns = list(display_candidates[0]["features"].keys())
        
        html = f"""
        <div class="section">
            <h2>📋 Candidate Materials Ranking Table (Top {len(display_candidates)})</h2>
            <div class="table-container">
                <table id="candidatesTable">
                    <thead>
                        <tr>
                            <th class="sortable" data-type="rank">Rank</th>
                            <th class="sortable" data-type="string">Sample Index</th>
        """
        
        # Add feature columns
        for feature_name in feature_columns:
            html += f'<th class="sortable" data-type="number">{feature_name}</th>'
        
        html += """
                            <th class="sortable" data-type="number">Acquisition Score</th>
                            <th class="sortable" data-type="number">Predictions</th>
                            <th class="sortable" data-type="number">Uncertainty</th>
                        </tr>
                    </thead>
                    <tbody>
        """
        
        for candidate in display_candidates:
            rank = candidate.get("rank", "N/A")
            candidate_index = candidate.get("candidate_index", "N/A")
            acquisition_score = candidate.get("acquisition_score", 0)
            
            html += f"""
                        <tr>
                            <td><span class="rank-badge">#{rank}</span></td>
                            <td>{candidate_index}</td>
            """
            
            # Add feature values
            features = candidate.get("features", {})
            for feature_name in feature_columns:
                value = features.get(feature_name, "N/A")
                if isinstance(value, (int, float)):
                    html += f'<td><span class="feature-value">{value:.4f}</span></td>'
                else:
                    html += f'<td><span class="feature-value">{value}</span></td>'
            
            # Acquisition score
            html += f'<td><span class="acquisition-score">{acquisition_score:.6f}</span></td>'
            
            # Predictions
            predictions = candidate.get("predictions", {})
            if isinstance(predictions, dict):
                if "original" in predictions:
                    pred_values = predictions["original"]
                    if isinstance(pred_values, dict):
                        pred_str = ", ".join([f"{v:.4f}" for v in pred_values.values()])
                    else:
                        pred_str = f"{pred_values:.4f}"
                else:
                    pred_str = "N/A"
            else:
                pred_str = f"{predictions:.4f}" if isinstance(predictions, (int, float)) else "N/A"
            
            html += f'<td>{pred_str}</td>'
            
            # Uncertainty
            uncertainties = candidate.get("uncertainties", {})
            if isinstance(uncertainties, dict):
                unc_str = ", ".join([f"{v:.4f}" for v in uncertainties.values()])
            else:
                unc_str = f"{uncertainties:.4f}" if isinstance(uncertainties, (int, float)) else "N/A"
            
            html += f'<td>{unc_str}</td>'
            html += "</tr>"
        
        html += """
                    </tbody>
                </table>
            </div>
        </div>
        """
        
        return html
    
    def _create_llm_results_section(self, ranked_candidates: List[Dict], llm_results: Optional[List[Dict]]) -> str:
        """Create knowledge-enhanced reasoning results section"""
        if not llm_results:
            return ""
        
        html = f"""
        <div class="section">
            <h2>🤖 Knowledge-Enhanced Reasoning Results</h2>
            <p>Candidate materials re-evaluated and ranked based on domain knowledge (Total: {len(llm_results)}):</p>
            <div class="table-container">
                <table id="llmResultsTable">
                    <thead>
                        <tr>
                            <th class="sortable" data-type="rank">LLM Rank</th>
                            <th class="sortable" data-type="string">Sample Index</th>
                            <th class="sortable" data-type="number">x1</th>
                            <th class="sortable" data-type="number">x2</th>
                            <th class="sortable" data-type="number">x3</th>
                            <th class="sortable" data-type="string">LLM Reasoning</th>
                        </tr>
                    </thead>
                    <tbody>
        """
        
        # Sort by LLM rank
        sorted_llm_results = sorted(llm_results, key=lambda x: int(x.get("llm_rank", 999999)))
        
        for candidate in sorted_llm_results:
            llm_rank = candidate.get("llm_rank", "N/A")
            sample_index = candidate.get("sample_index", "N/A")
            x1 = candidate.get("x1", "N/A")
            x2 = candidate.get("x2", "N/A") 
            x3 = candidate.get("x3", "N/A")
            llm_reasoning = candidate.get("llm_reasoning", "No reasoning information")
            
            # Format feature values
            x1_str = f"{x1:.4f}" if isinstance(x1, (int, float)) else str(x1)
            x2_str = f"{x2:.4f}" if isinstance(x2, (int, float)) else str(x2)
            x3_str = f"{x3:.4f}" if isinstance(x3, (int, float)) else str(x3)
            
            html += f"""
                        <tr>
                            <td><span class="llm-rank-badge">#{llm_rank}</span></td>
                            <td>{sample_index}</td>
                            <td><span class="feature-value">{x1_str}</span></td>
                            <td><span class="feature-value">{x2_str}</span></td>
                            <td><span class="feature-value">{x3_str}</span></td>
                            <td><div class="reasoning-text">{llm_reasoning}</div></td>
                        </tr>
            """
        
        html += """
                    </tbody>
                </table>
            </div>
        </div>
        """
        
        return html
    
    def _get_html_footer(self) -> str:
        """Get HTML footer"""
        return """
        <div class="section">
            <h2>ℹ️ Usage Instructions</h2>
            <ul>
                <li><strong>Table Sorting:</strong> Click table headers to sort columns in ascending/descending order</li>
                <li><strong>Acquisition Score:</strong> Higher values indicate more valuable candidate materials (for most acquisition functions)</li>
                <li><strong>LLM Rank:</strong> Re-evaluated ranking based on domain knowledge, may differ from original ranking</li>
                <li><strong>Feature Values:</strong> Original feature parameters of candidate materials</li>
                <li><strong>Predictions:</strong> Model performance predictions for candidate materials</li>
                <li><strong>Uncertainty:</strong> Model prediction confidence, lower values indicate more reliable predictions</li>
            </ul>
        </div>
    </div>
</body>
</html>"""
    
    def _save_html_report(self, html_content: str, model_id: str, evaluation_id: str) -> Path:
        """
        Save HTML report file
        
        Args:
            html_content: HTML content
            model_id: Model ID
            evaluation_id: Evaluation ID
            
        Returns:
            Path to saved file
        """
        # Create output directory
        output_dir = self.models_dir / model_id / "active_learning"/ evaluation_id
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"active_learning_report_{evaluation_id}_{timestamp}.html"
        report_path = output_dir / filename
        
        # Save file
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        return report_path 