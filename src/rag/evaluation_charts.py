"""
Visualization utilities for vector store evaluation reports.
Generates charts and graphs from evaluation metrics.
"""
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any
import numpy as np
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10


class EvaluationChartGenerator:
    """Generate visualizations from evaluation reports."""
    
    def __init__(self, output_dir: str = "evaluation_charts"):
        """
        Initialize chart generator.
        
        Args:
            output_dir: Directory to save chart images
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
    
    def generate_all_charts(self, report, prefix: str = "eval"):
        """
        Generate all available charts from evaluation report.
        
        Args:
            report: EvaluationReport instance
            prefix: Prefix for saved chart files
            
        Returns:
            List of generated file paths
        """
        generated_files = []
        
        print("\n📊 Generating evaluation charts...")
        
        # 1. Quality Distribution Pie Chart
        file1 = self.plot_quality_distribution(report, f"{prefix}_quality_dist.png")
        generated_files.append(file1)
        
        # 2. Relevance Scores Bar Chart
        file2 = self.plot_relevance_scores(report, f"{prefix}_relevance_scores.png")
        generated_files.append(file2)
        
        # 3. Retrieval Time Chart
        file3 = self.plot_retrieval_times(report, f"{prefix}_retrieval_times.png")
        generated_files.append(file3)
        
        # 4. Redundancy Analysis
        file4 = self.plot_redundancy_analysis(report, f"{prefix}_redundancy.png")
        generated_files.append(file4)
        
        # 5. Comprehensive Dashboard
        file5 = self.plot_comprehensive_dashboard(report, f"{prefix}_dashboard.png")
        generated_files.append(file5)
        
        print(f"\n✅ Generated {len(generated_files)} charts in: {self.output_dir}")
        return generated_files
    
    def plot_quality_distribution(self, report, filename: str) -> str:
        """Plot pie chart of quality distribution."""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        labels = ['Excellent', 'Good', 'Fair', 'Poor']
        sizes = [
            report.excellent_retrievals,
            report.good_retrievals,
            report.fair_retrievals,
            report.poor_retrievals
        ]
        colors = ['#2ecc71', '#3498db', '#f39c12', '#e74c3c']
        explode = (0.1, 0, 0, 0)  # Explode excellent slice
        
        # Create pie chart
        wedges, texts, autotexts = ax.pie(
            sizes,
            explode=explode,
            labels=labels,
            colors=colors,
            autopct='%1.1f%%',
            startangle=90,
            textprops={'fontsize': 12, 'weight': 'bold'}
        )
        
        # Enhance autotext
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontsize(14)
        
        ax.set_title(
            f'Retrieval Quality Distribution\n({report.total_queries} queries)',
            fontsize=16,
            weight='bold',
            pad=20
        )
        
        # Add legend with counts
        legend_labels = [
            f'{label}: {size} ({size/report.total_queries*100:.1f}%)'
            for label, size in zip(labels, sizes)
        ]
        ax.legend(legend_labels, loc='upper left', bbox_to_anchor=(1, 1))
        
        plt.tight_layout()
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Quality distribution chart: {filepath}")
        return str(filepath)
    
    def plot_relevance_scores(self, report, filename: str) -> str:
        """Plot bar chart of relevance scores per query."""
        fig, ax = plt.subplots(figsize=(14, 8))
        
        queries = [m.query[:40] + '...' if len(m.query) > 40 else m.query 
                   for m in report.query_metrics]
        relevances = [m.avg_relevance for m in report.query_metrics]
        qualities = [m.context_quality for m in report.query_metrics]
        
        # Color map based on quality
        color_map = {
            'excellent': '#2ecc71',
            'good': '#3498db',
            'fair': '#f39c12',
            'poor': '#e74c3c'
        }
        colors = [color_map.get(q, '#95a5a6') for q in qualities]
        
        # Create bar chart
        bars = ax.barh(queries, relevances, color=colors, alpha=0.8, edgecolor='black')
        
        # Add value labels on bars
        for i, (bar, val) in enumerate(zip(bars, relevances)):
            ax.text(
                val + 0.02,
                bar.get_y() + bar.get_height() / 2,
                f'{val:.2f}',
                va='center',
                fontsize=10,
                weight='bold'
            )
        
        ax.set_xlabel('Average Relevance Score', fontsize=12, weight='bold')
        ax.set_ylabel('Query', fontsize=12, weight='bold')
        ax.set_title(
            'Relevance Scores by Query\n(Colors indicate quality: Green=Excellent, Blue=Good, Orange=Fair, Red=Poor)',
            fontsize=14,
            weight='bold',
            pad=20
        )
        ax.set_xlim(0, 1.1)
        ax.axvline(x=0.7, color='green', linestyle='--', alpha=0.5, label='Good threshold (0.7)')
        ax.axvline(x=0.5, color='orange', linestyle='--', alpha=0.5, label='Fair threshold (0.5)')
        ax.legend()
        
        plt.tight_layout()
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Relevance scores chart: {filepath}")
        return str(filepath)
    
    def plot_retrieval_times(self, report, filename: str) -> str:
        """Plot retrieval time analysis."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        queries = [f"Q{i+1}" for i in range(len(report.query_metrics))]
        times = [m.retrieval_time for m in report.query_metrics]
        
        # 1. Bar chart of retrieval times
        bars = ax1.bar(queries, times, color='#3498db', alpha=0.8, edgecolor='black')
        ax1.axhline(
            y=report.avg_retrieval_time,
            color='red',
            linestyle='--',
            label=f'Average: {report.avg_retrieval_time:.3f}s'
        )
        ax1.set_xlabel('Query', fontsize=12, weight='bold')
        ax1.set_ylabel('Retrieval Time (seconds)', fontsize=12, weight='bold')
        ax1.set_title('Retrieval Time per Query', fontsize=14, weight='bold')
        ax1.legend()
        ax1.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar, val in zip(bars, times):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.01,
                f'{val:.3f}s',
                ha='center',
                va='bottom',
                fontsize=9
            )
        
        # 2. Histogram of retrieval times
        ax2.hist(times, bins=10, color='#9b59b6', alpha=0.7, edgecolor='black')
        ax2.axvline(
            x=report.avg_retrieval_time,
            color='red',
            linestyle='--',
            linewidth=2,
            label=f'Average: {report.avg_retrieval_time:.3f}s'
        )
        ax2.set_xlabel('Retrieval Time (seconds)', fontsize=12, weight='bold')
        ax2.set_ylabel('Frequency', fontsize=12, weight='bold')
        ax2.set_title('Retrieval Time Distribution', fontsize=14, weight='bold')
        ax2.legend()
        ax2.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Retrieval times chart: {filepath}")
        return str(filepath)
    
    def plot_redundancy_analysis(self, report, filename: str) -> str:
        """Plot redundancy scores analysis."""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        queries = [m.query[:30] + '...' if len(m.query) > 30 else m.query 
                   for m in report.query_metrics]
        redundancies = [m.redundancy_score for m in report.query_metrics]
        relevances = [m.avg_relevance for m in report.query_metrics]
        
        # Scatter plot with size based on relevance
        scatter = ax.scatter(
            range(len(queries)),
            redundancies,
            s=[r * 500 for r in relevances],  # Size proportional to relevance
            c=redundancies,
            cmap='RdYlGn_r',
            alpha=0.6,
            edgecolors='black',
            linewidth=1.5
        )
        
        # Add threshold lines
        ax.axhline(y=0.7, color='red', linestyle='--', alpha=0.5, label='High redundancy (0.7)')
        ax.axhline(y=0.3, color='green', linestyle='--', alpha=0.5, label='Low redundancy (0.3)')
        
        ax.set_xticks(range(len(queries)))
        ax.set_xticklabels(queries, rotation=45, ha='right')
        ax.set_ylabel('Redundancy Score', fontsize=12, weight='bold')
        ax.set_xlabel('Query', fontsize=12, weight='bold')
        ax.set_title(
            'Redundancy Analysis\n(Bubble size = relevance score)',
            fontsize=14,
            weight='bold',
            pad=20
        )
        ax.set_ylim(-0.05, 1.05)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Redundancy Score', rotation=270, labelpad=20, weight='bold')
        
        plt.tight_layout()
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Redundancy analysis chart: {filepath}")
        return str(filepath)
    
    def plot_comprehensive_dashboard(self, report, filename: str) -> str:
        """Create a comprehensive dashboard with multiple metrics."""
        fig = plt.figure(figsize=(18, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. Quality Distribution (top-left)
        ax1 = fig.add_subplot(gs[0, 0])
        labels = ['Excellent', 'Good', 'Fair', 'Poor']
        sizes = [
            report.excellent_retrievals,
            report.good_retrievals,
            report.fair_retrievals,
            report.poor_retrievals
        ]
        colors = ['#2ecc71', '#3498db', '#f39c12', '#e74c3c']
        ax1.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        ax1.set_title('Quality Distribution', fontsize=12, weight='bold')
        
        # 2. Overall Metrics (top-middle)
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.axis('off')
        metrics_text = f"""
        OVERALL METRICS
        
        Total Queries: {report.total_queries}
        Overall Quality: {report.overall_quality.upper()}
        
        Avg Relevance: {report.avg_relevance_score:.3f}
        Avg Retrieval Time: {report.avg_retrieval_time:.3f}s
        
        Excellent: {report.excellent_retrievals} ({report.excellent_retrievals/report.total_queries*100:.1f}%)
        Good: {report.good_retrievals} ({report.good_retrievals/report.total_queries*100:.1f}%)
        Fair: {report.fair_retrievals} ({report.fair_retrievals/report.total_queries*100:.1f}%)
        Poor: {report.poor_retrievals} ({report.poor_retrievals/report.total_queries*100:.1f}%)
        """
        ax2.text(0.1, 0.5, metrics_text, fontsize=11, family='monospace',
                verticalalignment='center')
        
        # 3. Recommendations (top-right)
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.axis('off')
        rec_text = "RECOMMENDATIONS\n\n" + "\n\n".join(
            [f"{i+1}. {rec}" for i, rec in enumerate(report.recommendations[:4])]
        )
        ax3.text(0.05, 0.95, rec_text, fontsize=9, verticalalignment='top',
                wrap=True, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        
        # 4. Relevance by Query (middle row, spanning all columns)
        ax4 = fig.add_subplot(gs[1, :])
        queries_short = [f"Q{i+1}" for i in range(len(report.query_metrics))]
        relevances = [m.avg_relevance for m in report.query_metrics]
        qualities = [m.context_quality for m in report.query_metrics]
        color_map = {'excellent': '#2ecc71', 'good': '#3498db', 'fair': '#f39c12', 'poor': '#e74c3c'}
        colors = [color_map.get(q, '#95a5a6') for q in qualities]
        
        ax4.bar(queries_short, relevances, color=colors, alpha=0.8, edgecolor='black')
        ax4.axhline(y=0.7, color='green', linestyle='--', alpha=0.5)
        ax4.set_xlabel('Query', fontsize=11, weight='bold')
        ax4.set_ylabel('Relevance Score', fontsize=11, weight='bold')
        ax4.set_title('Relevance Score by Query', fontsize=12, weight='bold')
        ax4.set_ylim(0, 1.0)
        ax4.grid(axis='y', alpha=0.3)
        
        # 5. Retrieval Times (bottom-left)
        ax5 = fig.add_subplot(gs[2, 0])
        times = [m.retrieval_time for m in report.query_metrics]
        ax5.hist(times, bins=8, color='#9b59b6', alpha=0.7, edgecolor='black')
        ax5.axvline(x=report.avg_retrieval_time, color='red', linestyle='--', linewidth=2)
        ax5.set_xlabel('Time (s)', fontsize=10, weight='bold')
        ax5.set_ylabel('Count', fontsize=10, weight='bold')
        ax5.set_title('Retrieval Time Distribution', fontsize=11, weight='bold')
        
        # 6. Redundancy Scores (bottom-middle)
        ax6 = fig.add_subplot(gs[2, 1])
        redundancies = [m.redundancy_score for m in report.query_metrics]
        ax6.boxplot([redundancies], vert=True, patch_artist=True,
                   boxprops=dict(facecolor='#e67e22', alpha=0.7))
        ax6.set_ylabel('Redundancy Score', fontsize=10, weight='bold')
        ax6.set_title('Redundancy Distribution', fontsize=11, weight='bold')
        ax6.set_xticklabels(['All Queries'])
        ax6.grid(axis='y', alpha=0.3)
        
        # 7. Score Correlation (bottom-right)
        ax7 = fig.add_subplot(gs[2, 2])
        scores = [m.avg_score for m in report.query_metrics]
        ax7.scatter(relevances, scores, c=colors, s=100, alpha=0.7, edgecolors='black')
        ax7.set_xlabel('Relevance Score', fontsize=10, weight='bold')
        ax7.set_ylabel('Similarity Score', fontsize=10, weight='bold')
        ax7.set_title('Relevance vs Similarity', fontsize=11, weight='bold')
        ax7.grid(alpha=0.3)
        
        # Main title
        fig.suptitle(
            f'Vector Store Evaluation Dashboard - Overall Quality: {report.overall_quality.upper()}',
            fontsize=16,
            weight='bold',
            y=0.98
        )
        
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Comprehensive dashboard: {filepath}")
        return str(filepath)
    
    def create_html_report(self, report, chart_files: List[str], filename: str = "evaluation_report.html") -> str:
        """
        Create an HTML report with embedded charts.
        
        Args:
            report: EvaluationReport instance
            chart_files: List of chart image file paths
            filename: Output HTML filename
            
        Returns:
            Path to generated HTML file
        """
        html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Vector Store Evaluation Report</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            max-width: 1400px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        h1 {{
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #34495e;
            margin-top: 30px;
        }}
        .metric-box {{
            background: white;
            padding: 20px;
            margin: 10px 0;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .metric {{
            display: inline-block;
            margin: 10px 20px;
            padding: 15px;
            background: #ecf0f1;
            border-radius: 5px;
        }}
        .metric-label {{
            font-weight: bold;
            color: #7f8c8d;
            font-size: 12px;
        }}
        .metric-value {{
            font-size: 24px;
            color: #2c3e50;
            font-weight: bold;
        }}
        .chart {{
            margin: 20px 0;
            text-align: center;
        }}
        .chart img {{
            max-width: 100%;
            border-radius: 8px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }}
        .recommendation {{
            background: #fff3cd;
            border-left: 4px solid #ffc107;
            padding: 15px;
            margin: 10px 0;
            border-radius: 4px;
        }}
        .quality-excellent {{ color: #27ae60; font-weight: bold; }}
        .quality-good {{ color: #3498db; font-weight: bold; }}
        .quality-fair {{ color: #f39c12; font-weight: bold; }}
        .quality-poor {{ color: #e74c3c; font-weight: bold; }}
        table {{
            width: 100%;
            border-collapse: collapse;
            background: white;
            border-radius: 8px;
            overflow: hidden;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background-color: #3498db;
            color: white;
            font-weight: bold;
        }}
        tr:hover {{
            background-color: #f5f5f5;
        }}
    </style>
</head>
<body>
    <h1>🔬 Vector Store Evaluation Report</h1>
    
    <div class="metric-box">
        <div class="metric">
            <div class="metric-label">OVERALL QUALITY</div>
            <div class="metric-value quality-{report.overall_quality}">{report.overall_quality.upper()}</div>
        </div>
        <div class="metric">
            <div class="metric-label">TOTAL QUERIES</div>
            <div class="metric-value">{report.total_queries}</div>
        </div>
        <div class="metric">
            <div class="metric-label">AVG RELEVANCE</div>
            <div class="metric-value">{report.avg_relevance_score:.3f}</div>
        </div>
        <div class="metric">
            <div class="metric-label">AVG TIME</div>
            <div class="metric-value">{report.avg_retrieval_time:.3f}s</div>
        </div>
    </div>
    
    <h2>📊 Visualizations</h2>
"""
        
        # Add charts
        for chart_file in chart_files:
            chart_name = Path(chart_file).stem.replace('_', ' ').title()
            html_content += f"""
    <div class="chart">
        <h3>{chart_name}</h3>
        <img src="{Path(chart_file).name}" alt="{chart_name}">
    </div>
"""
        
        # Add recommendations
        html_content += """
    <h2>💡 Recommendations</h2>
"""
        for i, rec in enumerate(report.recommendations, 1):
            html_content += f'    <div class="recommendation">{i}. {rec}</div>\n'
        
        # Add detailed metrics table
        html_content += """
    <h2>📈 Detailed Query Metrics</h2>
    <table>
        <tr>
            <th>Query</th>
            <th>Results</th>
            <th>Avg Score</th>
            <th>Relevance</th>
            <th>Quality</th>
            <th>Time (s)</th>
            <th>Redundancy</th>
        </tr>
"""
        
        for m in report.query_metrics:
            html_content += f"""
        <tr>
            <td>{m.query}</td>
            <td>{m.num_results}</td>
            <td>{m.avg_score:.3f}</td>
            <td>{m.avg_relevance:.3f}</td>
            <td class="quality-{m.context_quality}">{m.context_quality}</td>
            <td>{m.retrieval_time:.3f}</td>
            <td>{m.redundancy_score:.2f}</td>
        </tr>
"""
        
        html_content += """
    </table>
</body>
</html>
"""
        
        filepath = self.output_dir / filename
        with open(filepath, 'w') as f:
            f.write(html_content)
        
        print(f"\n  ✓ HTML report: {filepath}")
        return str(filepath)
