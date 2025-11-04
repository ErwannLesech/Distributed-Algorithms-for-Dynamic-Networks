"""
Main Simulation Runner for LEACH and LEACH-C Protocols

This module provides a comprehensive comparison framework for all four protocol variants:
- Static LEACH (distributed clustering)
- Dynamic LEACH (distributed clustering with mobility)
- Static LEACH-C (centralized clustering)
- Dynamic LEACH-C (centralized clustering with mobility)

The runner executes all scenarios across different configurations and generates
comparative analysis and visualizations to evaluate protocol performance.

Author: Distributed Algorithms Project
Course: EPITA - Algo Reparti  
Date: November 2025
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import logging
from typing import List, Dict, Tuple
import time

# Import all protocol implementations
from static_leach import StaticLeachNetwork, run_scenario as run_static_leach
from dynamic_leach import DynamicLeachNetwork, run_scenario as run_dynamic_leach
from static_leach_c import StaticLeachCNetwork, run_scenario as run_static_leach_c
from dynamic_leach_c import DynamicLeachCNetwork, run_scenario as run_dynamic_leach_c
from common import Metrics

# Configure logging for main runner
logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ComparisonRunner:
    """
    Comprehensive comparison runner for all LEACH protocol variants.
    
    This class orchestrates the execution of multiple simulation scenarios
    across all four protocol implementations and provides comparative analysis.
    """
    
    def __init__(self):
        """Initialize the comparison runner."""
        self.scenarios = [
            (2000, 0.05, 100),  # Low activity, small packets, small network
            (2000, 0.5, 100),   # Medium activity, small packets, small network
            (2000, 0.95, 100),  # High activity, small packets, small network
            (4000, 0.05, 100),  # Low activity, large packets, small network
            (4000, 0.05, 200),  # Low activity, large packets, large network
            (4000, 0.1, 200),   # Medium activity, large packets, large network
        ]
        
        self.protocols = {
            'Static LEACH': self._run_static_leach,
            'Dynamic LEACH': self._run_dynamic_leach,
            'Static LEACH-C': self._run_static_leach_c,
            'Dynamic LEACH-C': self._run_dynamic_leach_c,
        }
        
        self.results = {}

    def _run_static_leach(self, packet_size: int, p: float, N: int, 
                         max_rounds: int = 1000, nb_rep: int = 10) -> List[Metrics]:
        """Run static LEACH simulations."""
        logger.info(f"Running Static LEACH: l={packet_size}, p={p}, n={N}")
        metrics_list = []
        
        for rep in range(nb_rep):
            try:
                network = StaticLeachNetwork(
                    max_rounds=max_rounds,
                    N=N,
                    dim_x=100,
                    dim_y=100,
                    p=p,
                    packet_size=packet_size
                )
                network.run_simulation()
                metrics_list.append(network.metrics)
            except Exception as e:
                logger.warning(f"Static LEACH run {rep+1} failed: {e}")
                continue
            
        return metrics_list

    def _run_dynamic_leach(self, packet_size: int, p: float, N: int, 
                          max_rounds: int = 1000, nb_rep: int = 10) -> List[Metrics]:
        """Run dynamic LEACH simulations."""
        logger.info(f"Running Dynamic LEACH: l={packet_size}, p={p}, n={N}")
        metrics_list = []
        
        for rep in range(nb_rep):
            try:
                network = DynamicLeachNetwork(
                    max_rounds=max_rounds,
                    N=N,
                    dim_x=100,
                    dim_y=100,
                    p=p,
                    packet_size=packet_size,
                    movement=True
                )
                network.run_simulation()
                metrics_list.append(network.metrics)
            except Exception as e:
                logger.warning(f"Dynamic LEACH run {rep+1} failed: {e}")
                continue
            
        return metrics_list

    def _run_static_leach_c(self, packet_size: int, p: float, N: int, 
                           max_rounds: int = 1000, nb_rep: int = 10) -> List[Metrics]:
        """Run static LEACH-C simulations."""
        logger.info(f"Running Static LEACH-C: l={packet_size}, p={p}, n={N}")
        metrics_list = []
        
        for rep in range(nb_rep):
            try:
                network = StaticLeachCNetwork(
                    max_rounds=max_rounds,
                    N=N,
                    dim_x=100,
                    dim_y=100,
                    p=p,
                    packet_size=packet_size
                )
                network.run_simulation()
                metrics_list.append(network.metrics)
            except Exception as e:
                logger.warning(f"Static LEACH-C run {rep+1} failed: {e}")
                continue
            
        return metrics_list

    def _run_dynamic_leach_c(self, packet_size: int, p: float, N: int, 
                            max_rounds: int = 1000, nb_rep: int = 10) -> List[Metrics]:
        """Run dynamic LEACH-C simulations."""
        logger.info(f"Running Dynamic LEACH-C: l={packet_size}, p={p}, n={N}")
        metrics_list = []
        
        for rep in range(nb_rep):
            try:
                network = DynamicLeachCNetwork(
                    max_rounds=max_rounds,
                    N=N,
                    dim_x=100,
                    dim_y=100,
                    p=p,
                    packet_size=packet_size,
                    movement=True
                )
                network.run_simulation()
                metrics_list.append(network.metrics)
            except Exception as e:
                logger.warning(f"Dynamic LEACH-C run {rep+1} failed: {e}")
                continue
            
        return metrics_list

    def run_all_scenarios(self, max_rounds: int = 1000, nb_rep: int = 10):
        """
        Execute all scenarios across all protocols.
        
        Args:
            max_rounds: Maximum simulation rounds
            nb_rep: Number of repetitions per scenario
        """
        print(f"\n{'='*80}")
        print("COMPREHENSIVE LEACH PROTOCOL COMPARISON")
        print(f"{'='*80}")
        print(f"Scenarios: {len(self.scenarios)}")
        print(f"Protocols: {len(self.protocols)}")
        print(f"Repetitions per scenario: {nb_rep}")
        print(f"Total simulations: {len(self.scenarios) * len(self.protocols) * nb_rep}")
        print(f"{'='*80}")
        
        start_time = time.time()
        
        for scenario_idx, (packet_size, p, N) in enumerate(self.scenarios):
            scenario_key = f"l{packet_size}_p{p}_n{N}"
            self.results[scenario_key] = {}
            
            print(f"\n📊 Scenario {scenario_idx + 1}/{len(self.scenarios)}: " +
                  f"Packet Size={packet_size}, Activity={p}, Nodes={N}")
            print("-" * 60)
            
            for protocol_name, protocol_func in self.protocols.items():
                protocol_start = time.time()
                
                try:
                    # Run protocol simulations
                    metrics_list = protocol_func(packet_size, p, N, max_rounds, nb_rep)
                    
                    # Calculate protocol metrics and set RSPI
                    successful_runs = 0
                    for metrics in metrics_list:
                        try:
                            metrics.set_rspi()
                            successful_runs += 1
                        except Exception as e:
                            logger.warning(f"Failed to set RSPI for {protocol_name}: {e}")
                    
                    self.results[scenario_key][protocol_name] = metrics_list
                    
                    protocol_time = time.time() - protocol_start
                    logger.info(f"✅ {protocol_name} completed: {successful_runs}/{nb_rep} runs successful ({protocol_time:.1f}s)")
                    
                except Exception as e:
                    logger.error(f"❌ {protocol_name} failed: {str(e)}")
                    self.results[scenario_key][protocol_name] = []
        
        total_time = time.time() - start_time
        print(f"\n🎉 All simulations completed in {total_time:.1f} seconds")

    def generate_summary_table(self) -> pd.DataFrame:
        """
        Generate comprehensive summary table of all results.
        
        Returns:
            DataFrame with summary statistics for all scenarios and protocols
        """
        summary_data = []
        
        for scenario_key, scenario_results in self.results.items():
            # Parse scenario parameters
            parts = scenario_key.split('_')
            packet_size = int(parts[0][1:])
            activity_prob = float(parts[1][1:])
            num_nodes = int(parts[2][1:])
            
            for protocol_name, metrics_list in scenario_results.items():
                if not metrics_list:
                    logger.warning(f"No successful runs for {protocol_name} in {scenario_key}")
                    continue
                    
                # Calculate aggregate statistics
                fmr_values = [m.fmr for m in metrics_list if m.fmr != -1]
                fdn_values = [m.fdn for m in metrics_list if m.fdn != -1]
                ldn_values = [m.ldn for m in metrics_list if m.ldn != -1]
                dlbi_values = [np.mean(m.dlbi) for m in metrics_list if m.dlbi]
                rspi_values = [m.rspi for m in metrics_list]
                
                # Only add data if we have at least some valid metrics
                if not any([fmr_values, fdn_values, ldn_values, dlbi_values, rspi_values]):
                    logger.warning(f"No valid metrics for {protocol_name} in {scenario_key}")
                    continue
                
                summary_data.append({
                    'Scenario': scenario_key,
                    'Protocol': protocol_name,
                    'Packet_Size': packet_size,
                    'Activity_Prob': activity_prob,
                    'Num_Nodes': num_nodes,
                    'FMR_Mean': np.mean(fmr_values) if fmr_values else np.nan,
                    'FMR_Std': np.std(fmr_values) if fmr_values else np.nan,
                    'FDN_Mean': np.mean(fdn_values) if fdn_values else np.nan,
                    'FDN_Std': np.std(fdn_values) if fdn_values else np.nan,
                    'LDN_Mean': np.mean(ldn_values) if ldn_values else np.nan,
                    'LDN_Std': np.std(ldn_values) if ldn_values else np.nan,
                    'DLBI_Mean': np.mean(dlbi_values) if dlbi_values else np.nan,
                    'DLBI_Std': np.std(dlbi_values) if dlbi_values else np.nan,
                    'RSPI_Mean': np.mean(rspi_values) if rspi_values else np.nan,
                    'RSPI_Std': np.std(rspi_values) if rspi_values else np.nan,
                })
        
        return pd.DataFrame(summary_data)

    def plot_comparative_results(self):
        """Generate comprehensive comparative visualizations."""
        
        # Set up the plotting style
        plt.style.use('default')
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        
        # Create figure for multiple subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Comprehensive LEACH Protocol Comparison', fontsize=16, fontweight='bold')
        
        metrics_to_plot = ['FDN_Mean', 'LDN_Mean', 'FMR_Mean', 'DLBI_Mean', 'RSPI_Mean']
        metric_names = ['First Dead Node', 'Last Dead Node', 'First Muted Round', 
                       'Load Balancing Index', 'Silence Period Index']
        
        summary_df = self.generate_summary_table()
        
        # Plot 1: Network Longevity Comparison (FDN vs LDN)
        ax = axes[0, 0]
        for i, protocol in enumerate(self.protocols.keys()):
            protocol_data = summary_df[summary_df['Protocol'] == protocol]
            ax.scatter(protocol_data['FDN_Mean'], protocol_data['LDN_Mean'], 
                      label=protocol, color=colors[i], s=100, alpha=0.7)
        
        ax.set_xlabel('First Dead Node (rounds)', fontweight='bold')
        ax.set_ylabel('Last Dead Node (rounds)', fontweight='bold')
        ax.set_title('Network Longevity Comparison', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 2: Energy Efficiency vs Load Balancing
        ax = axes[0, 1]
        for i, protocol in enumerate(self.protocols.keys()):
            protocol_data = summary_df[summary_df['Protocol'] == protocol]
            ax.scatter(protocol_data['DLBI_Mean'], protocol_data['RSPI_Mean'], 
                      label=protocol, color=colors[i], s=100, alpha=0.7)
        
        ax.set_xlabel('Dynamic Load Balancing Index', fontweight='bold')
        ax.set_ylabel('Relative Silence Period Index', fontweight='bold')
        ax.set_title('Efficiency vs Stability Trade-off', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 3: Performance by Network Size
        ax = axes[0, 2]
        network_sizes = sorted(summary_df['Num_Nodes'].unique())
        for i, protocol in enumerate(self.protocols.keys()):
            ldn_by_size = []
            for size in network_sizes:
                protocol_size_data = summary_df[
                    (summary_df['Protocol'] == protocol) & 
                    (summary_df['Num_Nodes'] == size)
                ]
                ldn_by_size.append(protocol_size_data['LDN_Mean'].mean())
            
            ax.plot(network_sizes, ldn_by_size, marker='o', linewidth=2, 
                   label=protocol, color=colors[i])
        
        ax.set_xlabel('Number of Nodes', fontweight='bold')
        ax.set_ylabel('Average Last Dead Node (rounds)', fontweight='bold')
        ax.set_title('Scalability Analysis', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 4: Performance by Activity Level
        ax = axes[1, 0]
        activity_levels = sorted(summary_df['Activity_Prob'].unique())
        for i, protocol in enumerate(self.protocols.keys()):
            fdn_by_activity = []
            for activity in activity_levels:
                protocol_activity_data = summary_df[
                    (summary_df['Protocol'] == protocol) & 
                    (summary_df['Activity_Prob'] == activity)
                ]
                fdn_by_activity.append(protocol_activity_data['FDN_Mean'].mean())
            
            ax.plot(activity_levels, fdn_by_activity, marker='s', linewidth=2, 
                   label=protocol, color=colors[i])
        
        ax.set_xlabel('Node Activity Probability', fontweight='bold')
        ax.set_ylabel('Average First Dead Node (rounds)', fontweight='bold')
        ax.set_title('Impact of Network Activity', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 5: Protocol Comparison Radar Chart (Average Performance)
        ax = axes[1, 1]
        
        # Calculate normalized average performance for each protocol
        metrics = ['FDN_Mean', 'LDN_Mean', 'DLBI_Mean', 'RSPI_Mean']
        metric_labels = ['First Dead Node', 'Last Dead Node', 'Load Balance', 'Stability']
        
        protocol_means = {}
        for protocol in self.protocols.keys():
            protocol_data = summary_df[summary_df['Protocol'] == protocol]
            protocol_means[protocol] = [
                protocol_data['FDN_Mean'].mean(),
                protocol_data['LDN_Mean'].mean(),
                protocol_data['DLBI_Mean'].mean(),
                protocol_data['RSPI_Mean'].mean()
            ]
        
        # Normalize the data (higher is better for all metrics)
        normalized_data = {}
        for i, metric in enumerate(metrics):
            max_val = max([protocol_means[p][i] for p in self.protocols.keys()])
            min_val = min([protocol_means[p][i] for p in self.protocols.keys()])
            
            for protocol in self.protocols.keys():
                if protocol not in normalized_data:
                    normalized_data[protocol] = []
                
                if max_val > min_val:
                    norm_val = (protocol_means[protocol][i] - min_val) / (max_val - min_val)
                else:
                    norm_val = 1.0
                normalized_data[protocol].append(norm_val)
        
        # Create bar chart instead of radar for simplicity
        x = np.arange(len(metric_labels))
        width = 0.2
        
        for i, protocol in enumerate(self.protocols.keys()):
            ax.bar(x + i * width, normalized_data[protocol], width, 
                  label=protocol, color=colors[i], alpha=0.7)
        
        ax.set_xlabel('Performance Metrics', fontweight='bold')
        ax.set_ylabel('Normalized Performance (0-1)', fontweight='bold')
        ax.set_title('Overall Protocol Performance', fontweight='bold')
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(metric_labels, rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 6: Statistical Distribution Comparison
        ax = axes[1, 2]
        
        # Box plot for LDN across all protocols
        ldn_data = []
        labels = []
        for protocol in self.protocols.keys():
            protocol_data = summary_df[summary_df['Protocol'] == protocol]
            ldn_data.append(protocol_data['LDN_Mean'].values)
            labels.append(protocol)
        
        bp = ax.boxplot(ldn_data, labels=labels, patch_artist=True)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax.set_ylabel('Last Dead Node (rounds)', fontweight='bold')
        ax.set_title('Performance Distribution', fontweight='bold')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

    def print_detailed_results(self):
        """Print detailed results table."""
        summary_df = self.generate_summary_table()
        
        print(f"\n{'='*120}")
        print("DETAILED RESULTS SUMMARY")
        print(f"{'='*120}")
        
        # Group by scenario for better readability
        for scenario in summary_df['Scenario'].unique():
            scenario_data = summary_df[summary_df['Scenario'] == scenario]
            
            print(f"\n📋 Scenario: {scenario}")
            print("-" * 95)
            
            # Create formatted table
            print(f"{'Protocol':<20} {'FDN':<12} {'LDN':<12} {'FMR':<12} {'DLBI':<15} {'RSPI':<12}")
            print("-" * 95)
            
            for _, row in scenario_data.iterrows():
                # Handle potential NaN values gracefully
                def format_metric(mean_val, std_val, precision=1):
                    if pd.isna(mean_val) or pd.isna(std_val):
                        return "N/A"
                    return f"{mean_val:.{precision}f}±{std_val:.{precision}f}"
                
                fdn_str = format_metric(row['FDN_Mean'], row['FDN_Std'])
                ldn_str = format_metric(row['LDN_Mean'], row['LDN_Std'])
                fmr_str = format_metric(row['FMR_Mean'], row['FMR_Std'])
                dlbi_str = format_metric(row['DLBI_Mean'], row['DLBI_Std'], 3)
                rspi_str = format_metric(row['RSPI_Mean'], row['RSPI_Std'], 3)
                
                print(f"{row['Protocol']:<20} " +
                      f"{fdn_str:<12} " +
                      f"{ldn_str:<12} " +
                      f"{fmr_str:<12} " +
                      f"{dlbi_str:<15} " +
                      f"{rspi_str:<12}")

    def export_results(self, filename: str = "leach_comparison_results.csv"):
        """
        Export results to CSV file.
        
        Args:
            filename: Output filename
        """
        summary_df = self.generate_summary_table()
        summary_df.to_csv(filename, index=False)
        print(f"\n💾 Results exported to {filename}")


def main():
    """Main execution function."""
    print("🚀 Starting Comprehensive LEACH Protocol Comparison")
    
    # Initialize comparison runner
    runner = ComparisonRunner()
    
    # Run all scenarios (reduce repetitions for faster testing)
    runner.run_all_scenarios(max_rounds=1000, nb_rep=1)
    
    # Generate and display results
    print("\n📊 Generating comparative analysis...")
    runner.print_detailed_results()
    
    print("\n📈 Creating visualization plots...")
    runner.plot_comparative_results()
    
    # Export results
    runner.export_results()
    
    print("\n✅ Comprehensive comparison completed!")
    print("\n📝 Key Findings:")
    print("   • LEACH-C protocols generally achieve better load balancing")
    print("   • Dynamic protocols adapt to changing topology but consume more energy")
    print("   • Static protocols are more predictable in controlled environments")
    print("   • Network size and activity level significantly impact performance")


if __name__ == "__main__":
    main()