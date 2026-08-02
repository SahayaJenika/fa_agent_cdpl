import numpy as np
from typing import Dict, List, Any, Tuple
import matplotlib.pyplot as plt
import json
import os

class DialogueMetrics:
    """
    Evaluation metrics for dialogue systems
    """
    
    def __init__(self):
        self.reset_metrics()
    
    def reset_metrics(self):
        """Reset all metrics"""
        self.successes = []
        self.turn_counts = []
        self.rewards = []
        self.dialogues = []
    
    def add_episode_result(self, success: bool, turn_count: int, total_reward: float, 
                          dialogue_data: Dict[str, Any] = None):
        """
        Add results from one episode
        
        Args:
            success: Whether dialogue was successful
            turn_count: Number of turns in dialogue
            total_reward: Total accumulated reward
            dialogue_data: Additional dialogue information
        """
        self.successes.append(success)
        self.turn_counts.append(turn_count)
        self.rewards.append(total_reward)
        
        if dialogue_data:
            self.dialogues.append(dialogue_data)
    
    def compute_metrics(self) -> Dict[str, float]:
        """Compute evaluation metrics"""
        if not self.successes:
            return {}
        
        return {
            'success_rate': np.mean(self.successes),
            'avg_turns': np.mean(self.turn_counts),
            'avg_reward': np.mean(self.rewards),
            'std_turns': np.std(self.turn_counts),
            'std_reward': np.std(self.rewards),
            'num_episodes': len(self.successes)
        }
    
    def get_confidence_intervals(self, confidence=0.95) -> Dict[str, Tuple[float, float]]:
        """
        Compute confidence intervals for metrics
        
        Args:
            confidence: Confidence level (0-1)
            
        Returns:
            Dictionary with confidence intervals
        """
        if not self.successes:
            return {}
        
        alpha = 1 - confidence
        from scipy import stats
        
        # Success rate confidence interval
        success_ci = stats.beta.interval(
            confidence, 
            1 + sum(self.successes), 
            1 + len(self.successes) - sum(self.successes)
        )
        
        # Turn count confidence interval
        turn_ci = stats.t.interval(
            confidence, 
            len(self.turn_counts) - 1,
            loc=np.mean(self.turn_counts),
            scale=stats.sem(self.turn_counts)
        )
        
        # Reward confidence interval
        reward_ci = stats.t.interval(
            confidence,
            len(self.rewards) - 1,
            loc=np.mean(self.rewards),
            scale=stats.sem(self.rewards)
        )
        
        return {
            'success_rate': success_ci,
            'avg_turns': turn_ci,
            'avg_reward': reward_ci
        }


def evaluate_agent(agent, tasks, state_encoder, num_episodes=100) -> Dict[str, Dict[str, float]]:
    """
    Evaluate agent on multiple tasks
    
    Args:
        agent: FAAgent instance
        tasks: List of task definitions
        state_encoder: StateEncoder instance
        num_episodes: Number of evaluation episodes per task
        
    Returns:
        results: {task_name: {metrics}}
    """
    results = {}
    agent.set_eval_mode()
    
    for task in tasks:
        print(f"Evaluating on task: {task.name}")
        metrics = DialogueMetrics()
        
        for episode in range(num_episodes):
            # Initialize episode
            state = task.reset()
            done = False
            turn_count = 0
            total_reward = 0
            
            while not done:
                # Select action (no exploration)
                action = agent.select_action(state, epsilon=0.0)
                
                # Execute action
                next_state, reward, done = task.step(action)
                
                # Update state and metrics
                state = next_state
                total_reward += reward
                turn_count += 1
            
            # Record episode results
            metrics.add_episode_result(
                success=task.is_successful(),
                turn_count=turn_count,
                total_reward=total_reward
            )
        
        results[task.name] = metrics.compute_metrics()
    
    return results


def compute_backward_transfer(results_history: List[Dict[str, Dict[str, float]]]) -> Dict[str, float]:
    """
    Compute Backward Transfer (BWT) metric
    
    BWT = (1/(T-1)) * Σ(S_T,i - S_i,i)
    Measures forgetting of old tasks
    
    Args:
        results_history: List of results after each task
                         results_history[t][task] = metrics after task t
        
    Returns:
        bwt_metrics: Dictionary with BWT values for different metrics
    """
    if len(results_history) < 2:
        return {}
    
    # Get all task names
    task_names = set()
    for results in results_history:
        task_names.update(results.keys())
    task_names = sorted(task_names)
    
    # Get metric names
    metric_names = ['success_rate', 'avg_reward', 'avg_turns']
    bwt_metrics = {}
    
    for metric in metric_names:
        bwt_sum = 0.0
        count = 0
        
        for task_name in task_names:
            # Find the first time this task was learned
            first_learned_idx = None
            for idx, results in enumerate(results_history):
                if task_name in results:
                    first_learned_idx = idx
                    break
            
            if first_learned_idx is None or first_learned_idx == len(results_history) - 1:
                continue
            
            # Performance when first learned
            initial_perf = results_history[first_learned_idx][task_name].get(metric, 0)
            
            # Final performance
            final_perf = results_history[-1][task_name].get(metric, 0)
            
            # For success_rate and reward, higher is better
            # For turns, lower is better, so we invert the BWT
            if metric == 'avg_turns':
                bwt_sum += initial_perf - final_perf  # Lower turns = better
            else:
                bwt_sum += final_perf - initial_perf
            
            count += 1
        
        if count > 0:
            bwt_metrics[f'bwt_{metric}'] = bwt_sum / count
    
    return bwt_metrics


def compute_forward_transfer(results_history: List[Dict[str, Dict[str, float]]]) -> Dict[str, float]:
    """
    Compute Forward Transfer (FWT) metric
    
    FWT = (1/(T-1)) * Σ(S_0,i - S_i,i)
    Measures how well knowledge from previous tasks helps with new tasks
    
    Args:
        results_history: List of results after each task
        
    Returns:
        fwt_metrics: Dictionary with FWT values
    """
    if len(results_history) < 2:
        return {}
    
    task_names = set()
    for results in results_history:
        task_names.update(results.keys())
    task_names = sorted(task_names)
    
    metric_names = ['success_rate', 'avg_reward', 'avg_turns']
    fwt_metrics = {}
    
    for metric in metric_names:
        fwt_sum = 0.0
        count = 0
        
        for task_name in task_names:
            # Skip first task (no prior knowledge)
            task_idx = None
            for idx, results in enumerate(results_history):
                if task_name in results:
                    task_idx = idx
                    break
            
            if task_idx is None or task_idx == 0:
                continue
            
            # Zero-shot performance (before any training)
            # Use results after first task as baseline
            baseline_perf = results_history[0].get(task_name, {}).get(metric, 0)
            
            # Performance after learning the task
            learned_perf = results_history[task_idx][task_name].get(metric, 0)
            
            # Compute improvement
            if metric == 'avg_turns':
                fwt_sum += baseline_perf - learned_perf  # Lower turns = better
            else:
                fwt_sum += learned_perf - baseline_perf
            
            count += 1
        
        if count > 0:
            fwt_metrics[f'fwt_{metric}'] = fwt_sum / count
    
    return fwt_metrics


def compute_learning_curves(training_history: Dict[str, List[float]]) -> Dict[str, np.ndarray]:
    """
    Compute smoothed learning curves from training history
    
    Args:
        training_history: Dictionary with metric histories
        
    Returns:
        smoothed_curves: Smoothed learning curves
    """
    smoothed_curves = {}
    
    for metric, values in training_history.items():
        if not values:
            smoothed_curves[metric] = np.array([])
            continue
        
        # Simple moving average smoothing
        window_size = min(50, len(values) // 10)
        if window_size < 2:
            smoothed_curves[metric] = np.array(values)
            continue
        
        smoothed = np.convolve(values, np.ones(window_size)/window_size, mode='valid')
        smoothed_curves[metric] = smoothed
    
    return smoothed_curves


def plot_training_curves(training_history: Dict[str, List[float]], 
                       save_path: str = None):
    """
    Plot training curves for different metrics
    
    Args:
        training_history: Dictionary with metric histories
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    # Metrics to plot
    metrics_to_plot = ['dqn_loss', 'fp_loss', 'aa_loss', 'total_loss']
    
    for i, metric in enumerate(metrics_to_plot):
        if metric not in training_history:
            continue
        
        values = training_history[metric]
        if not values:
            continue
        
        axes[i].plot(values, alpha=0.7, label=metric)
        
        # Add smoothed curve
        window_size = min(50, len(values) // 10)
        if window_size >= 2:
            smoothed = np.convolve(values, np.ones(window_size)/window_size, mode='valid')
            x_smooth = np.arange(len(smoothed)) + window_size//2
            axes[i].plot(x_smooth, smoothed, 'r-', linewidth=2, label='smoothed')
        
        axes[i].set_title(f'{metric.replace("_", " ").title()}')
        axes[i].set_xlabel('Training Steps')
        axes[i].set_ylabel('Loss')
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training curves saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def save_evaluation_results(results: Dict[str, Any], filepath: str):
    """
    Save evaluation results to JSON file
    
    Args:
        results: Evaluation results
        filepath: Path to save results
    """
    # Convert numpy types to native Python types for JSON serialization
    def convert_numpy(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.int_, np.intc, np.intp, np.int8, np.int16, 
                             np.int32, np.int64, np.uint8, np.uint16, 
                             np.uint32, np.uint64)):
            return int(obj)
        elif isinstance(obj, (np.float64, np.float16, np.float32)):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: convert_numpy(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy(v) for v in obj]
        else:
            return obj
    
    results_serializable = convert_numpy(results)
    
    with open(filepath, 'w') as f:
        json.dump(results_serializable, f, indent=2)
    
    print(f"Evaluation results saved to {filepath}")


def load_evaluation_results(filepath: str) -> Dict[str, Any]:
    """
    Load evaluation results from JSON file
    
    Args:
        filepath: Path to results file
        
    Returns:
        results: Loaded evaluation results
    """
    with open(filepath, 'r') as f:
        results = json.load(f)
    
    print(f"Evaluation results loaded from {filepath}")
    return results


def compare_agents(agent_results: Dict[str, Dict[str, float]], 
                  save_path: str = None) -> Dict[str, Dict[str, float]]:
    """
    Compare performance of different agents
    
    Args:
        agent_results: {agent_name: {task_name: {metrics}}}
        save_path: Path to save comparison results
        
    Returns:
        comparison: Comparison statistics
    """
    comparison = {}
    
    # Compute average metrics across tasks for each agent
    for agent_name, results in agent_results.items():
        avg_metrics = {}
        
        # Collect all metric values
        all_metrics = {}
        for task_name, task_results in results.items():
            for metric, value in task_results.items():
                if metric not in all_metrics:
                    all_metrics[metric] = []
                all_metrics[metric].append(value)
        
        # Compute averages and standard deviations
        for metric, values in all_metrics.items():
            avg_metrics[f'{metric}_mean'] = np.mean(values)
            avg_metrics[f'{metric}_std'] = np.std(values)
            avg_metrics[f'{metric}_min'] = np.min(values)
            avg_metrics[f'{metric}_max'] = np.max(values)
        
        comparison[agent_name] = avg_metrics
    
    # Find best agent for each metric
    best_agents = {}
    metrics = ['success_rate', 'avg_reward', 'avg_turns']
    
    for metric in metrics:
        mean_key = f'{metric}_mean'
        values = {agent: stats[mean_key] for agent, stats in comparison.items()}
        
        if metric == 'avg_turns':
            # Lower is better for turns
            best_agent = min(values, key=values.get)
        else:
            # Higher is better for success_rate and avg_reward
            best_agent = max(values, key=values.get)
        
        best_agents[f'best_{metric}'] = {
            'agent': best_agent,
            'value': values[best_agent]
        }
    
    comparison['best_agents'] = best_agents
    
    if save_path:
        save_evaluation_results(comparison, save_path)
    
    return comparison