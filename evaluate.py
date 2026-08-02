#!/usr/bin/env python3
"""
FA-Agent Evaluation Script

Evaluates trained FA-Agent models and computes continual learning metrics.
"""

import argparse
import os
import sys
import numpy as np
import torch
import json
import logging
from datetime import datetime

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import load_config, get_device
from agents.fa_agent import FAAgent
from utils.state_encoder import StateEncoder
from utils.metrics import (
    evaluate_agent, compute_backward_transfer, compute_forward_transfer,
    compare_agents, save_evaluation_results, load_evaluation_results
)


class SmartDialogueTask:
    """
    Action-dependent dialogue task for evaluating FA-Agent.

    Mirrors the training task exactly so evaluation metrics are meaningful.
    Each domain owns a non-overlapping slice of the 400-dim action space.
    Success requires the agent to select all required slot-filling actions
    for the correct domain within max_turns steps.

    State layout (393 dims):
      [0:6]    domain one-hot
      [6:72]   required action indicators (local indices in domain's 66-action slice)
      [72:138] filled action indicators   (same local indices)
      [138]    fraction of slots remaining (progress signal)
      [139]    normalised turn count
      [140:393] zeros (padding)
    """

    DOMAIN_ACTION_RANGES = {
        'restaurant': (0,   65),
        'hotel':      (66,  131),
        'attraction': (132, 197),
        'train':      (198, 263),
        'taxi':       (264, 329),
        'hospital':   (330, 395),
    }
    DOMAINS = ['restaurant', 'hotel', 'attraction', 'train', 'taxi', 'hospital']

    def __init__(self, domain, difficulty=0.5):
        self.domain = domain
        self.name = domain
        self.difficulty = difficulty
        self.state_dim = 393
        self.action_dim = 400

        self.action_start, self.action_end = self.DOMAIN_ACTION_RANGES[domain]
        self.num_domain_actions = self.action_end - self.action_start + 1  # 66

        self.min_required = 2
        self.max_required = max(2, int(self.num_domain_actions * difficulty * 0.15))
        self.max_turns = 20
        self.reset()

    def reset(self):
        """Sample a new set of required actions for this episode."""
        num_required = np.random.randint(self.min_required, self.max_required + 1)
        local_indices = np.random.choice(self.num_domain_actions, size=num_required, replace=False)
        self.required_actions = set(int(self.action_start + i) for i in local_indices)
        self.filled_actions = set()
        self.turn_count = 0
        self.done = False
        self.success = False
        self.current_state = self._encode_state()
        return self.current_state

    def _encode_state(self):
        state = np.zeros(self.state_dim)
        state[self.DOMAINS.index(self.domain)] = 1.0
        for action in self.required_actions:
            local_idx = action - self.action_start
            state[6 + local_idx] = 1.0
            if action in self.filled_actions:
                state[72 + local_idx] = 1.0
        remaining = len(self.required_actions - self.filled_actions)
        state[138] = remaining / len(self.required_actions)
        state[139] = self.turn_count / self.max_turns
        return state

    def step(self, action):
        """Execute action; reward agent only for correct domain slot-filling actions."""
        self.turn_count += 1
        reward = -0.05

        if action in self.required_actions:
            if action not in self.filled_actions:
                self.filled_actions.add(action)
                reward += 1.0
        elif action < self.action_start or action > self.action_end:
            reward -= 0.2

        if self.filled_actions == self.required_actions:
            reward += 5.0
            self.success = True
            self.done = True
        elif self.turn_count >= self.max_turns:
            self.done = True

        self.current_state = self._encode_state()
        return self.current_state, reward, self.done

    def is_successful(self):
        """Return True only when all required slots were filled."""
        return self.success


def setup_logging():
    """Setup logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)


def evaluate_single_model(args):
    """
    Evaluate a single trained model
    
    Args:
        args: Command line arguments
    """
    logger = setup_logging()
    logger.info(f"Evaluating model: {args.checkpoint}")
    
    # Load configuration
    config = load_config(args.config)
    device = get_device(config)
    logger.info(f"Device: {device}")

    # Initialize components
    state_encoder = StateEncoder()
    agent = FAAgent(config)
    
    # Load trained model
    agent.load_checkpoint(args.checkpoint)
    agent.set_eval_mode()
    
    # Create evaluation tasks
    task_order = config.tasks.task_orders[args.task_order]
    tasks = [SmartDialogueTask(domain) for domain in task_order]
    
    logger.info(f"Evaluating on {len(tasks)} tasks: {[task.name for task in tasks]}")
    
    # Evaluate model
    results = evaluate_agent(agent, tasks, state_encoder, num_episodes=args.episodes)
    
    # Print results
    logger.info("\n=== Evaluation Results ===")
    for task_name, metrics in results.items():
        logger.info(f"{task_name}:")
        logger.info(f"  Success Rate: {metrics.get('success_rate', 0):.3f} ± {metrics.get('success_rate_std', 0):.3f}")
        logger.info(f"  Avg Turns: {metrics.get('avg_turns', 0):.1f} ± {metrics.get('avg_turns_std', 0):.1f}")
        logger.info(f"  Avg Reward: {metrics.get('avg_reward', 0):.3f} ± {metrics.get('avg_reward_std', 0):.3f}")
        logger.info(f"  Episodes: {metrics.get('num_episodes', 0)}")
    
    # Save results
    output_dir = args.output_dir or "outputs"
    os.makedirs(output_dir, exist_ok=True)
    
    results_path = os.path.join(
        output_dir,
        f"eval_{os.path.basename(args.checkpoint).replace('.pt', '')}.json"
    )
    save_evaluation_results(results, results_path)
    
    logger.info(f"Results saved to: {results_path}")
    
    return results


def evaluate_continual_learning(args):
    """
    Evaluate continual learning performance from training history
    
    Args:
        args: Command line arguments
    """
    logger = setup_logging()
    logger.info(f"Evaluating continual learning from: {args.results_file}")
    
    # Load training results
    results_data = load_evaluation_results(args.results_file)
    results_history = results_data['results_history']
    
    if len(results_history) < 2:
        logger.error("Need at least 2 task evaluations for continual learning metrics")
        return
    
    # Compute backward transfer (BWT)
    bwt_metrics = compute_backward_transfer(results_history)
    
    # Compute forward transfer (FWT)
    fwt_metrics = compute_forward_transfer(results_history)
    
    # Print results
    logger.info("\n=== Continual Learning Metrics ===")
    
    if bwt_metrics:
        logger.info("Backward Transfer (BWT):")
        for metric, value in bwt_metrics.items():
            logger.info(f"  {metric}: {value:.4f}")
    
    if fwt_metrics:
        logger.info("Forward Transfer (FWT):")
        for metric, value in fwt_metrics.items():
            logger.info(f"  {metric}: {value:.4f}")
    
    # Learning trajectory
    logger.info("\n=== Learning Trajectory ===")
    for i, results in enumerate(results_history):
        task_names = list(results.keys())
        avg_success = np.mean([metrics.get('success_rate', 0) for metrics in results.values()])
        logger.info(f"After task {i}: tasks={task_names}, avg_success_rate={avg_success:.3f}")
    
    # Save results
    output_dir = args.output_dir or "outputs"
    os.makedirs(output_dir, exist_ok=True)
    
    cl_metrics = {
        'bwt_metrics': bwt_metrics,
        'fwt_metrics': fwt_metrics,
        'results_history': results_history,
        'experiment_name': results_data.get('experiment_name', 'unknown')
    }
    
    cl_results_path = os.path.join(
        output_dir,
        f"cl_metrics_{os.path.basename(args.results_file).replace('.json', '')}.json"
    )
    save_evaluation_results(cl_metrics, cl_results_path)
    
    logger.info(f"Continual learning metrics saved to: {cl_results_path}")
    
    return cl_metrics


def compare_models(args):
    """
    Compare multiple trained models
    
    Args:
        args: Command line arguments
    """
    logger = setup_logging()
    logger.info(f"Comparing models: {args.checkpoints}")

    # Load configuration
    config = load_config(args.config)
    device = get_device(config)
    logger.info(f"Device: {device}")
    
    # Initialize components
    state_encoder = StateEncoder()
    
    # Create evaluation tasks
    task_order = config.tasks.task_orders[args.task_order]
    tasks = [SmartDialogueTask(domain) for domain in task_order]
    
    # Evaluate each model
    agent_results = {}
    
    for checkpoint_path in args.checkpoints:
        logger.info(f"Evaluating: {checkpoint_path}")
        
        # Initialize and load agent
        agent = FAAgent(config)
        agent.load_checkpoint(checkpoint_path)
        agent.set_eval_mode()
        
        # Evaluate
        results = evaluate_agent(agent, tasks, state_encoder, num_episodes=args.episodes)
        
        # Extract model name from checkpoint path
        model_name = os.path.basename(checkpoint_path).replace('.pt', '').replace('.pth', '')
        agent_results[model_name] = results
    
    # Compare agents
    comparison = compare_agents(agent_results)
    
    # Print comparison
    logger.info("\n=== Model Comparison ===")
    
    for agent_name, stats in comparison.items():
        if agent_name == 'best_agents':
            continue
        
        logger.info(f"\n{agent_name}:")
        logger.info(f"  Success Rate: {stats.get('success_rate_mean', 0):.3f} ± {stats.get('success_rate_std', 0):.3f}")
        logger.info(f"  Avg Turns: {stats.get('avg_turns_mean', 0):.1f} ± {stats.get('avg_turns_std', 0):.1f}")
        logger.info(f"  Avg Reward: {stats.get('avg_reward_mean', 0):.3f} ± {stats.get('avg_reward_std', 0):.3f}")
    
    if 'best_agents' in comparison:
        logger.info("\n=== Best Performing Agents ===")
        for metric, best in comparison['best_agents'].items():
            logger.info(f"{metric}: {best['agent']} ({best['value']:.3f})")
    
    # Save results
    output_dir = args.output_dir or "outputs"
    os.makedirs(output_dir, exist_ok=True)
    
    comparison_path = os.path.join(
        output_dir,
        f"model_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    save_evaluation_results(comparison, comparison_path)
    
    logger.info(f"Comparison results saved to: {comparison_path}")
    
    return comparison


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Evaluate FA-Agent models')
    
    # Common arguments
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--task_order', type=str, choices=['A', 'B', 'C'], default='A',
                       help='Task order to use (A, B, or C)')
    parser.add_argument('--episodes', type=int, default=100,
                       help='Number of evaluation episodes per task')
    parser.add_argument('--output_dir', type=str, default='outputs',
                       help='Output directory for results')
    
    # Sub-commands
    subparsers = parser.add_subparsers(dest='mode', help='Evaluation mode')
    
    # Single model evaluation
    single_parser = subparsers.add_parser('single', help='Evaluate single model')
    single_parser.add_argument('--checkpoint', type=str, required=True,
                              help='Path to model checkpoint')
    
    # Continual learning evaluation
    cl_parser = subparsers.add_parser('cl', help='Evaluate continual learning metrics')
    cl_parser.add_argument('--results_file', type=str, required=True,
                          help='Path to training results JSON file')
    
    # Model comparison
    compare_parser = subparsers.add_parser('compare', help='Compare multiple models')
    compare_parser.add_argument('--checkpoints', type=str, nargs='+', required=True,
                               help='List of checkpoint paths to compare')
    
    args = parser.parse_args()
    
    if args.mode == 'single':
        evaluate_single_model(args)
    elif args.mode == 'cl':
        evaluate_continual_learning(args)
    elif args.mode == 'compare':
        compare_models(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()