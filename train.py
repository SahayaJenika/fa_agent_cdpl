#!/usr/bin/env python3
"""
FA-Agent Training Script

Implements Algorithm 1 from the FA-Agent paper for continual dialogue policy learning.
"""

import argparse
import os
import sys
import numpy as np
import torch
from tqdm import tqdm
import json
import logging
from datetime import datetime

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import load_config, get_device
from agents.fa_agent import FAAgent
from utils.state_encoder import StateEncoder
from utils.metrics import evaluate_agent, compute_backward_transfer, save_evaluation_results, plot_training_curves


class SmartDialogueTask:
    """
    Action-dependent dialogue task for training FA-Agent.

    Each domain owns a non-overlapping slice of the 400-dim action space.
    The agent must learn to:
      1. Stay within the correct domain's action range.
      2. Select the required slot-filling actions (sampled per episode).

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

        # Number of required slots: 2 to ~5 depending on difficulty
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
        # Domain one-hot
        state[self.DOMAINS.index(self.domain)] = 1.0
        # Required / filled indicators
        for action in self.required_actions:
            local_idx = action - self.action_start
            state[6 + local_idx] = 1.0
            if action in self.filled_actions:
                state[72 + local_idx] = 1.0
        # Progress signals
        remaining = len(self.required_actions - self.filled_actions)
        state[138] = remaining / len(self.required_actions)
        state[139] = self.turn_count / self.max_turns
        return state

    def step(self, action):
        """Execute action; reward agent only for correct domain slot-filling actions."""
        self.turn_count += 1
        reward = -0.05  # step penalty

        if action in self.required_actions:
            if action not in self.filled_actions:
                self.filled_actions.add(action)
                reward += 1.0  # filled a required slot
        elif action < self.action_start or action > self.action_end:
            reward -= 0.2   # wrong domain penalty

        if self.filled_actions == self.required_actions:
            reward += 5.0   # task completion bonus
            self.success = True
            self.done = True
        elif self.turn_count >= self.max_turns:
            self.done = True

        self.current_state = self._encode_state()
        return self.current_state, reward, self.done

    def is_successful(self):
        """Return True only when all required slots were filled."""
        return self.success


def setup_logging(log_dir, experiment_name):
    """Setup logging configuration"""
    os.makedirs(log_dir, exist_ok=True)
    
    log_file = os.path.join(log_dir, f"{experiment_name}.log")
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__)


def train_fa_agent(args, status_callback=None):
    """
    Main training function implementing Algorithm 1
    
    Args:
        args: Command line arguments
        status_callback: Optional callback function for UI updates (status, metrics)
    """
    # Load configuration
    config = load_config(args.config)
    device = get_device(config)

    # Setup logging
    experiment_name = f"fa_agent_{args.task_order}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    logger = setup_logging(config.logging.log_dir, experiment_name)

    logger.info(f"Starting FA-Agent training with task order: {args.task_order}")
    logger.info(f"Device: {device}")
    logger.info(f"Configuration: {config}")
    
    if status_callback:
        status_callback("Starting training...", {"task_order": args.task_order})
    
    # Initialize components
    state_encoder = StateEncoder()
    agent = FAAgent(config)
    
    # Create output directories
    os.makedirs(config.logging.save_dir, exist_ok=True)
    
    # Get task sequence
    task_order = config.tasks.task_orders[args.task_order]
    tasks = [SmartDialogueTask(domain) for domain in task_order]
    
    logger.info(f"Training on {len(tasks)} tasks: {[task.name for task in tasks]}")
    
    # Training history for metrics
    results_history = []
    training_losses = {
        'dqn_loss': [],
        'fp_loss': [],
        'aa_loss': [],
        'total_loss': []
    }
    
    # Main training loop (Algorithm 1)
    for task_id, task in enumerate(tasks):
        logger.info(f"=== Training on Task {task_id}: {task.name} ===")
        if status_callback:
            status_callback(f"Training on Task {task_id}: {task.name}", {"task_id": task_id})
        
        # Warm-up with rule-based policy (simplified)
        if config.experiment.warmup_episodes > 0:
            logger.info(f"Warm-up phase: {config.experiment.warmup_episodes} episodes")
            for episode in range(config.experiment.warmup_episodes):
                state = task.reset()
                while not task.done:
                    # Random action constrained to domain's action range
                    action = np.random.randint(task.action_start, task.action_end + 1)
                    next_state, reward, done = task.step(action)
                    agent.store_transition(state, action, reward, next_state, done)
                    state = next_state
        
        # Early-stopping state for this task
        early_stop_threshold = getattr(config.experiment, 'early_stop_threshold', 0.85)
        early_stop_patience  = getattr(config.experiment, 'early_stop_patience',  3)
        consec_above = 0  # consecutive evals above threshold

        # Main training episodes
        for episode in tqdm(range(config.experiment.num_episodes),
                          desc=f"Task {task_id}"):
            state = task.reset()
            episode_reward = 0

            while not task.done:
                # ε-greedy action selection
                action = agent.select_action(state, epsilon=agent.epsilon)

                # Execute action
                next_state, reward, done = task.step(action)

                # Store transition
                agent.store_transition(state, action, reward, next_state, done)

                state = next_state
                episode_reward += reward

            # Update epsilon every episode
            agent.update_epsilon()

            # Update policy every update_freq episodes
            if episode % config.experiment.update_freq == 0:
                # Multiple training epochs per update
                current_step_losses = {}
                for epoch in range(config.experiment.update_epochs):
                    losses = agent.train_step(task_id)

                    if losses:
                        for key, value in losses.items():
                            if key in training_losses and isinstance(value, torch.Tensor):
                                val = value.item()
                                training_losses[key].append(val)
                                current_step_losses[key] = val

                # Update target network
                if episode % config.training.target_update_freq == 0:
                    agent.update_target_network()

                # Report metrics to UI
                if status_callback and current_step_losses:
                    status_callback(
                        f"Task {task_id} ({task.name}) - Episode {episode}",
                        {
                            "task_id": task_id,
                            "episode": episode,
                            "losses": current_step_losses,
                            "epsilon": agent.epsilon,
                            "reward": episode_reward
                        }
                    )

            # Evaluation, checkpointing, and early stopping
            if episode % config.experiment.eval_freq == 0:
                # Evaluate on current task and previous tasks
                eval_tasks = tasks[:task_id + 1]
                results = evaluate_agent(agent, eval_tasks, state_encoder, num_episodes=50)
                agent.set_train_mode()
                results_history.append(results)

                # Log current performance
                current_task_perf = results[task.name].get('success_rate', 0)
                logger.info(f"Episode {episode}: {task.name} success_rate = {current_task_perf:.3f}")

                if status_callback:
                    status_callback(
                        f"Eval: Task {task_id} Success Rate: {current_task_perf:.3f}",
                        {"success_rate": current_task_perf, "episode": episode}
                    )

                # Save checkpoint
                if episode % config.logging.checkpoint_freq == 0:
                    checkpoint_path = os.path.join(
                        config.logging.save_dir,
                        f"{experiment_name}_task{task_id}_ep{episode}.pt"
                    )
                    agent.save_checkpoint(checkpoint_path, episode, task_id)

                # Early stopping check
                if current_task_perf >= early_stop_threshold:
                    consec_above += 1
                    logger.info(
                        f"Early-stop counter: {consec_above}/{early_stop_patience} "
                        f"(threshold={early_stop_threshold:.2f})"
                    )
                    if consec_above >= early_stop_patience:
                        logger.info(
                            f"Early stopping task {task_id} ({task.name}) at episode {episode} "
                            f"— success_rate {current_task_perf:.3f} >= {early_stop_threshold:.2f} "
                            f"for {early_stop_patience} consecutive evals."
                        )
                        break
                else:
                    consec_above = 0  # reset if it dips below threshold
        
        # After completing task
        logger.info(f"Completed task {task_id}: {task.name}")
        agent.complete_task(task_id)
        
        # Final evaluation for this task
        final_results = evaluate_agent(agent, tasks[:task_id + 1], state_encoder, num_episodes=100)
        agent.set_train_mode()
        results_history.append(final_results)
        
        # Save intermediate results
        results_path = os.path.join(
            config.logging.save_dir,
            f"{experiment_name}_after_task{task_id}.json"
        )
        save_evaluation_results({
            'results_history': results_history,
            'task_id': task_id,
            'task_name': task.name
        }, results_path)
    
    # Final evaluation on all tasks
    logger.info("=== Final Evaluation ===")
    if status_callback:
        status_callback("Running final evaluation...", {})
        
    final_results = evaluate_agent(agent, tasks, state_encoder, num_episodes=200)
    results_history.append(final_results)
    
    # Compute continual learning metrics
    bwt_metrics = compute_backward_transfer(results_history)
    
    # Save final results
    final_results_data = {
        'experiment_name': experiment_name,
        'task_order': args.task_order,
        'config': dict(config),
        'results_history': results_history,
        'bwt_metrics': bwt_metrics,
        'training_losses': training_losses,
        'final_results': final_results
    }
    
    final_results_path = os.path.join(
        config.logging.save_dir,
        f"{experiment_name}_final.json"
    )
    save_evaluation_results(final_results_data, final_results_path)
    
    # Save final model
    final_model_path = os.path.join(
        config.logging.save_dir,
        f"{experiment_name}_final_model.pt"
    )
    agent.save_checkpoint(final_model_path)
    
    # Plot training curves
    if training_losses['total_loss']:
        plot_path = os.path.join(
            config.logging.save_dir,
            f"{experiment_name}_training_curves.png"
        )
        plot_training_curves(training_losses, plot_path)
    
    logger.info("=== Training Complete ===")
    if status_callback:
        status_callback("Training Complete!", {"final_results": final_results})
    logger.info(f"Final results saved to {final_results_path}")
    logger.info(f"Final model saved to {final_model_path}")
    
    # Print summary
    logger.info("\n=== Performance Summary ===")
    for task_name, metrics in final_results.items():
        logger.info(f"{task_name}:")
        logger.info(f"  Success Rate: {metrics.get('success_rate', 0):.3f}")
        logger.info(f"  Avg Turns: {metrics.get('avg_turns', 0):.1f}")
        logger.info(f"  Avg Reward: {metrics.get('avg_reward', 0):.3f}")
    
    if bwt_metrics:
        logger.info(f"\n=== Backward Transfer ===")
        for metric, value in bwt_metrics.items():
            logger.info(f"{metric}: {value:.3f}")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Train FA-Agent for Continual Dialogue Policy Learning')
    
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--task_order', type=str, choices=['A', 'B', 'C'], default='A',
                       help='Task order to use (A, B, or C)')
    parser.add_argument('--episodes', type=int, default=25000,
                       help='Number of training episodes per task')
    parser.add_argument('--mode', type=str, choices=['train', 'test'], default='train',
                       help='Training or testing mode')
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        train_fa_agent(args)
    else:
        print("Testing mode not implemented yet")


if __name__ == '__main__':
    main()