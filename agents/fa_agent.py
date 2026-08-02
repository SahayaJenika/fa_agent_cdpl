import torch
import torch.nn.functional as F
import numpy as np
import os
from typing import Dict, List, Any, Optional

from models.dqn_policy import DQNPolicy
from models.forgetting_preventor import ForgettingPreventor
from models.adaptation_accelerator import AdaptationAccelerator
from models.replay_manager import ReplayManager, ReplayBuffer
from utils.state_encoder import StateEncoder

class FAAgent:
    """
    FA-Agent (Agent with Forgetting Preventor and Adaptation Accelerator)
    
    Main agent class implementing continual dialogue policy learning.
    Integrates all components: DQN backbone, FP, AA, and Replay Manager.
    """
    
    def __init__(self, config):
        """
        Initialize FA-Agent
        
        Args:
            config: Configuration object with hyperparameters
        """
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize neural networks
        self.q_network = DQNPolicy(
            state_dim=config.model.state_dim,
            action_dim=config.model.action_dim,
            hidden_dim=config.model.hidden_dim
        ).to(self.device)
        
        self.target_network = DQNPolicy(
            state_dim=config.model.state_dim,
            action_dim=config.model.action_dim,
            hidden_dim=config.model.hidden_dim
        ).to(self.device)
        
        # Initialize target network
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Initialize components
        self.fp = ForgettingPreventor()
        self.aa = AdaptationAccelerator(irm_lambda=1.0)
        self.replay_manager = ReplayManager(
            max_size=config.buffers.old_buffer_size,
            decay_coeff=config.buffers.power_decay_coeff
        )
        
        # Initialize buffers
        self.Dn = ReplayBuffer(config.buffers.current_buffer_size)  # Current task buffer
        self.Do = ReplayBuffer(config.buffers.old_buffer_size)     # Old tasks buffer
        
        # Initialize optimizer
        self.optimizer = torch.optim.Adam(
            self.q_network.parameters(),
            lr=config.training.initial_lr
        )
        
        # Initialize scheduler
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(
            self.optimizer,
            gamma=config.training.lr_decay
        )
        
        # Training state
        self.current_task_id = 0
        self.total_steps = 0
        self.epsilon = config.training.epsilon_start
        
        # Metrics tracking
        self.loss_history = {
            'dqn_loss': [],
            'fp_loss': [],
            'aa_loss': [],
            'total_loss': []
        }
    
    def select_action(self, state, epsilon=None):
        """
        Select action using ε-greedy policy
        
        Args:
            state: State vector (numpy array)
            epsilon: Exploration probability (optional)
            
        Returns:
            action: Selected action index
        """
        if epsilon is None:
            epsilon = self.epsilon
        
        # Convert state to tensor
        if not isinstance(state, torch.Tensor):
            state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        # ε-greedy action selection
        if np.random.random() < epsilon:
            return np.random.randint(0, self.config.model.action_dim)
        
        with torch.no_grad():
            q_values = self.q_network(state)
            action = q_values.argmax(dim=-1).item()
            return action
    
    def compute_dqn_loss(self, batch):
        """
        Compute DQN loss for a batch
        
        L_Q(θ) = E[(r + γ * max_a' Q'(s', a'; θ') - Q(s, a; θ))²]
        
        Args:
            batch: Dictionary with transition data
            
        Returns:
            loss: DQN loss tensor
        """
        states = torch.FloatTensor(np.array(batch['states'])).to(self.device)
        actions = torch.LongTensor(np.array(batch['actions'])).to(self.device)
        rewards = torch.FloatTensor(np.array(batch['rewards'])).to(self.device)
        next_states = torch.FloatTensor(np.array(batch['next_states'])).to(self.device)
        dones = torch.BoolTensor(np.array(batch['dones'])).to(self.device)
        
        # Compute target Q-values
        with torch.no_grad():
            next_q_values = self.target_network(next_states)
            max_next_q = next_q_values.max(1)[0]
            target_q_values = rewards + (self.config.training.discount_factor * 
                                       max_next_q * (~dones))
        
        # Compute current Q-values
        current_q_values = self.q_network(states)
        q_values = current_q_values.gather(1, actions.unsqueeze(1)).squeeze()
        
        # Compute MSE loss
        loss = F.mse_loss(q_values, target_q_values)
        
        return loss
    
    def train_step(self, task_id):
        """
        Perform one training step (Algorithm 1, line 13)
        
        Args:
            task_id: Current task ID
            
        Returns:
            losses: Dictionary of component losses
        """
        losses = {}
        
        # Update replay manager quotas for current task
        self.replay_manager.update_quotas(task_id)
        
        # Sample from current task buffer (Dn)
        if len(self.Dn) < self.config.training.batch_size:
            return losses
        
        batch_n = self.Dn.sample_batch(self.config.training.batch_size)
        
        # DQN Loss on current task (Eq. 3)
        loss_q = self.compute_dqn_loss(batch_n)
        losses['dqn_loss'] = loss_q
        
        # AA Loss on current task (Eq. 10)
        # Ensure batch components are tensors
        batch_n_tensors = {
            'states': torch.FloatTensor(np.array(batch_n['states'])).to(self.device),
            'actions': torch.LongTensor(np.array(batch_n['actions'])).to(self.device),
            'rewards': torch.FloatTensor(np.array(batch_n['rewards'])).to(self.device),
            'next_states': torch.FloatTensor(np.array(batch_n['next_states'])).to(self.device),
            'dones': torch.BoolTensor(np.array(batch_n['dones'])).to(self.device)
        }
        loss_aa_current = self.aa.compute_batch_irm_loss(
            self.q_network, self.target_network, batch_n_tensors,
            gamma=self.config.training.discount_factor
        )
        losses['aa_loss_current'] = loss_aa_current
        
        total_loss = loss_q + loss_aa_current
        
        # Add FP and AA Loss for old tasks (Eq. 8, 9)
        old_task_losses = []
        for old_task_id, old_buffer in self.replay_manager.sub_buffers.items():
            if old_task_id == task_id or len(old_buffer) == 0:
                continue
            
            # Sample from old task buffer
            batch_o = old_buffer.sample_batch(self.config.training.batch_size)
            if batch_o is None:
                continue
            
            # FP Loss for old task
            states_o = torch.FloatTensor(batch_o['states']).to(self.device)
            actions_o = torch.LongTensor(batch_o['actions']).to(self.device)
            
            loss_fp = self.fp.compute_loss(self.q_network, states_o, actions_o)
            old_task_losses.append(loss_fp)
            
            # AA Loss for old task
            loss_aa_old = self.aa.compute_batch_irm_loss(
                self.q_network, self.target_network, batch_o,
                gamma=self.config.training.discount_factor
            )
            old_task_losses.append(loss_aa_old)
        
        if old_task_losses:
            old_task_loss = torch.stack(old_task_losses).mean()
            losses['old_tasks_loss'] = old_task_loss
            total_loss = total_loss + old_task_loss
        
        # Update network
        self.optimizer.zero_grad()
        total_loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        
        self.optimizer.step()
        losses['total_loss'] = total_loss
        
        # Update learning rate
        self.total_steps += 1
        if self.total_steps % self.config.training.lr_decay_steps == 0:
            self.scheduler.step()
        
        return losses
    
    def update_target_network(self):
        """Update target network with current network weights"""
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def update_epsilon(self):
        """Update exploration rate"""
        self.epsilon = max(
            self.config.training.epsilon_end,
            self.epsilon * self.config.training.epsilon_decay
        )
    
    def complete_task(self, task_id):
        """
        Called when a task is completed
        
        Args:
            task_id: Completed task ID
        """
        # Add current buffer to replay manager
        self.replay_manager.update_task_completion(task_id, self.Dn)
        
        # Clear current buffer
        self.Dn.clear()
        
        # Update task ID
        self.current_task_id = task_id
        
        # Reset epsilon for new task
        self.epsilon = self.config.training.epsilon_start
    
    def store_transition(self, state, action, reward, next_state, done=False):
        """
        Store transition in current task buffer
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode ended
        """
        self.Dn.add(state, action, reward, next_state, done)
    
    def save_checkpoint(self, filepath, episode=None, task_id=None):
        """
        Save agent checkpoint
        
        Args:
            filepath: Path to save checkpoint
            episode: Current episode (optional)
            task_id: Current task ID (optional)
        """
        checkpoint = {
            'q_network_state': self.q_network.state_dict(),
            'target_network_state': self.target_network.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'scheduler_state': self.scheduler.state_dict(),
            'replay_manager': {
                'sub_buffers': self.replay_manager.sub_buffers,
                'task_a_coeff': self.replay_manager.task_a_coeff,
                'current_task_id': self.replay_manager.current_task_id
            },
            'training_state': {
                'current_task_id': self.current_task_id,
                'total_steps': self.total_steps,
                'epsilon': self.epsilon,
                'episode': episode,
                'task_id': task_id
            },
            'loss_history': self.loss_history,
            'config': self.config
        }
        
        torch.save(checkpoint, filepath)
        print(f"Checkpoint saved to {filepath}")
    
    def load_checkpoint(self, filepath):
        """
        Load agent from checkpoint
        
        Args:
            filepath: Path to checkpoint file
            
        Returns:
            checkpoint: Loaded checkpoint data
        """
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        
        self.q_network.load_state_dict(checkpoint['q_network_state'])
        self.target_network.load_state_dict(checkpoint['target_network_state'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state'])
        
        # Restore replay manager state
        rm_state = checkpoint['replay_manager']
        self.replay_manager.sub_buffers = rm_state['sub_buffers']
        self.replay_manager.task_a_coeff = rm_state['task_a_coeff']
        self.replay_manager.current_task_id = rm_state['current_task_id']
        
        # Restore training state
        train_state = checkpoint['training_state']
        self.current_task_id = train_state['current_task_id']
        self.total_steps = train_state['total_steps']
        self.epsilon = train_state['epsilon']
        
        if 'loss_history' in checkpoint:
            self.loss_history = checkpoint['loss_history']
        
        print(f"Checkpoint loaded from {filepath}")
        return checkpoint
    
    def get_training_stats(self):
        """Get current training statistics"""
        memory_usage = self.replay_manager.get_memory_usage()
        
        return {
            'current_task_id': self.current_task_id,
            'total_steps': self.total_steps,
            'epsilon': self.epsilon,
            'current_lr': self.optimizer.param_groups[0]['lr'],
            'memory_usage': memory_usage,
            'loss_history': {k: (v[-10:] if v else []) for k, v in self.loss_history.items()}
        }
    
    def set_eval_mode(self):
        """Set agent to evaluation mode"""
        self.q_network.eval()
        self.target_network.eval()
    
    def set_train_mode(self):
        """Set agent to training mode"""
        self.q_network.train()
        self.target_network.train()