import random
import numpy as np
from collections import deque, defaultdict

class ReplayBuffer:
    """
    Basic replay buffer for storing dialogue experiences
    """
    
    def __init__(self, max_size=8000):
        """
        Initialize replay buffer
        
        Args:
            max_size: Maximum number of experiences to store
        """
        self.max_size = max_size
        self.buffer = []
        self.position = 0
    
    def add(self, state, action, reward, next_state, done=False):
        """
        Add experience to buffer
        
        Args:
            state: State vector
            action: Action taken
            reward: Reward received
            next_state: Next state vector
            done: Whether episode ended
        """
        if len(self.buffer) < self.max_size:
            self.buffer.append(None)
        
        self.buffer[self.position] = {
            'state': state,
            'action': action,
            'reward': reward,
            'next_state': next_state,
            'done': done
        }
        self.position = (self.position + 1) % self.max_size
    
    def sample(self, batch_size=32):
        """
        Sample random batch from buffer
        
        Args:
            batch_size: Number of experiences to sample
            
        Returns:
            batch: List of dictionaries
        """
        if len(self.buffer) < batch_size:
            batch_size = len(self.buffer)
        
        return random.sample(self.buffer, batch_size)
    
    def sample_batch(self, size=32):
        """
        Sample batch and convert to tensors
        
        Args:
            size: Batch size
            
        Returns:
            batch: Dictionary with tensorized data
        """
        if len(self.buffer) == 0:
            return None
        
        samples = self.sample(min(size, len(self.buffer)))
        
        states = []
        actions = []
        rewards = []
        next_states = []
        dones = []
        
        for sample in samples:
            states.append(sample['state'])
            actions.append(sample['action'])
            rewards.append(sample['reward'])
            next_states.append(sample['next_state'])
            dones.append(sample['done'])
        
        return {
            'states': np.array(states),
            'actions': np.array(actions),
            'rewards': np.array(rewards, dtype=np.float32),
            'next_states': np.array(next_states),
            'dones': np.array(dones, dtype=np.bool_)
        }
    
    def __len__(self):
        return len(self.buffer)
    
    def clear(self):
        """Clear all experiences"""
        self.buffer = []
        self.position = 0
    
    def truncate(self, new_size):
        """Truncate buffer to new size"""
        if new_size < len(self.buffer):
            self.buffer = self.buffer[:new_size]
            self.position = new_size % self.max_size


class ReplayManager:
    """
    Replay Manager for FA-Agent
    
    Manages experience buffer with power function decay:
    Memory at time t = a * t^(-b)
    
    Size of task_i when training task_j:
    quota_i = a_i * (j - i)^(-b_i)
    """
    
    def __init__(self, max_size=10000, decay_coeff=1.0):
        """
        Initialize Replay Manager
        
        Args:
            max_size: Maximum total size across all buffers
            decay_coeff: Decay coefficient b for power function
        """
        self.max_size = max_size
        self.decay_coeff = decay_coeff  # b coefficient
        self.sub_buffers = {}  # {task_id: ReplayBuffer}
        self.task_a_coeff = {}  # {task_id: a coefficient}
        self.current_task_id = 0
        
    def add_task_buffer(self, task_id, buffer, a_coeff=1.0):
        """
        Add a new task buffer to the manager
        
        Args:
            task_id: Task identifier
            buffer: ReplayBuffer for this task
            a_coeff: Coefficient a for power function
        """
        self.sub_buffers[task_id] = buffer
        self.task_a_coeff[task_id] = a_coeff
    
    def update_task_completion(self, task_id, completed_buffer):
        """
        Called when a task is completed
        
        Args:
            task_id: Completed task ID
            completed_buffer: Buffer from completed task
        """
        # Create a new buffer for this completed task
        new_buffer = ReplayBuffer(self.max_size)
        
        # Copy all experiences from completed buffer
        for i in range(len(completed_buffer)):
            exp = completed_buffer.buffer[i]
            new_buffer.add(
                exp['state'], exp['action'], exp['reward'],
                exp['next_state'], exp['done']
            )
        
        self.add_task_buffer(task_id, new_buffer)
    
    def update_quotas(self, current_task_id):
        """
        Reallocate buffer sizes based on power decay
        
        Args:
            current_task_id: Currently training task ID
        """
        self.current_task_id = current_task_id
        quotas = {}
        
        for task_id in self.sub_buffers:
            if task_id == current_task_id:
                continue  # Don't limit current task buffer
            
            time_diff = current_task_id - task_id
            if time_diff > 0:
                # Power function decay: quota_i = a_i * (j - i)^(-b_i)
                a_i = self.task_a_coeff.get(task_id, 1.0)
                quota_i = int(a_i * (time_diff ** -self.decay_coeff))
                quotas[task_id] = quota_i
        
        # Normalize quotas to fit within max_size
        if quotas:
            total = sum(quotas.values())
            if total > self.max_size:
                scale = self.max_size / total
                quotas = {k: int(v * scale) for k, v in quotas.items()}
            
            # Truncate buffers to quotas
            for task_id, quota in quotas.items():
                if task_id in self.sub_buffers:
                    self.sub_buffers[task_id].truncate(quota)
    
    def get_buffer(self, task_id):
        """Get buffer for specific task"""
        return self.sub_buffers.get(task_id, None)
    
    def get_all_buffers(self):
        """Get all task buffers (excluding current)"""
        all_buffers = []
        for task_id, buffer in self.sub_buffers.items():
            if task_id != self.current_task_id:
                all_buffers.append(buffer)
        return all_buffers
    
    def sample_old_tasks(self, total_samples=32):
        """
        Sample experiences from old task buffers
        
        Args:
            total_samples: Total number of samples to collect
            
        Returns:
            samples: List of samples from various old tasks
        """
        old_buffers = self.get_all_buffers()
        if not old_buffers:
            return []
        
        # Distribute samples across old buffers
        num_buffers = len(old_buffers)
        samples_per_buffer = max(1, total_samples // num_buffers)
        
        all_samples = []
        for buffer in old_buffers:
            if len(buffer) > 0:
                batch = buffer.sample_batch(samples_per_buffer)
                if batch is not None:
                    all_samples.append(batch)
        
        return all_samples
    
    def get_memory_usage(self):
        """Get current memory usage statistics"""
        total_size = sum(len(buffer) for buffer in self.sub_buffers.values())
        buffer_sizes = {task_id: len(buffer) 
                       for task_id, buffer in self.sub_buffers.items()}
        
        return {
            'total_size': total_size,
            'max_size': self.max_size,
            'buffer_sizes': buffer_sizes,
            'num_tasks': len(self.sub_buffers)
        }
    
    def get_decay_schedule(self, task_sequence):
        """
        Get the memory allocation schedule for a sequence of tasks
        
        Args:
            task_sequence: List of task IDs in training order
            
        Returns:
            schedule: Dictionary with memory allocation over time
        """
        schedule = {}
        
        for j, current_task in enumerate(task_sequence):
            quotas = {}
            for i, task_id in enumerate(task_sequence[:j+1]):
                if task_id == current_task:
                    continue
                
                time_diff = j - i
                if time_diff > 0:
                    a_i = self.task_a_coeff.get(task_id, 1.0)
                    quota_i = a_i * (time_diff ** -self.decay_coeff)
                    quotas[task_id] = quota_i
            
            # Normalize quotas
            if quotas:
                total = sum(quotas.values())
                if total > self.max_size:
                    scale = self.max_size / total
                    quotas = {k: int(v * scale) for k, v in quotas.items()}
            
            schedule[f'task_{j}_{current_task}'] = quotas
        
        return schedule
    
    def clear_all(self):
        """Clear all task buffers"""
        self.sub_buffers.clear()
        self.task_a_coeff.clear()