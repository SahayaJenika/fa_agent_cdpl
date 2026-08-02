import torch
import torch.nn as nn
import numpy as np

class DQNPolicy(nn.Module):
    """
    Deep Q-Network Policy for dialogue system
    Backbone neural network for FA-Agent
    """
    
    def __init__(self, state_dim=393, action_dim=400, hidden_dim=100):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize network weights"""
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.constant_(layer.bias, 0)
    
    def forward(self, state):
        """
        Forward pass through the network
        
        Args:
            state: torch.Tensor of shape [batch_size, state_dim]
            
        Returns:
            Q-values: torch.Tensor of shape [batch_size, action_dim]
        """
        return self.network(state)
    
    def select_action(self, state, epsilon=0.0):
        """
        ε-greedy action selection
        
        Args:
            state: torch.Tensor of shape [state_dim] or [batch_size, state_dim]
            epsilon: exploration probability
            
        Returns:
            action: int or np.ndarray of selected actions
        """
        if np.random.random() < epsilon:
            # Random exploration
            batch_size = state.shape[0] if len(state.shape) > 1 else 1
            return np.random.randint(0, self.action_dim, size=batch_size)
        
        with torch.no_grad():
            q_values = self.forward(state)
            return q_values.argmax(dim=-1).cpu().numpy()
    
    def get_q_values(self, state):
        """Get Q-values for given states"""
        with torch.no_grad():
            return self.forward(state)
    
    def save_checkpoint(self, filepath):
        """Save model checkpoint"""
        torch.save({
            'model_state_dict': self.state_dict(),
            'model_config': {
                'state_dim': self.state_dim,
                'action_dim': self.action_dim
            }
        }, filepath)
    
    def load_checkpoint(self, filepath):
        """Load model from checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.load_state_dict(checkpoint['model_state_dict'])
        return checkpoint['model_config']