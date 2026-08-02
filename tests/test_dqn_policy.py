import unittest
import torch
import numpy as np
import sys
import os

# Add project root and fa_agent_cdpl to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_root)
sys.path.append(os.path.join(project_root, 'fa_agent_cdpl'))

from models.dqn_policy import DQNPolicy


class TestDQNPolicy(unittest.TestCase):
    """Test cases for DQN Policy model"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.state_dim = 10
        self.action_dim = 5
        self.hidden_dim = 8
        self.batch_size = 4
        
        self.model = DQNPolicy(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            hidden_dim=self.hidden_dim
        )
    
    def test_model_initialization(self):
        """Test model initialization"""
        self.assertEqual(self.model.state_dim, self.state_dim)
        self.assertEqual(self.model.action_dim, self.action_dim)
        
        # Test forward pass
        state = torch.randn(self.batch_size, self.state_dim)
        q_values = self.model(state)
        self.assertEqual(q_values.shape, (self.batch_size, self.action_dim))
    
    def test_action_selection(self):
        """Test action selection"""
        state = torch.randn(self.batch_size, self.state_dim)
        
        # Test with exploration (epsilon = 1.0)
        actions = self.model.select_action(state, epsilon=1.0)
        self.assertEqual(len(actions), self.batch_size)
        self.assertTrue(all(0 <= a < self.action_dim for a in actions))
        
        # Test without exploration (epsilon = 0.0)
        actions = self.model.select_action(state, epsilon=0.0)
        self.assertEqual(len(actions), self.batch_size)
        self.assertTrue(all(0 <= a < self.action_dim for a in actions))
    
    def test_single_state_action_selection(self):
        """Test action selection with single state"""
        state = torch.randn(self.state_dim)
        
        action = self.model.select_action(state, epsilon=0.0)
        # Handle both int and 0-dim numpy arrays
        self.assertTrue(isinstance(action, (int, np.integer)) or (isinstance(action, np.ndarray) and action.ndim == 0))
        self.assertTrue(0 <= action < self.action_dim)
    
    def test_checkpoint_save_load(self):
        """Test model checkpoint saving and loading"""
        # Save checkpoint
        checkpoint_path = "test_checkpoint.pt"
        self.model.save_checkpoint(checkpoint_path)
        self.assertTrue(os.path.exists(checkpoint_path))
        
        # Create new model and load checkpoint
        new_model = DQNPolicy(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            hidden_dim=self.hidden_dim
        )
        
        config = new_model.load_checkpoint(checkpoint_path)
        
        # Test that parameters match
        for p1, p2 in zip(self.model.parameters(), new_model.parameters()):
            torch.testing.assert_close(p1, p2)
        
        # Test config
        self.assertEqual(config['state_dim'], self.state_dim)
        self.assertEqual(config['action_dim'], self.action_dim)
        
        # Clean up
        os.remove(checkpoint_path)


if __name__ == '__main__':
    unittest.main()