import torch
import torch.nn.functional as F

class ForgettingPreventor:
    """
    Forgetting Preventor (FP) component for FA-Agent
    
    Uses behavior cloning (cross-entropy loss) to force the agent 
    to take actions consistent with replayed experience from old tasks.
    
    L_FP = -Σ log(softmax(Q(s, ·))[a_replay])
    """
    
    def __init__(self, temperature=1.0):
        """
        Initialize Forgetting Preventor
        
        Args:
            temperature: Temperature for softmax scaling
        """
        self.temperature = temperature
    
    def compute_loss(self, q_network, states, actions, reduction='mean'):
        """
        Compute cross-entropy loss between replayed action and predicted action
        
        Args:
            q_network: DQN policy network
            states: torch.Tensor of shape [batch_size, state_dim]
            actions: torch.Tensor of shape [batch_size] (action indices)
            reduction: 'mean', 'sum', or 'none'
            
        Returns:
            loss: Cross-entropy loss tensor
        """
        q_values = q_network(states)  # [batch_size, num_actions]
        
        # Apply temperature scaling if needed
        if self.temperature != 1.0:
            q_values = q_values / self.temperature
        
        # Compute log softmax over actions
        log_softmax = F.log_softmax(q_values, dim=1)
        
        # Gather log probabilities for the replayed actions
        # actions shape: [batch_size] -> [batch_size, 1]
        actions_unsqueezed = actions.unsqueeze(1)
        log_probs = log_softmax.gather(1, actions_unsqueezed)

        # Cross-entropy loss is negative log likelihood
        loss = -log_probs.squeeze(1)
        
        if reduction == 'mean':
            return loss.mean()
        elif reduction == 'sum':
            return loss.sum()
        else:  # 'none'
            return loss
    
    def compute_batch_loss(self, q_network, batch):
        """
        Compute FP loss from a batch of replayed experience
        
        Args:
            q_network: DQN policy network
            batch: Dictionary containing 'states' and 'actions' tensors
            
        Returns:
            loss: Cross-entropy loss tensor
        """
        states = batch['states']
        actions = batch['actions']
        
        return self.compute_loss(q_network, states, actions)
    
    def evaluate_consistency(self, q_network, states, actions):
        """
        Evaluate how consistent the current policy is with replayed actions
        
        Args:
            q_network: DQN policy network
            states: torch.Tensor of shape [batch_size, state_dim]
            actions: torch.Tensor of shape [batch_size] (action indices)
            
        Returns:
            metrics: Dictionary containing consistency metrics
        """
        with torch.no_grad():
            q_values = q_network(states)
            predicted_actions = q_values.argmax(dim=1)
            
            # Accuracy: how many predicted actions match replayed actions
            accuracy = (predicted_actions == actions).float().mean()
            
            # Cross-entropy loss
            loss = self.compute_loss(q_network, states, actions, reduction='mean')
            
            # KL divergence (approximate)
            q_probs = F.softmax(q_values, dim=1)
            target_probs = F.one_hot(actions, num_classes=q_values.size(1)).float()
            kl_div = F.kl_div(q_probs.log(), target_probs, reduction='batchmean')
            
            return {
                'accuracy': accuracy.item(),
                'cross_entropy_loss': loss.item(),
                'kl_divergence': kl_div.item()
            }