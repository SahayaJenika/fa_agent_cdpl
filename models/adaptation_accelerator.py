import torch
import torch.nn.functional as F
import numpy as np

class AdaptationAccelerator:
    """
    Adaptation Accelerator (AA) component for FA-Agent
    
    Applies Invariant Risk Minimization (IRM) to extract stable 
    features across tasks and improve generalization to new tasks.
    
    L_AA = Σ ||∇_w L_Q(w·Q)||² at w=1
    """
    
    def __init__(self, irm_lambda=1.0):
        """
        Initialize Adaptation Accelerator
        
        Args:
            irm_lambda: Weight for IRM penalty term
        """
        self.irm_lambda = irm_lambda
    
    def compute_dqn_loss(self, q_values, target_q_values, actions):
        """
        Compute standard DQN loss
        
        Args:
            q_values: torch.Tensor of shape [batch_size, action_dim]
            target_q_values: torch.Tensor of shape [batch_size]
            actions: torch.Tensor of shape [batch_size]
            
        Returns:
            loss: MSE loss tensor
        """
        # Gather Q-values for taken actions
        q_pred = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        return F.mse_loss(q_pred, target_q_values)
    
    def compute_irm_penalty(self, q_network, target_network, states, actions, 
                           rewards, next_states, gamma=0.99):
        """
        Compute IRM gradient norm penalty for a single environment/task
        
        L_IRM = ||∇_w L_Q(w·Q)||² at w=1
        
        Args:
            q_network: DQN policy network
            target_network: Target Q-network
            states: torch.Tensor of shape [batch_size, state_dim]
            actions: torch.Tensor of shape [batch_size]
            rewards: torch.Tensor of shape [batch_size]
            next_states: torch.Tensor of shape [batch_size, state_dim]
            gamma: Discount factor
            
        Returns:
            irm_penalty: Gradient norm penalty tensor
        """
        # Convert inputs to tensors if they aren't already
        if not isinstance(states, torch.Tensor):
            states = torch.FloatTensor(np.array(states)).to(q_network.device)
        if not isinstance(actions, torch.Tensor):
            actions = torch.LongTensor(np.array(actions)).to(q_network.device)
        if not isinstance(rewards, torch.Tensor):
            rewards = torch.FloatTensor(np.array(rewards)).to(q_network.device)
        if not isinstance(next_states, torch.Tensor):
            next_states = torch.FloatTensor(np.array(next_states)).to(q_network.device)

        # Scale factor w with gradient tracking
        w = torch.tensor(1.0, requires_grad=True, device=states.device)
        
        # Compute scaled Q-values
        q_values = w * q_network(states)
        
        # Compute target Q-values
        with torch.no_grad():
            next_q_values = target_network(next_states)
            max_next_q = next_q_values.max(1)[0]
            target_q_values = rewards + gamma * max_next_q
        
        # Compute DQN loss with scaled Q-values
        loss = self.compute_dqn_loss(q_values, target_q_values, actions)
        
        # Compute gradient of loss w.r.t. scaling factor w
        grad = torch.autograd.grad(loss, w, create_graph=True)[0]
        
        # IRM penalty is squared gradient norm
        irm_penalty = grad ** 2
        
        return irm_penalty
    
    def compute_loss(self, q_network, target_network, buffers, gamma=0.99):
        """
        Compute total Adaptation Accelerator loss across multiple buffers
        
        Args:
            q_network: DQN policy network
            target_network: Target Q-network
            buffers: List of replay buffers (old and new tasks)
            gamma: Discount factor
            
        Returns:
            total_penalty: Combined IRM penalty from all buffers
        """
        total_penalty = torch.tensor(0.0, device=q_network.device)
        
        for buffer in buffers:
            if len(buffer) == 0:
                continue
                
            # Sample batch from buffer
            batch = buffer.sample_batch()
            if batch is None:
                continue
                
            states = batch['states']
            actions = batch['actions']
            rewards = batch['rewards']
            next_states = batch['next_states']
            
            # Compute IRM penalty for this buffer
            irm_penalty = self.compute_irm_penalty(
                q_network, target_network, 
                states, actions, rewards, next_states, gamma
            )
            
            total_penalty += irm_penalty
        
        return self.irm_lambda * total_penalty
    
    def compute_batch_irm_loss(self, q_network, target_network, batch, gamma=0.99):
        """
        Compute IRM loss for a single batch
        
        Args:
            q_network: DQN policy network
            target_network: Target Q-network
            batch: Dictionary with transition data
            gamma: Discount factor
            
        Returns:
            irm_loss: IRM penalty tensor
        """
        states = batch['states']
        actions = batch['actions']
        rewards = batch['rewards']
        next_states = batch['next_states']
        
        return self.compute_irm_penalty(
            q_network, target_network,
            states, actions, rewards, next_states, gamma
        )
    
    def evaluate_feature_invariance(self, q_network, buffers):
        """
        Evaluate how invariant the learned features are across tasks
        
        Args:
            q_network: DQN policy network
            buffers: List of replay buffers from different tasks
            
        Returns:
            metrics: Dictionary with invariance metrics
        """
        if len(buffers) < 2:
            return {'feature_variance': 0.0, 'gradient_similarity': 0.0}
        
        features = []
        gradients = []
        
        for i, buffer in enumerate(buffers):
            if len(buffer) == 0:
                continue
                
            batch = buffer.sample_batch(size=64)
            if batch is None:
                continue
                
            states = batch['states']
            
            # Extract features from the first hidden layer
            with torch.no_grad():
                # Assume first layer extracts features
                feature = q_network.network[0](states)  # First linear layer
                feature = q_network.network[1](feature)  # ReLU activation
                features.append(feature.mean(dim=0))
            
            # Compute gradient norms for this task
            q_values = q_network(states)
            q_values.mean().backward(retain_graph=True)
            grad_norms = []
            for param in q_network.parameters():
                if param.grad is not None:
                    grad_norms.append(param.grad.norm().item())
            gradients.append(grad_norms)
            q_network.zero_grad()
        
        # Compute feature variance across tasks
        if len(features) >= 2:
            features = torch.stack(features)
            feature_variance = features.var(dim=0).mean().item()
        else:
            feature_variance = 0.0
        
        # Compute gradient similarity across tasks
        if len(gradients) >= 2:
            import numpy as np
            grad_similarities = []
            for i in range(len(gradients)):
                for j in range(i + 1, len(gradients)):
                    grad_i = np.array(gradients[i])
                    grad_j = np.array(gradients[j])
                    # Cosine similarity
                    similarity = np.dot(grad_i, grad_j) / (
                        np.linalg.norm(grad_i) * np.linalg.norm(grad_j) + 1e-8
                    )
                    grad_similarities.append(similarity)
            gradient_similarity = np.mean(grad_similarities)
        else:
            gradient_similarity = 0.0
        
        return {
            'feature_variance': feature_variance,
            'gradient_similarity': gradient_similarity,
            'num_tasks_evaluated': len(features)
        }