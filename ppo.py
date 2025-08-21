"""
PPO (Proximal Policy Optimization) Agent for Mini Bridge
Implements PPO from scratch using PyTorch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
import random


@dataclass
class Experience:
    """Single experience tuple for PPO"""
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool
    action_prob: float
    value: float
    action_mask: np.ndarray


class ActorCriticNetwork(nn.Module):
    """
    Combined Actor-Critic network for PPO
    Shared backbone with separate heads for policy and value
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dims: List[int] = None):
        super().__init__()
        
        if hidden_dims is None:
            hidden_dims = [256, 256, 128]
        
        # Shared layers
        layers = []
        prev_dim = state_dim
        for hidden_dim in hidden_dims[:-1]:  # All but last hidden layer
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            prev_dim = hidden_dim
        
        # Last shared layer (no dropout)
        layers.extend([
            nn.Linear(prev_dim, hidden_dims[-1]),
            nn.LayerNorm(hidden_dims[-1]),
            nn.ReLU()
        ])
        
        self.shared = nn.Sequential(*layers)
        
        # Actor head (policy)
        self.actor = nn.Sequential(
            nn.Linear(hidden_dims[-1], 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )
        
        # Critic head (value function)
        self.critic = nn.Sequential(
            nn.Linear(hidden_dims[-1], 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights using orthogonal initialization"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.constant_(module.bias, 0)
        
        # Special initialization for output layers
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)
    
    def forward(self, state: torch.Tensor, action_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass returning both policy logits and value estimate
        
        Args:
            state: Batch of states [batch_size, state_dim]
            action_mask: Valid actions mask [batch_size, action_dim]
        
        Returns:
            action_logits: Unnormalized action probabilities [batch_size, action_dim]
            value: State value estimates [batch_size, 1]
        """
        shared_features = self.shared(state)
        action_logits = self.actor(shared_features)
        
        # Apply action mask if provided
        if action_mask is not None:
            # Set invalid actions to very negative value
            action_logits = action_logits.masked_fill(action_mask == 0, -1e10)
        
        value = self.critic(shared_features)
        
        return action_logits, value
    
    def get_action(self, state: torch.Tensor, action_mask: Optional[torch.Tensor] = None, 
                   deterministic: bool = False) -> Tuple[int, float, float]:
        """
        Sample action from policy
        
        Returns:
            action: Selected action
            action_prob: Probability of selected action
            value: State value estimate
        """
        with torch.no_grad():
            action_logits, value = self.forward(state, action_mask)
            
            if deterministic:
                action = action_logits.argmax(dim=-1)
                action_probs = F.softmax(action_logits, dim=-1)
                action_prob = action_probs.gather(1, action.unsqueeze(-1)).squeeze(-1)
            else:
                dist = Categorical(logits=action_logits)
                action = dist.sample()
                action_prob = dist.probs.gather(1, action.unsqueeze(-1)).squeeze(-1)
            
            return action.item(), action_prob.item(), value.item()


class PPOAgent:
    """PPO Agent for training Mini Bridge"""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        device: str = None
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        
        # Device selection
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        # Initialize network
        self.network = ActorCriticNetwork(state_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=1000, eta_min=lr * 0.1
        )
        
        # Training statistics
        self.training_step = 0
        self.episode_count = 0
    
    def act(self, state: np.ndarray, action_mask: np.ndarray = None, 
            deterministic: bool = False) -> Tuple[int, float, float]:
        """
        Select action given state
        
        Returns:
            action: Selected action
            action_prob: Probability of action
            value: Estimated state value
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        if action_mask is not None:
            mask_tensor = torch.FloatTensor(action_mask).unsqueeze(0).to(self.device)
        else:
            mask_tensor = None
        
        action, action_prob, value = self.network.get_action(
            state_tensor, mask_tensor, deterministic
        )
        
        return action, action_prob, value
    
    def compute_gae(self, experiences: List[Experience]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute Generalized Advantage Estimation (GAE)
        
        Returns:
            advantages: GAE advantages for each experience
            returns: Discounted returns for each experience
        """
        rewards = [exp.reward for exp in experiences]
        values = [exp.value for exp in experiences]
        dones = [exp.done for exp in experiences]
        
        # Calculate discounted returns and advantages
        advantages = []
        returns = []
        
        # Bootstrap from last value if not done
        if not dones[-1]:
            # Get value of last next_state
            last_state = torch.FloatTensor(experiences[-1].next_state).unsqueeze(0).to(self.device)
            with torch.no_grad():
                _, last_value = self.network(last_state)
                last_value = last_value.item()
        else:
            last_value = 0
        
        # Calculate GAE backwards
        gae = 0
        for t in reversed(range(len(experiences))):
            if t == len(experiences) - 1:
                next_value = last_value
            else:
                next_value = values[t + 1]
            
            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            
            advantages.append(gae)
            returns.append(gae + values[t])
        
        advantages.reverse()
        returns.reverse()
        
        advantages = torch.FloatTensor(advantages).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        return advantages, returns
    
    def update(self, experiences: List[Experience], epochs: int = 4, 
               batch_size: int = 64) -> Dict[str, float]:
        """
        Update policy and value network using PPO
        
        Returns:
            Dictionary of training metrics
        """
        # Prepare data
        states = torch.FloatTensor([exp.state for exp in experiences]).to(self.device)
        actions = torch.LongTensor([exp.action for exp in experiences]).to(self.device)
        old_probs = torch.FloatTensor([exp.action_prob for exp in experiences]).to(self.device)
        action_masks = torch.FloatTensor([exp.action_mask for exp in experiences]).to(self.device)
        
        # Compute advantages and returns
        advantages, returns = self.compute_gae(experiences)
        
        # Training metrics
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        total_updates = 0
        
        # PPO epochs
        for epoch in range(epochs):
            # Shuffle indices for mini-batch training
            indices = np.arange(len(experiences))
            np.random.shuffle(indices)
            
            for start in range(0, len(experiences), batch_size):
                end = min(start + batch_size, len(experiences))
                batch_indices = indices[start:end]
                
                # Get batch data
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_probs = old_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                batch_masks = action_masks[batch_indices]
                
                # Forward pass
                action_logits, values = self.network(batch_states, batch_masks)
                values = values.squeeze(-1)
                
                # Calculate action probabilities
                dist = Categorical(logits=action_logits)
                new_probs = dist.probs.gather(1, batch_actions.unsqueeze(-1)).squeeze(-1)
                entropy = dist.entropy().mean()
                
                # PPO clipped objective
                ratio = new_probs / (batch_old_probs + 1e-8)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss (MSE)
                value_loss = F.mse_loss(values, batch_returns)
                
                # Total loss
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy
                
                # Backpropagation
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                self.optimizer.step()
                
                # Track metrics
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.item()
                total_updates += 1
        
        # Update learning rate
        self.scheduler.step()
        self.training_step += 1
        
        # Return training metrics
        return {
            'policy_loss': total_policy_loss / total_updates,
            'value_loss': total_value_loss / total_updates,
            'entropy': total_entropy / total_updates,
            'learning_rate': self.scheduler.get_last_lr()[0]
        }
    
    def save(self, path: str):
        """Save model checkpoint"""
        torch.save({
            'network_state': self.network.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'scheduler_state': self.scheduler.state_dict(),
            'training_step': self.training_step,
            'episode_count': self.episode_count
        }, path)
    
    def load(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.network.load_state_dict(checkpoint['network_state'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state'])
        self.training_step = checkpoint['training_step']
        self.episode_count = checkpoint['episode_count']