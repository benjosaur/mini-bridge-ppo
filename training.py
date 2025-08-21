"""
Self-Play Training System for Mini Bridge using PPO
Coordinates multi-agent self-play training
"""

import numpy as np
import torch
from typing import List, Dict, Optional
from collections import deque
import time
import json
from pathlib import Path
import matplotlib.pyplot as plt
from datetime import datetime

from wrapper import BridgeEnv, PlayerID
from ppo import PPOAgent, Experience


class SelfPlayTrainer:
    """Manages self-play training for Mini Bridge"""
    
    def __init__(
        self,
        state_dim: int = 256,
        action_dim: int = 19,
        buffer_size: int = 2048,
        batch_size: int = 64,
        ppo_epochs: int = 4,
        learning_rate: float = 3e-4,
        save_dir: str = "checkpoints",
        log_dir: str = "logs"
    ):
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.ppo_epochs = ppo_epochs
        
        # Create directories
        self.save_dir = Path(save_dir)
        self.log_dir = Path(log_dir)
        self.save_dir.mkdir(exist_ok=True)
        self.log_dir.mkdir(exist_ok=True)
        
        # Initialize agent (single policy for all players in self-play)
        self.agent = PPOAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            lr=learning_rate
        )
        
        # Experience buffers for each player
        self.experience_buffers = {
            pid: deque(maxlen=buffer_size) for pid in PlayerID
        }
        
        # Training metrics
        self.episode_rewards = deque(maxlen=100)
        self.contract_success_rate = deque(maxlen=100)
        self.training_metrics = []
        self.episode_count = 0
        
    def collect_episode(self, env: BridgeEnv, deterministic: bool = False) -> Dict:
        """
        Collect one complete episode of self-play
        
        Returns:
            Episode statistics
        """
        # Reset environment
        states = env.reset()
        episode_experiences = {pid: [] for pid in PlayerID}
        episode_done = False
        
        # Track episode stats
        total_rewards = {pid: 0 for pid in PlayerID}
        action_counts = {pid: 0 for pid in PlayerID}
        
        while not episode_done:
            # Get current player
            current_player = env.get_current_player()
            
            # Get state and action mask for current player
            state = states[current_player]
            action_mask = env.get_valid_actions_mask(current_player)
            
            # Select action using the agent
            action, action_prob, value = self.agent.act(
                state, action_mask, deterministic=deterministic
            )
            
            # Execute action in environment
            next_states, rewards, done, info = env.step(action, current_player)
            
            # Store experience for current player
            exp = Experience(
                state=state,
                action=action,
                reward=rewards[current_player],
                next_state=next_states[current_player],
                done=done,
                action_prob=action_prob,
                value=value,
                action_mask=action_mask
            )
            episode_experiences[current_player].append(exp)
            
            # Update tracking
            total_rewards[current_player] += rewards[current_player]
            action_counts[current_player] += 1
            
            # Update states
            states = next_states
            episode_done = done
        
        # Add experiences to buffers
        for pid in PlayerID:
            self.experience_buffers[pid].extend(episode_experiences[pid])
        
        # Calculate episode statistics
        episode_stats = {
            'total_rewards': total_rewards,
            'action_counts': action_counts,
            'contract_made': info.get('contract_made', False),
            'declarer': info.get('declarer'),
            'contract': info.get('contract')
        }
        
        return episode_stats
    
    def update_agent(self) -> Dict[str, float]:
        """
        Update agent using collected experiences from all players
        
        Returns:
            Training metrics
        """
        # Combine experiences from all players
        all_experiences = []
        for pid in PlayerID:
            all_experiences.extend(list(self.experience_buffers[pid]))
        
        if len(all_experiences) < self.batch_size:
            return {}
        
        # Shuffle experiences
        np.random.shuffle(all_experiences)
        
        # Update using PPO
        metrics = self.agent.update(
            all_experiences[:self.buffer_size],
            epochs=self.ppo_epochs,
            batch_size=self.batch_size
        )
        
        # Clear buffers after update
        for pid in PlayerID:
            self.experience_buffers[pid].clear()
        
        return metrics
    
    def train(
        self,
        num_episodes: int = 10000,
        update_frequency: int = 4,
        save_frequency: int = 100,
        eval_frequency: int = 50,
        verbose: bool = True
    ):
        """
        Main training loop
        
        Args:
            num_episodes: Total number of episodes to train
            update_frequency: Update agent every N episodes
            save_frequency: Save checkpoint every N episodes
            eval_frequency: Evaluate agent every N episodes
            verbose: Print training progress
        """
        env = BridgeEnv()
        start_time = time.time()
        
        for episode in range(num_episodes):
            # Collect episode
            episode_stats = self.collect_episode(env, deterministic=False)
            
            # Track metrics
            avg_reward = np.mean(list(episode_stats['total_rewards'].values()))
            self.episode_rewards.append(avg_reward)
            self.contract_success_rate.append(float(episode_stats['contract_made']))
            self.episode_count += 1
            
            # Update agent
            if (episode + 1) % update_frequency == 0:
                update_metrics = self.update_agent()
                
                if update_metrics:
                    self.training_metrics.append({
                        'episode': episode,
                        'timestamp': time.time() - start_time,
                        **update_metrics
                    })
            
            # Evaluation
            if (episode + 1) % eval_frequency == 0:
                eval_stats = self.evaluate(num_episodes=10)
                
                if verbose:
                    self._print_progress(episode, eval_stats)
            
            # Save checkpoint
            if (episode + 1) % save_frequency == 0:
                self.save_checkpoint(episode)
            
            # Save training curves periodically
            if (episode + 1) % 500 == 0:
                self.plot_training_curves()
        
        # Final save
        self.save_checkpoint(num_episodes)
        self.plot_training_curves()
        
        if verbose:
            print(f"\nTraining complete! Total time: {time.time() - start_time:.2f}s")
    
    def evaluate(self, num_episodes: int = 10) -> Dict:
        """
        Evaluate current policy
        
        Returns:
            Evaluation statistics
        """
        env = BridgeEnv()
        eval_rewards = []
        eval_contract_rate = []
        
        for _ in range(num_episodes):
            episode_stats = self.collect_episode(env, deterministic=True)
            avg_reward = np.mean(list(episode_stats['total_rewards'].values()))
            eval_rewards.append(avg_reward)
            eval_contract_rate.append(float(episode_stats['contract_made']))
        
        return {
            'mean_reward': np.mean(eval_rewards),
            'std_reward': np.std(eval_rewards),
            'contract_success_rate': np.mean(eval_contract_rate),
            'recent_train_reward': np.mean(self.episode_rewards) if self.episode_rewards else 0,
            'recent_train_contract_rate': np.mean(self.contract_success_rate) if self.contract_success_rate else 0
        }
    
    def _print_progress(self, episode: int, eval_stats: Dict):
        """Print training progress"""
        print(f"\n{'='*60}")
        print(f"Episode: {episode + 1}")
        print(f"Eval Mean Reward: {eval_stats['mean_reward']:.3f} ± {eval_stats['std_reward']:.3f}")
        print(f"Eval Contract Success: {eval_stats['contract_success_rate']*100:.1f}%")
        print(f"Train Mean Reward (recent 100): {eval_stats['recent_train_reward']:.3f}")
        print(f"Train Contract Success (recent 100): {eval_stats['recent_train_contract_rate']*100:.1f}%")
        
        if self.training_metrics:
            latest = self.training_metrics[-1]
            print(f"Policy Loss: {latest['policy_loss']:.4f}")
            print(f"Value Loss: {latest['value_loss']:.4f}")
            print(f"Entropy: {latest['entropy']:.4f}")
            print(f"Learning Rate: {latest['learning_rate']:.6f}")
    
    def save_checkpoint(self, episode: int):
        """Save training checkpoint"""
        checkpoint_path = self.save_dir / f"checkpoint_ep{episode}.pt"
        self.agent.save(str(checkpoint_path))
        
        # Save training metrics
        metrics_path = self.log_dir / f"metrics_ep{episode}.json"
        with open(metrics_path, 'w') as f:
            json.dump({
                'episode': episode,
                'episode_rewards': list(self.episode_rewards),
                'contract_success_rate': list(self.contract_success_rate),
                'training_metrics': self.training_metrics
            }, f)
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load training checkpoint"""
        self.agent.load(checkpoint_path)
        
        # Try to load metrics
        metrics_path = checkpoint_path.replace('checkpoints', 'logs').replace('.pt', '.json')
        try:
            with open(metrics_path, 'r') as f:
                data = json.load(f)
                self.episode_rewards = deque(data['episode_rewards'], maxlen=100)
                self.contract_success_rate = deque(data['contract_success_rate'], maxlen=100)
                self.training_metrics = data['training_metrics']
                self.episode_count = data['episode']
        except:
            pass
    
    def plot_training_curves(self):
        """Plot and save training curves"""
        if not self.training_metrics:
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        fig.suptitle('Mini Bridge PPO Training Progress', fontsize=16)
        
        # Episode rewards
        if self.episode_rewards:
            episodes = list(range(len(self.episode_rewards)))
            axes[0, 0].plot(episodes, list(self.episode_rewards), alpha=0.3)
            axes[0, 0].plot(episodes, np.convolve(list(self.episode_rewards), 
                                                  np.ones(20)/20, mode='valid'), 'r-')
            axes[0, 0].set_title('Episode Rewards')
            axes[0, 0].set_xlabel('Episode')
            axes[0, 0].set_ylabel('Mean Reward')
        
        # Contract success rate
        if self.contract_success_rate:
            episodes = list(range(len(self.contract_success_rate)))
            axes[0, 1].plot(episodes, list(self.contract_success_rate), alpha=0.3)
            axes[0, 1].plot(episodes, np.convolve(list(self.contract_success_rate),
                                                  np.ones(20)/20, mode='valid'), 'g-')
            axes[0, 1].set_title('Contract Success Rate')
            axes[0, 1].set_xlabel('Episode')
            axes[0, 1].set_ylabel('Success Rate')
        
        # Training losses
        episodes = [m['episode'] for m in self.training_metrics]
        policy_losses = [m['policy_loss'] for m in self.training_metrics]
        value_losses = [m['value_loss'] for m in self.training_metrics]
        entropies = [m['entropy'] for m in self.training_metrics]
        lrs = [m['learning_rate'] for m in self.training_metrics]
        
        axes[0, 2].plot(episodes, policy_losses)
        axes[0, 2].set_title('Policy Loss')
        axes[0, 2].set_xlabel('Episode')
        axes[0, 2].set_ylabel('Loss')
        
        axes[1, 0].plot(episodes, value_losses)
        axes[1, 0].set_title('Value Loss')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Loss')
        
        axes[1, 1].plot(episodes, entropies)
        axes[1, 1].set_title('Policy Entropy')
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Entropy')
        
        axes[1, 2].plot(episodes, lrs)
        axes[1, 2].set_title('Learning Rate')
        axes[1, 2].set_xlabel('Episode')
        axes[1, 2].set_ylabel('LR')
        
        plt.tight_layout()
        
        # Save figure
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        plt.savefig(self.log_dir / f"training_curves_{timestamp}.png", dpi=100)
        plt.close()


def main():
    """Main entry point for training"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train Mini Bridge with PPO Self-Play')
    parser.add_argument('--episodes', type=int, default=10000, help='Number of episodes to train')
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--buffer-size', type=int, default=2048, help='Experience buffer size')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size for PPO updates')
    parser.add_argument('--update-freq', type=int, default=4, help='Update frequency in episodes')
    parser.add_argument('--save-freq', type=int, default=100, help='Save frequency in episodes')
    parser.add_argument('--eval-freq', type=int, default=50, help='Evaluation frequency')
    parser.add_argument('--load', type=str, default=None, help='Load checkpoint path')
    parser.add_argument('--verbose', action='store_true', help='Print training progress')
    
    args = parser.parse_args()
    
    # Initialize trainer
    trainer = SelfPlayTrainer(
        learning_rate=args.lr,
        buffer_size=args.buffer_size,
        batch_size=args.batch_size
    )
    
    # Load checkpoint if specified
    if args.load:
        print(f"Loading checkpoint from {args.load}")
        trainer.load_checkpoint(args.load)
    
    # Start training
    print("Starting Mini Bridge PPO Self-Play Training")
    print(f"Device: {trainer.agent.device}")
    print(f"Episodes: {args.episodes}")
    print(f"Learning Rate: {args.lr}")
    print(f"Buffer Size: {args.buffer_size}")
    print(f"Batch Size: {args.batch_size}")
    print("-" * 60)
    
    trainer.train(
        num_episodes=args.episodes,
        update_frequency=args.update_freq,
        save_frequency=args.save_freq,
        eval_frequency=args.eval_freq,
        verbose=args.verbose
    )


if __name__ == "__main__":
    main()