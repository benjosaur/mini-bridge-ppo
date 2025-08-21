"""
Interactive play against trained PPO agent
Allows humans to play Mini Bridge against the trained AI
"""

import torch
import numpy as np
from pathlib import Path
import os
import time
from typing import Optional

from mini_bridge import MiniBridgeGame, PlayerID, BidType, Card, GameState
from bridge_env import BridgeEnv
from ppo_agent import PPOAgent


class TrainedAgentPlayer:
    """Wrapper for using trained PPO agent in the original game"""
    
    def __init__(self, checkpoint_path: str, device: str = None):
        """
        Load trained agent from checkpoint
        
        Args:
            checkpoint_path: Path to saved model checkpoint
            device: Device to run inference on
        """
        self.env = BridgeEnv()
        
        # Load agent
        self.agent = PPOAgent(
            state_dim=256,
            action_dim=19,
            device=device
        )
        self.agent.load(checkpoint_path)
        self.agent.network.eval()  # Set to evaluation mode
        
        print(f"Loaded trained agent from {checkpoint_path}")
    
    async def get_bid(self, game: MiniBridgeGame, player: PlayerID) -> BidType:
        """Get bid from trained agent"""
        # Sync game state with environment
        self._sync_game_state(game)
        
        # Get state and action mask
        state = self.env._get_state_vector(player)
        action_mask = self.env.get_valid_actions_mask(player)
        
        # Get action from agent (deterministic for play)
        action, _, _ = self.agent.act(state, action_mask, deterministic=True)
        
        # Convert action to bid
        if action < 7:
            bid_type = self.env.action_to_bid.get(action, BidType.PASS)
            return bid_type
        
        return BidType.PASS
    
    async def get_card_play(self, game: MiniBridgeGame, player: PlayerID) -> Card:
        """Get card play from trained agent"""
        # Sync game state
        self._sync_game_state(game)
        
        # Get state and action mask
        state = self.env._get_state_vector(player)
        action_mask = self.env.get_valid_actions_mask(player)
        
        # Get action from agent
        action, _, _ = self.agent.act(state, action_mask, deterministic=True)
        
        # Convert action to card
        if action >= 7:
            card_idx = action - 7
            if card_idx < len(self.env.all_possible_cards):
                card = self.env.all_possible_cards[card_idx]
                # Check if player has this card
                if card in game.players[player]["hand"]:
                    return card
        
        # Fallback to first legal card
        legal_cards = game.get_legal_moves(player)
        return legal_cards[0] if legal_cards else game.players[player]["hand"][0]
    
    def _sync_game_state(self, game: MiniBridgeGame):
        """Synchronize environment with game state"""
        # Copy game state to environment
        self.env.game = game


class InteractiveGame:
    """Interactive game interface for playing against trained agent"""
    
    def __init__(self, checkpoint_path: Optional[str] = None, 
                 human_players: list = None,
                 use_original_ai: bool = False):
        """
        Initialize interactive game
        
        Args:
            checkpoint_path: Path to trained model (None for original AI)
            human_players: List of PlayerIDs that are human controlled
            use_original_ai: If True, use original Claude AI for non-human players
        """
        self.game = MiniBridgeGame()
        
        if human_players is None:
            # Default: North and South are human
            human_players = [PlayerID.NORTH, PlayerID.SOUTH]
        
        # Set player types
        for pid in PlayerID:
            self.game.players[pid]["is_human"] = pid in human_players
        
        # Initialize AI player
        self.trained_agent = None
        self.use_original_ai = use_original_ai
        
        if checkpoint_path and os.path.exists(checkpoint_path):
            self.trained_agent = TrainedAgentPlayer(checkpoint_path)
            print(f"Using trained PPO agent for AI players")
        elif not use_original_ai:
            print("No checkpoint provided, using random AI")
        else:
            print("Using original Claude AI for AI players")
    
    async def play_game(self):
        """Main game loop"""
        print("\n" + "="*60)
        print("🌉 Welcome to Mini Bridge! 🌉")
        print("="*60)
        
        if self.trained_agent:
            print("You're playing against a trained PPO agent!")
        elif self.use_original_ai:
            print("You're playing against Claude AI!")
        else:
            print("You're playing against a random AI!")
        
        print("\nHuman players:", [p.value for p in PlayerID if self.game.players[p]["is_human"]])
        print("AI players:", [p.value for p in PlayerID if not self.game.players[p]["is_human"]])
        print("\nEnter 'q' at any prompt to quit.\n")
        
        input("Press Enter to start the game...")
        
        # Deal cards
        self.game.deal_cards()
        
        # Bidding phase
        while self.game.game_state == GameState.BIDDING:
            self.game.clear_screen()
            self.game.display_game_state()
            
            if self.game.players[self.game.current_player]["is_human"]:
                bid = self.game.get_human_bid(self.game.current_player)
            else:
                print(f"\n🤖 {self.game.current_player.value} is thinking...")
                
                if self.trained_agent:
                    bid = await self.trained_agent.get_bid(self.game, self.game.current_player)
                elif self.use_original_ai:
                    bid = await self.game.get_ai_bid(self.game.current_player)
                else:
                    bid = self._get_random_bid()
                
                print(f"{self.game.current_player.value} bids: {bid.value}")
                time.sleep(1.5)
            
            bidding_complete = self.game.process_bid(bid)
            if bidding_complete:
                break
        
        # Card play phase
        while self.game.game_state == GameState.CARD_PLAY:
            self.game.clear_screen()
            self.game.display_game_state()
            
            # Handle declarer playing for dummy
            active_player = self.game.current_player
            if self.game.current_player == self.game.dummy:
                active_player = self.game.declarer
                print(f"\n🎭 {self.game.declarer.value} plays for dummy ({self.game.dummy.value})")
            
            if self.game.players[active_player]["is_human"]:
                card = self.game.get_human_card_play(self.game.current_player)
            else:
                print(f"\n🤖 {active_player.value} is thinking...")
                
                if self.trained_agent:
                    card = await self.trained_agent.get_card_play(self.game, self.game.current_player)
                elif self.use_original_ai:
                    card = await self.game.get_ai_card_play(self.game.current_player)
                else:
                    card = self._get_random_card(self.game.current_player)
                
                print(f"{active_player.value} plays: {card}")
                time.sleep(1.5)
            
            hand_complete = self.game.process_card_play(card)
            if hand_complete:
                break
        
        # Display final results
        self.game.display_final_results()
        
        # Ask if want to play again
        print("\n" + "="*60)
        again = input("Play another game? (y/n): ").strip().lower()
        if again == 'y':
            await self.play_game()
    
    def _get_random_bid(self) -> BidType:
        """Get random valid bid"""
        valid_bids = self.game.get_valid_bids()
        # Bias towards passing for random player
        if BidType.PASS in valid_bids and np.random.random() > 0.3:
            return BidType.PASS
        return np.random.choice(valid_bids)
    
    def _get_random_card(self, player: PlayerID) -> Card:
        """Get random legal card"""
        legal_cards = self.game.get_legal_moves(player)
        return np.random.choice(legal_cards)


async def main():
    """Main entry point for interactive play"""
    import argparse
    import asyncio
    
    parser = argparse.ArgumentParser(description='Play Mini Bridge against trained AI')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to trained model checkpoint')
    parser.add_argument('--human-north', action='store_true',
                       help='Make North player human-controlled')
    parser.add_argument('--human-south', action='store_true',
                       help='Make South player human-controlled')
    parser.add_argument('--human-east', action='store_true',
                       help='Make East player human-controlled')
    parser.add_argument('--human-west', action='store_true',
                       help='Make West player human-controlled')
    parser.add_argument('--all-human', action='store_true',
                       help='Make all players human-controlled')
    parser.add_argument('--all-ai', action='store_true',
                       help='Make all players AI-controlled (watch mode)')
    parser.add_argument('--use-claude', action='store_true',
                       help='Use original Claude AI instead of trained agent')
    
    args = parser.parse_args()
    
    # Determine human players
    human_players = []
    if args.all_human:
        human_players = list(PlayerID)
    elif args.all_ai:
        human_players = []
    else:
        # Default is North and South are human
        human_players = [PlayerID.NORTH, PlayerID.SOUTH]
        
        # Override with specific flags
        if args.human_north or args.human_south or args.human_east or args.human_west:
            human_players = []
            if args.human_north:
                human_players.append(PlayerID.NORTH)
            if args.human_south:
                human_players.append(PlayerID.SOUTH)
            if args.human_east:
                human_players.append(PlayerID.EAST)
            if args.human_west:
                human_players.append(PlayerID.WEST)
    
    # Find latest checkpoint if not specified
    if not args.checkpoint and not args.use_claude:
        checkpoints_dir = Path("checkpoints")
        if checkpoints_dir.exists():
            checkpoints = list(checkpoints_dir.glob("checkpoint_ep*.pt"))
            if checkpoints:
                # Sort by episode number
                checkpoints.sort(key=lambda x: int(x.stem.split('_ep')[1]))
                args.checkpoint = str(checkpoints[-1])
                print(f"Using latest checkpoint: {args.checkpoint}")
    
    # Initialize game
    game = InteractiveGame(
        checkpoint_path=args.checkpoint,