"""
RL Environment Wrapper for Mini Bridge
Provides gymnasium-style interface for training RL agents
"""

import numpy as np
from typing import Dict, Tuple, Optional, List
from enum import Enum
import copy
from dataclasses import dataclass

# Import from the main game file
from human.main import (
    MiniBridgeGame, PlayerID, Suit, BidType, Card,
    GameState, Trick, Contract
)


class ActionType(Enum):
    """Unified action space for bidding and card play"""
    # Bidding actions (0-6)
    BID_1H = 0
    BID_1S = 1
    BID_1NT = 2
    BID_2H = 3
    BID_2S = 4
    BID_2NT = 5
    BID_PASS = 6
    # Card play actions (7-18) - one for each possible card
    PLAY_CARD_0 = 7
    PLAY_CARD_1 = 8
    PLAY_CARD_2 = 9
    PLAY_CARD_3 = 10
    PLAY_CARD_4 = 11
    PLAY_CARD_5 = 12
    PLAY_CARD_6 = 13
    PLAY_CARD_7 = 14
    PLAY_CARD_8 = 15
    PLAY_CARD_9 = 16
    PLAY_CARD_10 = 17
    PLAY_CARD_11 = 18


class BridgeEnv:
    """RL-friendly wrapper for Mini Bridge game"""
    
    def __init__(self):
        self.game = MiniBridgeGame()
        self.action_space_size = 19  # 7 bids + 12 possible cards
        self.state_size = 256  # Will be calculated based on encoding
        
        # Mapping between game enums and action indices
        self.bid_to_action = {
            BidType.ONE_HEART: ActionType.BID_1H.value,
            BidType.ONE_SPADE: ActionType.BID_1S.value,
            BidType.ONE_NOTRUMP: ActionType.BID_1NT.value,
            BidType.TWO_HEART: ActionType.BID_2H.value,
            BidType.TWO_SPADE: ActionType.BID_2S.value,
            BidType.TWO_NOTRUMP: ActionType.BID_2NT.value,
            BidType.PASS: ActionType.BID_PASS.value,
        }
        
        self.action_to_bid = {v: k for k, v in self.bid_to_action.items()}
        
        # Card encoding
        self.all_possible_cards = self._get_all_cards()
        self.card_to_index = {card: i for i, card in enumerate(self.all_possible_cards)}
        
        # Track episode info
        self.current_trajectory = []
        self.episode_rewards = {pid: 0 for pid in PlayerID}
        
    def _get_all_cards(self) -> List[Card]:
        """Get all 12 possible cards in consistent order"""
        cards = []
        ranks = [('A', 14), ('K', 13), ('Q', 12), ('J', 11), ('10', 10), ('9', 9)]
        for suit in [Suit.SPADES, Suit.HEARTS]:
            for rank, value in ranks:
                cards.append(Card(suit, rank, value))
        return cards
    
    def reset(self) -> Dict[PlayerID, np.ndarray]:
        """Reset environment and return initial observations for all players"""
        self.game.reset_game()
        self.game.deal_cards()
        self.current_trajectory = []
        self.episode_rewards = {pid: 0 for pid in PlayerID}
        
        # Return initial state for all players
        states = {}
        for pid in PlayerID:
            states[pid] = self._get_state_vector(pid)
        
        return states
    
    def _get_state_vector(self, player: PlayerID) -> np.ndarray:
        """
        Encode game state from player's perspective
        
        State components:
        - Current game phase (3 bits: bidding, card_play, complete)
        - Current player indicator (4 bits: one-hot)
        - My position (4 bits: one-hot)
        - My hand (12 bits: which cards I have)
        - Dummy's visible hand if revealed (12 bits)
        - Bidding history (28 bits: 4 players x 7 possible bids)
        - Current contract if set (10 bits: level, trump, declarer)
        - Tricks won by each partnership (6 bits: 3 per partnership)
        - Current trick state (48 bits: 4 positions x 12 cards)
        - Cards played history (108 bits: up to 9 cards x 12 card encoding)
        - Partnership indicators (4 bits)
        - Dealer position (4 bits)
        - Valid actions mask embedded (19 bits)
        
        Total: ~256 dimensions
        """
        state = []
        
        # Game phase (3 bits)
        phase = [0, 0, 0]
        if self.game.game_state == GameState.BIDDING:
            phase[0] = 1
        elif self.game.game_state == GameState.CARD_PLAY:
            phase[1] = 1
        elif self.game.game_state == GameState.HAND_COMPLETE:
            phase[2] = 1
        state.extend(phase)
        
        # Current player (4 bits one-hot)
        current_player_vec = [0] * 4
        player_index = list(PlayerID).index(self.game.current_player)
        current_player_vec[player_index] = 1
        state.extend(current_player_vec)
        
        # My position (4 bits one-hot)
        my_position = [0] * 4
        my_index = list(PlayerID).index(player)
        my_position[my_index] = 1
        state.extend(my_position)
        
        # My hand (12 bits)
        my_hand = [0] * 12
        for card in self.game.players[player]["hand"]:
            my_hand[self.card_to_index[card]] = 1
        state.extend(my_hand)
        
        # Dummy's visible hand (12 bits)
        dummy_hand = [0] * 12
        if self.game.dummy_revealed and self.game.dummy:
            for card in self.game.players[self.game.dummy]["hand"]:
                dummy_hand[self.card_to_index[card]] = 1
        state.extend(dummy_hand)
        
        # Bidding history (28 bits: last 4 bids x 7 bid types)
        bid_history = [0] * 28
        recent_bids = self.game.bids[-4:] if self.game.bids else []
        for i, bid in enumerate(recent_bids):
            bid_offset = i * 7
            if bid.bid_type in self.bid_to_action:
                bid_idx = self.bid_to_action[bid.bid_type]
                if bid_idx < 7:  # Only bidding actions
                    bid_history[bid_offset + bid_idx] = 1
        state.extend(bid_history)
        
        # Contract info (10 bits)
        contract_info = [0] * 10
        if self.game.contract:
            # Level (2 bits)
            contract_info[self.game.contract.level - 1] = 1
            # Trump suit (3 bits: hearts, spades, notrump)
            if self.game.contract.trump_suit == Suit.HEARTS:
                contract_info[2] = 1
            elif self.game.contract.trump_suit == Suit.SPADES:
                contract_info[3] = 1
            elif self.game.contract.trump_suit == Suit.NOTRUMP:
                contract_info[4] = 1
            # Declarer (4 bits)
            if self.game.declarer:
                decl_idx = list(PlayerID).index(self.game.declarer)
                contract_info[5 + decl_idx] = 1
            # Tricks required normalized
            if self.game.contract.tricks_required:
                contract_info[9] = self.game.contract.tricks_required / 3.0
        state.extend(contract_info)
        
        # Tricks won (6 bits: 3 per partnership)
        tricks_ns = [0] * 3
        tricks_ew = [0] * 3
        if self.game.tricks_won_ns < 3:
            tricks_ns[self.game.tricks_won_ns] = 1
        if self.game.tricks_won_ew < 3:
            tricks_ew[self.game.tricks_won_ew] = 1
        state.extend(tricks_ns + tricks_ew)
        
        # Current trick (48 bits: 4 positions x 12 cards)
        current_trick = [0] * 48
        if self.game.current_trick:
            for pid, card in self.game.current_trick.cards_played:
                player_offset = list(PlayerID).index(pid) * 12
                card_idx = self.card_to_index[card]
                current_trick[player_offset + card_idx] = 1
        state.extend(current_trick)
        
        # Cards played history (108 bits: tracking all cards played)
        cards_played = [0] * 12
        for trick in self.game.completed_tricks:
            for _, card in trick.cards_played:
                cards_played[self.card_to_index[card]] = 1
        if self.game.current_trick:
            for _, card in self.game.current_trick.cards_played:
                cards_played[self.card_to_index[card]] = 1
        state.extend(cards_played)
        
        # Partnership indicators (4 bits)
        partnership = [0] * 4
        if player in [PlayerID.NORTH, PlayerID.SOUTH]:
            partnership[0] = 1  # I'm NS
            partnership[1] = 1 if self.game.current_player in [PlayerID.NORTH, PlayerID.SOUTH] else 0
        else:
            partnership[2] = 1  # I'm EW
            partnership[3] = 1 if self.game.current_player in [PlayerID.EAST, PlayerID.WEST] else 0
        state.extend(partnership)
        
        # Dealer position (4 bits)
        dealer_vec = [0] * 4
        dealer_idx = list(PlayerID).index(self.game.dealer)
        dealer_vec[dealer_idx] = 1
        state.extend(dealer_vec)
        
        # Pad to fixed size
        while len(state) < self.state_size:
            state.append(0)
        
        return np.array(state[:self.state_size], dtype=np.float32)
    
    def get_valid_actions_mask(self, player: PlayerID) -> np.ndarray:
        """Get mask of valid actions for current player"""
        mask = np.zeros(self.action_space_size, dtype=np.float32)
        
        if self.game.game_state == GameState.BIDDING:
            # Only bidding actions are valid
            if player == self.game.current_player:
                valid_bids = self.game.get_valid_bids()
                for bid in valid_bids:
                    if bid in self.bid_to_action:
                        mask[self.bid_to_action[bid]] = 1.0
        
        elif self.game.game_state == GameState.CARD_PLAY:
            # Only card play actions are valid
            active_player = player
            if self.game.current_player == self.game.dummy:
                # Declarer plays for dummy
                active_player = self.game.declarer
            
            if active_player == player and self.game.current_player == player:
                legal_cards = self.game.get_legal_moves(player)
                for card in legal_cards:
                    if card in self.card_to_index:
                        # Map card to action index (offset by 7 for card actions)
                        action_idx = 7 + self.card_to_index[card]
                        if action_idx < self.action_space_size:
                            mask[action_idx] = 1.0
            elif active_player == player and self.game.current_player == self.game.dummy:
                # Declarer playing for dummy
                legal_cards = self.game.get_legal_moves(self.game.dummy)
                for card in legal_cards:
                    if card in self.card_to_index:
                        action_idx = 7 + self.card_to_index[card]
                        if action_idx < self.action_space_size:
                            mask[action_idx] = 1.0
        
        # Ensure at least one action is valid (shouldn't happen but safety check)
        if mask.sum() == 0:
            mask[ActionType.BID_PASS.value] = 1.0
        
        return mask
    
    def step(self, action: int, player: PlayerID) -> Tuple[Dict[PlayerID, np.ndarray], 
                                                           Dict[PlayerID, float], 
                                                           bool, 
                                                           Dict]:
        """
        Execute action and return (states, rewards, done, info)
        Note: This assumes it's the correct player's turn
        """
        # Validate it's this player's turn
        if self.game.game_state == GameState.BIDDING:
            assert player == self.game.current_player, f"Not {player}'s turn to bid"
        elif self.game.game_state == GameState.CARD_PLAY:
            active_player = self.game.current_player
            if self.game.current_player == self.game.dummy:
                active_player = self.game.declarer
            assert player == active_player, f"Not {player}'s turn to play"
        
        # Execute action
        if action < 7:
            # Bidding action
            bid_type = self.action_to_bid.get(action)
            if bid_type:
                self.game.process_bid(bid_type)
        else:
            # Card play action
            card_idx = action - 7
            if card_idx < len(self.all_possible_cards):
                card = self.all_possible_cards[card_idx]
                # Check if player has this card
                target_player = self.game.current_player
                if card in self.game.players[target_player]["hand"]:
                    self.game.process_card_play(card)
        
        # Get new states for all players
        states = {}
        for pid in PlayerID:
            states[pid] = self._get_state_vector(pid)
        
        # Calculate rewards (will be non-zero only at episode end)
        rewards = {pid: 0.0 for pid in PlayerID}
        done = False
        info = {}
        
        if self.game.game_state == GameState.HAND_COMPLETE:
            done = True
            rewards = self._calculate_final_rewards()
            info['contract_made'] = self._check_contract_made()
            info['declarer'] = self.game.declarer
            info['contract'] = self.game.contract
        
        return states, rewards, done, info
    
    def _calculate_final_rewards(self) -> Dict[PlayerID, float]:
        """
        Calculate rewards at end of hand using bridge-like scoring
        Zero-sum game with higher rewards/penalties for more ambitious contracts
        """
        rewards = {}
        
        if not self.game.contract or not self.game.declarer:
            # All passed - small penalty to encourage bidding
            return {pid: -0.1 for pid in PlayerID}
        
        declaring_partnership = self._get_partnership(self.game.declarer)
        tricks_won = self.game.tricks_won_ns if declaring_partnership == "NS" else self.game.tricks_won_ew
        contract_made = tricks_won >= self.game.contract.tricks_required
        
        # Calculate base contract value (similar to bridge scoring)
        # Level 1 contracts: base value 1.0
        # Level 2 contracts: base value 2.0 (much harder - need all tricks)
        level_multiplier = self.game.contract.level
        
        # Suit hierarchy bonus: NT > Spades > Hearts
        suit_bonus = 0.0
        if self.game.contract.trump_suit == Suit.NOTRUMP:
            suit_bonus = 0.3  # NT is most valuable
        elif self.game.contract.trump_suit == Suit.SPADES:
            suit_bonus = 0.15  # Spades (major suit) next
        elif self.game.contract.trump_suit == Suit.HEARTS:
            suit_bonus = 0.0   # Hearts (major suit) baseline
        
        # Base contract value
        contract_value = level_multiplier * (1.0 + suit_bonus)
        
        # Calculate score based on success/failure
        if contract_made:
            # Contract made - declarers get positive score
            overtricks = tricks_won - self.game.contract.tricks_required
            
            # Base score for making contract
            declarer_score = contract_value
            
            # Overtrick bonus (smaller than base to encourage bidding higher)
            declarer_score += overtricks * 0.2
            
            # Small bonus for making exactly (good bidding)
            if overtricks == 0:
                declarer_score += 0.1
                
        else:
            # Contract failed - declarers get negative score
            undertricks = self.game.contract.tricks_required - tricks_won
            
            # Penalty scales with contract level (failing high contracts hurts more)
            declarer_score = -contract_value * (1.0 + 0.2 * undertricks)
        
        # Zero-sum scoring: defenders get opposite of declarers
        defender_score = -declarer_score
        
        # Assign rewards to players
        for pid in PlayerID:
            if self._get_partnership(pid) == declaring_partnership:
                rewards[pid] = declarer_score
            else:
                rewards[pid] = defender_score
        
        # Normalize rewards to prevent explosion (optional)
        max_reward = 3.0  # Maximum possible reward
        for pid in PlayerID:
            rewards[pid] = rewards[pid] / max_reward
        
        return rewards
    
    def _get_partnership(self, player: PlayerID) -> str:
        """Get partnership for a player"""
        if player in [PlayerID.NORTH, PlayerID.SOUTH]:
            return "NS"
        return "EW"
    
    def _check_contract_made(self) -> bool:
        """Check if contract was made"""
        if not self.game.contract or not self.game.declarer:
            return False
        
        declaring_partnership = self._get_partnership(self.game.declarer)
        tricks_won = self.game.tricks_won_ns if declaring_partnership == "NS" else self.game.tricks_won_ew
        
        return tricks_won >= self.game.contract.tricks_required
    
    def get_current_player(self) -> PlayerID:
        """Get the current player who needs to act"""
        if self.game.game_state == GameState.CARD_PLAY:
            if self.game.current_player == self.game.dummy:
                return self.game.declarer
        return self.game.current_player