#!/usr/bin/env python3
"""
Mini Bridge Terminal Game Implementation
A simplified 4-player bridge variant with 12 cards (6 Spades, 6 Hearts)
"""

import random
import os
import time
from enum import Enum
from typing import List, Optional, Dict, Tuple
from dataclasses import dataclass
import anthropic
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class Suit(Enum):
    HEARTS = "♥"
    SPADES = "♠"
    NOTRUMP = "NT"


class PlayerID(Enum):
    NORTH = "North"
    SOUTH = "South"
    EAST = "East"
    WEST = "West"


class GameState(Enum):
    DEALING = "DEALING"
    BIDDING = "BIDDING"
    CARD_PLAY = "CARD_PLAY"
    HAND_COMPLETE = "HAND_COMPLETE"


class BidType(Enum):
    ONE_HEART = "1♥"
    ONE_SPADE = "1♠"
    ONE_NOTRUMP = "1NT"
    TWO_HEART = "2♥"
    TWO_SPADE = "2♠"
    TWO_NOTRUMP = "2NT"
    PASS = "Pass"


@dataclass
class Card:
    suit: Suit
    rank: str
    value: int  # For comparison (A=14, K=13, Q=12, J=11, 10=10, 9=9)
    
    def __str__(self):
        return f"{self.rank}{self.suit.value}"
    
    def __eq__(self, other):
        return self.suit == other.suit and self.rank == other.rank
    
    def __hash__(self):
        return hash((self.suit, self.rank))


@dataclass
class Bid:
    player: PlayerID
    bid_type: BidType
    level: int
    suit: Optional[Suit]


@dataclass
class Contract:
    declarer: PlayerID
    level: int
    trump_suit: Optional[Suit]
    tricks_required: int


@dataclass
class Trick:
    leader: PlayerID
    cards_played: List[Tuple[PlayerID, Card]]
    winner: Optional[PlayerID] = None
    winning_card: Optional[Card] = None
    complete: bool = False


class MiniBridgeGame:
    def __init__(self):
        # Get API key from environment variable
        api_key = os.getenv('ANTHROPIC_API_KEY')
        if not api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY not found in environment variables. "
                "Please create a .env file with: ANTHROPIC_API_KEY=your_key_here"
            )
        
        self.client = anthropic.Anthropic(api_key=api_key)
        self.reset_game()
        
    def reset_game(self, keep_dealer=False):
        """Initialize a new game"""
        self.game_state = GameState.DEALING
        self.players = {
            PlayerID.NORTH: {"hand": [], "is_human": True},
            PlayerID.SOUTH: {"hand": [], "is_human": True},
            PlayerID.EAST: {"hand": [], "is_human": False},
            PlayerID.WEST: {"hand": [], "is_human": False}
        }
        
        # Randomize dealer at start, or rotate if redeal
        if not keep_dealer:
            # First game or explicit reset - randomize dealer
            self.dealer = random.choice(list(PlayerID))
        else:
            # Redeal after all pass - rotate dealer clockwise
            self.dealer = self._next_player(self.dealer)
            
        self.current_player = self._next_player(self.dealer)
        
        # Bidding state
        self.bids = []
        self.consecutive_passes = 0
        self.contract = None
        self.declarer = None
        self.dummy = None
        
        # Card play state
        self.current_trick = None
        self.completed_tricks = []
        self.tricks_won_ns = 0
        self.tricks_won_ew = 0
        self.dummy_revealed = False
        
        # Game history for final display
        self.starting_hands = {}
        
    def create_deck(self) -> List[Card]:
        """Create a 12-card deck with 6 Spades and 6 Hearts"""
        deck = []
        ranks = [('A', 14), ('K', 13), ('Q', 12), ('J', 11), ('10', 10), ('9', 9)]
        
        for suit in [Suit.SPADES, Suit.HEARTS]:
            for rank, value in ranks:
                deck.append(Card(suit, rank, value))
        
        return deck
    
    def deal_cards(self):
        """Deal 3 cards to each player"""
        deck = self.create_deck()
        random.shuffle(deck)
        
        for i, card in enumerate(deck):
            player_id = list(PlayerID)[i % 4]
            self.players[player_id]["hand"].append(card)
        
        # Sort hands by suit then value (Spades first, then Hearts)
        for player_id in PlayerID:
            hand = self.players[player_id]["hand"]
            hand.sort(key=lambda c: (0 if c.suit == Suit.SPADES else 1, -c.value))
        
        # Store starting hands for final display
        self.starting_hands = {
            pid: hand.copy() for pid, hand in 
            [(pid, self.players[pid]["hand"]) for pid in PlayerID]
        }
        
        self.game_state = GameState.BIDDING
    
    def _next_player(self, current: PlayerID) -> PlayerID:
        """Get next player clockwise"""
        order = [PlayerID.NORTH, PlayerID.EAST, PlayerID.SOUTH, PlayerID.WEST]
        current_idx = order.index(current)
        return order[(current_idx + 1) % 4]
    
    def _get_partnership(self, player: PlayerID) -> str:
        """Get partnership for a player"""
        if player in [PlayerID.NORTH, PlayerID.SOUTH]:
            return "NS"
        return "EW"
    
    def clear_screen(self):
        """Clear terminal screen"""
        os.system('cls' if os.name == 'nt' else 'clear')
    
    def display_game_state(self):
        """Display current game state"""
        print("=" * 60)
        print("                    MINI BRIDGE")
        print("=" * 60)
        print(f"Dealer: {self.dealer.value}")
        
        if self.game_state == GameState.BIDDING:
            self._display_bidding_state()
        elif self.game_state == GameState.CARD_PLAY:
            self._display_card_play_state()
    
    def _display_bidding_state(self):
        """Display state during bidding"""
        print(f"\n🎯 BIDDING PHASE - Current bidder: {self.current_player.value}")
        
        # Show bidding history
        if self.bids:
            print("\n📋 Bidding History:")
            for bid in self.bids:
                print(f"   {bid.player.value}: {bid.bid_type.value}")
        else:
            print("\n📋 No bids yet")
        
        # Show current player's hand
        if self.players[self.current_player]["is_human"]:
            print(f"\n🃏 Your hand ({self.current_player.value}):")
            hand = self.players[self.current_player]["hand"]
            for i, card in enumerate(hand, 1):
                print(f"   {i}. {card}")
    
    def _display_card_play_state(self):
        """Display state during card play"""
        print(f"\n🎯 CARD PLAY PHASE - Current player: {self.current_player.value}")
        print(f"Contract: {self.contract.level}{self.contract.trump_suit.value if self.contract.trump_suit else 'NT'} by {self.contract.declarer.value}")
        print(f"Declarer: {self.declarer.value}, Dummy: {self.dummy.value}")
        
        # Show tricks won
        print(f"Tricks won - NS: {self.tricks_won_ns}, EW: {self.tricks_won_ew}")
        print(f"Tricks needed by declarer: {self.contract.tricks_required}")
        
        # Show current trick
        if self.current_trick and self.current_trick.cards_played:
            print(f"\n🎲 Current trick (led by {self.current_trick.leader.value}):")
            for player, card in self.current_trick.cards_played:
                print(f"   {player.value}: {card}")
        
        # Show completed tricks
        if self.completed_tricks:
            print(f"\n📚 Completed tricks:")
            for i, trick in enumerate(self.completed_tricks, 1):
                winner = trick.winner.value if trick.winner else "Unknown"
                print(f"   Trick {i}: Won by {winner} with {trick.winning_card}")
        
        # Show dummy's hand (revealed after opening lead)
        if self.dummy_revealed and self.dummy:
            print(f"\n🤖 Dummy's hand ({self.dummy.value}):")
            dummy_hand = self.players[self.dummy]["hand"]
            for card in dummy_hand:
                print(f"   {card}")
        
        # Show declarer's hand when dummy is playing (for humans)
        if self.current_player == self.dummy and self.players[self.declarer]["is_human"]:
            print(f"\n🃏 Declarer's hand ({self.declarer.value}) - you control dummy:")
            declarer_hand = self.players[self.declarer]["hand"]
            for card in declarer_hand:
                print(f"   {card}")
        
        # Show current player's hand (for non-dummy turns)
        if self.current_player != self.dummy and self.players[self.current_player]["is_human"]:
            print(f"\n🃏 Your hand ({self.current_player.value}):")
            hand = self.players[self.current_player]["hand"]
            for i, card in enumerate(hand, 1):
                print(f"   {i}. {card}")
        
        # Show dummy's cards as options when declarer plays for dummy
        if self.current_player == self.dummy and self.players[self.declarer]["is_human"]:
            print(f"\n🎭 Choose card from dummy's hand ({self.dummy.value}):")
            dummy_hand = self.players[self.dummy]["hand"]
            for i, card in enumerate(dummy_hand, 1):
                print(f"   {i}. {card}")
    
    def get_valid_bids(self) -> List[BidType]:
        """Get valid bids for current state"""
        valid_bids = [BidType.PASS]
        
        if not self.bids:
            # First bid can be anything
            return [BidType.ONE_HEART, BidType.ONE_SPADE, BidType.ONE_NOTRUMP,
                   BidType.TWO_HEART, BidType.TWO_SPADE, BidType.TWO_NOTRUMP,
                   BidType.PASS]
        
        # Find highest non-pass bid
        highest_bid = None
        for bid in reversed(self.bids):
            if bid.bid_type != BidType.PASS:
                highest_bid = bid
                break
        
        if not highest_bid:
            # All previous bids were passes
            return [BidType.ONE_HEART, BidType.ONE_SPADE, BidType.ONE_NOTRUMP,
                   BidType.TWO_HEART, BidType.TWO_SPADE, BidType.TWO_NOTRUMP,
                   BidType.PASS]
        
        # Determine valid higher bids
        bid_order = [
            BidType.ONE_HEART, BidType.ONE_SPADE, BidType.ONE_NOTRUMP,
            BidType.TWO_HEART, BidType.TWO_SPADE, BidType.TWO_NOTRUMP
        ]
        
        try:
            current_idx = bid_order.index(highest_bid.bid_type)
            valid_bids.extend(bid_order[current_idx + 1:])
        except ValueError:
            pass  # Shouldn't happen
        
        return valid_bids
    
    def process_bid(self, bid_type: BidType) -> bool:
        """Process a bid and return if bidding is complete"""
        # Create bid object
        level = 2 if bid_type.value.startswith('2') else 1
        suit = None
        if '♥' in bid_type.value:
            suit = Suit.HEARTS
        elif '♠' in bid_type.value:
            suit = Suit.SPADES
        elif 'NT' in bid_type.value:
            suit = Suit.NOTRUMP
        
        bid = Bid(self.current_player, bid_type, level, suit)
        self.bids.append(bid)
        
        # Update consecutive passes
        if bid_type == BidType.PASS:
            self.consecutive_passes += 1
        else:
            self.consecutive_passes = 0
        
        # Check if all four players passed without any bid
        if len(self.bids) == 4 and all(b.bid_type == BidType.PASS for b in self.bids):
            print("\n❌ All four players passed. Dealing new hand...")
            print(f"Dealer rotates to {self._next_player(self.dealer).value}")
            time.sleep(3)
            self.reset_game(keep_dealer=True)
            self.deal_cards()
            return False
        
        # Check if bidding is complete (3 passes after a bid)
        if self.consecutive_passes >= 3 and len(self.bids) >= 4:
            # Find winning bid (last non-pass bid)
            winning_bid = None
            for bid in reversed(self.bids):
                if bid.bid_type != BidType.PASS:
                    winning_bid = bid
                    break
            
            if winning_bid:
                self._determine_contract(winning_bid)
                self._start_card_play()
                return True
            else:
                # This shouldn't happen as we check for 4 passes above
                print("\n❌ No valid contract. Dealing new hand...")
                time.sleep(2)
                self.reset_game(keep_dealer=True)
                self.deal_cards()
                return False
        
        # Move to next player
        self.current_player = self._next_player(self.current_player)
        return False
    
    def _determine_contract(self, winning_bid: Bid):
        """Determine declarer and contract details"""
        # Find first player of winning partnership to bid the trump suit
        partnership = self._get_partnership(winning_bid.player)
        
        # Search for first bid of this suit by this partnership
        for bid in self.bids:
            if (self._get_partnership(bid.player) == partnership and 
                bid.suit == winning_bid.suit and 
                bid.level > 0 and  # Ensure it's not a pass
                bid.bid_type != BidType.PASS):
                self.declarer = bid.player
                break
        
        # Set dummy (declarer's partner)
        if self.declarer in [PlayerID.NORTH, PlayerID.SOUTH]:
            self.dummy = PlayerID.SOUTH if self.declarer == PlayerID.NORTH else PlayerID.NORTH
        else:
            self.dummy = PlayerID.WEST if self.declarer == PlayerID.EAST else PlayerID.EAST
        
        # Create contract
        tricks_required = 2 if winning_bid.level == 1 else 3
        self.contract = Contract(self.declarer, winning_bid.level, winning_bid.suit, tricks_required)
    
    def _start_card_play(self):
        """Start the card play phase"""
        self.game_state = GameState.CARD_PLAY
        # Opening leader is left of declarer
        self.current_player = self._next_player(self.declarer)
        self.current_trick = Trick(self.current_player, [])
    
    def get_legal_moves(self, player: PlayerID) -> List[Card]:
        """Get legal card moves for a player"""
        hand = self.players[player]["hand"]
        
        if not self.current_trick.cards_played:
            # Can lead any card
            return hand.copy()
        
        # Must follow suit if possible
        led_suit = self.current_trick.cards_played[0][1].suit
        suit_cards = [card for card in hand if card.suit == led_suit]
        
        if suit_cards:
            return suit_cards
        else:
            return hand.copy()  # Can play any card if can't follow suit
    
    def determine_trick_winner(self, trick: Trick) -> Tuple[PlayerID, Card]:
        """Determine winner of a completed trick"""
        if not trick.cards_played:
            raise ValueError("No cards played in trick")
        
        led_suit = trick.cards_played[0][1].suit
        trump_suit = self.contract.trump_suit
        
        # Separate trump cards and led suit cards
        trump_cards = []
        led_suit_cards = []
        
        for player, card in trick.cards_played:
            if trump_suit != Suit.NOTRUMP and trump_suit and card.suit == trump_suit:
                trump_cards.append((player, card))
            elif card.suit == led_suit:
                led_suit_cards.append((player, card))
        
        # If trumps were played, highest trump wins
        if trump_cards:
            winner_player, winner_card = max(trump_cards, key=lambda x: x[1].value)
        else:
            # Highest card of led suit wins
            winner_player, winner_card = max(led_suit_cards, key=lambda x: x[1].value)
        
        return winner_player, winner_card
    
    def process_card_play(self, card: Card) -> bool:
        """Process a card play and return if hand is complete"""
        # Remove card from player's hand
        self.players[self.current_player]["hand"].remove(card)
        
        # Add card to current trick
        self.current_trick.cards_played.append((self.current_player, card))
        
        # Reveal dummy after opening lead
        if len(self.current_trick.cards_played) == 1 and len(self.completed_tricks) == 0:
            self.dummy_revealed = True
        
        # Check if trick is complete
        if len(self.current_trick.cards_played) == 4:
            winner, winning_card = self.determine_trick_winner(self.current_trick)
            self.current_trick.winner = winner
            self.current_trick.winning_card = winning_card
            self.current_trick.complete = True
            
            # Update trick counts
            if self._get_partnership(winner) == "NS":
                self.tricks_won_ns += 1
            else:
                self.tricks_won_ew += 1
            
            # Move trick to completed tricks
            self.completed_tricks.append(self.current_trick)
            
            # Check if hand is complete
            if len(self.completed_tricks) == 3:
                self.game_state = GameState.HAND_COMPLETE
                return True
            
            # Start new trick with winner leading
            self.current_player = winner
            self.current_trick = Trick(winner, [])
        else:
            # Move to next player
            self.current_player = self._next_player(self.current_player)
        
        return False
    
    async def get_ai_bid(self, player: PlayerID) -> BidType:
        """Get AI bid using Claude"""
        hand = self.players[player]["hand"]
        valid_bids = self.get_valid_bids()
        
        # Build complete bidding history
        bidding_history = ""
        if self.bids:
            bidding_history = "Complete bidding sequence:\n"
            for bid in self.bids:
                bidding_history += f"  {bid.player.value}: {bid.bid_type.value}\n"
        else:
            bidding_history = "You are the first to bid."
        
        # Create prompt for AI
        prompt = f"""You are playing Mini Bridge as {player.value}.

GAME RULES:
- 12 card deck: 6 Spades (A,K,Q,J,10,9) and 6 Hearts (A,K,Q,J,10,9)  
- 3 cards per player
- Partnerships: North-South vs East-West
- Level 1 bids (1♥,1♠,1NT): need 2 out of 3 tricks to make contract
- Level 2 bids (2♥,2♠,2NT): need all 3 tricks to make contract
- Dealer: {self.dealer.value}

YOUR HAND: {', '.join(str(card) for card in hand)}

{bidding_history}

VALID BIDS: {', '.join(bid.value for bid in valid_bids)}

BIDDING STRATEGY:
- Count your honor points: A=4, K=3, Q=2, J=1
- With 7+ points and 2+ cards in a suit, consider bidding that suit at level 1
- With 10+ points, consider level 2 bids
- Bid NT with balanced hand and stoppers in both suits
- Support partner's suit with 2+ cards
- Pass with weak hands (<6 points)
- Level 1 is safer than level 2 (only need 2/3 tricks vs 3/3)

Respond with exactly one of the valid bids listed above.

Your bid:"""
        
        try:
            message = self.client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=50,
                messages=[{"role": "user", "content": prompt}]
            )
            
            response = message.content[0].text.strip()
            
            # Parse response to find valid bid
            for bid_type in valid_bids:
                if bid_type.value in response:
                    return bid_type
            
            # Default to pass if no valid bid found
            return BidType.PASS
            
        except Exception as e:
            print(f"AI Error: {e}")
            return BidType.PASS
    
    async def get_ai_card_play(self, player: PlayerID) -> Card:
        """Get AI card play using Claude"""
        hand = self.players[player]["hand"]
        legal_moves = self.get_legal_moves(player)
        
        # Build complete game context
        context = f"""You are playing Mini Bridge as {player.value}.

CONTRACT: {self.contract.level}{self.contract.trump_suit.value if self.contract.trump_suit else 'NT'} by {self.declarer.value}
DECLARER: {self.declarer.value}, DUMMY: {self.dummy.value}
TRUMP SUIT: {self.contract.trump_suit.value if self.contract.trump_suit else 'None (No Trump)'}
PARTNERSHIP: You are {"defending" if self._get_partnership(player) != self._get_partnership(self.declarer) else "declaring"}

TRICKS NEEDED: Declarer needs {self.contract.tricks_required} tricks to make contract
TRICKS WON SO FAR: North-South: {self.tricks_won_ns}, East-West: {self.tricks_won_ew}

YOUR HAND: {', '.join(str(card) for card in hand)}
LEGAL PLAYS: {', '.join(str(card) for card in legal_moves)}"""

        # Add complete bidding history
        context += "\n\nCOMPLETE BIDDING HISTORY:"
        for bid in self.bids:
            context += f"\n  {bid.player.value}: {bid.bid_type.value}"

        # Show declarer's hand if this is dummy's turn
        if player == self.dummy:
            declarer_hand = self.players[self.declarer]["hand"]
            context += f"\n\nDECLARER'S HAND ({self.declarer.value}): {', '.join(str(card) for card in declarer_hand)}"
            context += "\n(You are dummy, playing for declarer)"

        # Show dummy's hand if revealed
        if self.dummy_revealed and self.dummy:
            dummy_hand = self.players[self.dummy]["hand"]
            context += f"\n\nDUMMY'S VISIBLE HAND ({self.dummy.value}): {', '.join(str(card) for card in dummy_hand)}"

        # Current trick
        if self.current_trick.cards_played:
            context += f"\n\nCURRENT TRICK (led by {self.current_trick.leader.value}):"
            for p, c in self.current_trick.cards_played:
                context += f"\n  {p.value}: {c}"
            # Analyze who's winning current trick
            if len(self.current_trick.cards_played) > 1:
                temp_trick = Trick(self.current_trick.leader, self.current_trick.cards_played.copy())
                try:
                    temp_winner, temp_card = self.determine_trick_winner(temp_trick)
                    context += f"\n  Currently winning: {temp_winner.value} with {temp_card}"
                except:
                    pass

        # Add detailed card play history
        if self.completed_tricks:
            context += "\n\nCOMPLETE CARD PLAY HISTORY:"
            for i, trick in enumerate(self.completed_tricks, 1):
                context += f"\nTrick {i} (led by {trick.leader.value}):"
                for player_id, card in trick.cards_played:
                    context += f"\n  {player_id.value}: {card}"
                context += f"\n  → Won by {trick.winner.value} with {trick.winning_card}"

        # Add strategic guidance
        prompt = context + f"""

CARD PLAY STRATEGY:
- You must follow suit if you can (play a card of the led suit)
- If defending: Try to win tricks to prevent declarer from making contract
- If declaring: Count your sure tricks and plan the play
- In trump contracts: Use trumps wisely to ruff losers
- Consider what cards remain based on what has been played
- High cards (A, K) are usually good to play early
- Lead low cards when trying to establish a suit

Analyze the situation and respond with exactly one card from your legal plays.

Your play:"""

        try:
            message = self.client.messages.create(
                model="claude-sonnet-4-20250514", 
                max_tokens=50,
                messages=[{"role": "user", "content": prompt}]
            )
            
            response = message.content[0].text.strip()
            
            # Parse response to find valid card
            for card in legal_moves:
                if str(card) in response:
                    return card
            
            # Default to first legal move
            return legal_moves[0] if legal_moves else hand[0]
            
        except Exception as e:
            print(f"AI Error: {e}")
            return legal_moves[0] if legal_moves else hand[0]
    
    def get_human_bid(self, player: PlayerID) -> BidType:
        """Get bid input from human player"""
        valid_bids = self.get_valid_bids()
        
        print(f"\n🎯 {player.value}, choose your bid:")
        for i, bid in enumerate(valid_bids, 1):
            print(f"   {i}. {bid.value}")
        
        while True:
            try:
                choice = input("\nEnter bid number: ").strip()
                if choice.lower() in ['q', 'quit']:
                    exit(0)
                
                idx = int(choice) - 1
                if 0 <= idx < len(valid_bids):
                    return valid_bids[idx]
                else:
                    print("Invalid choice. Try again.")
            except (ValueError, IndexError):
                print("Invalid input. Enter a number or 'q' to quit.")
    
    def get_human_card_play(self, player: PlayerID) -> Card:
        """Get card play input from human player"""
        legal_moves = self.get_legal_moves(player)
        
        print(f"\n🎯 {player.value}, choose your card:")
        for i, card in enumerate(legal_moves, 1):
            print(f"   {i}. {card}")
        
        while True:
            try:
                choice = input("\nEnter card number: ").strip()
                if choice.lower() in ['q', 'quit']:
                    exit(0)
                
                idx = int(choice) - 1
                if 0 <= idx < len(legal_moves):
                    return legal_moves[idx]
                else:
                    print("Invalid choice. Try again.")
            except (ValueError, IndexError):
                print("Invalid input. Enter a number or 'q' to quit.")
    
    def display_final_results(self):
        """Display complete game results"""
        self.clear_screen()
        print("=" * 60)
        print("                   GAME COMPLETE")
        print("=" * 60)
        
        # Contract result
        contract_made = False
        declaring_partnership = self._get_partnership(self.declarer)
        tricks_won = self.tricks_won_ns if declaring_partnership == "NS" else self.tricks_won_ew
        
        print(f"\n📋 CONTRACT: {self.contract.level}{self.contract.trump_suit.value if self.contract.trump_suit else 'NT'} by {self.declarer.value}")
        print(f"Required tricks: {self.contract.tricks_required}")
        print(f"Actual tricks won: {tricks_won}")
        
        if tricks_won >= self.contract.tricks_required:
            excess = tricks_won - self.contract.tricks_required
            if excess == 0:
                print("✅ CONTRACT MADE EXACTLY")
            else:
                print(f"✅ CONTRACT MADE with {excess} overtrick(s)")
            contract_made = True
        else:
            deficit = self.contract.tricks_required - tricks_won
            print(f"❌ CONTRACT FAILED by {deficit} trick(s)")
        
        # Starting hands
        print("\n🃏 STARTING HANDS:")
        for player in [PlayerID.NORTH, PlayerID.EAST, PlayerID.SOUTH, PlayerID.WEST]:
            hand_str = ', '.join(str(card) for card in self.starting_hands[player])
            print(f"   {player.value}: {hand_str}")
        
        # Full bidding history
        print("\n📋 COMPLETE BIDDING HISTORY:")
        print(f"Dealer: {self.dealer.value}")
        if self.bids:
            for bid in self.bids:
                print(f"   {bid.player.value}: {bid.bid_type.value}")
        else:
            print("   No bids made")
        
        # Card play history
        print("\n🎲 CARD PLAY HISTORY:")
        for i, trick in enumerate(self.completed_tricks, 1):
            print(f"   Trick {i} (led by {trick.leader.value}):")
            for player, card in trick.cards_played:
                print(f"      {player.value}: {card}")
            print(f"      → Won by {trick.winner.value} with {trick.winning_card}")
        
        print("\n" + "=" * 60)
        print("Thanks for playing Mini Bridge!")
    
    async def play_game(self):
        """Main game loop"""
        print("🌉 Welcome to Mini Bridge! 🌉")
        print("Instructions: North and South are human players.")
        print("East and West are AI players powered by Claude.")
        print("Enter 'q' at any prompt to quit.\n")
        
        input("Press Enter to start the game...")
        
        # Deal cards
        self.deal_cards()
        
        # Bidding phase
        while self.game_state == GameState.BIDDING:
            self.clear_screen()
            self.display_game_state()
            
            if self.players[self.current_player]["is_human"]:
                bid = self.get_human_bid(self.current_player)
            else:
                print(f"\n🤖 {self.current_player.value} is thinking...")
                bid = await self.get_ai_bid(self.current_player)
                print(f"{self.current_player.value} bids: {bid.value}")
                time.sleep(1.5)
            
            bidding_complete = self.process_bid(bid)
            if bidding_complete:
                break
        
        # Card play phase
        while self.game_state == GameState.CARD_PLAY:
            self.clear_screen()
            self.display_game_state()
            
            # Handle declarer playing for dummy
            active_player = self.current_player
            if self.current_player == self.dummy:
                active_player = self.declarer
                print(f"\n🎭 {self.declarer.value} plays for dummy ({self.dummy.value})")
            
            if self.players[active_player]["is_human"]:
                card = self.get_human_card_play(self.current_player)
            else:
                print(f"\n🤖 {active_player.value} is thinking...")
                card = await self.get_ai_card_play(self.current_player) 
                print(f"{active_player.value} plays: {card}")
                time.sleep(1.5)
            
            hand_complete = self.process_card_play(card)
            if hand_complete:
                break
        
        # Display final results
        self.display_final_results()


async def main():
    """Main function to run the game"""
    try:
        game = MiniBridgeGame()
        await game.play_game()
    except ValueError as e:
        print(f"Configuration Error: {e}")
        print("\nTo set up the API key:")
        print("1. Create a .env file in the same directory as this script")
        print("2. Add the line: ANTHROPIC_API_KEY=your_actual_api_key_here")
        print("3. Save the file and run the game again")
        return
    except Exception as e:
        print(f"Game Error: {e}")
        return


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())