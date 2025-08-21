# Simplified Bridge Game Design Document

## Game Overview

**Name:** Mini Bridge  
**Players:** 4 (North, South, East, West in partnerships N-S vs E-W)  
**Deck:** 12 cards total (6 Spades: A,K,Q,J,10,9 + 6 Hearts: A,K,Q,J,10,9)  
**Objective:** Win tricks through bidding and card play

## Core Game Components

### 1. Card System
```
Deck Structure:
- Spades: A♠, K♠, Q♠, J♠, 10♠, 9♠
- Hearts: A♥, K♥, Q♥, J♥, 10♥, 9♥
- Card Ranking: A (high) > K > Q > J > 10 > 9 (low)
- Total Cards: 12
- Cards per Player: 3
```

### 2. Player Positions
```
    North
West    East  
    South

Partnerships:
- North-South (Team 1)
- East-West (Team 2)
```

### 3. Bidding System

**Available Bids (in ascending order):**
1. 1♥ (1 Heart) - Hearts trump, contract for 2 tricks
2. 1♠ (1 Spade) - Spades trump, contract for 2 tricks  
3. 1NT (1 No Trump) - No trump, contract for 2 tricks
4. 2♥ (2 Hearts) - Hearts trump, contract for 3 tricks
5. 2♠ (2 Spades) - Spades trump, contract for 3 tricks
6. 2NT (2 No Trump) - No trump, contract for 3 tricks
7. Pass

**Bid Interpretation:**
- Level 1 (1♥, 1♠, 1NT): Must win 2 out of 3 tricks
- Level 2 (2♥, 2♠, 2NT): Must win all 3 tricks

## Game Flow Structure

### Phase 1: Deal
```
1. Shuffle 12-card deck
2. Deal 3 cards to each player
3. Assign dealer (rotates clockwise each hand)
4. First bidder = player left of dealer
```

### Phase 2: Bidding
```
Bidding Rules:
1. Players bid in clockwise order starting left of dealer
2. Each bid must be higher than the previous bid
3. Players can Pass or Bid
4. Bidding ends when 3 consecutive players Pass
5. If all 4 players Pass initially, redeal

Declarer Assignment:
- Declarer = first player of winning partnership to bid the trump suit
- If NT contract: declarer = first player of partnership to bid NT
- Dummy = declarer's partner
- Opening Leader = player to declarer's left
```

### Phase 3: Card Play

**Trick Structure:**
```
1. Opening lead by player left of declarer
2. Players follow clockwise
3. Must follow suit if possible
4. Can trump if cannot follow suit (only if trump suit exists)
5. Highest card of led suit wins UNLESS trumped
6. Highest trump wins if multiple trumps played
7. Winner of trick leads next trick
```

**Play Rules:**
- 3 tricks total per hand
- Dummy's cards revealed after opening lead
- Declarer plays both their cards and dummy's cards
- Defenders play their own cards

## Game State Management

### 1. Game State Enum
```
DEALING
BIDDING  
CARD_PLAY
SCORING
HAND_COMPLETE
GAME_COMPLETE
```

### 2. Player Data Structure
```
Player {
    id: PlayerID (North/South/East/West)
    partnership: Team (NS/EW)
    hand: Array<Card>
    isDealer: boolean
    isCurrentBidder: boolean
    isCurrentPlayer: boolean
    isDeclarer: boolean
    isDummy: boolean
}
```

### 3. Bidding Data Structure
```
Bid {
    player: PlayerID
    bidType: BidType (1H/1S/1NT/2H/2S/2NT/PASS)
    level: int (1 or 2)
    suit: Suit (HEARTS/SPADES/NOTRUMP)
}

BiddingState {
    currentBidder: PlayerID
    bids: Array<Bid>
    highestBid: Bid
    consecutivePasses: int
    biddingComplete: boolean
    contract: Contract
}
```

### 4. Contract Data Structure
```
Contract {
    declarer: PlayerID
    level: int (1 or 2)
    trumpSuit: Suit (HEARTS/SPADES/NOTRUMP)
    tricksRequired: int (2 for level 1, 3 for level 2)
}
```

### 5. Trick Data Structure
```
Trick {
    leader: PlayerID
    cardsPlayed: Array<{player: PlayerID, card: Card}>
    winner: PlayerID
    winningCard: Card
    complete: boolean
}

CardPlayState {
    currentTrick: Trick
    completedTricks: Array<Trick>
    currentPlayer: PlayerID
    tricksWonNS: int
    tricksWonEW: int
    dummyRevealed: boolean
}
```

## Core Game Logic Functions

### 1. Bidding Logic
```
isValidBid(currentBid, proposedBid):
    - Check if proposed bid is higher than current
    - Validate bid format and legality
    - Handle Pass logic

determineDeclarer(winningBid, biddingHistory):
    - Find first player of winning partnership to bid the suit
    - Assign declarer and dummy roles

processBid(bid):
    - Update bidding state
    - Check for bidding completion
    - Set contract if bidding complete
```

### 2. Card Play Logic
```
isValidPlay(card, player, currentTrick, playerHand):
    - Must follow suit if possible
    - Can only trump if cannot follow led suit
    - Validate card is in player's hand

determineTrackWinner(trick, trumpSuit):
    - Highest card of led suit wins
    - Unless trump is played: highest trump wins
    - Return winning player and card

updateTrickState(playedCard, player):
    - Add card to current trick
    - Remove card from player's hand
    - Check if trick is complete
    - Award trick to winner if complete
```

### 3. Legal Move Generation
```
getLegalMoves(player, hand, currentTrick, trumpSuit):
    if (currentTrick.isEmpty()):
        return hand // Can lead any card
    
    ledSuit = currentTrick.ledSuit
    suitCards = getCardsOfSuit(hand, ledSuit)
    
    if (suitCards.length > 0):
        return suitCards // Must follow suit
    else:
        return hand // Can play any card (including trumps)
```

## User Interface Requirements

### 1. Game Board Layout
```
Visual Elements:
- 4 player positions with card areas
- Central trick area
- Bidding display area
- Score display
- Contract information panel
- Game state indicator
```

### 2. Bidding Interface
```
- Bid buttons: 1♥, 1♠, 1NT, 2♥, 2♠, 2NT
- Pass button
- Bidding history display
- Current highest bid indicator
```

### 3. Card Play Interface
```
- Clickable cards in player's hand
- Highlight legal moves
- Trick animation
- Dummy hand display (face up after opening lead)
- Trick winner indication
```

## AI Considerations

### 1. Bidding AI
```
Basic Strategy:
- Count high cards and distribution
- Bid suits with 2+ cards and honors
- Conservative approach: prefer lower level bids
- Pass with weak hands
```

### 2. Card Play AI
```
Declarer AI:
- Count sure tricks
- Plan trump usage
- Consider dummy's cards

Defender AI:
- Lead honors when possible
- Try to win tricks when partnership can win
- Basic signaling through card selection
```

## Technical Implementation Notes

### 1. Random Number Generation
```
- Use cryptographically secure random for card shuffling
- Ensure reproducible games with seed support
- Fair dealing algorithm
```

### 2. Validation Systems
```
- Comprehensive move validation
- State consistency checks
- Anti-cheat measures for online play
- Undo/redo support for single player
```

### 3. Data Persistence
```
- Save/load game states
- Hand history logging
- Statistics tracking
- Replay functionality
```

### 4. Network Architecture (if multiplayer)
```
- Turn-based synchronization
- State validation on server
- Disconnect handling
- Spectator mode support
```

## Scoring Framework (Placeholder)
```
ScoringSystem {
    basicScore: calculateBasicScore(contract, tricksMade)
    bonuses: calculateBonuses(contract, vulnerable)
    penalties: calculatePenalties(contract, tricksShort)
    matchpoints: calculateMatchpoints(score, fieldResults)
}

// Specific scoring values to be defined later
```

## Testing Requirements

### 1. Unit Tests
- Card dealing randomness
- Bidding validation
- Trick winner determination
- Legal move generation

### 2. Integration Tests  
- Complete hand simulation
- AI vs AI games
- Edge case handling
- State transition validation

### 3. Performance Tests
- AI decision speed
- Memory usage with game history
- Network latency handling

## Future Extensions
- Vulnerability system
- Advanced scoring
- Tournament formats
- Statistical analysis
- Tutorial system
- Multiple AI difficulty levels

---

This design document provides a complete technical specification for implementing the simplified Bridge variant in any game engine, with clear data structures, game logic, and system requirements.