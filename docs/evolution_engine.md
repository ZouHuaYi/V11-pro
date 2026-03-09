# Evolution Engine

The evolution engine orchestrates training and architectural change.

## Default Cycle

1. build model from DNA
2. train for a short cycle
3. evaluate loss and perplexity
4. generate multiple bounded DNA candidates
5. expand each candidate from the accepted checkpoint
6. score each candidate with an explicit fitness function
7. accept the best candidate or roll back to the current checkpoint
8. continue training from the selected state

## Current Fitness Signal

The V1 engine scores each candidate with:

- validation loss
- model size penalty
- instability penalty from the train/eval gap

Lower fitness is better.

## Safety Controls

- DNA bounds enforce minimum and maximum layers, embedding size, and attention heads
- mutation candidates are normalized to maintain valid head divisibility
- rollback preserves the current checkpoint when no candidate clears the improvement threshold
