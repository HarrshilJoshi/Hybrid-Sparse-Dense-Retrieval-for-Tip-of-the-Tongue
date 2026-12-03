import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import count_hedges, has_negation, HEDGE_LEXICON, NEGATION_REGEX

print(f"HEDGE_LEXICON count: {len(HEDGE_LEXICON)}")
print(f"HEDGE_LEXICON: {HEDGE_LEXICON}")
print(f"NEGATION_REGEX pattern: {NEGATION_REGEX.pattern}")

all_words = []
all_hedges = []
all_negs = []

for split in ['train', 'dev', 'test']:
    p = Path(f'data/{split}/queries.jsonl')
    queries = []
    with open(p, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                queries.append(json.loads(line))
    
    words = [len(f"{q.get('title','')} {q.get('text','')}".split()) for q in queries]
    hedges = [count_hedges(f"{q.get('title','')} {q.get('text','')}") for q in queries]
    negs = [has_negation(f"{q.get('title','')} {q.get('text','')}") for q in queries]
    
    all_words.extend(words)
    all_hedges.extend(hedges)
    all_negs.extend(negs)
    
    h_ge_1 = sum(1 for h in hedges if h >= 1)
    h_ge_3 = sum(1 for h in hedges if h >= 3)
    neg_cnt = sum(1 for n in negs if n == 1)
    
    print(f"\n=== Split: {split.upper()} (N={len(queries)}) ===")
    print(f"  Words: mean={sum(words)/len(words):.2f}, min={min(words)}, max={max(words)}")
    print(f"  Hedges >= 1: {h_ge_1}/{len(queries)} ({h_ge_1/len(queries)*100:.2f}%)")
    print(f"  Hedges >= 3: {h_ge_3}/{len(queries)} ({h_ge_3/len(queries)*100:.2f}%)")
    print(f"  Negations:   {neg_cnt}/{len(queries)} ({neg_cnt/len(queries)*100:.2f}%)")

print("\n=== TOTAL OVER ALL 450 QUERIES ===")
print(f"  Words: mean={sum(all_words)/len(all_words):.2f}, min={min(all_words)}, max={max(all_words)}")
print(f"  Hedges >= 1: {sum(1 for h in all_hedges if h >= 1)}/{len(all_hedges)} ({sum(1 for h in all_hedges if h >= 1)/len(all_hedges)*100:.2f}%)")
print(f"  Hedges >= 3: {sum(1 for h in all_hedges if h >= 3)}/{len(all_hedges)} ({sum(1 for h in all_hedges if h >= 3)/len(all_hedges)*100:.2f}%)")
print(f"  Negations:   {sum(1 for n in all_negs if n == 1)}/{len(all_negs)} ({sum(1 for n in all_negs if n == 1)/len(all_negs)*100:.2f}%)")
