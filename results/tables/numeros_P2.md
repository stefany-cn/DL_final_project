# Números-chave da P2 e da análise de erros (gerado por notebooks/03_analise_P2_erros.ipynb)

## Seleção automática

- flowers102 k5 (random_head): acerto 0%, posição média 6.0 de 6, regret 0.080; F1 escolhido 0.708, melhor 0.789, E3+E4 0.788, aleatório 0.756
- flowers102 k5 (warmup): acerto 0%, posição média 6.0 de 6, regret 0.080; F1 escolhido 0.708, melhor 0.789, E3+E4 0.788, aleatório 0.756
- flowers102 k10 (random_head): acerto 0%, posição média 6.0 de 6, regret 0.072; F1 escolhido 0.801, melhor 0.873, E3+E4 0.871, aleatório 0.844
- flowers102 k10 (warmup): acerto 0%, posição média 6.0 de 6, regret 0.072; F1 escolhido 0.801, melhor 0.873, E3+E4 0.871, aleatório 0.844
- bloodmnist frac10 (random_head): acerto 0%, posição média 2.8 de 6, regret 0.002; F1 escolhido 0.976, melhor 0.978, E3+E4 0.970, aleatório 0.974
- bloodmnist frac10 (warmup): acerto 0%, posição média 2.8 de 6, regret 0.002; F1 escolhido 0.976, melhor 0.978, E3+E4 0.970, aleatório 0.974
- bloodmnist frac100 (random_head): acerto 0%, posição média 5.3 de 6, regret 0.003; F1 escolhido 0.989, melhor 0.992, E3+E4 0.988, aleatório 0.990
- bloodmnist frac100 (warmup): acerto 0%, posição média 5.3 de 6, regret 0.003; F1 escolhido 0.989, melhor 0.992, E3+E4 0.988, aleatório 0.990
- Combinações escolhidas (todas as medições): stages_12 = 36

## Wilcoxon da seleção

- flowers102: auto_random_head x stages_34: diferença média -0.0747, p = 0.0020, p (Holm) = 0.0352
- flowers102: auto_random_head x stages_12: diferença média +0.0000, p = 1.0000, p (Holm) = 1.0000
- flowers102: auto_random_head x best_stages: diferença média -0.0756, p = 0.0020, p (Holm) = 0.0352
- flowers102: auto_warmup x stages_34: diferença média -0.0747, p = 0.0020, p (Holm) = 0.0352
- flowers102: auto_warmup x stages_12: diferença média +0.0000, p = 1.0000, p (Holm) = 1.0000
- flowers102: auto_warmup x best_stages: diferença média -0.0756, p = 0.0020, p (Holm) = 0.0352
- bloodmnist: auto_random_head x stages_34: diferença média +0.0037, p = 0.0391, p (Holm) = 0.3125
- bloodmnist: auto_random_head x stages_12: diferença média +0.0000, p = 1.0000, p (Holm) = 1.0000
- bloodmnist: auto_random_head x best_stages: diferença média -0.0010, p = 0.2500, p (Holm) = 1.0000
- bloodmnist: auto_warmup x stages_34: diferença média +0.0037, p = 0.0391, p (Holm) = 0.3125
- bloodmnist: auto_warmup x stages_12: diferença média +0.0000, p = 1.0000, p (Holm) = 1.0000
- bloodmnist: auto_warmup x best_stages: diferença média -0.0010, p = 0.2500, p (Holm) = 1.0000

## Diagnóstico

- Escore estritamente decrescente (E1 > E2 > E3 > E4) em 30 de 36 medições.
- Razão média E1/E4 do escore: 1.94.
- Spearman escore x F1, bloodmnist frac10 (random_head): +0.50
- Spearman escore x F1, bloodmnist frac10 (warmup): +0.51
- Spearman escore x F1, bloodmnist frac100 (random_head): +0.14
- Spearman escore x F1, bloodmnist frac100 (warmup): +0.18
- Spearman escore x F1, flowers102 k10 (random_head): -0.86
- Spearman escore x F1, flowers102 k10 (warmup): -0.87
- Spearman escore x F1, flowers102 k5 (random_head): -0.83
- Spearman escore x F1, flowers102 k5 (warmup): -0.86

## Critérios alternativos (PÓS-HOC: só como trabalho futuro)

- bloodmnist frac10, ganho do aquecimento: regret 0.0028, acerto 0% (stages_12×3, stages_23×2)
- bloodmnist frac10, invertido (menores escores): regret 0.0071, acerto 0% (stages_34×5)
- bloodmnist frac10, original (maiores escores): regret 0.0015, acerto 0% (stages_12×5)
- bloodmnist frac100, ganho do aquecimento: regret 0.0020, acerto 33% (stages_12×2, stages_23×1)
- bloodmnist frac100, invertido (menores escores): regret 0.0031, acerto 0% (stages_34×3)
- bloodmnist frac100, original (maiores escores): regret 0.0027, acerto 0% (stages_12×3)
- flowers102 k10, ganho do aquecimento: regret 0.0440, acerto 0% (stages_13×4, stages_23×1)
- flowers102 k10, invertido (menores escores): regret 0.0017, acerto 40% (stages_34×5)
- flowers102 k10, original (maiores escores): regret 0.0719, acerto 0% (stages_12×5)
- flowers102 k5, ganho do aquecimento: regret 0.0375, acerto 20% (stages_34×2, stages_13×1, stages_23×1, stages_12×1)
- flowers102 k5, invertido (menores escores): regret 0.0013, acerto 60% (stages_34×5)
- flowers102 k5, original (maiores escores): regret 0.0805, acerto 0% (stages_12×5)

## Análise de erros: pares mais confundidos

- flowers102 #1: 45 (wallflower) → 88 (watercress) (0.176)
- flowers102 #2: 2 (canterbury bells) → 8 (monkshood) (0.162)
- flowers102 #3: 3 (sweet pea) → 87 (cyclamen) (0.112)
- flowers102 #4: 31 (garden phlox) → 84 (desert-rose) (0.102)
- flowers102 #5: 50 (petunia) → 82 (hibiscus) (0.099)
- bloodmnist #1: monócito → granulócito imaturo (0.034)
- bloodmnist #2: granulócito imaturo → neutrófilo (0.026)
- bloodmnist #3: neutrófilo → granulócito imaturo (0.026)
- bloodmnist #4: basófilo → granulócito imaturo (0.024)
- bloodmnist #5: granulócito imaturo → monócito (0.016)

## Arquivos

- Tabela 2: `results/tables/p2_summary.tex`
- Figuras: `figures/fig4_selection_scores.pdf`, `figures/fig5_stage_combinations.pdf`, `figures/errors_cm_<dataset>_<cenario>.pdf`
