# Números-chave da P1 (gerado por notebooks/02_analise_P1.ipynb)

## Melhor técnica por cenário (F1 macro médio no teste)

- Flowers k5: **E2+E4** (0.788 ± 0.008); FT = 0.778; do zero = 0.247
- Flowers k10: **E2+E4** (0.872 ± 0.004); FT = 0.862; do zero = 0.363
- Blood frac10: **FT** (0.980 ± 0.002); FT = 0.980; do zero = 0.965
- Blood frac100: **E2+E3** (0.992 ± 0.001); FT = 0.992; do zero = 0.988

## H1: LP contra FT

- Flowers k5: LP 0.717 contra FT 0.778 (-6.0 pontos; LP alcança 92.3% do FT)
- Flowers k10: LP 0.797 contra FT 0.862 (-6.6 pontos; LP alcança 92.4% do FT)
- Blood frac10: LP 0.902 contra FT 0.980 (-7.9 pontos; LP alcança 92.0% do FT)
- Blood frac100: LP 0.938 contra FT 0.992 (-5.4 pontos; LP alcança 94.6% do FT)
- Wilcoxon LP x FT, flowers102: diferença média -0.0629, vitórias LP/FT = 0/10, p = 0.0020, p (Holm) = 0.0352
- Wilcoxon LP x FT, bloodmnist: diferença média -0.0693, vitórias LP/FT = 0/8, p = 0.0078, p (Holm) = 0.0938

## H2: LP-FT contra FT

- Flowers k5: LP-FT 0.767 contra FT 0.778 (-1.1 pontos); desvio LP-FT 0.0156 contra FT 0.0087 (razão 1.79)
- Flowers k10: LP-FT 0.844 contra FT 0.862 (-1.8 pontos); desvio LP-FT 0.0058 contra FT 0.0074 (razão 0.79)
- Blood frac10: LP-FT 0.970 contra FT 0.980 (-1.0 pontos); desvio LP-FT 0.0044 contra FT 0.0024 (razão 1.80)
- Blood frac100: LP-FT 0.990 contra FT 0.992 (-0.2 pontos); desvio LP-FT 0.0006 contra FT 0.0005 (razão 1.35)
- LP-FT teve desvio menor que o FT em 1 de 4 cenários.
- Wilcoxon LP-FT x FT, flowers102: diferença média -0.0144, vitórias LP-FT/FT = 2/8, p = 0.0098, p (Holm) = 0.0938
- Wilcoxon LP-FT x FT, bloodmnist: diferença média -0.0070, vitórias LP-FT/FT = 0/8, p = 0.0078, p (Holm) = 0.0938

## Âncora MedMNIST (ACC no teste, BloodMNIST)

- ResNet-18 (28): 0.958 (MedMNIST v2 (publicado))
- ResNet-18 (224): 0.963 (MedMNIST v2 (publicado))
- ResNet-50 (28): 0.956 (MedMNIST v2 (publicado))
- ResNet-50 (224): 0.950 (MedMNIST v2 (publicado))
- Nosso FT (frac100): 0.990 (este trabalho)
- Nosso LP-FT (frac100): 0.988 (este trabalho)
- Nosso Do zero (frac100): 0.987 (este trabalho)
- Nosso LP (frac100): 0.939 (este trabalho)

## Arquivos

- Tabela 1: `results/tables/tabela_principal_f1.tex`
- Tabela completa (apêndice): `results/tables/summary_stats.tex`
- Wilcoxon: `results/tables/wilcoxon.tex`
- Figuras: `figures/fig1_f1_vs_data.pdf`, `figures/fig2_f1_vs_params.pdf`, `figures/fig3_seed_std.pdf`
