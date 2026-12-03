# Литература

Ниже — работы, определяющие исследовательский контекст. Не все перечисленные алгоритмы реализованы как экспериментальные методы сравнения.

1. **Roy, O.; Vetterli, M. (2007).** *The effective rank: A measure of effective dimensionality.* [Источник](https://zenodo.org/records/40328). Отсюда взята формула эффективного ранга через **нормированные сингулярные значения** матрицы активаций.
2. **Li, H. et al. (2017).** *Pruning Filters for Efficient ConvNets.* [arXiv:1608.08710](https://arxiv.org/abs/1608.08710). Мотивация структурного удаления фильтров и L1-оценки.
3. **Liu, Z. et al. (2019).** *Rethinking the Value of Network Pruning.* [arXiv:1810.05270](https://arxiv.org/abs/1810.05270). Почему нужно сравнивать fine-tune с обучением **той же сжатой архитектуры с нуля**.
4. **Lin, M. et al. (2020).** *HRank: Filter Pruning using High-Rank Feature Map.* [arXiv:2002.10179](https://arxiv.org/abs/2002.10179). Ранг карт признаков — **родственная, но не эквивалентная** формула. HRank в эксперименте не реализован.
5. **Garrido, Q. et al. (2023).** *RankMe: Assessing the Downstream Performance of Pretrained Self-Supervised Representations by Their Rank.* [PMLR](https://proceedings.mlr.press/v202/garrido23a.html). Спектральная диагностика представлений, **не** прямой алгоритм прунинга отдельных каналов.
6. **Dosovitskiy, A. et al. (2021).** *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* [arXiv:2010.11929](https://arxiv.org/abs/2010.11929). Архитектурная мотивация второй модели. Реально использована собственная маленькая ViT с 12 блоками, `d_model=192` и FFN 768.

**Лекции курса:** [Efficient Models Course · ITMO 2026](https://github.com/On-Point-RND/Efficient-Models-course-ITMO-2026): материалы по NAS и структурному прунингу.

**Граница реализованного:** проверены Uniform, Random и нормированный L1. Network Slimming, Taylor, HRank и SVD не включены в фактические контрольные запуски и не должны изображаться как выполненные эксперименты.
