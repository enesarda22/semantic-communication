# Semantic Forwarding for Next Generation Relay Networks

[Enes Arda](https://enesarda.com/), Emrecan Kutay, and Aylin Yener<br>
**CISS 2024**

[Paper](https://arxiv.org/abs/2401.17247) · [IEEE Xplore](https://ieeexplore.ieee.org/document/10480169)

This repository contains the simulation code accompanying our paper.

### Training
```
python train_semantic_transformer.py \
--data-fp ~/data \
--checkpoint-path ~/data/checkpoints/improved-semantic-transformer-with-channel \
--mode sentence \
--rate 1 \
--batch-size 512 \
--n-epochs 30 \
--lr 6e-4 \
--n-blocks 6 \
--n-heads 6 \
--channel-block-input-dim 384 \
--channel-block-latent-dim 96 \
--channel-type AWGN \
--alpha 4 \
--sig-pow 1 \
--noise-pow 4e-15 \
--d-min 1e3 \
--d-max 3e3 \
--gamma-min 0.1 \
--gamma-max 0.9
```

```
torchrun --standalone --nproc_per_node=4 train_end_to_end.py \
--data-fp ~/data \
--checkpoint-path ~/data/checkpoints/ \
--semantic-transformer-path ~/data/checkpoints/improved-semantic-transformer-with-channel/semantic-transformer/semantic_transformer_30.pt \
--mode sentence \
--rate 1 \
--batch-size 1024 \
--n-epochs 15 \
--eval-iter 400 \
--lr 1e-3 \
--n-blocks 6 \
--n-heads 6 \
--channel-block-input-dim 384 \
--channel-block-latent-dim 96 \
--channel-type AWGN \
--alpha 4 \
--sig-pow 1 \
--noise-pow 4e-15 \
--d-min 1e3 \
--d-max 3e3 \
--gamma-min 0.1 \
--gamma-max 0.9
```

```
python baseline_train_source_relay.py \
--data-fp ~/data \
--checkpoint-path ~/data/checkpoints/ \
--batch-size 512 \
--n-epochs 30 \
--lr 5e-4 \
--channel-block-input-dim 384 \
--channel-block-latent-dim 4 \
--channel-type AWGN \
--alpha 4 \
--sig-pow 1 \
--noise-pow 4e-15 \
--d-min 1e3 \
--d-max 3e3 \
--gamma-min 0.1 \
--gamma-max 0.9
```

```
python baseline_train_entire_network.py \
--data-fp ~/data \
--checkpoint-path ~/data/checkpoints/ \
--baseline-tx-relay-path ~/data/checkpoints/baseline-tx-relay/baseline_tx_relay_24.pt \
--batch-size 512 \
--n-epochs 15 \
--lr 5e-4 \
--channel-block-input-dim 384 \
--channel-block-latent-dim 4 \
--channel-type AWGN \
--alpha 4 \
--sig-pow 1 \
--noise-pow 4e-15 \
--d-min 1e3 \
--d-max 3e3 \
--gamma-min 0.1 \
--gamma-max 0.9
```

### Citation

```bibtex
@inproceedings{arda_semantic_2024,
  title     = {Semantic Forwarding for Next Generation Relay Networks},
  author    = {Arda, Enes and Kutay, Emrecan and Yener, Aylin},
  booktitle = {2024 58th Annual Conference on Information Sciences and Systems (CISS)},
  year      = {2024},
  month     = mar,
  pages     = {1--6},
  doi       = {10.1109/CISS59072.2024.10480169},
  url       = {https://ieeexplore.ieee.org/document/10480169}
}
```
