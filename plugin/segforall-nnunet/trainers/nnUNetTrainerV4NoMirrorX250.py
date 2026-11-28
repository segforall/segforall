"""Trainer do NasalSeg: nao espelha o eixo esquerda-direita (rotulos D/E) e treina 250 epocas.

Copie este arquivo para nnunetv2/training/nnUNetTrainer/ no Colab (o notebook faz isso)."""
import torch

from nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerNoMirroring import (
    nnUNetTrainer_onlyMirror01,
)


class nnUNetTrainerV4NoMirrorX250(nnUNetTrainer_onlyMirror01):
    NUM_EPOCHS = 250

    # assinatura explicita, como nas variantes do nnU-Net: ele a inspeciona em __init__
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = self.NUM_EPOCHS
