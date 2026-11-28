"""Trainer do nnU-Net v2 para o NasalSeg: sem espelhar o eixo esquerda-direita e com 250 epocas.

Este arquivo e copiado para dentro do pacote nnunetv2 por trainer_setup.install_trainer(), porque o
nnU-Net so encontra trainers la (no treino e na inferencia).
"""
import torch

from nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerNoMirroring import (
    nnUNetTrainer_onlyMirror01,
)


class nnUNetTrainer_onlyMirror01_250epochs(nnUNetTrainer_onlyMirror01):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 250
