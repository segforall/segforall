"""Trainers com parada antecipada relativa (desligada por padrao; ver early_stop.py).

O notebook copia este arquivo e early_stop.py (com o nome segforall_early_stop.py, que e o que este arquivo importa) para
nnunetv2/training/nnUNetTrainer/ (o nnU-Net so acha trainers dentro do pacote, no treino e na inferencia).
Quem usar o modelo exportado precisa dos dois arquivos instalados do mesmo jeito."""
import torch

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.nnUNetTrainer.segforall_early_stop import RelativePatience
from nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerNoMirroring import nnUNetTrainer_onlyMirror01


# assinatura explicita, como nas variantes do nnU-Net: ele a inspeciona em __init__
class nnUNetTrainerRelPatience(RelativePatience, nnUNetTrainer):
    """Espelhamento padrao (sem rotulos esquerdo/direito)."""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self._patience_setup()


class nnUNetTrainerRelPatienceNoMirrorX(RelativePatience, nnUNetTrainer_onlyMirror01):
    """Sem espelhar o eixo esquerda-direita (rotulos com lado, como o NasalSeg)."""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self._patience_setup()
