import torch
import torch.nn as nn
import torch.nn.functional as F
import torch
from abc import ABC, abstractmethod


class EncoderDecoderModule(nn.Module, ABC):
    """
    Abstract base class that enforces an encode/decode contract for backbone models.
    Subclasses must implement `encode` and `decode` methods with the expected shapes.
    """

    @abstractmethod
    def encode(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        """Encode input sequence into hidden representation.
        Expected shape: input (B, C, L) -> output (B, C, H) or model-specific.
        """
        raise NotImplementedError()

    @abstractmethod
    def decode(self, h: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        """Decode hidden representation into output sequence.
        Expected shape: input (B, C, H) -> output (B, pred_len, C)
        """
        raise NotImplementedError()
