"""HuggingFace 오디오 인코더를 NeMo NeuralModule로 래핑.

Cohere Transcribe의 ConformerEncoder처럼 (B, D, T) 피처를 입력 받아
(B, T', H) hidden states를 반환하는 HF 인코더 모듈에 사용.
"""

from collections import OrderedDict

import torch
import torch.nn as nn

from nemo.core import NeuralModule
from nemo.core.neural_types import ChannelType, LengthsType, NeuralType, SpectrogramType


class HFAudioEncoder(NeuralModule):
    """HuggingFace 오디오 인코더를 NeMo NeuralModule 인터페이스로 노출.

    HF 인코더 서브모듈을 래핑하여 NeMo의 `(audio_signal, length) → (encoder_states,
    encoded_lengths)` 컨벤션에 맞춘다.  ConvSubsampling이 내부적으로 길이를 축소하므로
    반환되는 `encoded_lengths`는 인코더 출력 프레임 수이다.

    Args:
        hf_encoder: HF 모델에서 추출한 인코더 서브모듈
            (``model.encoder`` 등).  ``forward(input_features, length) ->
            (hidden_states, lengths)`` 시그니처를 가져야 한다.
        feat_out: 인코더 출력 차원 (d_model).
    """

    def __init__(self, hf_encoder: nn.Module, feat_out: int):
        super().__init__()
        self.hf_encoder = hf_encoder
        self._feat_out = feat_out

    # --- NeuralModule interface ---

    @property
    def input_types(self):
        return OrderedDict([
            ("audio_signal", NeuralType(('B', 'D', 'T'), SpectrogramType())),
            ("length", NeuralType(tuple('B'), LengthsType())),
        ])

    @property
    def output_types(self):
        return OrderedDict([
            ("encoder_states", NeuralType(('B', 'T', 'D'), ChannelType())),
            ("encoded_lengths", NeuralType(tuple('B'), LengthsType())),
        ])

    # --- properties ---

    @property
    def feat_out(self) -> int:
        """인코더 출력 hidden 차원."""
        return self._feat_out

    # --- forward ---

    def forward(self, audio_signal: torch.Tensor, length: torch.Tensor):
        """
        Args:
            audio_signal: ``(B, D, T)`` 멜 스펙트로그램 피처.
            length: ``(B,)`` 오디오 샘플 수 또는 멜 프레임 수.

        Returns:
            encoder_states: ``(B, T', H)`` 인코더 출력 hidden states.
            encoded_lengths: ``(B,)`` 인코더 출력 유효 프레임 수.
        """
        encoder_states, encoded_lengths = self.hf_encoder(audio_signal, length)
        return encoder_states, encoded_lengths
