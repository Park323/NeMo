"""HuggingFace 자기회귀 디코더를 NeMo NeuralModule로 래핑.

Cohere Transcribe의 TransformerDecoderWrapper + TokenClassifierHead를 NeMo
NeuralModule 인터페이스로 노출한다.  Teacher-forcing 학습에 최적화되어 있으며,
단일 forward 패스로 로짓을 반환한다.
"""

from collections import OrderedDict
from typing import Optional

import torch
import torch.nn as nn

from nemo.core import NeuralModule
from nemo.core.neural_types import ChannelType, LabelsType, LogprobsType, MaskType, NeuralType


class HFAutoregressiveDecoder(NeuralModule):
    """HuggingFace 자기회귀 디코더를 NeMo NeuralModule 인터페이스로 노출.

    Cohere Transcribe의 ``transf_decoder`` (TransformerDecoderWrapper) 와
    ``log_softmax`` (TokenClassifierHead) 를 결합한 모듈.  Teacher-forcing
    학습 시 ``forward`` 로 로짓을 얻고, 인퍼런스 시에는 상위 모델의
    ``generate`` 를 사용한다.

    Args:
        hf_transf_decoder: ``TransformerDecoderWrapper`` 서브모듈
            (``model.transf_decoder``).
        hf_log_softmax: ``TokenClassifierHead`` 서브모듈
            (``model.log_softmax``).
        encoder_decoder_proj: 인코더-디코더 차원 변환 레이어 (``model.encoder_decoder_proj``).
            인코더/디코더 hidden 크기가 다를 때만 non-None.
        vocab_size: 어휘 크기.
    """

    def __init__(
        self,
        hf_transf_decoder: nn.Module,
        hf_log_softmax: nn.Module,
        encoder_decoder_proj: Optional[nn.Module] = None,
        vocab_size: int = 16384,
    ):
        super().__init__()
        self.hf_transf_decoder = hf_transf_decoder
        self.hf_log_softmax = hf_log_softmax
        self.encoder_decoder_proj = encoder_decoder_proj
        self.vocab_size = vocab_size

    # --- NeuralModule interface ---

    @property
    def input_types(self):
        return OrderedDict([
            ("input_ids", NeuralType(('B', 'T'), LabelsType())),
            ("encoder_hidden_states", NeuralType(('B', 'T', 'D'), ChannelType())),
            ("self_attention_mask", NeuralType(('B', 'D', 'T', 'T'), MaskType(), optional=True)),
            ("cross_attention_mask", NeuralType(('B', 'D', 'T', 'T'), MaskType(), optional=True)),
        ])

    @property
    def output_types(self):
        return OrderedDict([
            ("logits", NeuralType(('B', 'T', 'D'), LogprobsType())),
        ])

    # --- properties ---

    @property
    def num_classes_with_blank(self) -> int:
        return self.vocab_size

    # --- forward ---

    def forward(
        self,
        input_ids: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        self_attention_mask: Optional[torch.Tensor] = None,
        cross_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Teacher-forcing forward pass.

        Args:
            input_ids: ``(B, T_dec)`` 디코더 입력 토큰 IDs.
            encoder_hidden_states: ``(B, T_enc, H_enc)`` 인코더 출력.
                ``encoder_decoder_proj`` 가 있으면 내부에서 투영된다.
            self_attention_mask: ``(B, 1, T_dec, T_dec)`` 캐주얼 마스크 (optional).
                None이면 모델 내부에서 자동 생성된다.
            cross_attention_mask: ``(B, 1, 1, T_enc)`` 패딩 마스크 (optional).

        Returns:
            logits: ``(B, T_dec, vocab_size)`` 비정규화 로짓.
        """
        if self.encoder_decoder_proj is not None:
            encoder_hidden_states = self.encoder_decoder_proj(encoder_hidden_states)

        positions = (
            torch.arange(input_ids.shape[1], device=input_ids.device)
            .unsqueeze(0).expand(input_ids.shape[0], -1)
        )

        hidden_states, _ = self.hf_transf_decoder(
            input_ids=input_ids,
            positions=positions,
            encoder_hidden_states=encoder_hidden_states,
            self_attention_mask=self_attention_mask,
            cross_attention_mask=cross_attention_mask,
        )
        return self.hf_log_softmax(hidden_states)
