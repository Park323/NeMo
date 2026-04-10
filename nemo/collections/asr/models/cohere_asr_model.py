"""Cohere Transcribe NeMo-native ASR 모델.

HuggingFace CohereAsrForConditionalGeneration을 NeMo ASRModel로 완전 통합.
NeMo 학습 파이프라인(exp_manager, 체크포인트, LoRA, WandB) 과 함께 사용 가능.

주요 특징:
- ConformerEncoder → HFAudioEncoder NeuralModule
- TransformerDecoder → HFAutoregressiveDecoder NeuralModule
- LoRALinear: custom LoRA (PEFT 없이 저장/복원 호환)
- ASRDataset + DurationBatchSampler: 기존 NeMo manifest 형식 지원
- speech_to_text_finetune.py 호환 (init_from_nemo_model 경로)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Union

import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, get_cosine_schedule_with_warmup

from nemo.collections.asr.models.asr_model import ASRModel
from nemo.collections.asr.modules.hf_audio_encoder import HFAudioEncoder
from nemo.collections.asr.modules.hf_autoregressive_decoder import HFAutoregressiveDecoder
from nemo.core.neural_types import AudioSignal, LengthsType, NeuralType
from nemo.utils import logging


# ---------------------------------------------------------------------------
# LoRA
# ---------------------------------------------------------------------------

class LoRALinear(nn.Module):
    """nn.Linear에 LoRA 어댑터를 추가하는 래퍼.

    original 가중치는 frozen, lora_A / lora_B만 학습.
    merge() 로 LoRA를 original에 흡수한 nn.Linear를 반환한다.
    """

    def __init__(self, original: nn.Linear, rank: int, alpha: int):
        super().__init__()
        self.original = original
        self.lora_A = nn.Parameter(torch.randn(rank, original.in_features) * (1 / math.sqrt(rank)))
        self.lora_B = nn.Parameter(torch.zeros(original.out_features, rank))
        self.scaling = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.original(x) + (x @ self.lora_A.T @ self.lora_B.T) * self.scaling

    def merge(self) -> nn.Linear:
        """LoRA를 original 가중치에 흡수한 새 nn.Linear 반환."""
        merged = nn.Linear(
            self.original.in_features,
            self.original.out_features,
            bias=self.original.bias is not None,
            dtype=self.original.weight.dtype,
        )
        merged.weight.data = self.original.weight.data + (self.lora_B @ self.lora_A * self.scaling)
        if self.original.bias is not None:
            merged.bias.data = self.original.bias.data.clone()
        return merged


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class ASRDataset(Dataset):
    """NeMo manifest JSON 파일을 읽는 데이터셋.

    각 줄은 ``{"audio_filepath": ..., "text": ..., "duration": ...}`` JSON.
    """

    def __init__(
        self,
        manifest_path: str,
        max_samples: Optional[int] = None,
        max_duration: float = 30.0,
        min_duration: float = 0.1,
    ):
        self.samples: List[Dict] = []
        with open(manifest_path) as f:
            for line in f:
                s = json.loads(line)
                dur = s.get("duration", s.get("duration_sec", 0))
                if not (min_duration <= dur <= max_duration):
                    continue
                self.samples.append(s)
                if max_samples and len(self.samples) >= max_samples:
                    break
        logging.info(f"Loaded {len(self.samples):,} samples from {manifest_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        s = self.samples[idx]
        audio_path = s.get("audio_filepath", s.get("audio_path"))
        audio, sr = sf.read(audio_path)
        if sr != 16000:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        return {
            "audio": audio,
            "text": s["text"],
            "duration": s.get("duration", s.get("duration_sec", 0)),
        }


class DurationBatchSampler:
    """Duration 기반 dynamic batching.

    배치를 미리 빌드하고 epoch마다 배치 순서만 셔플한다.
    같은 epoch seed에서 항상 동일한 배치가 생성되므로 재현성이 보장된다.
    """

    def __init__(
        self,
        dataset: ASRDataset,
        max_batch_duration: float = 960.0,
        shuffle: bool = True,
        seed: int = 42,
    ):
        self.durations = [s.get("duration", s.get("duration_sec", 0)) for s in dataset.samples]
        self.max_batch_duration = max_batch_duration
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

        sorted_indices = sorted(range(len(self.durations)), key=lambda i: self.durations[i])
        self.batches: List[List[int]] = []
        cur_batch: List[int] = []
        cur_dur = 0.0
        for idx in sorted_indices:
            dur = self.durations[idx]
            if cur_dur + dur > max_batch_duration and cur_batch:
                self.batches.append(cur_batch)
                cur_batch, cur_dur = [], 0.0
            cur_batch.append(idx)
            cur_dur += dur
        if cur_batch:
            self.batches.append(cur_batch)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        import random
        rng = random.Random(self.seed + self.epoch)
        order = list(range(len(self.batches)))
        if self.shuffle:
            rng.shuffle(order)
        for i in order:
            yield self.batches[i]

    def __len__(self) -> int:
        return len(self.batches)


def collate_fn(batch: List[Dict], processor, vocab_size: int) -> Optional[Dict]:
    """오디오 배치 → 모델 입력 텐서.

    trust_remote_code Cohere 프로세서 API:
    - processor(): input_features + length 반환 (attention_mask 없음)
    - decoder_input_ids = [BOS] + text_ids
    - labels         = text_ids + [EOS]
    """
    audios = [s["audio"] for s in batch]
    texts = [s["text"] for s in batch]

    inputs = processor(
        audios, sampling_rate=16000, return_tensors="pt",
        language="ja", padding=True,
    )

    tok = processor.tokenizer
    bos_id = tok.bos_token_id or 4
    eos_id = tok.eos_token_id or 3
    pad_id = tok.pad_token_id or 2
    MAX_LABEL_LEN = 448

    dec_ids_list, labels_list, dec_attn_list = [], [], []
    for text in texts:
        ids = tok.encode(text, add_special_tokens=False)
        ids = [t for t in ids if 0 <= t < vocab_size][:MAX_LABEL_LEN]
        dec_ids_list.append([bos_id] + ids)
        labels_list.append(ids + [eos_id])

    max_dec = max(len(x) for x in dec_ids_list)
    max_lbl = max(len(x) for x in labels_list)
    for i in range(len(texts)):
        dec_pad = max_dec - len(dec_ids_list[i])
        lbl_pad = max_lbl - len(labels_list[i])
        dec_attn_list.append([1] * len(dec_ids_list[i]) + [0] * dec_pad)
        dec_ids_list[i] += [pad_id] * dec_pad
        labels_list[i] += [-100] * lbl_pad

    dec_tensor = torch.tensor(dec_ids_list, dtype=torch.long)
    lbl_tensor = torch.tensor(labels_list, dtype=torch.long)

    # OOB 검사 — CUDA assertion 방지
    if (dec_tensor < 0).any() or (dec_tensor >= vocab_size).any():
        logging.warning("[collate] OOB decoder_input_ids — batch skipped")
        return None
    valid = lbl_tensor[lbl_tensor >= 0]
    if valid.numel() > 0 and valid.max() >= vocab_size:
        logging.warning("[collate] OOB labels — batch skipped")
        return None

    return {
        "input_features": inputs["input_features"],
        "length": inputs["length"],
        "decoder_input_ids": dec_tensor,
        "decoder_attention_mask": torch.tensor(dec_attn_list, dtype=torch.long),
        "labels": lbl_tensor,
    }


def build_dataloader(cfg: DictConfig, processor, vocab_size: int, shuffle: bool) -> DataLoader:
    """config에서 DataLoader를 생성한다."""
    dataset = ASRDataset(
        manifest_path=cfg.manifest_filepath,
        max_samples=cfg.get("max_samples", None),
        max_duration=cfg.get("max_duration", 30.0),
        min_duration=cfg.get("min_duration", 0.1),
    )
    batch_sampler = DurationBatchSampler(
        dataset,
        max_batch_duration=cfg.get("batch_duration", 960.0),
        shuffle=shuffle,
        seed=cfg.get("seed", 42),
    )
    return DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=cfg.get("num_workers", 0),
        collate_fn=lambda b: collate_fn(b, processor, vocab_size),
        pin_memory=True,
    )


# ---------------------------------------------------------------------------
# NeMo Model
# ---------------------------------------------------------------------------

class CohereTranscribeModel(ASRModel):
    """Cohere Transcribe의 NeMo-native 구현.

    HuggingFace ``CohereAsrForConditionalGeneration`` 의 컴포넌트를 NeMo
    NeuralModule 로 분해하여 노출한다:

    - ``self.encoder``: :class:`HFAudioEncoder` — ConformerEncoder 래퍼
    - ``self.decoder``: :class:`HFAutoregressiveDecoder` — TransformerDecoder + LM Head 래퍼

    학습은 HF 모델 전체 forward (``_hf_model``) 를 사용하여 내부 마스킹 로직을
    그대로 활용한다.  LoRA는 decoder attention 레이어에 적용된다.

    Config 예시::

        model:
          pretrained_hf_model: CohereLabs/cohere-transcribe-03-2026
          lora:
            rank: 16
            alpha: 32
          train_ds:
            manifest_filepath: data/nemo/train.json
            batch_duration: 960.0
            defer_setup: true
          val_ds:
            manifest_filepath: data/nemo/dev.json
            batch_duration: 960.0
            defer_setup: true
          optim:
            name: adamw
            lr: 3e-4
            weight_decay: 0.01
            sched:
              name: CosineAnnealing
              warmup_steps: 500
    """

    # LoRA 적용 대상: decoder attention q/v proj
    LORA_TARGETS = frozenset(["q_proj", "v_proj", "query_net", "value_net"])

    def __init__(self, cfg: DictConfig, trainer=None):
        # ModelPT.__init__ 이 defer_setup=true를 확인하고 data setup을 건너뜀
        super().__init__(cfg=cfg, trainer=trainer)

        pretrained = cfg.pretrained_hf_model
        logging.info(f"Loading Cohere Transcribe: {pretrained}")

        self.hf_processor = AutoProcessor.from_pretrained(pretrained, trust_remote_code=True)
        self._hf_model = AutoModelForSpeechSeq2Seq.from_pretrained(
            pretrained, dtype=torch.bfloat16, trust_remote_code=True,
        )
        self.vocab_size = self.hf_processor.tokenizer.vocab_size

        # 전체 freeze
        for p in self._hf_model.parameters():
            p.requires_grad = False

        # LoRA 적용
        lora_cfg = cfg.get("lora", None)
        self._lora_count = 0
        if lora_cfg is not None:
            self._apply_lora(lora_cfg)

        # NeMo NeuralModule 래퍼 생성
        self.encoder = HFAudioEncoder(
            hf_encoder=self._hf_model.encoder,
            feat_out=self._hf_model.encoder.d_model,
        )
        self.decoder = HFAutoregressiveDecoder(
            hf_transf_decoder=self._hf_model.transf_decoder,
            hf_log_softmax=self._hf_model.log_softmax,
            encoder_decoder_proj=self._hf_model.encoder_decoder_proj,
            vocab_size=self.vocab_size,
        )

        trainable = sum(p.numel() for p in self._hf_model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self._hf_model.parameters())
        logging.info(
            f"LoRA applied to {self._lora_count} layers — "
            f"trainable {trainable / 1e6:.1f}M / total {total / 1e6:.0f}M ({trainable / total * 100:.2f}%)"
        )

        # 데이터 설정 (defer_setup: true가 아닌 경우에만)
        if cfg.get("train_ds") and not cfg.train_ds.get("defer_setup", False):
            self.setup_training_data(cfg.train_ds)
        else:
            self._train_dl = None

        if cfg.get("val_ds") and not cfg.val_ds.get("defer_setup", False):
            self.setup_validation_data(cfg.val_ds)
        else:
            self._validation_dl = None

    # --- LoRA ---

    def _apply_lora(self, lora_cfg: DictConfig) -> None:
        """decoder의 attention q/v 레이어에 LoRALinear를 적용한다."""
        rank = lora_cfg.rank
        alpha = lora_cfg.alpha
        for name, module in self._hf_model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            leaf = name.split(".")[-1]
            if "decoder" not in name or leaf not in self.LORA_TARGETS:
                continue
            parent_name, attr_name = name.rsplit(".", 1)
            parent = self._hf_model.get_submodule(parent_name)
            lora_layer = LoRALinear(module, rank, alpha).to(dtype=module.weight.dtype)
            setattr(parent, attr_name, lora_layer)
            self._lora_count += 1

    # --- Data ---

    def setup_training_data(self, cfg: DictConfig) -> None:
        self._train_dl = build_dataloader(cfg, self.hf_processor, self.vocab_size, shuffle=True)

    def setup_validation_data(self, cfg: DictConfig) -> None:
        self._validation_dl = build_dataloader(cfg, self.hf_processor, self.vocab_size, shuffle=False)

    # --- ASRModel NeuralType interface (optional, for type checking) ---

    @property
    def input_types(self) -> Optional[Dict]:
        return {
            "input_signal": NeuralType(('B', 'T'), AudioSignal(freq=16000), optional=True),
            "input_signal_length": NeuralType(tuple('B'), LengthsType(), optional=True),
        }

    @property
    def output_types(self) -> Optional[Dict]:
        return None

    # --- Forward ---

    def forward(self, batch: Dict) -> torch.Tensor:
        """HF 모델 전체 forward — loss를 반환한다.

        NeMo 모듈 래퍼(encoder/decoder)는 인트로스펙션 용도이며,
        학습 시에는 HF 모델 native forward를 그대로 사용하여
        내부 마스킹 로직을 보존한다.
        """
        outputs = self._hf_model(**batch)
        return outputs.loss

    # --- Lightning steps ---

    def training_step(self, batch: Optional[Dict], batch_idx: int):
        if batch is None:
            return None
        loss = self.forward(batch)
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=False)
        return loss

    def validation_step(self, batch: Optional[Dict], batch_idx: int, dataloader_idx: int = 0):
        if batch is None:
            return
        outputs = self._hf_model(**batch)
        self.log(
            "val_loss", outputs.loss,
            prog_bar=True, on_step=False, on_epoch=True, sync_dist=True,
        )
        return {"val_loss": outputs.loss}

    # --- Optimizer ---

    def configure_optimizers(self):
        opt_cfg = self._cfg.optim
        optimizer = torch.optim.AdamW(
            [p for p in self._hf_model.parameters() if p.requires_grad],
            lr=opt_cfg.lr,
            weight_decay=opt_cfg.get("weight_decay", 0.01),
        )
        total_steps = self.trainer.estimated_stepping_batches
        warmup = opt_cfg.get("sched", {}).get("warmup_steps", opt_cfg.get("warmup_steps", 500))
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup, total_steps)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    # --- NeMo required ---

    @classmethod
    def list_available_models(cls):
        return []

    # --- Inference ---

    @torch.no_grad()
    def transcribe(
        self,
        audio: Union[str, List[str]],
        batch_size: int = 8,
        language: str = "ja",
        **kwargs,
    ) -> List[str]:
        """오디오 파일 경로 리스트를 텍스트로 변환한다.

        Args:
            audio: 파일 경로 또는 경로 리스트.
            batch_size: 한 번에 처리할 배치 크기.
            language: 언어 코드 (default: ``"ja"``).

        Returns:
            transcriptions: 텍스트 리스트.
        """
        if isinstance(audio, str):
            audio = [audio]

        self._hf_model.eval()
        tok = self.hf_processor.tokenizer
        results = []

        for i in range(0, len(audio), batch_size):
            batch_paths = audio[i: i + batch_size]
            waveforms = []
            for path in batch_paths:
                wav, sr = sf.read(path)
                if sr != 16000:
                    import librosa
                    wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
                waveforms.append(wav)

            inputs = self.hf_processor(
                waveforms, sampling_rate=16000,
                return_tensors="pt", language=language, padding=True,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            bos_id = tok.bos_token_id or 4
            decoder_input_ids = torch.full(
                (len(batch_paths), 1), bos_id, dtype=torch.long, device=self.device
            )

            generated = self._hf_model.generate(
                input_features=inputs["input_features"],
                length=inputs["length"],
                decoder_input_ids=decoder_input_ids,
                max_new_tokens=448,
                **kwargs,
            )
            texts = tok.batch_decode(generated, skip_special_tokens=True)
            results.extend(texts)

        return results

    # --- LoRA checkpoint utils ---

    def save_lora_weights(self, path: str) -> None:
        """LoRA 가중치를 safetensors로 저장한다."""
        from safetensors.torch import save_file
        save_file(
            {k: v.contiguous() for k, v in self._hf_model.state_dict().items()},
            path,
        )
        logging.info(f"LoRA weights saved → {path}")

    def merge_and_save(self, save_path: str) -> None:
        """LoRA를 원본 가중치에 흡수한 뒤 HF 형식으로 저장한다."""
        logging.info("Merging LoRA weights into base model...")
        for name, module in list(self._hf_model.named_modules()):
            if isinstance(module, LoRALinear):
                parent_name, attr_name = name.rsplit(".", 1)
                parent = self._hf_model.get_submodule(parent_name)
                setattr(parent, attr_name, module.merge())
        self._hf_model.save_pretrained(save_path)
        self.hf_processor.save_pretrained(save_path)
        logging.info(f"Merged model saved → {save_path}")
