"""Frozen XLS-R feature extraction for training and evaluation batches."""

from pathlib import Path

import numpy as np
import torch


class XLSRExtractor:
    def __init__(self, config, device="cpu"):
        self.config = config
        self.device = torch.device(device)
        self.model = None
        self.processor = None

    def load(self):
        if self.model is not None:
            self.model.to(self.device).eval()
            return
        from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model

        folder = self.config["model_dir"]
        model_config = Wav2Vec2Config.from_pretrained(folder, local_files_only=True)
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(
            folder, local_files_only=True
        )
        with torch.random.fork_rng(devices=[]):
            self.model = Wav2Vec2Model(model_config)
        checkpoint = torch.load(
            Path(folder) / "pytorch_model.bin", map_location="cpu", weights_only=True
        )
        state = {
            name[len("wav2vec2.") :]: value
            for name, value in checkpoint.items()
            if name.startswith("wav2vec2.")
        }
        if not state:
            state = dict(checkpoint)
        expected = self.model.state_dict()
        for old_suffix, new_suffix in [
            ("weight_g", "parametrizations.weight.original0"),
            ("weight_v", "parametrizations.weight.original1"),
        ]:
            old = "encoder.pos_conv_embed.conv." + old_suffix
            new = "encoder.pos_conv_embed.conv." + new_suffix
            if old in state and new in expected:
                state[new] = state.pop(old)
        self.model.load_state_dict(state, strict=True)
        self.model.requires_grad_(False).to(self.device).eval()

    def offload(self):
        if self.model is not None:
            self.model.cpu()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    @torch.no_grad()
    def extract(self, waveforms, cut_samples=None):
        self.load()
        cut = self.config["cut_samples"] if cut_samples is None else cut_samples
        processed = []
        for waveform in waveforms:
            waveform = np.asarray(waveform, dtype=np.float32)
            if cut:
                if waveform.size < cut:
                    waveform = np.tile(waveform, cut // waveform.size + 1)
                waveform = waveform[:cut]
            processed.append(waveform)
        inputs = self.processor(
            processed,
            sampling_rate=self.config["sample_rate"],
            return_tensors="pt",
            padding=False,
        ).input_values.to(self.device)
        features = self.model(inputs, output_hidden_states=True).hidden_states[
            self.config["layer"]
        ]
        return features.detach().cpu()

    def prepare_batch(self, samples, cut_samples=None):
        """Extract raw audio online and retain already generated embeddings."""
        features = [sample.get("feature") for sample in samples]
        audio_indices = [
            index for index, sample in enumerate(samples) if "audio" in sample
        ]
        # Batch only the observed audio through the frozen encoder.
        for start in range(0, len(audio_indices), 4):
            indices = audio_indices[start : start + 4]
            waveforms = [samples[index]["audio"] for index in indices]
            extracted = self.extract(waveforms, cut_samples=cut_samples)
            for index, feature in zip(indices, extracted):
                features[index] = feature
        return {
            "features": torch.stack(features).float(),
            "labels": torch.tensor([sample["label"] for sample in samples]),
            "attack_types": [sample["attack"] for sample in samples],
            "sources": [sample["source"] for sample in samples],
            "ids": [sample["id"] for sample in samples],
        }
