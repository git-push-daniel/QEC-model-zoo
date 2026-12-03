"""LSTM full decoder pretrained on Stim-simulated shots, then fine-tuned on real shots."""

from typing import Dict

import numpy as np
import torch
from torch import nn

from data.stim_shot_generator import StimShotGenerator
from model.full_decoder.sequence.lstm_sequence_classifier import LSTMSequenceClassifier


class LSTMSimSequenceClassifier(LSTMSequenceClassifier):
    """
    Same network and inference as ``LSTMSequenceClassifier``, trained in two stages:

    1. Pretraining on fresh Stim shots sampled from the dataset's own Google circuits
       (``StimShotGenerator``). Every chunk is new data, so it is never repeated.
       The real validation split is used to keep the best pretrained state.
    2. Optional fine-tuning on the real training shots with the unchanged parent ``fit``
       (same early stopping and checkpointing as the LSTM).

    Extra parameters (``experiments/configs/model/full-decoder/lstm_sim.yaml``):
        sim_total_shots    : synthetic shots used for pretraining.
        sim_chunk_shots    : synthetic shots per chunk, spread evenly over the circuits.
        sim_seed           : seed for the Stim samplers.
        finetune_epochs    : real-data epochs after pretraining (0 = pretraining only).
        finetune_lr_factor : learning-rate multiplier used for fine-tuning.
    """

    def _build_model(self, n_features: int) -> nn.Module:
        # The parent fit() always builds a new network; hand it the pretrained one instead.
        pretrained = getattr(self, "_pretrained_model", None)
        if pretrained is not None:
            return pretrained
        return super()._build_model(n_features)

    def fit(self, dataloader) -> None:
        if dataloader.get_shot_feature_columns():
            raise ValueError("lstm_sim does not support shot-level features (simulated shots have none).")

        self._pretrain(dataloader)

        finetune_epochs = int(self.params.get("finetune_epochs", 0))
        if finetune_epochs > 0:
            self.params["epochs"] = finetune_epochs
            self.params["learning_rate"] = (
                float(self.params.get("learning_rate", 1e-3))
                * float(self.params.get("finetune_lr_factor", 0.3))
            )
            super().fit(dataloader)
        else:
            self.is_trained = True

    def _pretrain(self, dataloader) -> None:
        verbose_level = self._verbose_level()

        generator = StimShotGenerator.from_dataloader(
            dataloader, seed=int(self.params.get("sim_seed", 0))
        )
        n_circuits = len(generator.circuit_paths)
        shots_per_circuit = max(1, int(self.params.get("sim_chunk_shots", 260_000)) // n_circuits)
        shots_per_chunk = shots_per_circuit * n_circuits
        n_chunks = max(1, int(self.params.get("sim_total_shots", 15_000_000)) // shots_per_chunk)

        X_val, y_val = dataloader.get_val(raw=True)
        X_val, self.n_features = self._validate_X(X_val)
        y_val = self._validate_y(y_val, len(X_val))
        if generator.n_raw_features != self.n_features:
            raise ValueError(
                f"Simulated shots have {generator.n_raw_features} features per round, "
                f"real shots have {self.n_features}."
            )

        self.model = super()._build_model(self.n_features).to(self.device)
        optimizer = self._build_optimizer()
        criterion = self._build_loss()
        gradient_clip = self.params.get("gradient_clip", 1.0)
        val_loader = self._make_torch_loader(X_val, y_val, shuffle=False)

        if verbose_level >= 1:
            print(f"Pretraining on {n_chunks * shots_per_chunk:,} simulated shots from {n_circuits} "
                  f"circuits ({n_chunks} chunks of {shots_per_chunk:,}).")

        best_val_loss = float("inf")
        best_state: Dict[str, torch.Tensor] | None = None
        self.sim_history = {"train_loss": [], "val_loss": []}
        for chunk in range(n_chunks):
            X_sim, y_sim = generator.sample(shots_per_circuit)
            X_sim, _ = self._validate_X(X_sim)
            y_sim = self._validate_y(y_sim, len(X_sim))
            loader = self._make_torch_loader(X_sim, y_sim, shuffle=True)

            train_loss = self._train_epoch(loader, optimizer, criterion, gradient_clip)
            val_loss = self._evaluate_loss(val_loader, criterion)
            self.sim_history["train_loss"].append(train_loss)
            self.sim_history["val_loss"].append(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

            if verbose_level >= 1:
                print(f"[sim] chunk {chunk + 1:03d}/{n_chunks} ({(chunk + 1) * shots_per_chunk:,} shots) "
                      f"- train_loss: {train_loss:.6f} - real val_loss: {val_loss:.6f}")

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self._pretrained_model = self.model

        # Attributes save_model() expects when no fine-tuning follows.
        self.history = self.sim_history
        self.best_epoch_ = None
        self.best_val_loss_ = best_val_loss
