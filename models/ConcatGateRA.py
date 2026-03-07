from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np
import torch

from models.ConcatRetrievalRA import Model as _ConcatRetrievalRAModel


class Model(_ConcatRetrievalRAModel):
    """Concat-based retrieval model with hard gate + stochastic training mask."""

    def __init__(self, configs, individual: bool = False):
        requested_mode = str(
            getattr(configs, "difficulty_mode", "difficulty-hard-gate") or "difficulty-hard-gate"
        ).lower()
        if requested_mode not in {"difficulty-hard-gate", "hard", "hard_gate"}:
            raise ValueError("ConcatGateRA only supports hard gating mode.")

        random_prob = float(getattr(configs, "random_gate_prob", 0.5))
        if not 0.0 <= random_prob <= 1.0:
            raise ValueError("random_gate_prob must lie in [0, 1].")

        setattr(configs, "difficulty_mode", "difficulty-hard-gate")
        setattr(configs, "hard_gate_low_scale", 0.0)
        setattr(configs, "hard_gate_high_scale", 1.0)

        super().__init__(configs, individual)
        self.random_gate_prob = random_prob

    def _build_gate_tensor(
        self,
        mode: str,
        difficulty_values: Optional[torch.Tensor],
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        if mode == "train":
            if self.random_gate_prob <= 0.0:
                return torch.zeros(batch_size, 1, 1, device=device)
            if self.random_gate_prob >= 1.0:
                return torch.ones(batch_size, 1, 1, device=device)
            probs = torch.full((batch_size, 1, 1), self.random_gate_prob, device=device)
            return torch.bernoulli(probs)

        if difficulty_values is None or difficulty_values.numel() == 0:
            return torch.ones(batch_size, 1, 1, device=device)

        mask = difficulty_values.view(batch_size, 1, 1) >= self.hard_gate_threshold
        return mask.float()

    def forecast(
        self,
        x: torch.Tensor,
        index: torch.Tensor,
        mode: str,
        y_true: Optional[torch.Tensor] = None,
        return_neighbors: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        assert mode in ("train", "valid", "test")
        if not self._prepared:
            raise RuntimeError("ConcatGateRA: prepare_dataset() must be called before forecast")

        x_in = x.float()
        B, seq_len, C = x_in.shape
        device = x_in.device

        local_mean: Optional[torch.Tensor] = None
        local_std: Optional[torch.Tensor] = None
        if self.concat_norm_mode in {"local_revin", "global_revin"}:
            local_mean = x_in.mean(dim=1)
            local_std = x_in.std(dim=1).clamp_min(self.normalize_eps)

        global_mean: Optional[torch.Tensor] = None
        global_std: Optional[torch.Tensor] = None
        if self.concat_norm_mode == "global_revin":
            if self.global_mean is None or self.global_std is None:
                raise RuntimeError("ConcatGateRA(global_revin): global statistics not prepared")
            global_mean = self.global_mean.to(device)
            global_std = self.global_std.to(device)

        batch_difficulty = self._fetch_batch_difficulty(index, mode, device)
        gate = self._build_gate_tensor(mode, batch_difficulty, B, device)
        gate_vector = gate.view(B, 1)

        nn_store = self.retrieval_dict.get(mode, {}).get("nn_time_idx", None)
        if nn_store is None:
            raise RuntimeError(f"ConcatGateRA: retrieval_dict for split {mode} is missing")

        train_vals: torch.Tensor = self.kb_dict["train"]["values"]
        train_fut: torch.Tensor = self.kb_dict["train"]["futures"]

        idx_b_np = index.detach().cpu().numpy().astype(np.int64)
        K = int(self.topk)
        pred_len = int(self.pred_len)

        nn_idx_list = [nn_store[c, idx_b_np, :] for c in range(C)]
        nn_idx_all = np.stack(nn_idx_list, axis=0)
        nn_idx_t = torch.from_numpy(nn_idx_all.astype(np.int64))
        nn_idx_clamped = nn_idx_t.clamp(min=0)

        x_concat = torch.zeros((B, self.concat_total_len, C), dtype=torch.float32, device=device)
        neighbor_hist_raw: Optional[torch.Tensor] = None
        neighbor_fut_raw: Optional[torch.Tensor] = None
        if return_neighbors:
            neighbor_hist_raw = torch.zeros((B, seq_len, C), dtype=torch.float32, device=device)
            neighbor_fut_raw = torch.zeros((B, pred_len, C), dtype=torch.float32, device=device)

        for c in range(C):
            nn_idx_c = nn_idx_clamped[c]

            nbr_hist_full = train_vals[nn_idx_c.view(-1), :, c].view(B, K, seq_len)
            nbr_hist = nbr_hist_full[:, 0, :].to(device)

            nbr_fut_full = train_fut[nn_idx_c.view(-1), :, c].view(B, K, pred_len)
            nbr_fut = nbr_fut_full[:, 0, :].to(device)

            if return_neighbors and neighbor_hist_raw is not None and neighbor_fut_raw is not None:
                raw_hist = nbr_hist.clone()
                raw_fut = nbr_fut.clone()

            cur_hist = x_in[:, :, c]

            if self.concat_norm_mode == "local_revin":
                mean_c = local_mean[:, c].unsqueeze(1)
                std_c = local_std[:, c].unsqueeze(1)
                nbr_hist = (nbr_hist - mean_c) / std_c
                nbr_fut = (nbr_fut - mean_c) / std_c
                cur_hist = (cur_hist - mean_c) / std_c
            elif self.concat_norm_mode == "global_revin":
                mean_c = local_mean[:, c].unsqueeze(1)
                std_c = local_std[:, c].unsqueeze(1)
                g_mean = global_mean[c]
                g_std = global_std[c]
                nbr_hist = (nbr_hist - g_mean) / g_std
                nbr_fut = (nbr_fut - g_mean) / g_std
                cur_hist = (cur_hist - mean_c) / std_c

            nbr_hist = nbr_hist * gate_vector
            nbr_fut = nbr_fut * gate_vector

            concat_segments = []
            for segment_name in self._SCHEME_SEGMENTS[self.concat_scheme]:
                if segment_name == "nbr_hist":
                    concat_segments.append(nbr_hist)
                elif segment_name == "nbr_fut":
                    concat_segments.append(nbr_fut)
                else:
                    concat_segments.append(cur_hist)
            concat_seq = torch.cat(concat_segments, dim=1)

            x_concat[:, :, c] = concat_seq

            if return_neighbors and neighbor_hist_raw is not None and neighbor_fut_raw is not None:
                neighbor_hist_raw[:, :, c] = raw_hist
                neighbor_fut_raw[:, :, c] = raw_fut

        output = self._forward_backbone(x_concat)

        have_aux_loss = False
        if isinstance(output, tuple):
            y_hat = output[0]
            aux_loss = output[1]
            have_aux_loss = True
        else:
            y_hat = output
            aux_loss = None

        if self.concat_norm_mode in {"local_revin", "global_revin"}:
            assert local_mean is not None and local_std is not None
            y_hat = y_hat * local_std.unsqueeze(1) + local_mean.unsqueeze(1)

        if return_neighbors:
            assert neighbor_hist_raw is not None and neighbor_fut_raw is not None
            return y_hat, neighbor_hist_raw, neighbor_fut_raw

        if have_aux_loss:
            return y_hat, aux_loss
        else:
            return y_hat
