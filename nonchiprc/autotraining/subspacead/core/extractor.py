import logging
import torch
from transformers import AutoImageProcessor, AutoModel
import cv2
import numpy as np
from PIL import Image
from gpu_gate import guarded_extract, gpu_lease

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FeatureExtractor:
    """Encapsulates the feature extraction model and logic."""

    def __init__(self, model_ckpt: str):
        logging.info(f"Loading feature extraction model: {model_ckpt}...")
        # The validated v2.3 experiments used the slow Hugging Face image
        # processor.  Make this explicit so a future transformers default does
        # not silently change preprocessing.
        self.processor = AutoImageProcessor.from_pretrained(
            model_ckpt, use_fast=False
        )
        self.model = AutoModel.from_pretrained(model_ckpt).eval()
        with gpu_lease():
            self.model = self.model.to(DEVICE)
        try:
            self.model.set_attn_implementation("eager")
            logging.info("Set model attention implementation to 'eager'.")
        except AttributeError:
            logging.warning(
                "Could not set attention implementation. Saliency masking might fail."
            )
        logging.info("Model loaded successfully.")

    def _apply_clahe(self, pil_imgs: list) -> list:
        """Applies CLAHE to a list of PIL images."""
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        processed_imgs = []
        for img in pil_imgs:
            img_np = np.array(img)
            img_lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
            l_, a, b = cv2.split(img_lab)
            l_clahe = clahe.apply(l_)
            img_lab_clahe = cv2.merge((l_clahe, a, b))
            img_rgb_clahe = cv2.cvtColor(img_lab_clahe, cv2.COLOR_LAB2RGB)
            processed_imgs.append(Image.fromarray(img_rgb_clahe))
        return processed_imgs

    def _spatial_from_seq(
        self,
        seq_tokens: torch.Tensor,
        drop_front: int,
        n_expected: int,
        h_p: int,
        w_p: int,
    ) -> torch.Tensor:
        """Converts a sequence of tokens to a spatial (grid) format."""
        B, N, C = seq_tokens.shape
        tokens = seq_tokens[:, drop_front : drop_front + n_expected, :]
        return tokens.reshape(B, h_p, w_p, C)

    def _get_saliency_mask(
        self,
        attentions: tuple,
        dino_saliency_layer: int,
        num_reg: int,
        drop_front: int,
        n_expected: int,
        batch_size: int,
        h_p: int,
        w_p: int,
    ) -> np.ndarray:
        """Extracts the DINO saliency mask from attention weights."""
        if dino_saliency_layer < 0:
            dino_saliency_layer = len(attentions) + dino_saliency_layer

        if dino_saliency_layer >= len(attentions):
            logging.warning(
                f"DINO saliency layer {dino_saliency_layer} is out of bounds (0-{len(attentions)-1}). Defaulting to 0."
            )
            dino_saliency_layer = 0

        attn_map = attentions[dino_saliency_layer]
        if num_reg > 0:
            reg_attn_to_patches = attn_map[
                :, :, 1:drop_front, drop_front : drop_front + n_expected
            ]
            saliency_mask = reg_attn_to_patches.mean(dim=(1, 2))
        else:
            logging.info(
                "No register tokens found. Using CLS token for saliency mask."
            )
            cls_attn_to_patches = attn_map[
                :, :, 0, drop_front : drop_front + n_expected
            ]
            saliency_mask = cls_attn_to_patches.mean(dim=1)

        return saliency_mask.reshape(batch_size, h_p, w_p).cpu().numpy()

    def _aggregate_layers(
        self,
        hidden_states: tuple,
        layers: list,
        grouped_layers: list,
        agg_method: str,
        drop_front: int,
        n_expected: int,
        h_p: int,
        w_p: int,
    ) -> np.ndarray:
        """Aggregates features from specified layers."""

        _spatial_converter = lambda x: self._spatial_from_seq(
            x, drop_front, n_expected, h_p, w_p
        )

        if agg_method == "group":
            if not grouped_layers:
                raise ValueError(
                    "Grouped layers must be provided for 'group' aggregation."
                )

            all_layer_indices = sorted(
                list(set(idx for group in grouped_layers for idx in group))
            )
            layer_tensors = {
                li: _spatial_converter(hidden_states[li])
                for li in all_layer_indices
            }
            fused_groups = [
                torch.stack([layer_tensors[li] for li in group], dim=0).mean(
                    dim=0
                )
                for group in grouped_layers
            ]
            fused = torch.cat(fused_groups, dim=-1)

        else:
            feats = [_spatial_converter(hidden_states[li]) for li in layers]
            if agg_method == "concat":
                fused = torch.cat(feats, dim=-1)
            elif agg_method == "mean":
                fused = torch.stack(feats, dim=0).mean(dim=0)
            else:
                raise ValueError(f"Unknown aggregation method: '{agg_method}'")

        return fused.cpu().numpy()

    @torch.no_grad()
    @guarded_extract
    def extract_tokens(
        self,
        pil_imgs: list,
        res: int,
        layers: list,
        agg_method: str,
        grouped_layers: list = [],
        docrop: bool = False,
        use_clahe: bool = False,
        dino_saliency_layer: int = 0,
        return_saliency: bool = True,
        stop_at_last_feature_layer: bool = False,
    ):
        """
        Extracts, aggregates features, and computes saliency from a batch of images.

        Returns:
            - fused_tokens (np.ndarray): The aggregated patch features.
            - grid_size (tuple): The (height, width) of the patch grid.
            - saliency_mask (np.ndarray | None): The mask, or None when not requested.

        Training callers retain the original default. Token-only inference keeps
        eager attention explicitly so disabling attention output cannot select a
        different attention kernel and silently change floating-point scores.
        """

        # 1. Preprocessing
        if use_clahe:
            pil_imgs = self._apply_clahe(pil_imgs)

        if docrop:
            resize_res = int(res / 0.875)
            size = {"height": resize_res, "width": resize_res}
            crop_size = {"height": res, "width": res}
        else:
            size = {"height": res, "width": res}
            crop_size = {"height": res, "width": res}

        inputs = self.processor(
            images=pil_imgs,
            return_tensors="pt",
            do_resize=True,
            size=size,
            do_center_crop=docrop,
            crop_size=crop_size,
        ).to(DEVICE)

        # 2. Model Inference
        # Resolve negative indices against the complete model before truncating.
        # Training and full BiCov keep their original saliency/default path.
        aggregate_layers, aggregate_groups = layers, grouped_layers
        previous_layers = None
        if stop_at_last_feature_layer and not return_saliency:
            original_layers = self.model.encoder.layer
            hidden_count = len(original_layers) + 1

            def absolute_index(index):
                if not -hidden_count <= index < hidden_count:
                    raise IndexError(
                        f"Feature layer index out of range: {index}"
                    )
                return index % hidden_count

            aggregate_layers = [absolute_index(index) for index in layers]
            aggregate_groups = [
                [absolute_index(index) for index in group]
                for group in grouped_layers
            ]
            used = (
                [index for group in aggregate_groups for index in group]
                if agg_method == "group"
                else aggregate_layers
            )
            last_required = max(used)
            if last_required < len(original_layers):
                previous_layers = original_layers
                self.model.encoder.layer = torch.nn.ModuleList(
                    list(original_layers)[:last_required]
                )
        previous_attention = None
        if not return_saliency:
            previous_attention = self.model.config._attn_implementation
            self.model.config._attn_implementation = "eager"
        try:
            outputs = self.model(
                **inputs,
                output_hidden_states=True,
                output_attentions=return_saliency,
            )
        finally:
            if not return_saliency:
                self.model.config._attn_implementation = previous_attention
            if previous_layers is not None:
                self.model.encoder.layer = previous_layers
        hidden_states = outputs.hidden_states
        attentions = outputs.attentions

        if return_saliency and attentions is None:
            raise ValueError(
                "Attention weights are None. Model may be using Flash Attention. "
                "Check transformers version or model compatibility."
            )

        # 3. Setup Parameters
        cfg = self.model.config
        ps = cfg.patch_size
        num_reg = getattr(cfg, "num_register_tokens", 0)
        drop_front = 1 + num_reg  # CLS token + register tokens
        h_p, w_p = res // ps, res // ps
        n_expected = h_p * w_p
        batch_size = inputs.pixel_values.shape[0]

        # 4. Saliency Mask Extraction
        saliency_mask = None
        if return_saliency:
            saliency_mask = self._get_saliency_mask(
                attentions,
                dino_saliency_layer,
                num_reg,
                drop_front,
                n_expected,
                batch_size,
                h_p,
                w_p,
            )

        # 5. Feature Aggregation
        fused_tokens = self._aggregate_layers(
            hidden_states,
            aggregate_layers,
            aggregate_groups,
            agg_method,
            drop_front,
            n_expected,
            h_p,
            w_p,
        )

        return fused_tokens, (h_p, w_p), saliency_mask
