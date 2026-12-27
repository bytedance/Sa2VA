from unittest.mock import patch

import pytest
import torch

from projects.samtok.models.sam2 import (
    VQ_SAM2,
    PositionEmbeddingRandom,
    SAM2Config,
    SAM2Model,
    VQ_SAM2Config,
    VQEmebedding,
)


@pytest.mark.parametrize("grid", [True, False])
def test_bfloat16_position_embedding(grid):
    layer = PositionEmbeddingRandom(4).bfloat16()
    coords = torch.tensor([[[1.0, 2.0], [4.0, 3.0]]])

    def encode():
        return layer((4, 6)) if grid else layer.forward_with_coords(coords, (4, 6))

    actual = encode()
    assert layer.positional_encoding_gaussian_matrix.dtype == torch.bfloat16
    layer.float()
    torch.testing.assert_close(actual, encode())


@pytest.mark.parametrize(
    "input_dtype, weight_dtype",
    [
        (torch.float32, torch.bfloat16),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.float32),
    ],
)
def test_codebook_distances(input_dtype, weight_dtype):
    layer = VQEmebedding(2, 2).to(weight_dtype)
    layer.weight[:2].copy_(torch.tensor([[1.0, 0.5], [-1.0, 0.0]]))
    inputs = torch.tensor([[[0.125, 0.0], [1.25, 0.5]]], dtype=input_dtype)
    expected = (inputs.float().unsqueeze(-2) - layer.weight[:-1].float()).square().sum(-1)

    torch.testing.assert_close(layer.compute_distances(inputs), expected)
    torch.testing.assert_close(layer.find_nearest_embedding(inputs), expected.argmin(-1))
    assert layer.weight.dtype == weight_dtype


@pytest.mark.parametrize("sample_points", [True, False])
def test_tokenizer_training_loss(monkeypatch, sample_points):
    monkeypatch.setenv("MASK_TOKENIZER_NUM_MASK_TOKEN", "1")
    config = VQ_SAM2Config(
        sam2_config=SAM2Config(),
        latent_dim=2,
        codebook_size=2,
        codebook_depth=2,
        loss_sample_points=sample_points,
        num_points=8,
        vq_loss_weight=0.25,
    )
    with patch.object(SAM2Model, "_from_config") as build:
        model = VQ_SAM2(config).train()
    backbone = build.return_value
    backbone.preprocess_image.side_effect = lambda image: image
    features = torch.tensor([[1.25, -0.5]], requires_grad=True)
    backbone.encode_mask_box_input.return_value = features
    logits = torch.zeros(1, 1, 2, 2, requires_grad=True)
    backbone.inject_language_embd.return_value = logits
    for book, code in zip(model.quantizer.codebooks, ([1.0, -0.5], [0.375, 0.0])):
        book.weight[:2].copy_(torch.tensor([[0.0, 0.0], code]))

    output = model(
        pixel_values=[torch.zeros(3, 2, 2)],
        gt_masks=[torch.zeros(1, 2, 2)],
        gt_boxes=torch.tensor([[0.0, 0.0, 1.0, 1.0]]),
        freeze_codebook=True,
    )

    # The residuals after each codebook are [0.25, 0] and [-0.125, 0].
    expected = (0.25**2 + 0.125**2) / 4 * config.vq_loss_weight
    torch.testing.assert_close(output.loss_quant, torch.tensor(expected))
    torch.testing.assert_close(output.loss, output.loss_recon + output.loss_quant)
    output.loss.backward()
    torch.testing.assert_close(features.grad, torch.tensor([[0.015625, 0.0]]))
    assert logits.grad.abs().sum() > 0
