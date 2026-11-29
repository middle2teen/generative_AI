import unittest

import torch

from training.train_csgo_improved import predict_original_sample, style_statistics_loss


class StyleStatisticsLossTest(unittest.TestCase):
    def test_epsilon_prediction_recovers_original_sample(self):
        alpha = torch.tensor([0.25])
        original = torch.full((1, 1, 2, 2), 2.0)
        noise = torch.full_like(original, 3.0)
        noisy = alpha.sqrt() * original + (1.0 - alpha).sqrt() * noise
        recovered, confidence = predict_original_sample(
            noisy, noise, alpha, torch.tensor([0]), "epsilon"
        )
        self.assertTrue(torch.allclose(recovered, original, atol=1e-6))
        self.assertTrue(torch.allclose(confidence, alpha))

    def test_identical_latents_have_zero_style_loss(self):
        latents = torch.randn(2, 4, 8, 8)
        loss = style_statistics_loss(latents, latents, torch.ones(2))
        self.assertLess(loss.item(), 1e-6)

    def test_v_prediction_recovers_original_sample(self):
        alpha = torch.tensor([0.25])
        original = torch.full((1, 1, 2, 2), 2.0)
        noise = torch.full_like(original, 3.0)
        noisy = alpha.sqrt() * original + (1.0 - alpha).sqrt() * noise
        velocity = alpha.sqrt() * noise - (1.0 - alpha).sqrt() * original
        recovered, _ = predict_original_sample(
            noisy, velocity, alpha, torch.tensor([0]), "v_prediction"
        )
        self.assertTrue(torch.allclose(recovered, original, atol=1e-6))

    def test_shape_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            style_statistics_loss(
                torch.zeros(1, 4, 8, 8), torch.zeros(1, 4, 4, 4), torch.ones(1)
            )


if __name__ == "__main__":
    unittest.main()
