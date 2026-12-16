import unittest
from unittest.mock import patch

import torch

from whisper.model import ModelDimensions, Whisper


def dimensions(layers):
    return ModelDimensions(
        n_mels=8, n_audio_ctx=12, n_audio_state=16, n_audio_head=2,
        n_audio_layer=layers, n_vocab=32, n_text_ctx=8, n_text_state=16,
        n_text_head=2, n_text_layer=2,
    )


class SvcEncoderTest(unittest.TestCase):
    def test_svc_skips_decoder_and_unused_blocks(self):
        with patch("whisper.model.TextDecoder") as decoder:
            model = Whisper(dimensions(32), svc_encoder_only=True)
            decoder.assert_not_called()
        self.assertEqual(len(model.encoder.blocks), 24)
        self.assertFalse(hasattr(model, "decoder"))

    def test_matches_truncated_checkpoint(self):
        torch.manual_seed(7)
        mel = torch.randn(2, 8, 24)
        for layers in (3, 4, 7, 8):
            with self.subTest(layers=layers):
                dims = dimensions(layers)
                original = Whisper(dims).eval()
                self.assertEqual(len(original.encoder.blocks), layers)
                checkpoint = original.state_dict()
                del original.decoder
                del original.encoder.blocks[-(layers // 4):]

                model = Whisper(dims, svc_encoder_only=True).eval()
                missing, _ = model.load_state_dict(checkpoint, strict=False)
                self.assertEqual(missing, [])
                self.assertEqual(model.state_dict().keys(), original.state_dict().keys())
                self.assertEqual(dims.n_audio_layer, layers)
                with torch.no_grad():
                    self.assertTrue(torch.equal(model.encoder(mel), original.encoder(mel)))


if __name__ == "__main__":
    unittest.main()
