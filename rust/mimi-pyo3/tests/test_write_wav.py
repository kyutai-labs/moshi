# Copyright (c) Kyutai, all rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
import rustymimi


class WriteWavTest(unittest.TestCase):
    def test_small_valid_wav(self):
        with tempfile.TemporaryDirectory() as directory:
            filename = Path(directory) / "samples.wav"
            samples = np.zeros(16, dtype=np.float32)
            rustymimi.write_wav(filename, samples, 24000)
            with wave.open(str(filename)) as reader:
                self.assertEqual(reader.getframerate(), 24000)
                self.assertEqual(reader.getnframes(), len(samples))

    @unittest.skipUnless(Path("/dev/full").exists(), "requires /dev/full")
    def test_buffered_write_failure_is_reported(self):
        # Small data remains buffered until flush; /dev/full fails every write.
        samples = np.zeros(16, dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "/dev/full"):
            rustymimi.write_wav("/dev/full", samples, 24000)


if __name__ == "__main__":
    unittest.main()
