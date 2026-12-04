"""EfficientNet-B0 on retinal images (binary: normal vs abnormal).

    python efficientnet_retinal.py          # full run
    python efficientnet_retinal.py 200      # quick test: at most 200 images per split

Training code is shared in transfer_retinal.py.
"""
import sys

import transfer_retinal

if __name__ == "__main__":
    transfer_retinal.main("efficientnet_b0", int(sys.argv[1]) if len(sys.argv) > 1 else None)