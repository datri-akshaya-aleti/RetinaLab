"""ConvNeXt-Tiny on retinal images (binary: normal vs abnormal).

    python convnext_retinal.py          # full run
    python convnext_retinal.py 200      # quick test: at most 200 images per split

Training code is shared in transfer_retinal.py.
"""
import sys

import transfer_retinal

if __name__ == "__main__":
    transfer_retinal.main("convnext_tiny", int(sys.argv[1]) if len(sys.argv) > 1 else None)