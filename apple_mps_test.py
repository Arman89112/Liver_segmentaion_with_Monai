import torch

if not torch.backends.mps.is_available():
    if not torch.backends.mps.is_built():
        # `torch.backends.mps.is_built()` checks if this version of PyTorch was compiled
        # with MPS support when PyTorch was created.
        print("MPS not available because the current PyTorch install was not "
              "built with MPS enabled.")
    # If it was built with MPS, but is_available() is still False, it means
    # either don't have an Apple Silicon GPU, or macOS is older than 12.3.
    else:
        print("MPS not available because the current MacOS version is not 12.3+ "
              "and/or you do not have an MPS-enabled device on this machine.")

else:
    print("All ok")