import os
import sys
from pathlib import Path

# Fix for Windows Python 3.8+ DLL resolution (PyTorch, ChromaDB, SQLite)
if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    # 1. PyTorch lib
    site_packages = Path(sys.executable).parent.parent / "Lib" / "site-packages"
    torch_lib = site_packages / "torch" / "lib"
    if torch_lib.exists():
        try:
            os.add_dll_directory(str(torch_lib))
        except Exception:
            pass

    # 2. Windows System32
    sys32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    if sys32.exists():
        try:
            os.add_dll_directory(str(sys32))
        except Exception:
            pass

    # Preload torch to ensure c10.dll and dependencies are bound
    try:
        import torch
    except Exception:
        pass
