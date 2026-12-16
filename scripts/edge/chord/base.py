from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2].resolve()
DATA_ROOT = (SRC_ROOT / "../data/").resolve()
RES_ROOT = (SRC_ROOT / "../results/").resolve()


if __name__ == "__main__":
    # Ensure directories exist
    if not SRC_ROOT.exists():
        raise FileNotFoundError(f"Repository src directory {SRC_ROOT} does not exist.")

    if not DATA_ROOT.exists():
        raise FileNotFoundError(f"Data root directory {DATA_ROOT} does not exist.")

    if not RES_ROOT.exists():
        raise FileNotFoundError(f"Results root directory {RES_ROOT} does not exist.")

    print(f"SRC_ROOT: {SRC_ROOT}\nDATA_ROOT: {DATA_ROOT}\nRES_ROOT: {RES_ROOT}")
