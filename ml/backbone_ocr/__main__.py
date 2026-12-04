from ..ocr_cli import run
from .crnn_pretrained import CRNNPretrained

if __name__ == "__main__":
    run("backbone", CRNNPretrained)
