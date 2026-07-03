"""
Sotaquezinho - Uma LLM Brasileira

Uma Large Language Model desenvolvida em português brasileiro,
inspirada no IBM Granite.
"""

__version__ = "0.1.0"
__author__ = "Sotaquezinho Contributors"
__license__ = "MIT"

from .models.transformer import SotaquezinhoTransformer
from .utils.tokenizer import SotaquezinhoTokenizer

__all__ = [
    "SotaquezinhoTransformer",
    "SotaquezinhoTokenizer",
]

# Made with Bob
