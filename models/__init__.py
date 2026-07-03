"""
Módulo de modelos do Sotaquezinho.
Contém a implementação da arquitetura Transformer e componentes relacionados.
"""

from .transformer import SotaquezinhoTransformer
from .attention import MultiHeadAttention
from .embeddings import PositionalEncoding, TokenEmbedding

__all__ = [
    "SotaquezinhoTransformer",
    "MultiHeadAttention",
    "PositionalEncoding",
    "TokenEmbedding",
]

# Made with Bob
