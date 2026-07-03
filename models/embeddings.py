"""
Módulo de embeddings para o Sotaquezinho.
Implementa embeddings de tokens e codificação posicional.
"""

import torch
import torch.nn as nn
import math


class TokenEmbedding(nn.Module):
    """
    Camada de embedding de tokens.
    Converte índices de tokens em vetores densos.
    """
    
    def __init__(self, vocab_size: int, d_model: int):
        """
        Args:
            vocab_size: Tamanho do vocabulário
            d_model: Dimensão do modelo
        """
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.d_model = d_model
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor de índices de tokens [batch_size, seq_len]
        
        Returns:
            Tensor de embeddings [batch_size, seq_len, d_model]
        """
        return self.embedding(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    """
    Adiciona informação posicional aos embeddings.
    Usa funções seno e cosseno de diferentes frequências.
    """
    
    def __init__(self, d_model: int, max_seq_length: int = 5000, dropout: float = 0.1):
        """
        Args:
            d_model: Dimensão do modelo
            max_seq_length: Comprimento máximo da sequência
            dropout: Taxa de dropout
        """
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Criar matriz de codificação posicional
        position = torch.arange(max_seq_length).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        
        pe = torch.zeros(max_seq_length, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Registrar como buffer (não é um parâmetro treinável)
        self.register_buffer('pe', pe.unsqueeze(0))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor de embeddings [batch_size, seq_len, d_model]
        
        Returns:
            Tensor com codificação posicional adicionada [batch_size, seq_len, d_model]
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class SotaquezinhoEmbedding(nn.Module):
    """
    Camada de embedding completa combinando token embeddings e positional encoding.
    """
    
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        max_seq_length: int = 512,
        dropout: float = 0.1
    ):
        """
        Args:
            vocab_size: Tamanho do vocabulário
            d_model: Dimensão do modelo
            max_seq_length: Comprimento máximo da sequência
            dropout: Taxa de dropout
        """
        super().__init__()
        self.token_embedding = TokenEmbedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_seq_length, dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor de índices de tokens [batch_size, seq_len]
        
        Returns:
            Tensor de embeddings com codificação posicional [batch_size, seq_len, d_model]
        """
        token_emb = self.token_embedding(x)
        return self.positional_encoding(token_emb)

# Made with Bob
