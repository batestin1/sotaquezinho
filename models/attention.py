"""
Módulo de atenção para o Sotaquezinho.
Implementa mecanismo de atenção multi-cabeça (Multi-Head Attention).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional


class MultiHeadAttention(nn.Module):
    """
    Implementação de Multi-Head Attention.
    Permite que o modelo atenda a informações de diferentes subespaços de representação.
    """
    
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        """
        Args:
            d_model: Dimensão do modelo
            num_heads: Número de cabeças de atenção
            dropout: Taxa de dropout
        """
        super().__init__()
        assert d_model % num_heads == 0, "d_model deve ser divisível por num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # Projeções lineares para Q, K, V
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        
        # Projeção de saída
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)
    
    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Divide a última dimensão em (num_heads, d_k).
        
        Args:
            x: Tensor [batch_size, seq_len, d_model]
        
        Returns:
            Tensor [batch_size, num_heads, seq_len, d_k]
        """
        batch_size, seq_len, d_model = x.size()
        return x.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
    
    def combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Combina as cabeças de volta.
        
        Args:
            x: Tensor [batch_size, num_heads, seq_len, d_k]
        
        Returns:
            Tensor [batch_size, seq_len, d_model]
        """
        batch_size, num_heads, seq_len, d_k = x.size()
        return x.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
    
    def attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Calcula a atenção escalada por produto escalar.
        
        Args:
            query: Tensor [batch_size, num_heads, seq_len_q, d_k]
            key: Tensor [batch_size, num_heads, seq_len_k, d_k]
            value: Tensor [batch_size, num_heads, seq_len_v, d_k]
            mask: Tensor opcional para mascarar posições
        
        Returns:
            Tupla (output, attention_weights)
        """
        # Calcula scores de atenção
        scores = torch.matmul(query, key.transpose(-2, -1)) / self.scale
        
        # Aplica máscara se fornecida
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # Aplica softmax para obter pesos de atenção
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Aplica atenção aos valores
        output = torch.matmul(attention_weights, value)
        
        return output, attention_weights
    
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass da Multi-Head Attention.
        
        Args:
            query: Tensor [batch_size, seq_len_q, d_model]
            key: Tensor [batch_size, seq_len_k, d_model]
            value: Tensor [batch_size, seq_len_v, d_model]
            mask: Tensor opcional para mascarar posições
        
        Returns:
            Tensor [batch_size, seq_len_q, d_model]
        """
        batch_size = query.size(0)
        
        # Projeções lineares
        Q = self.split_heads(self.W_q(query))
        K = self.split_heads(self.W_k(key))
        V = self.split_heads(self.W_v(value))
        
        # Aplica atenção
        attn_output, _ = self.attention(Q, K, V, mask)
        
        # Combina cabeças
        attn_output = self.combine_heads(attn_output)
        
        # Projeção final
        output = self.W_o(attn_output)
        
        return output


class SelfAttention(nn.Module):
    """
    Camada de Self-Attention (atenção sobre si mesmo).
    """
    
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        """
        Args:
            d_model: Dimensão do modelo
            num_heads: Número de cabeças de atenção
            dropout: Taxa de dropout
        """
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads, dropout)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: Tensor [batch_size, seq_len, d_model]
            mask: Tensor opcional para mascarar posições
        
        Returns:
            Tensor [batch_size, seq_len, d_model]
        """
        return self.attention(x, x, x, mask)

# Made with Bob
