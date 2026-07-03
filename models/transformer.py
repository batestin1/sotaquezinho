"""
Módulo principal do Transformer para o Sotaquezinho.
Implementa a arquitetura completa do modelo.
"""

import torch
import torch.nn as nn
from typing import Optional

from .attention import MultiHeadAttention
from .embeddings import SotaquezinhoEmbedding


class FeedForward(nn.Module):
    """
    Rede Feed-Forward com duas camadas lineares e ativação GELU.
    """
    
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        """
        Args:
            d_model: Dimensão do modelo
            d_ff: Dimensão da camada intermediária
            dropout: Taxa de dropout
        """
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor [batch_size, seq_len, d_model]
        
        Returns:
            Tensor [batch_size, seq_len, d_model]
        """
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x


class TransformerEncoderLayer(nn.Module):
    """
    Uma camada do Transformer Encoder.
    """
    
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1
    ):
        """
        Args:
            d_model: Dimensão do modelo
            num_heads: Número de cabeças de atenção
            d_ff: Dimensão da feed-forward network
            dropout: Taxa de dropout
        """
        super().__init__()
        
        # Multi-Head Attention
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        
        # Feed-Forward Network
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        
        # Layer Normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: Tensor [batch_size, seq_len, d_model]
            mask: Tensor opcional para mascarar posições
        
        Returns:
            Tensor [batch_size, seq_len, d_model]
        """
        # Self-Attention com conexão residual
        attn_output = self.self_attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Feed-Forward com conexão residual
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        
        return x


class TransformerDecoderLayer(nn.Module):
    """
    Uma camada do Transformer Decoder.
    """
    
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1
    ):
        """
        Args:
            d_model: Dimensão do modelo
            num_heads: Número de cabeças de atenção
            d_ff: Dimensão da feed-forward network
            dropout: Taxa de dropout
        """
        super().__init__()
        
        # Masked Multi-Head Attention
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        
        # Cross-Attention (encoder-decoder attention)
        self.cross_attention = MultiHeadAttention(d_model, num_heads, dropout)
        
        # Feed-Forward Network
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        
        # Layer Normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        encoder_output: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: Tensor [batch_size, tgt_seq_len, d_model]
            encoder_output: Tensor [batch_size, src_seq_len, d_model]
            src_mask: Máscara para o encoder
            tgt_mask: Máscara para o decoder (causal)
        
        Returns:
            Tensor [batch_size, tgt_seq_len, d_model]
        """
        # Masked Self-Attention com conexão residual
        self_attn_output = self.self_attention(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(self_attn_output))
        
        # Cross-Attention com conexão residual
        cross_attn_output = self.cross_attention(
            x, encoder_output, encoder_output, src_mask
        )
        x = self.norm2(x + self.dropout(cross_attn_output))
        
        # Feed-Forward com conexão residual
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout(ff_output))
        
        return x


class SotaquezinhoTransformer(nn.Module):
    """
    Modelo Transformer completo do Sotaquezinho.
    """
    
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        num_heads: int = 8,
        num_layers: int = 6,
        d_ff: int = 2048,
        max_seq_length: int = 512,
        dropout: float = 0.1,
        pad_token_id: int = 0
    ):
        """
        Args:
            vocab_size: Tamanho do vocabulário
            d_model: Dimensão do modelo
            num_heads: Número de cabeças de atenção
            num_layers: Número de camadas do encoder/decoder
            d_ff: Dimensão da feed-forward network
            max_seq_length: Comprimento máximo da sequência
            dropout: Taxa de dropout
            pad_token_id: ID do token de padding
        """
        super().__init__()
        
        self.d_model = d_model
        self.pad_token_id = pad_token_id
        
        # Embeddings
        self.embedding = SotaquezinhoEmbedding(
            vocab_size, d_model, max_seq_length, dropout
        )
        
        # Encoder Layers
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        # Decoder Layers
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        # Camada de saída
        self.output_projection = nn.Linear(d_model, vocab_size)
        
        # Inicialização de pesos
        self._init_weights()
    
    def _init_weights(self):
        """Inicializa os pesos do modelo."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def create_padding_mask(self, seq: torch.Tensor) -> torch.Tensor:
        """
        Cria máscara para tokens de padding.
        
        Args:
            seq: Tensor [batch_size, seq_len]
        
        Returns:
            Tensor [batch_size, 1, 1, seq_len]
        """
        mask = (seq != self.pad_token_id).unsqueeze(1).unsqueeze(2)
        return mask
    
    def create_causal_mask(self, size: int) -> torch.Tensor:
        """
        Cria máscara causal (look-ahead mask) para o decoder.
        
        Args:
            size: Tamanho da sequência
        
        Returns:
            Tensor [1, 1, size, size]
        """
        mask = torch.triu(torch.ones(size, size), diagonal=1).bool()
        return ~mask.unsqueeze(0).unsqueeze(0)
    
    def encode(
        self,
        src: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Passa a entrada pelo encoder.
        
        Args:
            src: Tensor [batch_size, src_seq_len]
            src_mask: Máscara opcional
        
        Returns:
            Tensor [batch_size, src_seq_len, d_model]
        """
        # Embeddings
        x = self.embedding(src)
        
        # Encoder layers
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
        
        return x
    
    def decode(
        self,
        tgt: torch.Tensor,
        encoder_output: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Passa a entrada pelo decoder.
        
        Args:
            tgt: Tensor [batch_size, tgt_seq_len]
            encoder_output: Tensor [batch_size, src_seq_len, d_model]
            src_mask: Máscara do encoder
            tgt_mask: Máscara causal do decoder
        
        Returns:
            Tensor [batch_size, tgt_seq_len, d_model]
        """
        # Embeddings
        x = self.embedding(tgt)
        
        # Decoder layers
        for layer in self.decoder_layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        
        return x
    
    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass completo do modelo.
        
        Args:
            src: Tensor [batch_size, src_seq_len]
            tgt: Tensor [batch_size, tgt_seq_len]
            src_mask: Máscara do encoder
            tgt_mask: Máscara do decoder
        
        Returns:
            Tensor [batch_size, tgt_seq_len, vocab_size]
        """
        # Criar máscaras se não fornecidas
        if src_mask is None:
            src_mask = self.create_padding_mask(src)
        if tgt_mask is None:
            tgt_mask = self.create_causal_mask(tgt.size(1)).to(tgt.device)
        
        # Encode
        encoder_output = self.encode(src, src_mask)
        
        # Decode
        decoder_output = self.decode(tgt, encoder_output, src_mask, tgt_mask)
        
        # Projeção para vocabulário
        output = self.output_projection(decoder_output)
        
        return output

# Made with Bob
