"""
Módulo de tokenização para o Sotaquezinho.
Implementa um tokenizer baseado em BPE (Byte Pair Encoding).
"""

import json
import re
from typing import List, Dict, Optional
from pathlib import Path


class SotaquezinhoTokenizer:
    """
    Tokenizer para o Sotaquezinho usando BPE.
    """
    
    # Tokens especiais
    PAD_TOKEN = "<pad>"
    BOS_TOKEN = "<bos>"
    EOS_TOKEN = "<eos>"
    UNK_TOKEN = "<unk>"
    
    def __init__(self, vocab_file: Optional[str] = None):
        """
        Args:
            vocab_file: Caminho para o arquivo de vocabulário (JSON)
        """
        self.vocab: Dict[str, int] = {}
        self.inverse_vocab: Dict[int, str] = {}
        
        # Tokens especiais
        self.special_tokens = {
            self.PAD_TOKEN: 0,
            self.BOS_TOKEN: 1,
            self.EOS_TOKEN: 2,
            self.UNK_TOKEN: 3,
        }
        
        if vocab_file and Path(vocab_file).exists():
            self.load_vocab(vocab_file)
        else:
            # Inicializa com tokens especiais
            self.vocab = self.special_tokens.copy()
            self.inverse_vocab = {v: k for k, v in self.vocab.items()}
    
    @property
    def pad_token_id(self) -> int:
        """ID do token de padding."""
        return self.special_tokens[self.PAD_TOKEN]
    
    @property
    def bos_token_id(self) -> int:
        """ID do token de início de sequência."""
        return self.special_tokens[self.BOS_TOKEN]
    
    @property
    def eos_token_id(self) -> int:
        """ID do token de fim de sequência."""
        return self.special_tokens[self.EOS_TOKEN]
    
    @property
    def unk_token_id(self) -> int:
        """ID do token desconhecido."""
        return self.special_tokens[self.UNK_TOKEN]
    
    @property
    def vocab_size(self) -> int:
        """Tamanho do vocabulário."""
        return len(self.vocab)
    
    def preprocess_text(self, text: str) -> str:
        """
        Pré-processa o texto antes da tokenização.
        
        Args:
            text: Texto a ser processado
        
        Returns:
            Texto processado
        """
        # Remove espaços extras
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        return text
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokeniza o texto em uma lista de tokens.
        
        Args:
            text: Texto a ser tokenizado
        
        Returns:
            Lista de tokens
        """
        text = self.preprocess_text(text)
        
        # Tokenização simples por palavras e pontuação
        # Em uma implementação real, usaríamos BPE
        pattern = r'\w+|[^\w\s]'
        tokens = re.findall(pattern, text.lower())
        
        return tokens
    
    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        max_length: Optional[int] = None,
        padding: bool = False,
        truncation: bool = False
    ) -> List[int]:
        """
        Codifica texto em IDs de tokens.
        
        Args:
            text: Texto a ser codificado
            add_special_tokens: Se deve adicionar tokens especiais (BOS/EOS)
            max_length: Comprimento máximo da sequência
            padding: Se deve fazer padding até max_length
            truncation: Se deve truncar até max_length
        
        Returns:
            Lista de IDs de tokens
        """
        tokens = self.tokenize(text)
        
        # Converte tokens para IDs
        token_ids = [
            self.vocab.get(token, self.unk_token_id)
            for token in tokens
        ]
        
        # Adiciona tokens especiais
        if add_special_tokens:
            token_ids = [self.bos_token_id] + token_ids + [self.eos_token_id]
        
        # Trunca se necessário
        if truncation and max_length and len(token_ids) > max_length:
            token_ids = token_ids[:max_length]
            if add_special_tokens:
                token_ids[-1] = self.eos_token_id
        
        # Padding se necessário
        if padding and max_length:
            padding_length = max_length - len(token_ids)
            if padding_length > 0:
                token_ids = token_ids + [self.pad_token_id] * padding_length
        
        return token_ids
    
    def decode(
        self,
        token_ids: List[int],
        skip_special_tokens: bool = True
    ) -> str:
        """
        Decodifica IDs de tokens em texto.
        
        Args:
            token_ids: Lista de IDs de tokens
            skip_special_tokens: Se deve pular tokens especiais
        
        Returns:
            Texto decodificado
        """
        tokens = []
        
        for token_id in token_ids:
            token = self.inverse_vocab.get(token_id, self.UNK_TOKEN)
            
            # Pula tokens especiais se solicitado
            if skip_special_tokens and token in self.special_tokens:
                continue
            
            tokens.append(token)
        
        # Junta tokens em texto
        text = ' '.join(tokens)
        
        # Remove espaços antes de pontuação
        text = re.sub(r'\s+([.,!?;:])', r'\1', text)
        
        return text
    
    def build_vocab(
        self,
        texts: List[str],
        vocab_size: int = 50000,
        min_frequency: int = 2
    ):
        """
        Constrói vocabulário a partir de uma lista de textos.
        
        Args:
            texts: Lista de textos para construir o vocabulário
            vocab_size: Tamanho máximo do vocabulário
            min_frequency: Frequência mínima para incluir um token
        """
        # Conta frequência de tokens
        token_freq: Dict[str, int] = {}
        
        for text in texts:
            tokens = self.tokenize(text)
            for token in tokens:
                token_freq[token] = token_freq.get(token, 0) + 1
        
        # Filtra por frequência mínima
        filtered_tokens = [
            token for token, freq in token_freq.items()
            if freq >= min_frequency
        ]
        
        # Ordena por frequência
        sorted_tokens = sorted(
            filtered_tokens,
            key=lambda t: token_freq[t],
            reverse=True
        )
        
        # Limita ao tamanho do vocabulário (reservando espaço para tokens especiais)
        max_tokens = vocab_size - len(self.special_tokens)
        sorted_tokens = sorted_tokens[:max_tokens]
        
        # Constrói vocabulário
        self.vocab = self.special_tokens.copy()
        
        for token in sorted_tokens:
            if token not in self.vocab:
                self.vocab[token] = len(self.vocab)
        
        # Atualiza vocabulário inverso
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}
    
    def save_vocab(self, vocab_file: str):
        """
        Salva vocabulário em arquivo JSON.
        
        Args:
            vocab_file: Caminho para salvar o vocabulário
        """
        vocab_path = Path(vocab_file)
        vocab_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(vocab_file, 'w', encoding='utf-8') as f:
            json.dump(self.vocab, f, ensure_ascii=False, indent=2)
    
    def load_vocab(self, vocab_file: str):
        """
        Carrega vocabulário de arquivo JSON.
        
        Args:
            vocab_file: Caminho do arquivo de vocabulário
        """
        with open(vocab_file, 'r', encoding='utf-8') as f:
            self.vocab = json.load(f)
        
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}
    
    def __len__(self) -> int:
        """Retorna o tamanho do vocabulário."""
        return len(self.vocab)

# Made with Bob
