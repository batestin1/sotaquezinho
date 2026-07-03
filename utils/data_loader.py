"""
Módulo de carregamento de dados para o Sotaquezinho.
Implementa dataset e data loader para treinamento.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Optional, Tuple
from pathlib import Path

from .tokenizer import SotaquezinhoTokenizer


class TextDataset(Dataset):
    """
    Dataset para textos em português.
    """
    
    def __init__(
        self,
        file_path: str,
        tokenizer: SotaquezinhoTokenizer,
        max_length: int = 512,
        stride: int = 128
    ):
        """
        Args:
            file_path: Caminho para o arquivo de texto
            tokenizer: Tokenizer para processar o texto
            max_length: Comprimento máximo da sequência
            stride: Stride para criar sequências sobrepostas
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.stride = stride
        
        # Carrega e processa o texto
        self.examples = self._load_and_process(file_path)
    
    def _load_and_process(self, file_path: str) -> List[Tuple[List[int], List[int]]]:
        """
        Carrega e processa o arquivo de texto.
        
        Args:
            file_path: Caminho para o arquivo
        
        Returns:
            Lista de tuplas (input_ids, target_ids)
        """
        examples = []
        
        # Lê o arquivo
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        # Tokeniza o texto completo
        token_ids = self.tokenizer.encode(
            text,
            add_special_tokens=False,
            max_length=None,
            padding=False,
            truncation=False
        )
        
        # Cria sequências com stride
        for i in range(0, len(token_ids) - self.max_length, self.stride):
            # Input: sequência atual
            input_ids = token_ids[i:i + self.max_length]
            
            # Target: próximo token para cada posição
            target_ids = token_ids[i + 1:i + self.max_length + 1]
            
            # Adiciona tokens especiais
            input_ids = [self.tokenizer.bos_token_id] + input_ids
            target_ids = target_ids + [self.tokenizer.eos_token_id]
            
            # Garante que ambos tenham o mesmo tamanho
            if len(input_ids) == len(target_ids) == self.max_length + 1:
                examples.append((input_ids, target_ids))
        
        return examples
    
    def __len__(self) -> int:
        """Retorna o número de exemplos no dataset."""
        return len(self.examples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Retorna um exemplo do dataset.
        
        Args:
            idx: Índice do exemplo
        
        Returns:
            Tupla (input_tensor, target_tensor)
        """
        input_ids, target_ids = self.examples[idx]
        
        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(target_ids, dtype=torch.long)
        )


class PairDataset(Dataset):
    """
    Dataset para pares de sequências (encoder-decoder).
    Útil para tarefas como tradução ou sumarização.
    """
    
    def __init__(
        self,
        src_file: str,
        tgt_file: str,
        tokenizer: SotaquezinhoTokenizer,
        max_length: int = 512
    ):
        """
        Args:
            src_file: Arquivo com sequências de entrada
            tgt_file: Arquivo com sequências de saída
            tokenizer: Tokenizer para processar o texto
            max_length: Comprimento máximo da sequência
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Carrega pares de sequências
        self.examples = self._load_pairs(src_file, tgt_file)
    
    def _load_pairs(
        self,
        src_file: str,
        tgt_file: str
    ) -> List[Tuple[List[int], List[int]]]:
        """
        Carrega pares de sequências dos arquivos.
        
        Args:
            src_file: Arquivo de entrada
            tgt_file: Arquivo de saída
        
        Returns:
            Lista de tuplas (src_ids, tgt_ids)
        """
        examples = []
        
        with open(src_file, 'r', encoding='utf-8') as f_src, \
             open(tgt_file, 'r', encoding='utf-8') as f_tgt:
            
            for src_line, tgt_line in zip(f_src, f_tgt):
                src_line = src_line.strip()
                tgt_line = tgt_line.strip()
                
                if not src_line or not tgt_line:
                    continue
                
                # Tokeniza
                src_ids = self.tokenizer.encode(
                    src_line,
                    add_special_tokens=True,
                    max_length=self.max_length,
                    padding=True,
                    truncation=True
                )
                
                tgt_ids = self.tokenizer.encode(
                    tgt_line,
                    add_special_tokens=True,
                    max_length=self.max_length,
                    padding=True,
                    truncation=True
                )
                
                examples.append((src_ids, tgt_ids))
        
        return examples
    
    def __len__(self) -> int:
        """Retorna o número de exemplos no dataset."""
        return len(self.examples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Retorna um exemplo do dataset.
        
        Args:
            idx: Índice do exemplo
        
        Returns:
            Tupla (src_tensor, tgt_tensor)
        """
        src_ids, tgt_ids = self.examples[idx]
        
        return (
            torch.tensor(src_ids, dtype=torch.long),
            torch.tensor(tgt_ids, dtype=torch.long)
        )


def create_data_loader(
    dataset: Dataset,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True
) -> DataLoader:
    """
    Cria um DataLoader para o dataset.
    
    Args:
        dataset: Dataset a ser carregado
        batch_size: Tamanho do batch
        shuffle: Se deve embaralhar os dados
        num_workers: Número de workers para carregamento paralelo
        pin_memory: Se deve usar pin_memory (mais rápido para GPU)
    
    Returns:
        DataLoader configurado
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True  # Remove último batch incompleto
    )


def load_text_file(file_path: str) -> List[str]:
    """
    Carrega um arquivo de texto e retorna lista de linhas.
    
    Args:
        file_path: Caminho para o arquivo
    
    Returns:
        Lista de linhas do arquivo
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]
    
    return lines

# Made with Bob
