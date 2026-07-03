"""
Script de treinamento para o Sotaquezinho.
"""

import argparse
import yaml
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR
from pathlib import Path
import logging
from tqdm import tqdm
from typing import Dict, Any
import sys

# Adiciona o diretório pai ao path
sys.path.append(str(Path(__file__).parent.parent))

from models.transformer import SotaquezinhoTransformer
from utils.tokenizer import SotaquezinhoTokenizer
from utils.data_loader import TextDataset, create_data_loader


# Configuração de logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class Trainer:
    """
    Classe para gerenciar o treinamento do modelo.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Args:
            config: Dicionário de configuração
        """
        self.config = config
        self.device = self._setup_device()
        
        # Inicializa tokenizer
        self.tokenizer = self._setup_tokenizer()
        
        # Inicializa modelo
        self.model = self._setup_model()
        
        # Inicializa otimizador e scheduler
        self.optimizer = self._setup_optimizer()
        self.scheduler = self._setup_scheduler()
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss(
            ignore_index=self.tokenizer.pad_token_id
        )
        
        # Métricas
        self.best_loss = float('inf')
        self.global_step = 0
    
    def _setup_device(self) -> torch.device:
        """Configura o dispositivo (CPU/GPU)."""
        if self.config['device']['use_cuda'] and torch.cuda.is_available():
            device = torch.device(f"cuda:{self.config['device']['cuda_device']}")
            logger.info(f"Usando GPU: {torch.cuda.get_device_name(0)}")
        else:
            device = torch.device('cpu')
            logger.info("Usando CPU")
        
        return device
    
    def _setup_tokenizer(self) -> SotaquezinhoTokenizer:
        """Configura o tokenizer."""
        vocab_file = self.config['data']['vocab_file']
        
        if Path(vocab_file).exists():
            logger.info(f"Carregando vocabulário de {vocab_file}")
            tokenizer = SotaquezinhoTokenizer(vocab_file)
        else:
            logger.info("Criando novo vocabulário")
            tokenizer = SotaquezinhoTokenizer()
            
            # Constrói vocabulário a partir do arquivo de treino
            train_file = self.config['data']['train_file']
            if Path(train_file).exists():
                with open(train_file, 'r', encoding='utf-8') as f:
                    texts = [f.read()]
                
                tokenizer.build_vocab(
                    texts,
                    vocab_size=self.config['model']['vocab_size']
                )
                
                # Salva vocabulário
                tokenizer.save_vocab(vocab_file)
                logger.info(f"Vocabulário salvo em {vocab_file}")
        
        logger.info(f"Tamanho do vocabulário: {len(tokenizer)}")
        return tokenizer
    
    def _setup_model(self) -> SotaquezinhoTransformer:
        """Configura o modelo."""
        model_config = self.config['model']
        
        model = SotaquezinhoTransformer(
            vocab_size=len(self.tokenizer),
            d_model=model_config['d_model'],
            num_heads=model_config['num_heads'],
            num_layers=model_config['num_layers'],
            d_ff=model_config['d_ff'],
            max_seq_length=model_config['max_seq_length'],
            dropout=model_config['dropout'],
            pad_token_id=self.tokenizer.pad_token_id
        )
        
        model = model.to(self.device)
        
        # Conta parâmetros
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        logger.info(f"Total de parâmetros: {total_params:,}")
        logger.info(f"Parâmetros treináveis: {trainable_params:,}")
        
        return model
    
    def _setup_optimizer(self) -> AdamW:
        """Configura o otimizador."""
        train_config = self.config['training']
        
        optimizer = AdamW(
            self.model.parameters(),
            lr=train_config['learning_rate'],
            weight_decay=train_config['weight_decay'],
            betas=(train_config['beta1'], train_config['beta2']),
            eps=train_config['epsilon']
        )
        
        return optimizer
    
    def _setup_scheduler(self):
        """Configura o scheduler de learning rate."""
        train_config = self.config['training']
        
        scheduler = LinearLR(
            self.optimizer,
            start_factor=0.1,
            total_iters=train_config['warmup_steps']
        )
        
        return scheduler
    
    def train_epoch(self, train_loader) -> float:
        """
        Treina por uma época.
        
        Args:
            train_loader: DataLoader de treino
        
        Returns:
            Loss médio da época
        """
        self.model.train()
        total_loss = 0
        
        progress_bar = tqdm(train_loader, desc="Treinando")
        
        for batch_idx, (src, tgt) in enumerate(progress_bar):
            src = src.to(self.device)
            tgt = tgt.to(self.device)
            
            # Forward pass
            # Para language modeling, usamos a mesma sequência como src e tgt
            output = self.model(src[:, :-1], tgt[:, :-1])
            
            # Calcula loss
            loss = self.criterion(
                output.reshape(-1, output.size(-1)),
                tgt[:, 1:].reshape(-1)
            )
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config['training']['max_grad_norm']
            )
            
            self.optimizer.step()
            self.scheduler.step()
            
            # Atualiza métricas
            total_loss += loss.item()
            self.global_step += 1
            
            # Atualiza progress bar
            progress_bar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'lr': f"{self.optimizer.param_groups[0]['lr']:.6f}"
            })
            
            # Logging
            if self.global_step % self.config['training']['logging_steps'] == 0:
                logger.info(
                    f"Step {self.global_step} | "
                    f"Loss: {loss.item():.4f} | "
                    f"LR: {self.optimizer.param_groups[0]['lr']:.6f}"
                )
        
        return total_loss / len(train_loader)
    
    def save_checkpoint(self, epoch: int, loss: float):
        """
        Salva checkpoint do modelo.
        
        Args:
            epoch: Número da época
            loss: Loss atual
        """
        checkpoint_dir = Path(self.config['paths']['checkpoint_dir'])
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
        
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'loss': loss,
            'global_step': self.global_step,
            'config': self.config
        }, checkpoint_path)
        
        logger.info(f"Checkpoint salvo em {checkpoint_path}")
        
        # Salva melhor modelo
        if loss < self.best_loss:
            self.best_loss = loss
            best_model_path = checkpoint_dir / "best_model.pt"
            torch.save(self.model.state_dict(), best_model_path)
            logger.info(f"Melhor modelo salvo em {best_model_path}")
    
    def train(self, train_loader):
        """
        Loop principal de treinamento.
        
        Args:
            train_loader: DataLoader de treino
        """
        num_epochs = self.config['training']['epochs']
        
        logger.info(f"Iniciando treinamento por {num_epochs} épocas")
        
        for epoch in range(1, num_epochs + 1):
            logger.info(f"\n{'='*50}")
            logger.info(f"Época {epoch}/{num_epochs}")
            logger.info(f"{'='*50}")
            
            # Treina
            avg_loss = self.train_epoch(train_loader)
            
            logger.info(f"Época {epoch} concluída | Loss médio: {avg_loss:.4f}")
            
            # Salva checkpoint
            if epoch % self.config['training']['save_steps'] == 0:
                self.save_checkpoint(epoch, avg_loss)
        
        logger.info("\nTreinamento concluído!")


def main():
    """Função principal."""
    parser = argparse.ArgumentParser(description="Treinar o Sotaquezinho")
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Caminho para o arquivo de configuração'
    )
    parser.add_argument(
        '--dataset',
        type=str,
        help='Caminho para o dataset de treino (sobrescreve config)'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        help='Número de épocas (sobrescreve config)'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        help='Tamanho do batch (sobrescreve config)'
    )
    parser.add_argument(
        '--learning_rate',
        type=float,
        help='Learning rate (sobrescreve config)'
    )
    
    args = parser.parse_args()
    
    # Carrega configuração
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Sobrescreve configurações se fornecidas
    if args.dataset:
        config['data']['train_file'] = args.dataset
    if args.epochs:
        config['training']['epochs'] = args.epochs
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size
    if args.learning_rate:
        config['training']['learning_rate'] = args.learning_rate
    
    # Cria diretórios necessários
    Path(config['paths']['checkpoint_dir']).mkdir(parents=True, exist_ok=True)
    Path(config['paths']['log_dir']).mkdir(parents=True, exist_ok=True)
    Path(config['data']['vocab_file']).parent.mkdir(parents=True, exist_ok=True)
    
    # Inicializa trainer
    trainer = Trainer(config)
    
    # Cria dataset e dataloader
    logger.info("Carregando dataset...")
    dataset = TextDataset(
        config['data']['train_file'],
        trainer.tokenizer,
        max_length=config['data']['max_length'],
        stride=config['data']['stride']
    )
    
    train_loader = create_data_loader(
        dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=config['device']['num_workers']
    )
    
    logger.info(f"Dataset carregado: {len(dataset)} exemplos")
    
    # Treina
    trainer.train(train_loader)


if __name__ == "__main__":
    main()

# Made with Bob
