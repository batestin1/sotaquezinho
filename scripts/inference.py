"""
Script de inferência para o Sotaquezinho.
Permite gerar texto usando o modelo treinado.
"""

import argparse
import yaml
import torch
import torch.nn.functional as F
from pathlib import Path
import sys
from typing import List, Optional

# Adiciona o diretório pai ao path
sys.path.append(str(Path(__file__).parent.parent))

from models.transformer import SotaquezinhoTransformer
from utils.tokenizer import SotaquezinhoTokenizer


class TextGenerator:
    """
    Classe para geração de texto usando o Sotaquezinho.
    """
    
    def __init__(
        self,
        model_path: str,
        config_path: str,
        device: Optional[str] = None
    ):
        """
        Args:
            model_path: Caminho para o modelo treinado
            config_path: Caminho para o arquivo de configuração
            device: Dispositivo (cpu/cuda)
        """
        # Carrega configuração
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Configura dispositivo
        if device:
            self.device = torch.device(device)
        elif torch.cuda.is_available():
            self.device = torch.device('cuda')
        else:
            self.device = torch.device('cpu')
        
        print(f"Usando dispositivo: {self.device}")
        
        # Carrega tokenizer
        self.tokenizer = SotaquezinhoTokenizer(
            self.config['data']['vocab_file']
        )
        print(f"Vocabulário carregado: {len(self.tokenizer)} tokens")
        
        # Carrega modelo
        self.model = self._load_model(model_path)
        print("Modelo carregado com sucesso!")
    
    def _load_model(self, model_path: str) -> SotaquezinhoTransformer:
        """
        Carrega o modelo treinado.
        
        Args:
            model_path: Caminho para o checkpoint do modelo
        
        Returns:
            Modelo carregado
        """
        model_config = self.config['model']
        
        # Cria modelo
        model = SotaquezinhoTransformer(
            vocab_size=len(self.tokenizer),
            d_model=model_config['d_model'],
            num_heads=model_config['num_heads'],
            num_layers=model_config['num_layers'],
            d_ff=model_config['d_ff'],
            max_seq_length=model_config['max_seq_length'],
            dropout=0.0,  # Sem dropout na inferência
            pad_token_id=self.tokenizer.pad_token_id
        )
        
        # Carrega pesos
        checkpoint = torch.load(model_path, map_location=self.device)
        
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        model = model.to(self.device)
        model.eval()
        
        return model
    
    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.95,
        repetition_penalty: float = 1.2,
        do_sample: bool = True
    ) -> str:
        """
        Gera texto a partir de um prompt.
        
        Args:
            prompt: Texto inicial
            max_new_tokens: Número máximo de tokens a gerar
            temperature: Temperatura para amostragem (maior = mais criativo)
            top_k: Número de tokens mais prováveis a considerar
            top_p: Probabilidade acumulada para nucleus sampling
            repetition_penalty: Penalidade para repetição
            do_sample: Se deve usar amostragem (False = greedy)
        
        Returns:
            Texto gerado
        """
        # Tokeniza prompt
        input_ids = self.tokenizer.encode(
            prompt,
            add_special_tokens=True,
            max_length=None,
            padding=False,
            truncation=False
        )
        
        input_ids = torch.tensor([input_ids], dtype=torch.long).to(self.device)
        
        # Gera tokens
        generated_ids = input_ids.clone()
        
        for _ in range(max_new_tokens):
            # Forward pass
            outputs = self.model(
                generated_ids,
                generated_ids,
                src_mask=None,
                tgt_mask=None
            )
            
            # Pega logits do último token
            next_token_logits = outputs[0, -1, :]
            
            # Aplica repetition penalty
            if repetition_penalty != 1.0:
                for token_id in set(generated_ids[0].tolist()):
                    next_token_logits[token_id] /= repetition_penalty
            
            # Aplica temperature
            next_token_logits = next_token_logits / temperature
            
            # Filtra com top-k
            if top_k > 0:
                indices_to_remove = next_token_logits < torch.topk(
                    next_token_logits, top_k
                )[0][..., -1, None]
                next_token_logits[indices_to_remove] = float('-inf')
            
            # Aplica softmax
            probs = F.softmax(next_token_logits, dim=-1)
            
            # Filtra com top-p (nucleus sampling)
            if top_p < 1.0:
                sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                
                # Remove tokens com probabilidade acumulada acima de top_p
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                
                indices_to_remove = sorted_indices[sorted_indices_to_remove]
                probs[indices_to_remove] = 0
                probs = probs / probs.sum()
            
            # Amostra próximo token
            if do_sample:
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(probs, dim=-1, keepdim=True)
            
            # Para se gerar EOS
            if next_token.item() == self.tokenizer.eos_token_id:
                break
            
            # Adiciona token gerado
            generated_ids = torch.cat([generated_ids, next_token.unsqueeze(0)], dim=1)
        
        # Decodifica
        generated_text = self.tokenizer.decode(
            generated_ids[0].tolist(),
            skip_special_tokens=True
        )
        
        return generated_text
    
    def interactive_mode(self):
        """
        Modo interativo para geração de texto.
        """
        print("\n" + "="*50)
        print("Modo Interativo do Sotaquezinho")
        print("Digite 'sair' para encerrar")
        print("="*50 + "\n")
        
        inference_config = self.config['inference']
        
        while True:
            try:
                prompt = input("\n🇧🇷 Prompt: ").strip()
                
                if prompt.lower() in ['sair', 'exit', 'quit']:
                    print("\nAté logo! 👋")
                    break
                
                if not prompt:
                    continue
                
                print("\n💭 Gerando...")
                
                generated_text = self.generate(
                    prompt,
                    max_new_tokens=inference_config['max_new_tokens'],
                    temperature=inference_config['temperature'],
                    top_k=inference_config['top_k'],
                    top_p=inference_config['top_p'],
                    repetition_penalty=inference_config['repetition_penalty'],
                    do_sample=inference_config['do_sample']
                )
                
                print(f"\n✨ Resposta:\n{generated_text}\n")
                
            except KeyboardInterrupt:
                print("\n\nInterrompido pelo usuário. Até logo! 👋")
                break
            except Exception as e:
                print(f"\n❌ Erro: {e}")


def main():
    """Função principal."""
    parser = argparse.ArgumentParser(
        description="Gerar texto com o Sotaquezinho"
    )
    parser.add_argument(
        '--model',
        type=str,
        default='checkpoints/best_model.pt',
        help='Caminho para o modelo treinado'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Caminho para o arquivo de configuração'
    )
    parser.add_argument(
        '--prompt',
        type=str,
        help='Prompt para geração de texto'
    )
    parser.add_argument(
        '--max_tokens',
        type=int,
        default=200,
        help='Número máximo de tokens a gerar'
    )
    parser.add_argument(
        '--temperature',
        type=float,
        default=0.8,
        help='Temperatura para amostragem'
    )
    parser.add_argument(
        '--top_k',
        type=int,
        default=50,
        help='Top-k para amostragem'
    )
    parser.add_argument(
        '--top_p',
        type=float,
        default=0.95,
        help='Top-p para nucleus sampling'
    )
    parser.add_argument(
        '--interactive',
        action='store_true',
        help='Modo interativo'
    )
    parser.add_argument(
        '--device',
        type=str,
        choices=['cpu', 'cuda'],
        help='Dispositivo (cpu/cuda)'
    )
    
    args = parser.parse_args()
    
    # Inicializa gerador
    generator = TextGenerator(
        args.model,
        args.config,
        args.device
    )
    
    # Modo interativo
    if args.interactive:
        generator.interactive_mode()
    
    # Geração única
    elif args.prompt:
        print(f"\n🇧🇷 Prompt: {args.prompt}\n")
        print("💭 Gerando...\n")
        
        generated_text = generator.generate(
            args.prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p
        )
        
        print(f"✨ Resposta:\n{generated_text}\n")
    
    else:
        print("❌ Erro: Forneça --prompt ou use --interactive")
        parser.print_help()


if __name__ == "__main__":
    main()

# Made with Bob
