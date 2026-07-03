"""
Testes para o tokenizer do Sotaquezinho.
"""

import sys
from pathlib import Path

# Adiciona o diretório pai ao path
sys.path.append(str(Path(__file__).parent.parent))

from utils.tokenizer import SotaquezinhoTokenizer


def test_tokenizer_initialization():
    """Testa inicialização do tokenizer."""
    tokenizer = SotaquezinhoTokenizer()
    
    assert tokenizer.vocab_size == 4  # Apenas tokens especiais
    assert tokenizer.pad_token_id == 0
    assert tokenizer.bos_token_id == 1
    assert tokenizer.eos_token_id == 2
    assert tokenizer.unk_token_id == 3
    
    print("✓ Teste de inicialização passou")


def test_tokenization():
    """Testa tokenização básica."""
    tokenizer = SotaquezinhoTokenizer()
    
    text = "O Brasil é um país tropical."
    tokens = tokenizer.tokenize(text)
    
    assert len(tokens) > 0
    assert isinstance(tokens, list)
    assert all(isinstance(token, str) for token in tokens)
    
    print(f"✓ Teste de tokenização passou: {tokens}")


def test_encode_decode():
    """Testa codificação e decodificação."""
    tokenizer = SotaquezinhoTokenizer()
    
    # Constrói vocabulário simples
    texts = [
        "O Brasil é um país tropical",
        "A língua portuguesa é bonita",
        "Inteligência artificial é fascinante"
    ]
    tokenizer.build_vocab(texts, vocab_size=100, min_frequency=1)
    
    # Testa encode
    text = "O Brasil é bonito"
    encoded = tokenizer.encode(text, add_special_tokens=True)
    
    assert len(encoded) > 0
    assert encoded[0] == tokenizer.bos_token_id
    assert encoded[-1] == tokenizer.eos_token_id
    
    # Testa decode
    decoded = tokenizer.decode(encoded, skip_special_tokens=True)
    
    assert isinstance(decoded, str)
    assert len(decoded) > 0
    
    print(f"✓ Teste de encode/decode passou")
    print(f"  Original: {text}")
    print(f"  Encoded: {encoded}")
    print(f"  Decoded: {decoded}")


def test_vocab_building():
    """Testa construção de vocabulário."""
    tokenizer = SotaquezinhoTokenizer()
    
    texts = [
        "O Brasil é um país tropical",
        "A língua portuguesa é bonita",
        "Inteligência artificial é fascinante",
        "Python é uma linguagem de programação"
    ]
    
    initial_size = tokenizer.vocab_size
    tokenizer.build_vocab(texts, vocab_size=100, min_frequency=1)
    
    assert tokenizer.vocab_size > initial_size
    assert "brasil" in tokenizer.vocab or "Brasil" in tokenizer.vocab.values()
    
    print(f"✓ Teste de construção de vocabulário passou")
    print(f"  Tamanho do vocabulário: {tokenizer.vocab_size}")


def test_padding_and_truncation():
    """Testa padding e truncation."""
    tokenizer = SotaquezinhoTokenizer()
    
    texts = ["O Brasil é um país"]
    tokenizer.build_vocab(texts, vocab_size=100, min_frequency=1)
    
    text = "O Brasil"
    max_length = 10
    
    # Com padding
    encoded_padded = tokenizer.encode(
        text,
        add_special_tokens=True,
        max_length=max_length,
        padding=True,
        truncation=False
    )
    
    assert len(encoded_padded) == max_length
    assert tokenizer.pad_token_id in encoded_padded
    
    print(f"✓ Teste de padding passou")
    print(f"  Encoded com padding: {encoded_padded}")


def run_all_tests():
    """Executa todos os testes."""
    print("\n" + "="*50)
    print("Executando testes do Tokenizer")
    print("="*50 + "\n")
    
    try:
        test_tokenizer_initialization()
        test_tokenization()
        test_encode_decode()
        test_vocab_building()
        test_padding_and_truncation()
        
        print("\n" + "="*50)
        print("✓ Todos os testes passaram!")
        print("="*50 + "\n")
        
    except AssertionError as e:
        print(f"\n✗ Teste falhou: {e}\n")
        raise
    except Exception as e:
        print(f"\n✗ Erro inesperado: {e}\n")
        raise


if __name__ == "__main__":
    run_all_tests()

# Made with Bob
