#!/usr/bin/env python3
"""
GPT-2 Inference / Sampling Script for llm.kittens binary checkpoints.
Loads model weights directly from the .bin checkpoint files and runs autoregressive sampling.
"""

import os
import math
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import tiktoken

from train_gpt2 import GPTConfig, GPT

def read_tensor(f, shape, version):
    num_elements = math.prod(shape)
    if version == 3: # float32
        bytes_to_read = num_elements * 4
        data = f.read(bytes_to_read)
        if len(data) < bytes_to_read:
            raise ValueError(f"Expected {bytes_to_read} bytes, got {len(data)}")
        tensor = torch.frombuffer(data, dtype=torch.float32).reshape(shape)
    elif version == 5: # bfloat16
        bytes_to_read = num_elements * 2
        data = f.read(bytes_to_read)
        if len(data) < bytes_to_read:
            raise ValueError(f"Expected {bytes_to_read} bytes, got {len(data)}")
        tensor = torch.frombuffer(data, dtype=torch.uint16).view(torch.bfloat16).reshape(shape)
    else:
        raise ValueError(f"Unsupported model version: {version}")
    return tensor.clone()

def load_checkpoint(checkpoint_path, device="cpu"):
    print(f"Loading checkpoint from: {checkpoint_path}")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")
        
    with open(checkpoint_path, "rb") as f:
        # 1. Read header (256 integers)
        header_data = f.read(256 * 4)
        if len(header_data) < 256 * 4:
            raise ValueError("File header is too short.")
        header = np.frombuffer(header_data, dtype=np.int32)
        
        # 2. Verify magic number
        magic = header[0]
        if magic != 20240326:
            raise ValueError(f"Bad magic number: {magic}. Expected 20240326.")
            
        # 3. Verify version
        version = header[1]
        if version not in (3, 5):
            raise ValueError(f"Unsupported version: {version}. Expected 3 (FP32) or 5 (BF16).")
            
        # 4. Extract hyperparameters
        block_size = int(header[2])
        vocab_size = int(header[3])
        n_layer = int(header[4])
        n_head = int(header[5])
        n_embd = int(header[6])
        padded_vocab_size = int(header[7])
        
        print("Model configuration from header:")
        print(f"  block_size:        {block_size}")
        print(f"  vocab_size:        {vocab_size}")
        print(f"  n_layer:           {n_layer}")
        print(f"  n_head:            {n_head}")
        print(f"  n_embd:            {n_embd}")
        print(f"  padded_vocab_size: {padded_vocab_size}")
        print(f"  precision:         {'bfloat16' if version == 5 else 'float32'}")
        
        # 5. Initialize config and model
        config = GPTConfig(
            block_size=block_size,
            vocab_size=padded_vocab_size, # Use padded vocab size to match the checkpoint tensors shape
            n_layer=n_layer,
            n_head=n_head,
            n_embd=n_embd
        )
        model = GPT(config)
        
        # 6. Read parameter tensors sequentially
        C = n_embd
        T = block_size
        Vp = padded_vocab_size
        L = n_layer
        
        param_specs = []
        param_specs.append(("transformer.wte.weight", (Vp, C)))
        param_specs.append(("transformer.wpe.weight", (T, C)))
        
        # 1. ln_1.weight
        for i in range(L):
            param_specs.append((f"transformer.h.{i}.ln_1.weight", (C,)))
        # 2. ln_1.bias
        for i in range(L):
            param_specs.append((f"transformer.h.{i}.ln_1.bias", (C,)))
        # 3. attn.c_attn.weight
        for i in range(L):
            param_specs.append((f"transformer.h.{i}.attn.c_attn.weight", (3*C, C)))
        # 4. attn.c_attn.bias
        for i in range(L):
            param_specs.append((f"transformer.h.{i}.attn.c_attn.bias", (3*C,)))
        # 5. attn.c_proj.weight
        for i in range(L):
            param_specs.append((f"transformer.h.{i}.attn.c_proj.weight", (C, C)))
        # 6. attn.c_proj.bias
        for i in range(L):
            param_specs.append((f"transformer.h.{i}.attn.c_proj.bias", (C,)))
        # 7. ln_2.weight
        for i in range(L):
            param_specs.append((f"transformer.h.{i}.ln_2.weight", (C,)))
        # 8. ln_2.bias
        for i in range(L):
            param_specs.append((f"transformer.h.{i}.ln_2.bias", (C,)))
        # 9. mlp.c_fc.weight
        for i in range(L):
            param_specs.append((f"transformer.h.{i}.mlp.c_fc.weight", (4*C, C)))
        # 10. mlp.c_fc.bias
        for i in range(L):
            param_specs.append((f"transformer.h.{i}.mlp.c_fc.bias", (4*C,)))
        # 11. mlp.c_proj.weight
        for i in range(L):
            param_specs.append((f"transformer.h.{i}.mlp.c_proj.weight", (C, 4*C)))
        # 12. mlp.c_proj.bias
        for i in range(L):
            param_specs.append((f"transformer.h.{i}.mlp.c_proj.bias", (C,)))
            
        param_specs.append(("transformer.ln_f.weight", (C,)))
        param_specs.append(("transformer.ln_f.bias", (C,)))
        
        print("Loading weights...")
        state_dict = {}
        for name, shape in param_specs:
            tensor = read_tensor(f, shape, version)
            state_dict[name] = tensor
            
        # Tie weights: lm_head.weight shares parameters with wte
        state_dict["lm_head.weight"] = state_dict["transformer.wte.weight"]
        
        # Load state dict
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        if len(missing_keys) > 0:
            # We expect 'transformer.h.*.attn.bias' to be missing since it is a persistent buffer, not a parameter
            filtered_missing = [k for k in missing_keys if not k.endswith('.attn.bias')]
            if len(filtered_missing) > 0:
                print(f"Warning: Missing keys in state dict: {filtered_missing}")
        if len(unexpected_keys) > 0:
            print(f"Warning: Unexpected keys in state dict: {unexpected_keys}")
            
        print("Model loaded successfully.")
        
        # Match weight precision to version
        if version == 5:
            model = model.bfloat16()
        else:
            model = model.float()
            
        model = model.to(device)
        model.eval()
        return model

def main():
    parser = argparse.ArgumentParser(description="Sample from a GPT-2 model checkpoint")
    parser.add_argument("--checkpoint", type=str, default="log124M/dict_S/model_00001000.bin",
                        help="Path to the model .bin checkpoint")
    parser.add_argument("--prompt", type=str, default="The military operation",
                        help="Text prompt to kick off generation")
    parser.add_argument("--max_tokens", type=str, default="64",
                        help="Max number of new tokens to generate")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Sampling temperature (higher = more creative/random)")
    parser.add_argument("--top_k", type=str, default="None",
                        help="Only sample from the top k candidate tokens")
    parser.add_argument("--device", type=str, default="auto",
                        help="Device to use ('cpu', 'cuda', 'auto')")
    args = parser.parse_args()
    
    # Parse numeric options that can be None or strings
    try:
        max_tokens = int(args.max_tokens)
    except ValueError:
        max_tokens = 64
        
    try:
        top_k = int(args.top_k) if args.top_k != "None" else None
    except ValueError:
        top_k = None
        
    # Resolve device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"Using device: {device}")
    
    # Load model
    model = load_checkpoint(args.checkpoint, device=device)
    
    # Initialize tokenizer
    enc = tiktoken.get_encoding("gpt2")
    
    # Encode prompt
    if not args.prompt:
        # If prompt is empty, use the EOT/start token
        prompt_tokens = [enc.eot_token]
    else:
        prompt_tokens = enc.encode(args.prompt, allowed_special="all")
        
    x = torch.tensor([prompt_tokens], dtype=torch.long, device=device)
    
    print("\nGenerating text...")
    print("---")
    print(args.prompt, end="", flush=True)
    
    # Autoregressive generation
    with torch.no_grad():
        for _ in range(max_tokens):
            # Crop sequence context if it grows beyond block_size
            x_cond = x if x.size(1) <= model.config.block_size else x[:, -model.config.block_size:]
            
            # Forward pass
            logits, _ = model(x_cond)
            
            # Pluck logits at the final step and scale by temperature
            logits = logits[:, -1, :] / args.temperature
            
            # Apply top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
                
            # Apply softmax to convert logits to probabilities
            probs = F.softmax(logits, dim=-1)
            
            # Sample next token
            next_token_tensor = torch.multinomial(probs, num_samples=1)
            next_token = next_token_tensor.item()
            
            # Stop if we generate the end-of-text stop token
            if next_token == enc.eot_token:
                break
                
            # Decode and print next token
            token_str = enc.decode([next_token])
            print(token_str, end="", flush=True)
            
            # Append next token to context
            x = torch.cat((x, next_token_tensor), dim=1)
            
    print("\n---")

if __name__ == "__main__":
    main()
