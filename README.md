 #  Small Language Model (SLM) - TinyStories Generator
 This project demonstrates the implementation of a Small Language Model (SLM) built from scratch using PyTorch and trained on the TinyStories dataset. It covers the complete pipeline including dataset preparation, tokenization, transformer-based architecture design, training, and evaluation. The model follows a simplified GPT-style structure with components like embeddings, attention mechanisms, and normalization layers. By focusing on a lightweight architecture, the project serves as an educational resource to understand the fundamentals of building and training transformer models for text generation, making it more approachable than large-scale LLM implementations.

 ## ✨ Features
 - **Custom GPT Architecture**: 6-layer transformer with 384-dimensional embeddings
 - **Interactive Story Generation**: User-friendly interface for custom and preset prompts
 - **Efficient Training**: Mixed precision training with gradient accumulation
 - **Multiprocessing Tokenization**: Fast dataset preprocessing with parallel processing
 - **Real-time Monitoring**: Training loss visualization and progress tracking
 - **Flexible Generation**: Adjustable temperature and top-k sampling parameters

##   Model Architecture
```
 GPT Configuration:
 ├──
 Vocabulary Size: 50,257 tokens GPT2 tokenizer)
 ├──
 Context Window: 128 tokens
 ├──
 Layers: 6 transformer blocks
 ├──
 Attention Heads: 6 heads per layer
 ├──
 Embedding Dimension: 384
 ├──
 Parameters: 22M total parameters
 └──
 Architecture: Decoder-only transformer with causal attention
```

### Key Components:- 
**Causal Self-Attention**: Masked attention for autoregressive generation- **Layer Normalization**: Pre-norm architecture for stable training- **Weight Tying**: Shared embeddings between input and output layers- **GELU Activation**: Smooth activation function in MLP layers
 ##  Dataset
 **TinyStories Dataset** by Microsoft Research:- **Training Set**: 2.1M short stories (~4-5 GB tokenized)- **Validation Set**: 22K stories (~40-50 MB tokenized)- **Vocabulary**: Simple, child-friendly language- **Story Length**: Short narratives perfect for small model training
 ##   Installation
 ### Prerequisites- Python 3.8+- CUDA-capable GPU (recommended)- 8GB+ RAM- 10GB+ storage space
 ### Setup
 1. **Clone the repository**
 ```bash
 git clone https://github.com/Bharathwaj7/slm-tinystories.git
 cd slm-tinystories
 ```
2. **Install dependencies**
```bash
 pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
 pip install datasets tiktoken matplotlib numpy tqdm
 ```
3. **Verify CUDA installation**
 ```bash
import torch
 print(f"CUDA Available: {torch.cuda.is_available()}")
 print(f"GPU {torch.cuda.get_device_name(0 ")
 ```
  ##  Usage
 ### Quick Start
 1. **Download and Run the Jupyter Notebook**
 ```bash
jupyter notebook SLM_Training.ipynb
 ```
 2. **Or run individual components**:
   **Training the Model**:
 ```bash
 Set your data path
 BASE_PATH = r"D\VS Code\LLM\SLM" # Change to your preferred path
 Run training cells sequentially
 Training takes 4 hours on modern GPU
 ```
**Interactive Story Generation**:
```bash
After training, run the interactive generator
simple_interactive_stories()
```
### Example Story Generation

#### Example prompts and outputs:
```bash
prompt = "Once upon a time there was a magic dragon"
```

Generated story: 
"Once upon a time there was a magic dragon who
 lived in a beautiful castle.
 The dragon was very kind and loved to help
 children. One day, a little girl
 named Emma came to visit..."
 
##   Training
### Training Configuration 
**Hyperparameters**
```bash
learning_rate = 1e-4
max_iters = 20,000
batch_size = 32
block_size = 128
gradient_accumulation_steps = 32
warmup_steps = 1,000
```
### Training Progress
- **Initial Loss**: ~7.4 (random predictions)
- **Final Loss**: ~3.2 (coherent generation)
- **Evaluation**: Every 500 iterations
- **Automatic Saving**: Best model based on validation loss
##  Results
### Training Metrics
- **Best Validation Loss**: 3.25
- **Training Convergence**: Stable after ~15K iterations
- **Generation Quality**: Coherent short stories with proper dialogue
- **Speed**: ~2.9 iterations/second on RTX 4080

##  Project Structure
```bash
 slm-tinystories/
 ├──
 SLM_Training.ipynb # Main training notebook
 ├──
 
README.md # This file
├──
 requirements.txt # Dependencies
 ├──
 data/ # Dataset files
 │├──
 train.bin # Tokenized training data
 │└──
 validation.bin # Tokenized validation data
 ├──
 models/ # Saved models
 │└──
 best_model_params.pt # Best trained model
 ├──
 outputs/ # Generated content
 │└──
 generated_stories.txt # Sample outputs
 └──
 training_loss.png # Training visualization
 ```

##  Performance Tips- **GPU**: RTX 3080+ recommended for reasonable training times
- **Memory**: 16GB+ RAM for comfortable dataset loading
- **Storage**: SSD recommended for faster data loading
- **Batch Size**: Increase if you have more VRAM available
##  Contributing
-  Fork the repository
- Create a feature branch 
- Commit your changes 
- Push to the branch 
- Open a Pull Request
### Areas for Contribution
- Model architecture improvements
- Training optimization techniques
- New story generation features
- Performance benchmarking
- Documentation improvements
##  License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for deta
##  Acknowledgments
- **Microsoft Research** for the TinyStories dataset
- **OpenAI** for the GPT architecture inspiration
- **Andrej Karpathy** for nanoGPT implementation guidance
- **HuggingFace** for the datasets library
---
⭐ **Star this repo if you found it helpful!** ⭐
 Made with ❤ by Bharathwaj for the AI community
