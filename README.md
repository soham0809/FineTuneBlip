# 🖼️ BLIP Image Captioning with Fine-tuning

A complete implementation of BLIP (Bootstrapping Language-Image Pre-training) image captioning model with fine-tuning on Flickr8k dataset, featuring both command-line tools and a beautiful Streamlit web interface.

## 🚀 Features

- **Fine-tuned BLIP Model**: Trained on Flickr8k dataset with 85.8% BLEU improvement
- **Streamlit Web Interface**: Beautiful side-by-side comparison of pretrained vs fine-tuned models
- **Command-line Tools**: Single image prediction and batch processing
- **Comprehensive Evaluation**: BLEU, ROUGE metrics and detailed analysis
- **Mac M1 Optimized**: Configured for Apple Silicon with proper PyTorch setup

## 📊 Performance Results

| Metric | Pretrained | Fine-tuned | Improvement |
|--------|------------|------------|-------------|
| **BLEU** | 0.1484 | 0.2758 | **+85.8%** ⬆️ |
| **ROUGE-1** | 0.4380 | 0.6085 | **+38.9%** ⬆️ |
| **ROUGE-2** | 0.2048 | 0.3943 | **+92.5%** ⬆️ |
| **ROUGE-L** | 0.4173 | 0.5733 | **+37.4%** ⬆️ |

## 🛠️ Installation

### Prerequisites
- Python 3.8+
- Mac M1/M2 (optimized for Apple Silicon)
- 8GB+ RAM recommended

### Setup
```bash
# Clone the repository
git clone <your-repo-url>
cd flickr8k_captioning

# Create virtual environment
python3 -m venv flickr8k_env
source flickr8k_env/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## 🎯 Quick Start

### 1. Streamlit Web Interface (Recommended)
```bash
# Launch the web interface
python run_streamlit_app.py
# or
streamlit run streamlit_captioning_app.py
```
- **URL**: http://localhost:8501
- **Features**: Upload images, see side-by-side comparisons, download results

### 2. Command-line Prediction
```bash
# Predict caption for a single image
python predict_single_image.py --image /path/to/your/image.jpg

# Save results to file
python predict_single_image.py --image /path/to/your/image.jpg --output results.json
```

### 3. Training Your Own Model
```bash
# Train on sample data (quick test)
python src/train.py --use_sample --num_epochs 2 --batch_size 4

# Train on full dataset
python src/train.py --num_epochs 3 --batch_size 8

# Train on subset of images
python src/train.py --max_images 500 --num_epochs 3 --batch_size 8
```

## 📁 Project Structure

```
flickr8k_captioning/
├── src/                          # Source code
│   ├── train.py                  # Training script
│   ├── evaluate.py               # Evaluation script
│   ├── dataset.py                # Dataset classes
│   └── preprocess.py             # Data preprocessing
├── streamlit_captioning_app.py   # Streamlit web interface
├── predict_single_image.py       # Single image prediction
├── run_streamlit_app.py          # Streamlit launcher
├── generate_outputs.py            # Batch output generation
├── requirements.txt               # Dependencies
├── .gitignore                    # Git ignore rules
└── README.md                     # This file
```

## 🎨 Streamlit Interface Features

- **🖼️ Image Upload**: Drag & drop or click to upload
- **📊 Side-by-Side Comparison**: Pretrained vs fine-tuned outputs
- **⚙️ Interactive Settings**: Adjustable caption length
- **📈 Performance Metrics**: Generation time, word count analysis
- **💾 Download Results**: Export comparisons as JSON
- **📱 Responsive Design**: Works on desktop and mobile

## 🔧 Usage Examples

### Web Interface
1. Launch Streamlit app
2. Upload any image (JPG, PNG, etc.)
3. Click "Generate Captions"
4. Compare pretrained vs fine-tuned results
5. Download results if needed

### Command Line
```bash
# Basic prediction
python predict_single_image.py --image photo.jpg

# With custom settings
python predict_single_image.py --image photo.jpg --max_length 100 --output results.json

# Using different model
python predict_single_image.py --image photo.jpg --model outputs/models/your_model/best_model
```

## 📊 Training Details

### Model Configuration
- **Base Model**: Salesforce BLIP Image Captioning Base
- **Dataset**: Flickr8k (500 images subset)
- **Training**: 3 epochs, batch size 8
- **Optimizer**: AdamW with learning rate 5e-5
- **Device**: CPU (Mac M1 optimized)

### Training Results
- **Best Validation Loss**: 0.2216
- **Training Time**: ~17 minutes (500 images)
- **Model Size**: ~224M parameters
- **Trainable Parameters**: ~33.5M

## 🎯 Example Results

### Image: Stage Performance
- **Reference**: "a girl is wearing a purple sash and matching skirt"
- **Pretrained**: "people on a stage"
- **Fine-tuned**: "a group of people perform on a stage"

### Image: Horseback Riders
- **Reference**: "a group of horseback riders travel down a dirt path"
- **Pretrained**: "the trees are green"
- **Fine-tuned**: "a group of people riding horses through a wooded area"

## 🔍 Key Improvements

The fine-tuned model shows significant improvements:
- **Better Detail Recognition**: More accurate identification of colors, clothing, objects
- **Improved Context**: Better understanding of scene locations and settings
- **More Descriptive Language**: Uses more precise and varied vocabulary
- **Consistent Performance**: Maintains quality across different image types

## 🛠️ Troubleshooting

### Common Issues

1. **Streamlit Won't Start**
   ```bash
   # Make sure environment is activated
   source flickr8k_env/bin/activate
   
   # Check if models exist
   ls outputs/models/blip_flickr8k_20251012_214657/
   ```

2. **Models Won't Load**
   - Verify model path exists
   - Check if training completed successfully
   - Ensure sufficient memory available

3. **Slow Performance**
   - Use CPU if GPU memory is limited
   - Reduce max caption length
   - Close other applications

### Performance Tips
- **First Load**: May take 30-60 seconds to load models
- **Subsequent Uses**: Much faster (models cached)
- **Memory Usage**: ~2-4GB RAM recommended

## 📈 Future Enhancements

- [ ] Support for more image formats
- [ ] Batch processing interface
- [ ] Model comparison with other architectures
- [ ] Real-time video captioning
- [ ] Multi-language support
- [ ] Custom dataset training

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Salesforce BLIP](https://github.com/salesforce/BLIP) for the base model
- [Flickr8k Dataset](https://www.kaggle.com/datasets/adityajn105/flickr8k) for training data
- [Streamlit](https://streamlit.io/) for the web interface
- [Hugging Face Transformers](https://huggingface.co/transformers/) for model implementation

## 📞 Support

If you encounter any issues or have questions:
- Open an issue on GitHub
- Check the troubleshooting section
- Review the example outputs and comparisons

---

**🎯 Ready to caption images with 85.8% better accuracy than the base model!**