# Benign Malignant Diagnosis

## Project Overview

This project implements a machine learning system for breast tumor shape analysis and classification. It provides tools for feature extraction, model training, and visualization of diagnostic results.

## Features

- **Shape Analysis**: Advanced contour analysis and feature extraction from medical images
- **Machine Learning Models**: Implementation of various classification algorithms
- **PCA Feature Processing**: Principal Component Analysis for dimensionality reduction
- **Interactive Visualization**: GUI interface for exploring samples and diagnostic results
- **Multi-modal Diagnosis**: TFDR, MFDR, BFDR, SFDR analysis methods

## Project Structure

```
├── MyModel_test10.py          # Main model implementation
├── Train_test14.py            # Training script
├── datasets_test13.py         # Dataset handling utilities
├── feature_extractor.py       # Feature extraction methods
├── pca_features_test10.py     # PCA feature processing
├── visualization_interface.py # Interactive GUI for result visualization
├── joint_transforms.py        # Data transformation utilities
├── utils.py                   # General utility functions
├── earlystop.py              # Early stopping implementation
├── new_exp_paper.py          # Experimental methods
└── requirements.txt          # Project dependencies
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/BenignMagDiagnosis.git
cd BenignMagDiagnosis
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training the Model

```bash
python Train_test14.py
```

### Running the Visualization Interface

```bash
python visualization_interface.py
```

Optionally, specify a custom dataset path:
```bash
python visualization_interface.py --dataset_path /path/to/your/dataset
```

### Model Testing

```bash
python MyModel_test10.py
```

## Visualization Interface Features

- **Sample Browser**: Navigate through dataset samples with filtering capabilities
- **Shape Analysis**: View original images, contour overlays, and similar contours
- **Diagnostic Results**: Display TFDR, MFDR, BFDR, SFDR, and Final Result classifications
- **Interactive Controls**: Easy sample selection and information display

## Dataset Requirements

The project expects a dataset with the following structure:
- Image files in supported formats (PNG, JPG, etc.)
- Corresponding label files or structured directory organization
- Compatible with the feature extraction pipeline

## Dependencies

Key dependencies include:
- Python 3.7+
- NumPy
- OpenCV
- Matplotlib
- Scikit-learn
- Tkinter (for GUI)
- PyTorch (if using deep learning components)

See `requirements.txt` for complete dependency list.

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/new-feature`)
3. Commit your changes (`git commit -am 'Add new feature'`)
4. Push to the branch (`git push origin feature/new-feature`)
5. Create a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contact

For questions or support, please open an issue on GitHub.

## Acknowledgments

- Medical imaging research community
- Open source machine learning libraries
- Contributors and collaborators