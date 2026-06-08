from setuptools import setup, find_packages

setup(
    name="bilog-net",
    version="1.0.0",
    description="BiLoG-Net: Bi-Context Location-Guided Network for Breast Mass Segmentation and Malignancy Classification",
    author="Abu Fatema Mohammad Abdun Noor, Md Imam Ahasan, et al.",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "numpy>=1.24.0",
        "opencv-python>=4.7.0",
        "Pillow>=9.5.0",
        "scikit-learn>=1.2.0",
        "albumentations>=1.3.0",
        "pydicom>=2.3.0",
        "omegaconf>=2.3.0",
        "tqdm>=4.65.0",
        "torchmetrics>=1.0.0",
    ],
)
