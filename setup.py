from pathlib import Path

from setuptools import find_packages, setup


ROOT = Path(__file__).parent

setup(
    name='ppaplace',
    version='1.0.0',
    description=(
        'Differentiable cross-stage objectives for chip placement '
        'optimization'),
    long_description=(ROOT / 'README.md').read_text(encoding='utf-8'),
    long_description_content_type='text/markdown',
    author='Ruogu Chen and Jie Han',
    url='https://github.com/ValleyC/PPAPlace',
    packages=find_packages(),
    python_requires='>=3.9',
    install_requires=[
        'torch>=2.0',
        'numpy>=1.23,<1.24',
        'scipy>=1.10',
        'matplotlib>=3.7',
        'pyyaml>=6.0',
        'ortools==9.10.4067',
        'pandas==2.0.3',
        'zstandard>=0.22',
    ],
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Science/Research',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3 :: Only',
        'Topic :: Scientific/Engineering :: Electronic Design Automation '
        '(EDA)',
    ],
)
