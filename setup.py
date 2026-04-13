from setuptools import setup, find_packages

setup(
    name='ppaplace',
    version='1.0.0',
    packages=find_packages(),
    python_requires='>=3.8',
    install_requires=[
        'torch>=2.0',
        'numpy>=1.24',
        'scipy>=1.10',
    ],
)
