# HSLU
#
# Created by Thomas Koller on 7/28/2020
#
from setuptools import setup, find_namespace_packages

with open("README.md", "r") as fh:
    long_description = fh.read()

setup(
    name="jass_kit",
    version="2.1",
    author="HSLU",
    author_email="thomas.koller@hslu.ch",
    description="Package for the game of jass",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="",
    packages=find_namespace_packages(include=['jass.*']),
    classifiers=[
        "Programming Language :: Python :: 3",
        "Operating System :: OS Independent",
    ],
    install_requires=[
        'numpy'
    ],
    extras_require={
        # only needed to serve an agent over the network (jass.service)
        'service': ['flask'],
        # only needed to train models (jass.train), never in the bot image
        'train': ['pandas', 'scikit-learn'],
        # only needed to train the neural trump model (jass.train.trump.train_nn), never in the bot image
        'train-nn': ['pandas', 'scikit-learn', 'tensorflow', 'matplotlib'],
        # only needed to train the policy+value card-play model (jass.train.play.train_play), never in the bot image
        'train-play': ['torch'],
    },
    python_requires='>=3.6'
)

