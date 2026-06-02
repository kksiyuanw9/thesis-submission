Overview of Bachelor Thesis Materials

This archive contains the code and experimental outputs accompanying the bachelor thesis.



Environment

Python version: 3.12.3

Main dependencies:

torch==2.11.0
transformers==5.5.0
captum==0.9.0
datasets==4.8.4

Install dependencies via:

pip install -r requirements.txt



Datasets used in this thesis:

1. SST-2
https://huggingface.co/datasets/stanfordnlp/sst2

2. TweetEval
https://huggingface.co/datasets/cardiffnlp/tweet_eval

The datasets are publicly available and were downloaded using the Hugging Face datasets library.



Directory Structure

scripts/ : Python scripts used for attribution generation, and faithfulness analysis
outputs/ : Experimental outputs, including attribution rankings and evaluation results
requirements.txt : List of Python packages required to reproduce the experiments
references.bib : Bibliography database used for the thesis
data.txt : Documentation of the datasets used in this thesis, including links to the publicly available SST-2 and TweetEval datasets on Hugging Face
thesis.pdf : PDF version of this thesis
README.md : Instructions for setting up the environment and reproducing the experiments
addition/ : Figure 1.1 and its python script



Contact

For questions regarding reproduction of the experiments, please contact the author.