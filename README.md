\# Computational Social Science: Python Demonstration Project



\## Overview



This repository demonstrates a reproducible Python workflow for a small

computational social science project using synthetic social-media data.



The project combines:



\- Data processing and validation

\- Natural language processing (NLP)

\- Machine learning

\- Statistical regression

\- Topic co-occurrence network analysis

\- Data visualization

\- Automated testing

\- Reproducible analysis pipelines



The project is designed as a technical demonstration of computational

social science methods rather than as an empirical study using real

human-participant data.



\---



\## Research Question



The demonstration explores the following general question:



> How can social-media text, economic indicators, and topic relationships

> be combined to study patterns in online social discourse?



The synthetic dataset contains simulated social-media posts associated

with economic topics and country-level economic indicators.



\---



\## Dataset



The dataset contains 1,200 synthetic social-media observations.



Variables include:



\- Country

\- Date

\- Platform

\- Topic

\- Text

\- Inflation rate

\- Unemployment rate

\- Policy rate

\- Sentiment score

\- Sentiment label

\- Engagement



The dataset is synthetic and is included solely for methodological and

software demonstration purposes.



No real individuals or real personal data are represented.



\---



\## Project Structure



```text

Computational\_Social\_Science\_Dummy\_Project/

│

├── data/

│   └── synthetic\_social\_posts.csv

│

├── src/

│   ├── data\_processing.py

│   ├── text\_model.py

│   ├── regression.py

│   └── network\_analysis.py

│

├── results/

│   ├── text\_model\_metrics\_v2.csv

│   ├── social\_science\_regression\_v2.csv

│   └── topic\_network\_v2.png

│

├── tests/

│   └── test\_pipeline.py

│

├── run\_pipeline.py

├── requirements.txt

├── README.md

├── Recruiter\_Project\_Brief.txt

└── .gitignore

