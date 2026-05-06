# Fair Entity Matching using Entropy-Regularized Fairness Constraints

<div align="center">

# FairEM

### Fairness-Aware Entity Matching with Entropy Regularization

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![Research](https://img.shields.io/badge/Research-Fairness-purple.svg)
![Status](https://img.shields.io/badge/Status-Active-success.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

</div>

---

# Table of Contents

- [Overview](#overview)
- [Motivation](#motivation)
- [Research Contributions](#research-contributions)
- [Architecture](#architecture)
- [Problem Formulation](#problem-formulation)
- [Entropy-Regularized Fairness](#entropy-regularized-fairness)
- [Fairness Metrics](#fairness-metrics)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Dataset Format](#dataset-format)
- [Supported Datasets](#supported-datasets)
- [Training](#training)
- [Evaluation](#evaluation)
- [Experiments](#experiments)
- [Visualization](#visualization)
- [Results](#results)
- [Ablation Studies](#ablation-studies)
- [Applications](#applications)
- [Future Work](#future-work)
- [Citation](#citation)
- [Contributing](#contributing)
- [License](#license)

---

# Overview

FairEM is a fairness-aware entity matching framework that integrates entropy-regularized fairness constraints into modern entity resolution systems.

Traditional Entity Matching (EM) systems focus primarily on optimizing similarity and predictive performance. However, such systems often introduce unintended demographic and representation biases during the matching process.

This repository introduces a novel entropy-aware fairness optimization framework that simultaneously optimizes:

- Matching accuracy
- Group fairness
- Representation diversity
- Prediction calibration
- Distributional balance

The framework is designed for scalable and fairness-aware entity resolution in:

- Knowledge Graphs
- Healthcare Systems
- Financial Systems
- Educational Platforms
- E-commerce Matching
- Scientific Author Matching
- Cross-domain Record Linkage

---

# Motivation

Entity Matching (EM), also known as Record Linkage or Deduplication, is a core problem in data integration systems.

Given two records:

```text
Record A:
"John Smith, MIT, AI Research"

Record B:
"J. Smith, Massachusetts Institute of Technology"
