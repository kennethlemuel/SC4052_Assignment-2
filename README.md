# PageRank Assignment Project

## Project Overview

This project is for **Question 6**, Assignment 2 on **PageRank**.

The main goal is to study how PageRank works on web graphs when a random surfer:

- follows hyperlinks with probability `1 - p`
- teleports to a random page with probability `p`

The project covers four main tasks:

1. derive the PageRank formula in analytical closed form
2. implement PageRank numerically using custom code
3. study how the ranking changes when `p` changes
4. evaluate the method on a large web dataset

It also includes one more-challenging extension:

- **AI crawler prioritization**
- use PageRank to decide which URLs a GPTBot-like crawler should crawl first
- improve the prioritization with a simple quality and crawl-permission heuristic

## Key Notation

This project uses:

- `p` = teleport probability
- `alpha = 1 - p` = hyperlink-following probability

The PageRank vector `r` is defined as:

```text
r = (1 - p) S r + p v
```

where:

- `S` is the column-stochastic hyperlink transition matrix
- `v` is the teleport vector, taken to be uniform

So the analytical form is:

```text
(I - (1 - p) S) r = p v
r = p (I - (1 - p) S)^(-1) v
```

Dangling nodes are handled by treating them as linking uniformly to all nodes.

## Project Structure

```text
project_root/
  README.md
  requirements.txt
  .gitignore
  src/
    pagerank/
      __init__.py
      io_utils.py
      graph_builder.py
      pagerank_iterative.py
      pagerank_closed_form.py
      pagerank_analysis.py
      crawler_priority.py
      visualization.py
      utils.py
  scripts/
      run_toy_examples.py
      run_dataset_experiments.py
      run_p_sweep.py
      run_crawler_demo.py
  tests/
      test_small_graphs.py
      test_dangling_nodes.py
      test_closed_form_vs_iterative.py
  data/
  outputs/
      figures/
      tables/
      json/
```

## File-Depth Overview

### Root files

- `README.md`
  - explains what the assignment project does, how to set it up, and which datasets are used
- `requirements.txt`
  - lists the Python packages required to run the code
- `.gitignore`
  - excludes local caches, datasets, and generated outputs from Git

### Source code: `src/pagerank/`

- `__init__.py`
  - exposes the main package functions and classes
- `io_utils.py`
  - loads edge-list datasets and saves CSV/JSON outputs
- `graph_builder.py`
  - builds sparse graph structures, handles node indexing, and defines toy graphs
- `pagerank_iterative.py`
  - implements custom sparse power-iteration PageRank
- `pagerank_closed_form.py`
  - computes PageRank using the analytical linear-system form
- `pagerank_analysis.py`
  - compares solvers, runs `p` sweeps, and computes rank-stability metrics
- `crawler_priority.py`
  - implements the AI crawler prioritization extension
- `visualization.py`
  - generates convergence plots, `p`-sweep plots, top-node charts, and runtime charts
- `utils.py`
  - shared helpers for normalization, outputs, top-k tables, and result containers

### Scripts: `scripts/`

- `run_toy_examples.py`
  - runs toy-graph experiments to show how PageRank changes with `p`
- `run_dataset_experiments.py`
  - runs large-scale experiments on datasets such as `web-Google_10k.txt`
- `run_p_sweep.py`
  - runs a standalone `p`-sensitivity analysis on a toy graph or dataset
- `run_crawler_demo.py`
  - runs the AI crawler prioritization demo

### Tests: `tests/`

- `test_small_graphs.py`
  - checks that PageRank is a valid probability distribution and respects graph symmetry
- `test_dangling_nodes.py`
  - checks dangling-node handling and high-`p` behavior
- `test_closed_form_vs_iterative.py`
  - checks that iterative and closed-form solutions match on small graphs

### Data and outputs

- `data/`
  - place datasets here
- `outputs/figures/`
  - generated plots
- `outputs/tables/`
  - generated CSV tables
- `outputs/json/`
  - generated JSON summaries

## Setup

Python 3.11+ is recommended, but the project also runs on the current local Python setup used during development.

Install dependencies:

```bash
cd "/Users/kennethlemuel/Documents/SC4052 - Assignment 2"
python3 -m pip install -r requirements.txt
```

## Datasets Used

### 1. `web-Google_10k.txt`

This is the 10,000-node subset used for the main assignment experiments.

- local dataset location:
  - `data/web-Google_10k.txt`
- original local zip:
  - `/Users/kennethlemuel/Downloads/web-Google_10k.zip`
- teaching/assignment context link:
  - [https://hunglvosu.github.io/posts/2020/07/PA3/](https://hunglvosu.github.io/posts/2020/07/PA3/)

To extract it into the project:

```bash
unzip -o "/Users/kennethlemuel/Downloads/web-Google_10k.zip" -d data
```

### 2. `web-Google.txt`

This is the official full Google web graph dataset from SNAP.

- dataset page:
  - [https://snap.stanford.edu/data/web-Google.html](https://snap.stanford.edu/data/web-Google.html)
- direct download:
  - [https://snap.stanford.edu/data/web-Google.txt.gz](https://snap.stanford.edu/data/web-Google.txt.gz)

This full dataset is optional for the current workflow, but it is the official source dataset behind the smaller 10k-style experiments.

## How To Run

### 1. Run the toy graph experiments

```bash
python3 scripts/run_toy_examples.py
```

This generates:

- toy graph convergence plots
- `p`-sweep plots
- rank-stability tables
- solver-comparison tables

### 2. Run the 10k dataset experiment

```bash
python3 scripts/run_dataset_experiments.py --datasets data/web-Google_10k.txt
```

This generates:

- top-20 PageRank results
- runtime and convergence information
- iterative vs linear-system comparison
- `p`-sweep outputs for the large dataset

### 3. Run the crawler extension

```bash
python3 scripts/run_crawler_demo.py
```

This generates:

- prioritized crawl targets
- PageRank-based authority scores
- heuristic-based crawl priority scores

### 4. Run the tests

```bash
python3 -m pytest
```

## Outputs

Generated files are written to:

- `outputs/figures/`
- `outputs/tables/`
- `outputs/json/`

These outputs are meant to support the later report by providing:

- figures for PageRank sensitivity
- tables for top-ranked nodes
- numerical-vs-analytical comparisons
- crawler prioritization evidence

