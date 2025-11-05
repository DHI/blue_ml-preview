<img src="docs\images\logo.svg" width="450">

# BlueML: machine learning for metocean models

 ![Python version](https://img.shields.io/pypi/pyversions/blue_ml.svg)
 [![Continuous Integration](https://github.com/DHI/blue_ml/actions/workflows/code_integration.yml/badge.svg)](https://github.com/DHI/blue_ml/actions/workflows/code_integration.yml)
[![PyPI version](https://badge.fury.io/py/blue_ml.svg)](https://badge.fury.io/py/blue_ml)
![OS](https://img.shields.io/badge/OS-Windows%20%7C%20Linux-blue)
![Downloads](https://img.shields.io/pypi/dm/blue_ml)

The library for finetuning your metocean model results to real world observations. 

## Overview

`blue_ml` is a Python library designed to simplify time series prediction tasks. It provides a comprehensive toolkit for data processing, machine learning model development, and time series analysis.

## Installation

### For Users

```bash
pip install blue_ml
```

### For Development

To set up the development environment:

```bash
git clone https://github.com/DHI/blue_ml.git
cd blue_ml
make dev-install
```

This will install the package in editable mode with all development dependencies including testing, linting, and notebook tools.

## Getting Started

- [Notebooks](./notebooks/README.md) - Interactive examples and tutorials
- [API Documentation](./docs/) - Detailed API reference []TODO

## Development

### Quick Setup

1. **Clone and install:**
   ```bash
   git clone https://github.com/DHI/blue_ml.git
   cd blue_ml
   make dev-install
   ```

2. **Before submitting a PR:**
   ```bash
   make check  # Runs lint, typecheck, test, doctest
   ```

### Essential Commands

- `make format` - Format code
- `make test` - Run tests
- `make coverage` - Test coverage report
- `make clean` - Clean build artifacts

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Support

For questions, issues, or contributions, please visit our [GitHub repository](https://github.com/DHI/blue_ml) or open an issue.  