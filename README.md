# _Snatch_ Tile Detection

## Requirements

- [uv](https://docs.astral.sh/uv/getting-started/installation/)

## Installation

1. clone this repo
2. run `uv sync`

## Usage

```
# see help
uv run ./app.py --help

# process an image "images/i1.png"
uv run ./app.py ./images/i1.png

# process all images
uv run ./app.py $(echo images/*)
```
