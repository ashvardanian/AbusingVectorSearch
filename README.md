# Abusing Vector Search

This repo contains the code for the ["Abusing Vector Search for Texts, Maps, and Chess ♟️" article](https://ashvardanian.com/posts/abusing-vector-search/).

- `photo-maps/gis.py` - working with Geo-Spatial data using HNSW and Haversine distance.
- `stocks-covariance/stocks.py` - covariance analysis for stocks using HNSW, checked against an exact scan with NumKong.
- `text-quotes/tokens.py` - finding misremembered quotes by MinHashes of StringZilla substrings or BERT tokens, with a JIT-compiled metric, but without the model :)

Each folder is its own project, so run a script from inside it, like `cd stocks-covariance && uv run stocks.py`.
