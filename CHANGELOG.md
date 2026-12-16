# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.0] - 2026-12-16

### Changed

- Expose `nprobe` as an integer value for the search POST
to control the depth of FAISS searches

## [0.3.3] - 2026-12-09

### Fixed

- Remove `kernels` via pip in Dockerfile to avoid `huggingface-hub` error
- Edit `argparse` descriptions for adding

### Changed

- improved handling of concurrent thread pools with `train` and `add`

## [0.3.2] - 2026-11-11

### Changed

- Fix `pyarrow` version to be compatible with 
`Uni2-h` numpy requirements when using `Prism2`

## [0.3.1] - 2026-09-28

### Changed

- Move embedding to device casting for GPU inside `asyncio.Lock()`
- Put tile processing on `asyncio` async threading
- Ensure L2 normalization match for embedding addition
- Use LRU caching for batch caching (`Virchow2` and `UNI2`)

## [0.3.0] - 2026-08-24

### Added

- **Draft/Experimental**: Add `chat` endpoint for `Prism2` dialogue 
(only available on GPU): yes/no + open response (both `UNI2` and `Prism2` on GPU)
- Ability to include or exclude projects or tissue from TCGA indexing #4

### Changed

- Make CLI index and metadata optional for `serve`: if not specified, 
`Prism2` is available (only on CUDA) and the `UNI2` model is not loaded
- model inference modes use asyncio locking
- FAISS metadata to `polars` operations

## [0.2.0] - 2026-08-05

### Added

- Support PNG encoding for patch in POST search
- slide and patch parameters for `train` and `add` can accept `None` to use the entire dataset
- LICENSE (MIT)

### Changed

- thread pooling now returns file paths instead of arrays, slide processing handled after result
- Adding writes parquet metadata in per-slide chunks

### Fixed

- Incorrect mapping of BRCA study codes to disease description

## [0.1.0] - 2026-07-17

- Initial dev release with CLI sub-parsers 
for `train`, `add`, and `serve`
