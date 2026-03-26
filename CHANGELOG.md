# CHANGELOG

<!-- version list -->

## v0.5.2 (2026-03-26)

### Bug Fixes

- Read-attrs for Mikeio ([#183](https://github.com/DHI/blue_ml/pull/183),
  [`af64dcf`](https://github.com/DHI/blue_ml/commit/af64dcff37c83b1e5d6f20b9ab87dfad0bec0304))


## v0.5.1 (2026-03-26)

### Bug Fixes

- Functional LSTM ([#178](https://github.com/DHI/blue_ml/pull/178),
  [`befcd4d`](https://github.com/DHI/blue_ml/commit/befcd4deaa9bfbbc74825f28bdf94c6f5cf66a27))


## v0.5.0 (2026-03-23)

### Features

- BlueDense improvements and fixes ([#166](https://github.com/DHI/blue_ml/pull/166),
  [`180e93f`](https://github.com/DHI/blue_ml/commit/180e93fa1746e7b88342dc95ed8101072bc5ac59))


## v0.4.0 (2026-03-18)

### Features

- Dummy Timeseries ([#167](https://github.com/DHI/blue_ml/pull/167),
  [`0e812e8`](https://github.com/DHI/blue_ml/commit/0e812e8e9616814ae8628097c2f87198ffc48661))


## v0.3.0 (2026-03-17)

### Features

- Remove bool-spec for source seperator ([#165](https://github.com/DHI/blue_ml/pull/165),
  [`ee56fef`](https://github.com/DHI/blue_ml/commit/ee56fef6a210c34602cf8624aa45110696126b56))


## v0.2.8 (2026-01-06)

### Testing

- Performance improvements and reformatting to follow timeseries folder structure
  ([#160](https://github.com/DHI/blue_ml/pull/160),
  [`0406ee6`](https://github.com/DHI/blue_ml/commit/0406ee6e46b5b63b1f20e6ef190883b8a245bf3b))


## v0.2.7 (2026-01-06)

### Bug Fixes

- **splitter**: Consolidating "train_val_test_split" and "train_test_split" and adding extra
  documentation ([#158](https://github.com/DHI/blue_ml/pull/158),
  [`cb2238c`](https://github.com/DHI/blue_ml/commit/cb2238c48584f15d3fd922f6f815f56c992bd840))


## v0.2.6 (2025-12-17)

### Chores

- **ci**: Removing bumpversion and devcontainer since we weren't using them
  ([#157](https://github.com/DHI/blue_ml/pull/157),
  [`2ee000a`](https://github.com/DHI/blue_ml/commit/2ee000a9b336948ba2fc8debef19f907c54eb26d))


## v0.2.5 (2025-12-17)

### Continuous Integration

- Add cache to continuous integration workflow to speed up ci workflow in PR
  ([#156](https://github.com/DHI/blue_ml/pull/156),
  [`2d9a86a`](https://github.com/DHI/blue_ml/commit/2d9a86a4582bf09e7afc6f9a3359383cc71f74f5))


## v0.2.4 (2025-12-17)

### Chores

- **ci**: Adding PR template ([#152](https://github.com/DHI/blue_ml/pull/152),
  [`485443d`](https://github.com/DHI/blue_ml/commit/485443d541b633a5432cc18bcf664f399538d8ce))


## v0.2.3 (2025-12-15)

### Bug Fixes

- Xarray join/merge error fix ([#139](https://github.com/DHI/blue_ml/pull/139),
  [`1baa73b`](https://github.com/DHI/blue_ml/commit/1baa73b54f82597a18d00a4e079465333705a2da))


## v0.2.2 (2025-12-15)

### Performance Improvements

- Performance degradation tests ([#140](https://github.com/DHI/blue_ml/pull/140),
  [`997e270`](https://github.com/DHI/blue_ml/commit/997e270d4e1c9f8b96b0c5d3210c3b91cc226675))


## v0.2.1 (2025-12-15)

### Bug Fixes

- Implement empty timeseries fix ([#136](https://github.com/DHI/blue_ml/pull/136),
  [`52a174c`](https://github.com/DHI/blue_ml/commit/52a174cf83c6d7e9c0ff1816a0c90b5d116e3e06))


## v0.2.0 (2025-12-15)

### Chores

- **ci**: Final semantic release fix [skip ci]
  ([`0549725`](https://github.com/DHI/blue_ml/commit/0549725080b6f85138a8099e43c0ea65029922a1))

### Features

- Add support for TimeseriesData as feature/target for TimeseriesFactory
  ([#134](https://github.com/DHI/blue_ml/pull/134),
  [`d6367f7`](https://github.com/DHI/blue_ml/commit/d6367f79f57fbbf6d7e11913155e082968264730))


## v0.1.12 (2025-12-12)

### Bug Fixes

- Time alignment issue - Adding warning to inform user
  ([#132](https://github.com/DHI/blue_ml/pull/132),
  [`cc14a8c`](https://github.com/DHI/blue_ml/commit/cc14a8c5b7ee5536b59f076605e60ff97b31feb0))

### Continuous Integration

- Use gh cli to create GitHub release
  ([`d07820a`](https://github.com/DHI/blue_ml/commit/d07820a5ebd2c3fce07d16cdebc0eea7731c1815))


## v0.1.11 (2025-12-12)

### Chores

- **release**: 1.0.0 [skip ci]
  ([`fecc181`](https://github.com/DHI/blue_ml/commit/fecc181a21397f9cd1a789bb7f56ade94e529289))

### Continuous Integration

- Adding new semantic release workflow ([#135](https://github.com/DHI/blue_ml/pull/135),
  [`890d2a9`](https://github.com/DHI/blue_ml/commit/890d2a9225bdbd47403d7258a6594e7c4717abfe))

- Another ci update ([#148](https://github.com/DHI/blue_ml/pull/148),
  [`420fe4e`](https://github.com/DHI/blue_ml/commit/420fe4ed1e6eee8e42736c1b554081f1c1e64845))

- Another test getting the workflow to run ([#144](https://github.com/DHI/blue_ml/pull/144),
  [`0e6447f`](https://github.com/DHI/blue_ml/commit/0e6447f667a46d5dbb2262e484b9437eb2434f5d))

- Another test to get automated releasing ([#147](https://github.com/DHI/blue_ml/pull/147),
  [`50f8ff0`](https://github.com/DHI/blue_ml/commit/50f8ff02419f9c26a079b9c72e39fc5d583deb14))

- Change workflow to ssh use ([#146](https://github.com/DHI/blue_ml/pull/146),
  [`fad86cd`](https://github.com/DHI/blue_ml/commit/fad86cd7a4ca4dd25a58120b1fbf73787d9f5182))

- Final changes to the continuous integration and deployment workflow
  ([#143](https://github.com/DHI/blue_ml/pull/143),
  [`ed985b3`](https://github.com/DHI/blue_ml/commit/ed985b3627479740b4f1c75cdb9ea09612bd6ecb))

- Fix continuous integration and release workflow ([#142](https://github.com/DHI/blue_ml/pull/142),
  [`c7b79b2`](https://github.com/DHI/blue_ml/commit/c7b79b291d138586cd6455ec2c3dd25e71377cb6))

- Fix semantic-release config and add debug output
  ([`f5b1ce6`](https://github.com/DHI/blue_ml/commit/f5b1ce6d67a679080d2e00f085839e7db09cd691))

- Force ssh instead of https
  ([`f4a54b6`](https://github.com/DHI/blue_ml/commit/f4a54b66af0ba07f4a046857ced6565f9eed0ef4))

- Force SSH URL in semantic-release remote config
  ([`e644176`](https://github.com/DHI/blue_ml/commit/e6441765a25b7bed7610177e4415f8e140244e8f))

- Implement new CI workflow ([#141](https://github.com/DHI/blue_ml/pull/141),
  [`6dc8d42`](https://github.com/DHI/blue_ml/commit/6dc8d42fca5ef0ccd16dcc91fbeb9e1e10ca140f))

- Improve semantic release workflow ([#151](https://github.com/DHI/blue_ml/pull/151),
  [`fb6bb57`](https://github.com/DHI/blue_ml/commit/fb6bb5762a613ce6e0483c0b5364759ba0ddf6c9))

- Patch release setup one more time ([#150](https://github.com/DHI/blue_ml/pull/150),
  [`2696a00`](https://github.com/DHI/blue_ml/commit/2696a003a70db34760139bd9c4d22345d82ec651))

- Use manual git push for deploy key bypass
  ([`b4d29ef`](https://github.com/DHI/blue_ml/commit/b4d29efc3a2e3add28930ed8d1cfaca952a8a05d))


## v1.0.0 (2025-12-10)


## v0.1.10 (2025-12-09)


## v0.1.9 (2025-11-10)


## v0.1.8 (2025-11-10)


## v0.1.7 (2025-11-10)


## v0.1.6 (2025-10-28)


## v0.1.5 (2025-10-28)


## v0.1.4 (2025-10-25)


## v0.1.3 (2025-10-24)


## v0.1.2 (2025-10-23)

### Refactoring

- Update patch release workflow to trigger on workflow_run completion
  ([`d882ff6`](https://github.com/DHI/blue_ml/commit/d882ff6075cd897cbf17fa5723ee3adc0fa26cf1))


## v0.1.1 (2025-10-23)


## v0.1.0 (2025-08-22)


## v0.0.1 (2025-01-14)

- Initial Release
