# pointops

CUDA point-cloud operators from [Pointcept](https://github.com/Pointcept/Pointcept), as shipped with
[ReSplat](https://github.com/cvg/resplat) (`src/model/encoder/pointops`, MIT licence, see `LICENSE`).
DriveWild3R uses its k-nearest-neighbour query in the refiner.

```bash
cd third_party/pointops
python setup.py install
```

Needs a CUDA toolkit (`CUDA_HOME`) matching your PyTorch build and `setuptools`.
