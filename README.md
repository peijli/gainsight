# GainSight: Profile-Guided Design for Heterogeneous On-Chip Memories in Next-Generation AI Accelerators

> Original author: Peijing Li, peli@stanford.edu

<div align="center">
<img src="logo.png" alt="GainSight Logo" width="30%">
</div>

This repository contains the source code for the Gainsight project, which aims to profile memory access patterns in machine learning workloads to align program behavior with the characteristics of gain cell memories and other forms of emerging on-chip memory.

<!-- Include logo.png for left 20% of page width and org.png for right 75% of page width -->
<div align="center">
<img src="org.png" alt="Stanford University Logo" width="75%">
</div>

## Quick Start

### Running with Docker

Docker is the preferred method of running this project.
Pull and run the Docker image using the following commands.
You can find more information about the Docker image in the [Container Registry](https://code.stanford.edu/tambe-lab/gainsight/container_registry/481).

```bash
docker pull scr.svc.stanford.edu/tambe-lab/gainsight:latest
docker run --gpus all -it --rm scr.svc.stanford.edu/tambe-lab/gainsight:latest
```

You can then run a sample CUDA program using the GPU simulator backend by running the following command within the Docker container:

```bash
cd /gainsight && conda activate gainsight
bash scripts/pipe_cleaner.sh
```

After the script finishes, you can view the output in the `logs/render` directory.
You can refer to [the data format wiki page](https://code.stanford.edu/tambe-lab/gainsight/-/wikis/home/Data-Formats) for more information about what each of the output files means.

For more information about initializing and running the project, refer to the [installation guide](https://code.stanford.edu/tambe-lab/gainsight/-/wikis/home/Installation).

### Clone the Repository

Please following the following steps to clone the repository and its submodules if you want to build the project from source or contribute to the project.

> [!warning]
> As of [release v1.0.0-alpha](https://code.stanford.edu/tambe-lab/gainsight/-/releases/v1.0.0-alpha), the source code for the following submodules are not yet publicly available through Git due to technical issues:
> 
> - `backend/scalesim`
> - `lib/nvbit_release`
> - `lib/pybind11`
> - `workloads/polybenchGpu`
> 
> Thus running `git submodule update --init --recursive` will not work for these submodules.
> Please refer to the latest distribution of [Docker image](https://code.stanford.edu/tambe-lab/gainsight/container_registry/481) for the complete source code.

It is essential to clone this repository with the `--recursive` flag to ensure that all submodules are cloned as well. If you have already cloned the repository without the `--recursive` flag, you can run the following command to clone the submodules:

```bash
git clone --recursive git@code.stanford.edu:tambe-lab/gainsight.git
git submodule update --init --recursive backend/accel-sim docs
```


## Wiki and Publication

**More detailed information about the implementation and usage of this project can be found in the [wiki](https://code.stanford.edu/tambe-lab/gainsight/-/wikis/home).**

For more information about technical details and experimental results, please refer to the publication located at <https://arxiv.org/abs/2504.14866>.
In order to cite this work, please use the following BibTeX entry:

```bibtex
@misc{gainsight,
    title={GainSight: Application-Guided Profiling for Composing Heterogeneous On-Chip Memories in AI Hardware Accelerators}, 
    author={Peijing Li and Matthew Hung and Yiming Tan and Konstantin Hoßfeld and Jake Cheng Jiajun and Shuhan Liu and Lixian Yan and Xinxin Wang and H. -S. Philip Wong and Thierry Tambe},
    year={2025},
    eprint={2504.14866},
    archivePrefix={arXiv},
    primaryClass={cs.AR},
    url={https://doi.org/10.48550/arXiv.2504.14866}, 
}
```

### License

This project is licensed under the Apache License 2.0. See the [LICENSE](LICENSE) file for details.
