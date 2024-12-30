FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV http_proxy="http://logo:mihomo@10.26.1.22:7895"
ENV https_proxy="http://logo:mihomo@10.26.1.22:7895"
ENV ftp_proxy="http://logo:mihomo@10.26.1.22:7895"

RUN apt-get update && apt-get install -y wget && rm -rf /var/lib/apt/lists/*
RUN wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda.sh && \
    bash ~/miniconda.sh -b -p /opt/conda && \
    rm ~/miniconda.sh
ENV PATH /opt/conda/bin:$PATH

WORKDIR /sldmcmc
RUN mkdir -p /DISCS-DATA
RUN mkdir -p /results

COPY environment.yml .
RUN conda env create -f environment.yml

SHELL ["conda", "run", "-n", "sldmcmc", "/bin/bash", "-c"]
CMD ["conda", "run", "-n", "sldmcmc", "python"]

RUN echo "conda activate sldmcmc" >> ~/.bashrc

ENV LANG=C.UTF-8 LC_ALL=C.UTF-8

ENV NVIDIA_VISIBLE_DEVICES all
ENV NVIDIA_DRIVER_CAPABILITIES compute,utility

ENV CUDA_VERSION=12.2.0
ENV CUDNN_VERSION=8


# docker build -t sldmcmc .

# docker run --gpus all -e CUDA_VISIBLE_DEVICES=2,3 -it -v $(pwd):/sldmcmc -v $(pwd)/DISCS-DATA:/DISCS-DATA -v $(pwd)/results:/results sldmcmc /bin/bash