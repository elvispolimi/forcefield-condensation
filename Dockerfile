FROM mambaorg/micromamba:1.5.1
LABEL authors="zhang"

WORKDIR /workspace

COPY environment.yml .


RUN micromamba create -y -n forcefield_condensation -f environment.yml && \
    micromamba run -n forcefield_condensation python --version && \
    micromamba clean --all --yes

ENV MAMBA_DOCKERFILE_ACTIVATE=1
ENV CONDA_DEFAULT_ENV=forcefield_condensation

CMD ["/bin/bash"]