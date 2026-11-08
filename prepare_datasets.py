import hydra
from omegaconf import DictConfig

from src.utils.data import prepare_dataset


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    prepare_dataset(**cfg.dataset, **cfg.split)


if __name__ == "__main__":
    main()