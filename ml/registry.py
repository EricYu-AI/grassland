""" ML Object Registry """
from ml.registry_lib import Registry
from utils.logger import logger

from dataset.base_dataloader import IDataLoader

def _model_loader(r: Registry) -> None:
    try:
        import models as vmm

        r.add_from_module(vmm, prefix="vmm.")
    except ImportError as ex:
        logger.warning("ML model not loading correctly!")
        raise ex


MODELS = Registry("model")  # default config name_key = "model"
MODELS.late_add(_model_loader)


LOADERS = Registry("loader")  # default config name_key = "loader"
LOADERS.add(IDataLoader)


__all__ = ["MODELS", "LOADERS"]
