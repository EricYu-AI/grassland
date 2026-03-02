from ml.registry_lib import Registry
from .reader.semseg_deepscene import SemsegDeepScene
from .reader.semseg_outdoor import SemsegOutDoor
from .reader.semseg_airlab import SemsegAirLab
from .reader.semseg_rellis import SemsegRELLIS
from .reader.semseg_rugd import SemsegRUGD
from .input_proc import AUGTRANSFORMS, AttributeDict


READERS = Registry("reader")  # default config name_key = "transform"
READERS.add(
    SemsegDeepScene,
    SemsegOutDoor,
    SemsegAirLab,
    SemsegRELLIS,
    SemsegRUGD,
)


__all__ = [
    "SemsegDeepScene",
    "SemsegOutDoor",
    "SemsegAirLab",
    "SemsegRELLIS",
    "SemsegRUGD",
    "READERS",
    "AUGTRANSFORMS",
    "AttributeDict",
]
