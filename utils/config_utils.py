""" Configuration utility functions """
from typing import Any, Dict, Union
import os
import yaml
from omegaconf import OmegaConf, DictConfig


class AttributeDict(object):
    """
    A class to convert a nested Dictionary into an object with key-values
    accessibly using attribute notation (AttributeDict.attribute) instead of
    key notation (Dict["key"]). This class recursively sets Dicts to objects,
    allowing you to recurse down nested dicts (like: AttributeDict.attr.attr)
    """

    def __init__(self, **entries: dict) -> None:
        self.add_entries(**entries)

    def add_entries(self, **entries: dict) -> None:
        for key, value in entries.items():
            if isinstance(value, dict):
                self.__dict__[key] = AttributeDict(**value)
            else:
                self.__dict__[key] = value

    def __repr__(self) -> str:
        return yaml.dump(
            self.__dict__, sort_keys=False, default_flow_style=False
        )

    def __getitem__(self, key: str) -> Any:
        """
        Provides dict-style access to attributes
        """
        return getattr(self, key)

    def get(self, item: str, dft: Any = None) -> Any:
        if item in self.__dict__:
            return self[item]
        else:
            return dft

    def update(self, new_entries: dict) -> None:
        self.add_entries(**new_entries)

    def to_dict(self) -> dict:
        out_dict = {}
        for key, value in self.__dict__.items():
            if isinstance(value, AttributeDict):
                value = value.to_dict()
            out_dict[key] = value
        return out_dict


def load_config(filepath: str) -> Dict:
    """Read config file.

    The config file can be in yaml, json or toml.
    toml is recommended for readability.
    """
    ext = os.path.splitext(filepath)[1]
    if ext == ".yaml":
        import yaml

        config_dict = yaml.load(
            open(filepath, "r").read(),
            Loader=yaml.Loader,
        )
    elif ext == ".toml":
        import toml

        config_dict = toml.load(filepath)
    elif ext == ".json":
        import json

        config_dict = json.load(open(filepath, "r"))
    else:
        raise NotImplementedError(f"Config extention {ext} not supported")
    assert isinstance(config_dict, dict)
    return config_dict


def parse_configurations(
    config_file: str, attribute_dict: bool = True
) -> Union[dict, AttributeDict]:
    """Yaml configuration parser
    Args:
        config_file: string, path to the configuration file
        attribute_dict: if Faluse, return plain dict object
    """
    if ".yaml" not in config_file:
        config_file = config_file + ".yaml"
    if not os.path.isfile(config_file):
        raise Exception(
            f"//E: job configuraiton YAML {config_file} do NOT exist!"
        )
    job = {}
    with open(config_file) as f:
        cfgs = yaml.load_all(f, Loader=yaml.FullLoader)
        for c in cfgs:
            if c:
                job.update(c)
    if attribute_dict:
        return AttributeDict(**job)
    else:
        return job


def check_yaml(yaml_file: str) -> str:
    if ".yaml" not in yaml_file:
        yaml_file = yaml_file + ".yaml"
    if not os.path.isfile(yaml_file):
        raise Exception(f"//E: Configuraiton YAML {yaml_file} do NOT exist!")
    return yaml_file


def load_nested_config(
    name: str, conf: Dict, config_root: str = "configs"
) -> Dict:
    entryconf = {name: {"_nested_entries": True}}
    for _sk, _sv in conf.items():
        if _sk == "group_params":
            entryconf[name].update(_sv)
        if _sk == "entries":
            entryconf[name]["entries"] = {}
            for _ssk, _ssv in _sv.items():
                subconf = {_ssk: {}}
                if not isinstance(_ssv, dict):
                    raise ValueError("//E: expect fields in Dict!")
                for _tk, _tv in _ssv.items():
                    extcfg = check_yaml(os.path.join(config_root, _tk, _tv))
                    with open(extcfg) as f:
                        subconf[_ssk].update(yaml.safe_load(f))
                entryconf[name]["entries"].update(subconf)
    return entryconf


def parse_experiment_config(
    config_file: str,
    config_root: str = "configs",
    config_topic: str = "experiments",
    attribute_dict: bool = True,
    output_yaml: str = "",
) -> Union[dict, AttributeDict, DictConfig]:
    """Yaml configuration parser for nested experiments

    Args:
        config_root: path to configurations directory root
        config_file: string, path to the configuration file
        config_topic: configuration topi, default to experiments
        attribute_dict: if Faluse, return plain dict object
    """

    ### load configuration yaml
    config_file = os.path.join(config_root, config_topic, config_file)
    config_file = check_yaml(config_file)
    job = {}
    with open(config_file) as f:
        _cfgs = yaml.load_all(f, Loader=yaml.FullLoader)
        for c in _cfgs:
            if c:
                job.update(c)

    ### filling in experiment configuration extensions
    extensions = job.pop("experiment", {})
    if extensions:
        for ek, ev in extensions.items():
            if ev is None:
                continue
            if isinstance(ev, str):
                extcfg = check_yaml(os.path.join(config_root, ek, ev))
                with open(extcfg) as f:
                    job.update(yaml.safe_load(f))
            elif isinstance(ev, dict):
                nested_entry_flag = ev.pop("_nested_entries", False)
                if nested_entry_flag:
                    job.update(load_nested_config(ek, ev, config_root))
                else:
                    # TODO: reserved for future list type of entires
                    raise NotImplementedError("//E: expect key-value entries")
            else:
                raise ValueError("//E: Undefined configuration setup!")

    ### apply modifications
    modifications = job.pop("modify", None)
    if modifications is not None:
        for mk, mv in modifications.items():
            mk = "".join([f"['{it}']" for it in mk.split(".")])
            exec(f"job{mk} = {mv}")

    ### output
    if output_yaml:
        with open(output_yaml, "w") as outfile:
            yaml.dump(job, outfile, default_flow_style=False, sort_keys=True)

    if attribute_dict:
        # return AttributeDict(**job)
        return OmegaConf.create(job)
    else:
        return job
