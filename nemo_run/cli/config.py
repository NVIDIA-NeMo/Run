# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib
import inspect
import json
import sys
import types
from pathlib import Path
from typing import Any, TextIO

import toml
import yaml
from fiddle._src import config as config_lib
from fiddle._src import partial as partial_lib

from nemo_run.cli._paths import split_config_path
from nemo_run.config import Config, Partial

_PRIMITIVE_TYPES = frozenset({str, int, float, bool, type(None)})
_CALLABLE_TYPES = (types.FunctionType, types.MethodType, types.BuiltinFunctionType)
_CSafeLoader: type[yaml.SafeLoader] = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def _buildable_to_dict(obj: Any, _seen: set[int] | None = None) -> Any:
    """Recursively convert a Fiddle Buildable graph into plain Python containers."""
    obj_type = type(obj)
    if obj_type in _PRIMITIVE_TYPES:
        return obj

    if isinstance(obj, (config_lib.Config, partial_lib.Partial)):
        obj_id = id(obj)
        if _seen is None:
            _seen = set()
        if obj_id in _seen:
            raise ValueError("Circular reference detected while serializing config.")
        _seen.add(obj_id)
        try:
            arguments = obj.__arguments__
            if "__fn_or_cls__" in arguments:
                raise ValueError(
                    "It is not supported to dump objects of functions/classes "
                    "that have a __fn_or_cls__ parameter."
                )
            result = {k: _buildable_to_dict(v, _seen) for k, v in arguments.items()}
            callable_obj = config_lib.get_callable(obj)
            result["_target_"] = (
                f"{inspect.getmodule(callable_obj).__name__}.{callable_obj.__qualname__}"  # type: ignore
            )
            if isinstance(obj, partial_lib.Partial):
                result["_partial_"] = True
            return result
        finally:
            _seen.remove(obj_id)

    if isinstance(obj, dict):
        obj_id = id(obj)
        if _seen is None:
            _seen = set()
        if obj_id in _seen:
            raise ValueError("Circular reference detected while serializing config.")
        _seen.add(obj_id)
        try:
            return {k: _buildable_to_dict(v, _seen) for k, v in obj.items()}
        finally:
            _seen.remove(obj_id)

    if isinstance(obj, (list, tuple)):
        obj_id = id(obj)
        if _seen is None:
            _seen = set()
        if obj_id in _seen:
            raise ValueError("Circular reference detected while serializing config.")
        _seen.add(obj_id)
        try:
            return [_buildable_to_dict(v, _seen) for v in obj]
        finally:
            _seen.remove(obj_id)

    if isinstance(obj, (_CALLABLE_TYPES, type)):
        return {
            "_target_": f"{inspect.getmodule(obj).__name__}.{obj.__qualname__}",  # type: ignore
            "_call_": False,
        }

    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(obj, torch_mod.dtype):
        return {"_target_": str(obj), "_call_": False}

    if obj_type in yaml.SafeDumper.yaml_representers:
        return yaml.safe_load(yaml.safe_dump(obj))

    return obj


def _dict_to_buildable(config_dict: Any) -> config_lib.Buildable:
    """Reconstruct a Config or Partial directly from a plain parsed dictionary."""
    if not isinstance(config_dict, dict) or "_target_" not in config_dict:
        raise ValueError("Missing '_target_' key in serialized config")

    from omegaconf import OmegaConf

    from nemo_run.cli.cli_parser import parse_cli_args
    from nemo_run.cli.lazy import dictconfig_to_dot_list

    remaining = dict(config_dict)
    target_path = remaining.pop("_target_")
    is_partial = remaining.pop("_partial_", False)

    module_name, func_name = target_path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    target = getattr(module, func_name)

    dot_list = dictconfig_to_dot_list(OmegaConf.create(remaining))
    args = [f"{name}{op}{value}" for name, op, value in dot_list]
    output_type = Partial if is_partial else Config
    return parse_cli_args(target, args, output_type=output_type)


def _get_yaml_dumper() -> type[yaml.SafeDumper]:
    base_dumper: type[yaml.SafeDumper] = getattr(yaml, "CSafeDumper", yaml.SafeDumper)

    class _NemoConfigDumper(base_dumper):  # type: ignore[valid-type, misc]
        pass

    def _config_representer(dumper, data):
        return dumper.represent_data(_buildable_to_dict(data))

    _NemoConfigDumper.add_representer(config_lib.Config, _config_representer)
    _NemoConfigDumper.add_representer(partial_lib.Partial, _config_representer)
    _NemoConfigDumper.add_representer(Config, _config_representer)
    _NemoConfigDumper.add_representer(Partial, _config_representer)
    return _NemoConfigDumper


_MODULE_YAML_DUMPER = _get_yaml_dumper()


def _yaml_safe_dump(data: Any, stream: TextIO | None = None, **kwargs: Any) -> Any:
    return yaml.dump(data, stream=stream, Dumper=_MODULE_YAML_DUMPER, **kwargs)


def _yaml_safe_load(stream: str | TextIO) -> Any:
    return yaml.load(stream, Loader=_CSafeLoader)


def _is_lazy_buildable(cfg: Any) -> bool:
    """Check whether *cfg* is a lazy wrapper without triggering Buildable.__getattr__."""
    return bool(getattr(type(cfg), "is_lazy", False)) or (
        isinstance(cfg, config_lib.Buildable) and bool(cfg.__arguments__.get("is_lazy", False))
    )


class ConfigSerializer:
    """Serializer that supports multiple formats (YAML, JSON, TOML) for Config objects.

    This class provides a unified interface for serializing and deserializing Buildable
    objects (Config/Partial) to and from YAML, JSON, and TOML directly without
    intermediate YAML round-trips.
    """

    def __init__(self):
        """Initialize the ConfigSerializer."""
        self._yaml_dumper = _MODULE_YAML_DUMPER

    def serialize_yaml(self, cfg: config_lib.Buildable, stream=None) -> str:
        """Serialize a Buildable to YAML format.

        Args:
            cfg: The Buildable object to serialize.
            stream: Optional stream to write to.

        Returns:
            YAML string representation of the Buildable.
        """
        if _is_lazy_buildable(cfg):
            cfg = cfg.resolve()

        return yaml.dump(cfg, stream=stream, Dumper=self._yaml_dumper)

    def dump_yaml(self, cfg: config_lib.Buildable, output_path: str | Path) -> None:
        """Serialize a Buildable to YAML and write it to a file.

        Args:
            cfg: The Buildable object to serialize.
            output_path: Path to the output file (str or Path).
        """
        Path(output_path).write_text(self.serialize_yaml(cfg))

    def deserialize_yaml(self, serialized: str) -> config_lib.Buildable:
        """Deserialize a YAML string into a Buildable object.

        Args:
            serialized: YAML string to deserialize.

        Returns:
            A Buildable object (Config or Partial).
        """
        return _dict_to_buildable(_yaml_safe_load(serialized))

    def serialize_json(self, cfg: config_lib.Buildable, stream=None) -> str:
        """Serialize a Buildable to JSON format.

        Args:
            cfg: The Buildable object to serialize.
            stream: Optional stream to write to.

        Returns:
            JSON string representation of the Buildable.
        """
        if _is_lazy_buildable(cfg):
            cfg = cfg.resolve()

        json_str = json.dumps(_buildable_to_dict(cfg), indent=2)
        if stream is not None:
            stream.write(json_str)
            return None  # type: ignore[return-value]
        return json_str

    def dump_json(self, cfg: config_lib.Buildable, output_path: str | Path) -> None:
        """Serialize a Buildable to JSON and write it to a file.

        Args:
            cfg: The Buildable object to serialize.
            output_path: Path to the output file (str or Path).
        """
        Path(output_path).write_text(self.serialize_json(cfg))

    def deserialize_json(self, serialized: str) -> config_lib.Buildable:
        """Deserialize a JSON string into a Buildable object.

        Args:
            serialized: JSON string to deserialize.

        Returns:
            A Buildable object (Config or Partial).
        """
        return _dict_to_buildable(json.loads(serialized))

    def serialize_toml(self, cfg: config_lib.Buildable, stream=None) -> str:
        """Serialize a Buildable to TOML format.

        Args:
            cfg: The Buildable object to serialize.
            stream: Optional stream to write to.

        Returns:
            TOML string representation of the Buildable.
        """
        if _is_lazy_buildable(cfg):
            cfg = cfg.resolve()

        toml_str = toml.dumps(_buildable_to_dict(cfg))
        if stream is not None:
            stream.write(toml_str)
            return None  # type: ignore[return-value]
        return toml_str

    def dump_toml(self, cfg: config_lib.Buildable, output_path: str | Path) -> None:
        """Serialize a Buildable to TOML and write it to a file.

        Args:
            cfg: The Buildable object to serialize.
            output_path: Path to the output file (str or Path).
        """
        Path(output_path).write_text(self.serialize_toml(cfg))

    def deserialize_toml(self, serialized: str) -> config_lib.Buildable:
        """Deserialize a TOML string into a Buildable object.

        Args:
            serialized: TOML string to deserialize.

        Returns:
            A Buildable object (Config or Partial).
        """
        return _dict_to_buildable(toml.loads(serialized))

    def load_yaml(self, input_path: str | Path) -> config_lib.Buildable:
        """Load a YAML file and deserialize it into a Buildable object.

        Args:
            input_path: Path to the YAML file (str or Path).

        Returns:
            A Buildable object (Config or Partial).
        """
        return self.deserialize_yaml(Path(input_path).read_text())

    def load_json(self, input_path: str | Path) -> config_lib.Buildable:
        """Load a JSON file and deserialize it into a Buildable object.

        Args:
            input_path: Path to the JSON file (str or Path).

        Returns:
            A Buildable object (Config or Partial).
        """
        return self.deserialize_json(Path(input_path).read_text())

    def load_toml(self, input_path: str | Path) -> config_lib.Buildable:
        """Load a TOML file and deserialize it into a Buildable object.

        Args:
            input_path: Path to the TOML file (str or Path).

        Returns:
            A Buildable object (Config or Partial).
        """
        return self.deserialize_toml(Path(input_path).read_text())

    def load(self, input_path: str | Path) -> config_lib.Buildable:
        """Load a file and deserialize it into a Buildable object based on file extension.

        Args:
            input_path: Path to the file (str or Path).

        Returns:
            A Buildable object (Config or Partial).

        Raises:
            ValueError: If the file extension is not supported.
        """
        path = Path(input_path)
        extension = path.suffix.lower()

        if extension in (".yaml", ".yml"):
            return self.load_yaml(path)
        elif extension == ".json":
            return self.load_json(path)
        elif extension == ".toml":
            return self.load_toml(path)
        else:
            raise ValueError(
                f"Unsupported file extension: {extension}. Supported extensions are: .yaml, .yml, .json, .toml"
            )

    def dump(self, cfg: config_lib.Buildable, output_path: str | Path) -> None:
        """Serialize a Buildable to a file based on the file extension.

        Args:
            cfg: The Buildable object to serialize.
            output_path: Path to the output file (str or Path).

        Raises:
            ValueError: If the file extension is not supported.
        """
        path = Path(output_path)
        extension = path.suffix.lower()

        if extension in (".yaml", ".yml"):
            self.dump_yaml(cfg, path)
        elif extension == ".json":
            self.dump_json(cfg, path)
        elif extension == ".toml":
            self.dump_toml(cfg, path)
        else:
            raise ValueError(
                f"Unsupported file extension: {extension}. Supported extensions are: .yaml, .yml, .json, .toml"
            )

    def load_dict(self, input_path: str | Path) -> dict:
        """Load a configuration file and return the raw dictionary data without resolving to a Buildable.

        Args:
            input_path: Path to the configuration file (str or Path).

        Returns:
            dict: The raw dictionary data from the configuration file.

        Raises:
            ValueError: If the file extension is not supported.
        """
        path = Path(input_path)
        extension = path.suffix.lower()

        if extension in (".yaml", ".yml"):
            with open(path) as f:
                return _yaml_safe_load(f)
        elif extension == ".json":
            with open(path) as f:
                return json.load(f)
        elif extension == ".toml":
            with open(path) as f:
                return toml.load(f)
        else:
            raise ValueError(
                f"Unsupported file extension: {extension}. Supported extensions are: .yaml, .yml, .json, .toml"
            )

    def dump_dict(
        self,
        data: dict,
        output_path: str | Path,
        format: str | None = None,
        section: str | None = None,
    ) -> None:
        """Write a dictionary to a configuration file in the specified format.

        Args:
            data: The dictionary to serialize.
            output_path: Path to the output file (str or Path).
            format: Optional format override ('yaml', 'json', 'toml'). If None,
                    format is determined from file extension.
            section: Optional section key to extract from the data dictionary.
                    If specified, only this section will be serialized.

        Raises:
            ValueError: If the file extension or specified format is not supported.
            KeyError: If the specified section doesn't exist in the data dictionary.
        """
        path_str, path_section = split_config_path(output_path)
        path = Path(path_str)

        if section:
            if section not in data:
                raise KeyError(f"Section '{section}' not found in configuration")
            data = data[section]

        if path_section is not None:
            if path_section not in data:
                raise KeyError(f"Section '{path_section}' not found in configuration")
            data = data[path_section]

        if format:
            file_format = format.lower()
        else:
            extension = path.suffix.lower()
            if extension in (".yaml", ".yml"):
                file_format = "yaml"
            elif extension == ".json":
                file_format = "json"
            elif extension == ".toml":
                file_format = "toml"
            else:
                raise ValueError(
                    f"Unsupported file extension: {extension}. "
                    f"Supported extensions are: .yaml, .yml, .json, .toml"
                )

        with open(path, "w") as f:
            if file_format == "yaml":
                _yaml_safe_dump(data, f)
            elif file_format == "json":
                json.dump(data, f, indent=2)
            elif file_format == "toml":
                f.write(toml.dumps(data))
            else:
                raise ValueError(
                    f"Unsupported format: {file_format}. Supported formats are: yaml, json, toml"
                )


def yaml_to_dict(yaml_str: str) -> dict[str, Any]:
    """Convert YAML string to Python dictionary."""
    return _yaml_safe_load(yaml_str)


def dict_to_yaml(data: dict[str, Any]) -> str:
    """Convert Python dictionary to YAML string."""
    return _yaml_safe_dump(data, default_flow_style=False)


def yaml_to_json(yaml_str: str) -> str:
    """Convert YAML string to JSON string."""
    data = yaml_to_dict(yaml_str)
    return json.dumps(data, indent=2)


def json_to_yaml(json_str: str) -> str:
    """Convert JSON string to YAML string."""
    data = json.loads(json_str)
    return dict_to_yaml(data)


def yaml_to_toml(yaml_str: str) -> str:
    """Convert YAML string to TOML string."""
    data = yaml_to_dict(yaml_str)
    return toml.dumps(data)


def toml_to_yaml(toml_str: str) -> str:
    """Convert TOML string to YAML string."""
    data = toml.loads(toml_str)
    return dict_to_yaml(data)


def json_to_toml(json_str: str) -> str:
    """Convert JSON string to TOML string."""
    data = json.loads(json_str)
    return toml.dumps(data)


def toml_to_json(toml_str: str) -> str:
    """Convert TOML string to JSON string."""
    data = toml.loads(toml_str)
    return json.dumps(data, indent=2)
