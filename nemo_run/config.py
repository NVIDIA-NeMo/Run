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

from __future__ import annotations

import copy
import dataclasses
import inspect
import os
import re
import sys
import typing
from pathlib import Path
from types import MappingProxyType, UnionType
from typing import (
    Any,
    Callable,
    Generic,
    Iterable,
    Optional,
    Type,
    TypeVar,
    Union,
    get_args,
    get_origin,
)

import fiddle as fdl
import fiddle._src.experimental.dataclasses as fdl_dc
import graphviz
from fiddle._src import config, daglish, daglish_extensions
from fiddle._src.casting import register_supported_cast
from fiddle._src.config import TypeOrCallableProducingT
from fiddle.graphviz import render, render_diff
from typing_extensions import Annotated, ParamSpec, Self

import nemo_run.exceptions as run_exceptions

Params = ParamSpec("Params")
ReturnType = TypeVar("ReturnType")

_T = TypeVar("_T")
_BuildableT = TypeVar("_BuildableT", bound=fdl.Buildable)

RECURSIVE_TYPES = (Union, Optional, UnionType)
_TRAVERSABLE_TYPES = (fdl.Config, fdl.Partial, dict, list, tuple, set)
_NEMORUN_HOME = os.environ.get("NEMORUN_HOME", os.path.expanduser("~/.nemo_run"))
RUNDIR_NAME = "nemo_run"
RUNDIR_SPECIAL_NAME = "/$nemo_run"
SCRIPTS_DIR = "scripts"

# Metadata keys
USE_WITH_RAY_CLUSTER_KEY = "use_with_ray_cluster"


def get_nemorun_home() -> str:
    """
    Get the current NEMORUN_HOME directory path.

    Returns:
        The path to the NEMORUN_HOME directory.
    """
    return _NEMORUN_HOME


def set_nemorun_home(path: str) -> None:
    """
    Set the NEMORUN_HOME directory path.

    Args:
        path: The new path for NEMORUN_HOME.
    """
    global _NEMORUN_HOME
    _NEMORUN_HOME = os.path.expanduser(path)


def get_type_namespace(typ: Type | Callable) -> str:
    """
    Get the namespace of a type or callable.

    Args:
        typ: The type or callable to get the namespace for.

    Returns:
        A string representing the namespace of the type or callable.

    Examples:
        >>> class MyClass:
        ...     pass
        >>> get_type_namespace(MyClass)
        'your_module.MyClass'
    """
    module = typ.__module__
    if module == "__main__":
        # Get the filename without extension
        main_module = sys.modules["__main__"]
        filename = os.path.basename(main_module.__file__)
        module = os.path.splitext(filename)[0]

    if isinstance(typ, fdl.Buildable):
        typ = typ.__fn_or_cls__

    _name = getattr(typ, "__qualname__", str(typ))
    if _name.startswith("ForwardRef"):
        _name = _name.split(".")[-1]
    return f"{module}.{_name}"


def _safe_get_type_hints(obj: Any) -> dict[str, Any]:
    try:
        return typing.get_type_hints(obj, include_extras=True)
    except Exception:
        return {}


def get_underlying_types(type_hint: typing.Any) -> set[Type]:
    origin = get_origin(type_hint)
    if origin is Annotated:
        args = get_args(type_hint)
        if args:
            return get_underlying_types(args[0])
    elif origin in (Union, UnionType):
        types_found: set[Type] = set()
        for arg in get_args(type_hint):
            types_found.update(get_underlying_types(arg))
        return types_found
    return {type_hint}


def from_dict(raw_data: dict | list | str | float | int | bool | None, cls: Type[_T]) -> _T:
    if raw_data is None:
        return None  # type: ignore

    underlying_types = [tp for tp in get_underlying_types(cls) if tp is not type(None)]
    if isinstance(raw_data, (dict, list)):
        assert len(underlying_types) == 1, (
            f"Unable to load {cls}. Nested union types are not currently supported."
        )
        cls = underlying_types[0]  # type: ignore

    if dataclasses.is_dataclass(cls) and isinstance(cls, type) and isinstance(raw_data, dict):
        type_hints = _safe_get_type_hints(cls)
        fields_dict = {
            f.name: from_dict(raw_data.get(f.name), type_hints.get(f.name, f.type))  # type: ignore
            for f in dataclasses.fields(cls)
            if f.init
        }
        return cls(**fields_dict)  # type: ignore
    elif isinstance(raw_data, dict) and get_origin(cls) is dict:
        args = get_args(cls)
        val_type = args[1] if len(args) == 2 else Any
        return {k: from_dict(v, val_type) for k, v in raw_data.items()}  # type: ignore
    elif isinstance(raw_data, list):
        origin = get_origin(cls)
        args = get_args(cls)
        if origin is list and args:
            return [from_dict(item, args[0]) for item in raw_data]  # type: ignore
        if origin is tuple and args:
            if len(args) == 2 and args[1] is Ellipsis:
                return tuple(from_dict(item, args[0]) for item in raw_data)  # type: ignore
            if len(args) == len(raw_data):
                return tuple(from_dict(item, t) for item, t in zip(raw_data, args))  # type: ignore
        if hasattr(cls, "__args__") and cls.__args__:  # type: ignore
            return [from_dict(item, cls.__args__[0]) for item in raw_data]  # type: ignore
        return raw_data  # type: ignore
    else:
        return raw_data  # type: ignore


def set_value(cfg: config.Buildable, key: str, value: Any) -> None:
    """Set an attribute's value.

    Args:
      cfg: A `fdl.Buildable` whose attribute is to be overridden.
      assignment: String representing attribute's override expression. Of the form
        `attribute=value`.
    """
    *parents, last = _parse_path(key)

    walk = typing.cast(Any, cfg)
    try:
        for parent in parents:
            walk = parent.follow(walk)
    except Exception as e:
        raise run_exceptions.SetValueError(f'Invalid path "{key}".') from e

    try:
        if isinstance(last, daglish.Attr):
            setattr(walk, last.name, value)
        elif isinstance(last, daglish.Key):
            walk[last.key] = value
        else:
            raise run_exceptions.SetValueError(f"Unexpected path element {last}.")
    except Exception as e:
        raise run_exceptions.SetValueError(f'Could not set "{key}" to "{value}".') from e


class _CloneAndFNMixin:
    def clone(self):
        """Returns a deep clone of the object."""
        return copy.deepcopy(self)

    def walk(self: _BuildableT, **kwargs) -> _BuildableT:  # type: ignore
        """
        Recursively applies a transformation function to attributes within the configuration object
        and its children that match the keys provided in kwargs. Attributes not listed in kwargs
        are not modified.

        Args:
            **kwargs (dict): A dictionary where keys are attribute names and values are functions
                             that take the current attribute value and return a new value.

        Returns
        -------
            Config: A new Config instance with selectively modified attributes.

        Examples
        --------
            >>> config = Config(model=ModelConfig(seq_length=128))
            >>> new_config = config.walk(seq_length=lambda cfg: cfg.seq_length * 2)
            >>> new_config.model.seq_length
            256
        """
        return _try_set_all(self, _walk=True, **kwargs)

    def broadcast(self: _BuildableT, **kwargs) -> _BuildableT:  # type: ignore
        """
        Sets new values to attributes within the configuration object and its children that match
        the keys provided in kwargs. Attributes not listed in kwargs are not modified.

        Args:
            **kwargs (dict): A dictionary where keys are attribute names and values are the new
                             values to be set.

        Returns
        -------
            Config: A new Config instance with selectively updated attributes.

        Examples
        --------
            >>> config = Config(model=ModelConfig(tensor_model_parallel_size=1))
            >>> new_config = config.broadcast(tensor_model_parallel_size=2)
            >>> new_config.model.tensor_model_parallel_size
            2
        """
        return _try_set_all(self, **kwargs)


class _VisualizeMixin:
    def visualize(self, **kwargs) -> graphviz.Graph:
        return render(self, **kwargs)

    def diff(self, old: Self, trim=True, **kwargs):
        return render_diff(old=old, new=self, trim=trim, **kwargs)

    def save_config_img(self, path_str: str) -> None:
        """
        Saves the configuration to a file.

        Args:
            path (str): The file path where the configuration should be saved.
            fdl_fn (Partial): The function descriptor library function to save.

        Example:
            >>> save_config_img("path/to/dir", some_fdl_fn)
        """
        path: Path = Path(path_str)

        if not path.suffix:
            path = path / "config.png"
        elif path.suffix != ".png":
            raise ValueError("The file extension must be .png")

        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("wb") as f:
            f.write(self.visualize().pipe("png"))

    def _repr_svg_(self):
        """Special method used by Jupyter to represent an object as SVG.

        Returns
        -------
            str: SVG representation of the Config object if Graphviz can render it.
            If Graphviz rendering fails or is not available, it returns None.
        """
        try:
            # Attempt to render using Graphviz and return SVG representation
            return self.visualize().pipe(format="svg").decode("utf-8")
        except Exception as e:
            # If rendering fails, log the exception or handle it as needed
            print(f"Graphviz rendering failed: {e}")
            return self.__repr__()


class Config(Generic[_T], fdl.Config[_T], _CloneAndFNMixin, _VisualizeMixin):
    """
    Wrapper around fdl.Config with nemo_run specific functionality.
    See `fdl.Config <https://fiddle.readthedocs.io/en/latest/api_reference/core.html#config>`_ for more.
    """

    def __init__(
        self,
        fn_or_cls: Union[fdl.Buildable[_T], TypeOrCallableProducingT[_T]],
        *args,
        bind_args: bool = True,
        **kwargs,
    ):
        # Handle dict types by converting to _kwargs_to_dict function
        if fn_or_cls == {} or (hasattr(fn_or_cls, "__origin__") and fn_or_cls.__origin__ is dict):
            fn_or_cls = dict  # type: ignore
            bind_args = False

        new_kwargs = kwargs
        if bind_args and not isinstance(fn_or_cls, fdl.Buildable):
            try:
                new_kwargs = _bind_args(fn_or_cls, *args, **kwargs)
            except Exception:
                new_kwargs = kwargs

        super().__init__(fn_or_cls, *args, **new_kwargs)

    @classmethod
    def __unflatten__(
        cls,
        values: Iterable[Any],
        metadata: config.BuildableTraverserMetadata,
    ):
        # If this is a dictionary config, reconstruct it with the arguments
        if metadata.fn_or_cls is dict:
            return cls(**metadata.arguments(values))
        return super().__unflatten__(values, metadata)


class Partial(Generic[_T], fdl.Partial[_T], _CloneAndFNMixin, _VisualizeMixin):
    """
    Wrapper around fdl.Partial with nemo_run specific functionality.
    See `fdl.Partial <https://fiddle.readthedocs.io/en/latest/api_reference/core.html#partial>`_ for more.
    """

    def __init__(
        self,
        fn_or_cls: Union[fdl.Buildable[_T], TypeOrCallableProducingT[_T]],
        *args,
        bind_args: bool = True,
        **kwargs,
    ):
        new_kwargs = kwargs
        if bind_args and not isinstance(fn_or_cls, fdl.Buildable):
            try:
                new_kwargs = _bind_args(fn_or_cls, *args, **kwargs)
            except Exception:
                new_kwargs = kwargs

        super().__init__(fn_or_cls, *args, **new_kwargs)


register_supported_cast(fdl.Config, Config)
register_supported_cast(fdl.Partial, Partial)
register_supported_cast(Config, Config)
register_supported_cast(Partial, Partial)


class ConfigurableMixin(_VisualizeMixin):
    """
    A mixin class that provides configuration and visualization functionality.

    This mixin adds methods for converting objects to Config instances,
    visualizing configurations, and comparing configurations.

    For classes that are not dataclasses, the `to_config` method needs to be
    overridden to provide custom conversion logic to Config instances.
    """

    def diff(self, old: Self, trim=True, **kwargs):
        """
        Generate a visual difference between this configuration and an old one.

        Args:
            old (Self): The old configuration to compare against.
            trim (bool, optional): Whether to trim unchanged parts. Defaults to True.
            **kwargs: Additional arguments to pass to render_diff.

        Returns:
            graphviz.Digraph: A graph representing the differences between configurations.
        """
        return render_diff(old=old.to_config(), new=self.to_config(), trim=trim, **kwargs)

    def to_config(self) -> Config[Self]:
        """
        Convert the current object to a Config instance.

        This method automatically converts dataclasses to Config instances.
        For classes that are not dataclasses, this method needs to be overridden
        to provide custom conversion logic.

        Returns:
            Config: A Config representation of the current object.

        Raises:
            NotImplementedError: If the object type cannot be converted to Config
                                 or if the method is not overridden for non-dataclass types.

        Note:
            For classes that are not dataclasses, you must override this method
            to define how the object should be converted to a Config instance.
        """
        if dataclasses.is_dataclass(self):
            try:
                return fdl.cast(
                    Config, fdl_dc.convert_dataclasses_to_configs(self, allow_post_init=True)
                )
            except Exception as e:
                raise NotImplementedError(
                    f"Cannot convert type {type(self)} to Config",
                    f"Please implement a method `to_config` on {type(self)}.",
                ) from e
        elif isinstance(self, (list, tuple, dict)):
            return self  # type: ignore
        else:
            raise NotImplementedError(
                f"Cannot convert type {type(self)} to Config. "
                f"Please override the `to_config` method for {type(self)}."
            )

    def _repr_svg_(self):
        """
        Generate an SVG representation of the object for Jupyter notebooks.

        Returns:
            str: SVG representation of the object if it can be rendered,
                 otherwise returns the string representation.
        """
        if isinstance(self, (list, tuple, dict)):
            try:
                return render(self).pipe(format="svg").decode("utf-8")
            except Exception as e:
                print(f"Graphviz rendering failed: {e}")
                return self.__repr__()

        return self.to_config()._repr_svg_()


@dataclasses.dataclass
class Script(ConfigurableMixin):
    """
    Dataclass to configure raw scripts.

    Examples:

    .. code-block:: python

        file_based_script = run.Script("./scripts/echo.sh")

        inline_script = run.Script(
            inline=\"\"\"
        env
        echo "Hello 1"
        echo "Hello 2"
        \"\"\"
        )

    """

    #: Path to your script
    path: str = ""
    #: Inline contents of the script. Either path or inline needs to be set.
    inline: str = ""
    #: Args to pass to your scripts, only applicable when path is set.
    args: list[str] = dataclasses.field(default_factory=list)
    #: Environment variables to set when running the script.
    env: dict[str, str] = dataclasses.field(default_factory=dict)
    #: Entrypoint to use, defaults to bash.
    entrypoint: str = "bash"
    #: Whether to use ``python -m`` when executing via python.
    m: bool = False

    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self):
        assert self.path or self.inline
        assert self.entrypoint, "Need to provide an entrypoint for script."
        if self.m:
            assert "python" in self.entrypoint, "-m can only be used with python"

    def get_name(self):
        if self.inline:
            name = self.inline.strip()[:10]
            return re.sub("[^0-9a-zA-Z]+", "_", name)
        else:
            return os.path.basename(self.path)

    def to_command(
        self,
        with_entrypoint: bool = False,
        filename: Optional[str] = None,
        is_local: bool = False,
        substitute_rundir_path: Optional[str] = None,
    ) -> list[str]:
        """Convert the script to a command.

        Args:
            with_entrypoint: If True, prepend the entrypoint to the command.
            filename: If provided, write the inline script to this file.
            is_local: If True, use the local filename in the command.
            substitute_rundir_path: If provided, substitute /{RUNDIR_NAME} paths
                with this path in the inline script content. Used for non-container
                mode where container paths need to be replaced with actual cluster paths.
        """
        if self.inline:
            if filename:
                os.makedirs(os.path.dirname(filename), exist_ok=True)
                inline_content = self.inline
                # Substitute /{RUNDIR_NAME} paths if specified (non-container mode)
                if substitute_rundir_path is not None:
                    inline_content = inline_content.replace(
                        f"/{RUNDIR_NAME}", substitute_rundir_path
                    )
                with open(filename, "w") as f:
                    f.write("#!/usr/bin/bash\n" + inline_content)
                # chmod with minimal +x permissions
                os.chmod(filename, os.stat(filename).st_mode | 0o755)

                if is_local:
                    cmd = [filename]
                else:
                    cmd = [os.path.join(f"/{RUNDIR_NAME}", SCRIPTS_DIR, Path(filename).name)]

                if with_entrypoint:
                    cmd = [self.entrypoint] + cmd

                return cmd

            inline = self.inline.replace('"', '\\"')
            cmd = ["-c", f'"{inline}"']
            if with_entrypoint:
                cmd = [self.entrypoint] + cmd

            return cmd

        args = [self.path] + self.args
        if self.m:
            cmd = ["-m"] + args
        else:
            cmd = args

        if with_entrypoint:
            if self.entrypoint:
                cmd = [self.entrypoint] + cmd
            else:
                raise ValueError("Cannot use with_entrypoint=True without specifying entrypoint")

        return cmd


# A type alias for an optional type that is annotated with a Config.
# This is useful for when you want to specify a type is Optional but
# always want to provide a default config.
OptionalDefaultConfig = Annotated[Optional[_T], Config[_T]]
OptionalDefaultPartial = Annotated[Optional[_T], Partial[_T]]


def _parse_path(path: str) -> daglish.Path:
    """Parses a path into a list of either attributes or index lookups."""
    if not path.startswith("[") and not path.startswith("."):
        path = f".{path}"  # Add a leading `.` to make parsing work properly.

    return daglish_extensions.parse_path(path)


def _bind_args(
    fn_or_cls: TypeOrCallableProducingT,
    *fn_args: fdl.Config | str | Callable,
    **fn_kwargs: fdl.Config | str | Callable,
) -> dict[str, fdl.Config | str | Callable]:
    sig = inspect.signature(fn_or_cls)
    params = sig.parameters

    if set(fn_kwargs) > set(params):
        raise TypeError(
            f"{set(fn_kwargs) - set(params)} does not exist as args in {fn_or_cls.__module__}:{fn_or_cls.__name__}. Please remove them."
        )

    final_args = _construct_args(fn_or_cls, params, fn_kwargs)
    final_args = fn_kwargs | final_args
    sig.bind(*fn_args, **final_args)
    return final_args


def _construct_args(
    fn_or_cls: TypeOrCallableProducingT,
    params: MappingProxyType[str, inspect.Parameter],
    kwargs: dict[str, fdl.Config | str | Callable],
):
    final_args = {}
    type_hints = _safe_get_type_hints(fn_or_cls)

    for name, parameter in params.items():
        arg = kwargs.get(name, None)

        if arg is not None:
            if dataclasses.is_dataclass(arg):
                final_args[name] = fdl.cast(
                    Config,
                    fdl_dc.convert_dataclasses_to_configs(arg, allow_post_init=True),
                )
            else:
                final_args[name] = arg
        else:
            annotation = type_hints.get(name, parameter.annotation)
            if get_origin(annotation) is Annotated:
                args = get_args(annotation)
                if len(args) > 1 and get_origin(args[0]) in (Union, UnionType):
                    inner_args = get_args(args[0])
                    non_none = [t for t in inner_args if t is not type(None)]
                    if type(None) in inner_args and len(non_none) == 1:
                        buildable = getattr(args[1], "__origin__", None)
                        if isinstance(buildable, type) and issubclass(buildable, fdl.Buildable):
                            final_args[name] = buildable(non_none[0])

    return final_args


ConfigT = TypeVar("ConfigT", Config, Partial)


def _collect_child_configs(value: Any, out: list[fdl.Config | fdl.Partial]) -> None:
    if isinstance(value, (fdl.Config, fdl.Partial)):
        out.append(value)
    elif isinstance(value, dict):
        for item in value.values():
            if isinstance(item, _TRAVERSABLE_TYPES):
                _collect_child_configs(item, out)
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            if isinstance(item, _TRAVERSABLE_TYPES):
                _collect_child_configs(item, out)


_POSITIONAL_ONLY_KINDS = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.VAR_POSITIONAL)


def _has_config_attr(node: fdl.Config | fdl.Partial, name: str) -> bool:
    """Check whether *name* is readable/settable on *node* without formatting repr(node)."""
    node_dict = object.__getattribute__(node, "__dict__")
    arguments = node_dict.get("__arguments__")
    if arguments is None:
        return False
    if name in arguments:
        return True
    sig_info = node_dict.get("__signature_info__")
    param = sig_info.parameters.get(name) if sig_info is not None else None
    if param is None or param.kind in _POSITIONAL_ONLY_KINDS:
        return False
    try:
        getattr(node, name)
        return True
    except (AttributeError, ValueError, RecursionError):
        return False


def _try_set_all(config: _BuildableT, _walk: bool = False, **kwargs) -> _BuildableT:
    visited: set[int] = set()
    stack: list[fdl.Config | fdl.Partial] = [config]
    child_configs: list[fdl.Config | fdl.Partial] = []

    while stack:
        node = stack.pop()
        node_id = id(node)
        if node_id in visited:
            continue
        visited.add(node_id)

        arguments = object.__getattribute__(node, "__dict__").get("__arguments__")
        if arguments is None:
            continue

        for key, val in kwargs.items():
            if _has_config_attr(node, key):
                _val = val(node) if _walk else val
                setattr(node, key, _val)

        child_configs.clear()
        for attr_val in arguments.values():
            if isinstance(attr_val, _TRAVERSABLE_TYPES):
                _collect_child_configs(attr_val, child_configs)
        for child in reversed(child_configs):
            if id(child) not in visited:
                stack.append(child)

    return config
