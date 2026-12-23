"""Run storage methods from a local SGLang 0.5.6 wheel without importing CUDA."""
import ast
import importlib
import logging
from pathlib import Path
import sys
import threading
import time
from types import ModuleType
from typing import List, Optional

import torch

logger = logging.getLogger(__name__)


def package(name, path):
    module = ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module
    if "." in name:
        parent, attr = name.rsplit(".", 1)
        setattr(sys.modules[parent], attr, module)
    return module


def methods(path, classes, **dependencies):
    # Avoid initializing device streams, attention kernels and distributed groups.
    # Compile only the pinned CPU routines; fail if a method disappears.
    tree = ast.parse(path.read_text(), filename=str(path))
    selected = []
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or node.name not in classes:
            continue
        names = classes[node.name]
        if names:
            node.bases = []
            node.body = [fn for fn in node.body if isinstance(fn, ast.FunctionDef)
                         and fn.name in names]
            if {fn.name for fn in node.body} != set(names):
                raise RuntimeError(f"unexpected API: {node.name}")
        selected.append(node)
    if len(selected) != len(classes):
        raise RuntimeError(f"unexpected classes: {path}")
    tree.body = selected
    namespace = dict(globals(), **dependencies)
    exec(compile(tree, str(path), "exec"), namespace)
    return [namespace[name] for name in classes]


def load(root):
    sg = package("sglang", Path(root))
    sg.__version__ = importlib.import_module("sglang.version").__version__
    if sg.__version__ != "0.5.6":
        raise RuntimeError("use the SGLang 0.5.6 source directory")
    srt = Path(root) / "srt"
    mem = srt / "mem_cache"
    package("sglang.srt", srt)
    package("sglang.srt.mem_cache", mem)
    package("sglang.srt.mem_cache.memory_pool_host", mem).HostKVCache = object
    package("sglang.srt.mem_cache.storage", mem / "storage")
    api = importlib.import_module("sglang.srt.mem_cache.hicache_storage")
    factory = importlib.import_module("sglang.srt.mem_cache.storage.backend_factory")
    global HiCacheStorageExtraInfo
    HiCacheStorageExtraInfo = api.HiCacheStorageExtraInfo
    pool, = methods(mem / "memory_pool_host.py", {
        "MHATokenToKVPoolHost": ("get_data_page", "get_dummy_flat_data_page", "get_page_buffer_meta",
                                 "set_from_flat_data_page")})
    save, get, control = methods(srt / "managers" / "cache_controller.py", {
        "StorageOperation": None, "PrefetchOperation": None,
        "HiCacheController": ("_page_backup", "_storage_hit_query", "_page_transfer",
                              "_generic_page_set", "_generic_page_get",
                              "_page_set_zero_copy", "_page_get_zero_copy",
                              "terminate_prefetch", "append_host_mem_release")})
    return api, factory.StorageBackendFactory, pool, save, get, control
