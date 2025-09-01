import gc
import inspect
import logging
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Union

import psutil
import torch
from torch import nn


def clean_mem():
    # import gc
    # import os
    # import sys
    # import time
    # import traceback

    # import psutil
    # import torch

    process = psutil.Process(os.getpid())

    # Measure RAM before cleanup
    ram_before = process.memory_info().rss / (1024**2)  # in MB

    # Measure GPU before cleanup
    if torch.cuda.is_available():
        gpu_alloc_before = torch.cuda.memory_allocated() / (1024**2)  # in MB
        gpu_reserved_before = torch.cuda.memory_reserved() / (1024**2)  # in MB
    else:
        gpu_alloc_before = gpu_reserved_before = 0

    # clean all traceback
    if hasattr(sys, "last_traceback"):
        traceback.clear_frames(sys.last_traceback)
        delattr(sys, "last_traceback")
    if hasattr(sys, "last_type"):
        delattr(sys, "last_type")
    if hasattr(sys, "last_value"):
        delattr(sys, "last_value")

    # clean all ipython history
    if "get_ipython" in globals():
        try:
            from IPython import get_ipython

            ip = get_ipython()
            user_ns = ip.user_ns
            ip.displayhook.flush()
            pc = ip.displayhook.prompt_count + 1
            for n in range(1, pc):
                user_ns.pop("_i" + repr(n), None)
            user_ns.update(dict(_i="", _ii="", _iii=""))
            hm = ip.history_manager
            hm.input_hist_parsed[:] = [""] * pc
            hm.input_hist_raw[:] = [""] * pc
            hm._i = hm._ii = hm._iii = hm._i00 = ""
        except Exception as e:
            print("ipython mem could not be cleared")

    # do a garbage collection and flush cuda cache
    gc.collect()
    torch.cuda.empty_cache()

    # Give system a small moment to settle (helps RAM measurement be more accurate)
    time.sleep(0.1)

    # Measure RAM after cleanup
    ram_after = process.memory_info().rss / (1024**2)  # in MB

    # Measure GPU after cleanup
    if torch.cuda.is_available():
        gpu_alloc_after = torch.cuda.memory_allocated() / (1024**2)  # in MB
        gpu_reserved_after = torch.cuda.memory_reserved() / (1024**2)  # in MB
    else:
        gpu_alloc_after = gpu_reserved_after = 0

    # Report freed memory
    print(
        f"RAM freed: {ram_before - ram_after:.2f} MB ({ram_before:.2f} -> {ram_after:.2f})"
    )
    if torch.cuda.is_available():
        print(
            f"GPU allocated freed: {gpu_alloc_before - gpu_alloc_after:.2f} MB ({gpu_alloc_before:.2f} -> {gpu_alloc_after:.2f})"
        )
        print(
            f"GPU reserved freed: {gpu_reserved_before - gpu_reserved_after:.2f} MB ({gpu_reserved_before:.2f} -> {gpu_reserved_after:.2f})"
        )
    else:
        print("No GPU detected.")


def create_logger(
    name: str = "main",
    log_level: str = "INFO",
    log_file: Optional[Union[str, Path]] = None,
    log_dir: Optional[Union[str, Path]] = "logs",
    console_output: bool = True,
    file_output: bool = True,
    format_string: Optional[str] = None,
    max_bytes: int = 10_000_000,  # 10MB
    backup_count: int = 5,
    include_timestamp_in_filename: bool = True,
) -> logging.Logger:
    """
    Create a fully featured logger
    Parameters
    ----------
    name : str, optional
        Logger name, by default "main"
    log_level : str, optional
        Logging level ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
        by default "INFO"
    log_file : str or Path, optional
        Specific log file path. If None, auto-generates based on name and timestamp
    log_dir : str or Path, optional
        Directory for log files, by default "logs"
    console_output : bool, optional
        Whether to output logs to console, by default True
    file_output : bool, optional
        Whether to output logs to file, by default True
    format_string : str, optional
        Custom log format string, by default None (uses comprehensive format)
    max_bytes : int, optional
        Maximum log file size before rotation, by default 10MB
    backup_count : int, optional
        Number of backup log files to keep, by default 5
    include_timestamp_in_filename : bool, optional
        Whether to include timestamp in log filename, by default True

    Returns
    -------
    logging.Logger
        Configured logger instance ready for use
    """

    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, log_level.upper()))

    # Clear existing handlers to avoid duplication
    logger.handlers.clear()

    # Default comprehensive format for ML workflows
    if format_string is None:
        format_string = "%(asctime)s | %(name)s | %(levelname)s | %(message)s"

    formatter = logging.Formatter(format_string, datefmt="%Y-%m-%d %H:%M:%S")

    # Console handler
    if console_output:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(getattr(logging, log_level.upper()))
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    # File handler with rotation
    if file_output:
        # Create log directory
        if log_dir:
            log_dir = Path(log_dir)
            log_dir.mkdir(exist_ok=True)

        # Generate log filename
        if log_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            if include_timestamp_in_filename:
                log_filename = f"{name}_{timestamp}.log"
            else:
                log_filename = f"{name}.log"
            log_file = log_dir / log_filename if log_dir else Path(log_filename)
        else:
            log_file = Path(log_file)
            if log_dir and not log_file.is_absolute():
                log_file = Path(log_dir) / log_file

        # Create rotating file handler
        from logging.handlers import RotatingFileHandler

        file_handler = RotatingFileHandler(
            log_file, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8"
        )
        file_handler.setLevel(getattr(logging, log_level.upper()))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    # Log logger creation
    logger.info(f"Logger '{name}' created successfully")
    logger.info(f"Log level: {log_level}")
    if file_output:
        logger.info(f"Log file: {log_file}")

    return logger


def get_ram_usage():
    process = psutil.Process()
    return process.memory_info().rss  # bytes


def free_vars(
    vars_to_delete: List[Union[str, object]],
    namespace: Optional[dict] = None,
    try_gpu: bool = True,
    logger=None,
):
    """
    Deletes variables by name or reference, frees RAM and GPU (PyTorch) memory,
    logs actions via logger if provided.

    Args:
      vars_to_delete: list of variable names (str) or object refs
      namespace: dict to remove names from (defaults to caller's globals())
      try_gpu: clear GPU memory for torch objects
      logger: logging object or None (use print)
    Returns:
      (freed_ram_bytes, freed_gpu_bytes)
    """
    # Setup logger if not provided
    if logger is None:

        def logger(msg):
            print(msg)

    else:
        logger = logger.info

    # Automatic namespace resolution
    if namespace is None:
        # Get frame of the caller, locals then globals
        frame = inspect.currentframe().f_back
        namespace = frame.f_globals

    before_ram = get_ram_usage()
    try:
        import torch
    except ImportError:
        torch = None

    freed_gpu_bytes = 0
    torch_objs = []
    deleted = []

    for var in vars_to_delete:
        if isinstance(var, str):
            obj = namespace.get(var, None)
            if obj is not None:
                deleted.append(var)
                if torch and try_gpu:
                    torch_objs.append(obj)
                del namespace[var]
                logger(f"Deleted variable '{var}'")
            else:
                logger(f"Variable '{var}' not found in namespace")
        else:
            # Try to remove all names referencing the object
            names = [n for n, v in namespace.items() if v is var]
            for n in names:
                del namespace[n]
                deleted.append(n)
                logger(f"Deleted variable '{n}' (by reference)")
            if not names:
                logger(
                    f"Could not find a variable name for object {var!r}, may not be deleted"
                )
            if torch and try_gpu:
                torch_objs.append(var)

    if torch and try_gpu and torch_objs and torch.cuda.is_available():
        before_gpu = torch.cuda.memory_allocated()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        after_gpu = torch.cuda.memory_allocated()
        freed_gpu_bytes = after_gpu - before_gpu
        logger(f"GPU memory freed: {freed_gpu_bytes/(1024**2):.2f} MB")
    # Always run gc
    gc.collect()
    after_ram = get_ram_usage()
    freed_ram_bytes = after_ram - before_ram
    logger(f"RAM memory freed: {freed_ram_bytes/(1024**2):.2f} MB")
    clean_mem()
    # return freed_ram_bytes, freed_gpu_bytes


def summary(
    model: nn.Module,
    input_size=None,
    input_data=None,
    device="cpu",
    depth=-1,
    precision="32",
):
    """
    Concise tree + parameter stats for a PyTorch model.
    Pure PyTorch (no external deps).
    Adds output shape tracking with minimal changes.
    """
    if input_size is None and input_data is not None:
        input_size = input_data.shape

    def get_precision_bytes(precision):
        """Get bytes per parameter based on precision"""
        precision = str(precision).lower()
        if precision in ["64", "64-true"]:
            return 8  # Double precision
        elif precision in ["32", "32-true"]:
            return 4  # Full precision
        elif precision in ["16", "16-mixed"]:
            return 2  # 16bit mixed precision
        elif precision in ["bf16", "bf16-mixed"]:
            return 2  # bfloat16 mixed precision
        else:
            return 4  # Default to full precision

    def get_max_depth(module, current_depth=0):
        """Calculate maximum depth of module tree"""
        children = list(module.named_children())
        if not children:
            return current_depth
        return max(get_max_depth(child, current_depth + 1) for _, child in children)

    def compute_effective_depth(depth, max_depth):
        """Convert negative depths to effective positive depths"""
        if depth >= 0:
            return depth
        else:
            # depth < 0 means full depth minus abs(depth + 1)
            return max(max_depth + depth + 1, 0)  # floor at 0

    def align_columns(
        lines, sep, names=["model", "#params", "w&b_shape", "in shape", "out shape"]
    ):
        """Align #params and shapes columns with optional in/out shapes"""
        parsed_lines = []
        max_cols = 0
        max_lens = [0] * len(names)  # max length for each column

        # Parse all lines and find max columns
        for line in lines:
            parts = line.split(sep)
            parts = [p.strip() for p in parts]
            max_cols = max(max_cols, len(parts))
            # Normalize to max columns
            while len(parts) < len(names):
                parts.append("")
            parsed_lines.append(parts)

            # Update max lengths for each column
            for i in range(min(len(parts), len(names))):
                max_lens[i] = max(max_lens[i], len(parts[i]))

        # Determine actual number of columns to use
        actual_cols = min(max_cols, len(names))

        # Build header using only the needed column names
        header_parts = [names[i].ljust(max_lens[i]) for i in range(actual_cols)]
        header = "  ".join(header_parts)

        # Build separator line
        separator_parts = ["=" * max_lens[i] for i in range(actual_cols)]
        separator = "  ".join(separator_parts)

        aligned_lines = [header, separator]

        # Build aligned data lines
        for parts in parsed_lines:
            line_parts = [parts[i].ljust(max_lens[i]) for i in range(actual_cols)]
            line = "  ".join(line_parts)
            aligned_lines.append(line)

        return aligned_lines

    def pretty_size(bytes_num):
        """Convert bytes to human readable format (B/KB/MB/GB/TB)"""
        for unit in ["B", "KB", "MB", "GB", "TB"]:
            if bytes_num < 1024 or unit == "TB":
                return f"{bytes_num:.2f} {unit}"
            bytes_num /= 1024

    def count_params(module):
        total = sum(p.numel() for p in module.parameters())
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        return total, trainable

    total_params, trainable_params = count_params(model)

    def get_module_info(module):
        # get weight and bias tensor shapes too
        weight_shape = None
        bias_shape = None
        if hasattr(module, "weight"):
            try:
                weight_shape = tuple(module.weight.shape)
            except Exception as e:
                weight_shape = None
        if hasattr(module, "bias"):
            try:
                bias_shape = tuple(module.bias.shape)
            except Exception as e:
                bias_shape = None
        # Get constructor args from repr and clean it up
        repr_str = module.__repr__()
        if "(" in repr_str:
            class_name = repr_str.split("(")[0]
            # # Extract parameters from repr
            # if "\n" in repr_str:
            #     # Multi-line repr - get the parameters
            #     lines = repr_str.split("\n")
            #     params = []
            #     for line in lines[1:-1]:  # Skip first and last line
            #         line = line.strip()
            #         if ":" not in line and "=" in line:  # Constructor parameters
            #             params.append(line)
            #     if params:
            #         param_str = ", ".join(params)
            #         result = f"{class_name}({param_str})"
            #         if result.endswith("("):
            #             result = result[:-1]
            #         return result, weight_shape, bias_shape
            # first_line = repr_str.split("\n")[0]
            # if first_line.endswith("("):
            #     first_line = first_line[:-1]
            # return first_line, weight_shape, bias_shape
            # # return class_name
        # return repr_str, weight_shape, bias_shape
        return class_name, weight_shape, bias_shape

    # Store output shapes by module
    output_shapes = {}
    input_shapes = {}

    # Hook to save output shape
    def hook_fn(module, in_data, out_data):
        if isinstance(in_data, (tuple, list)):
            try:
                shapes = [
                    tuple(o.shape) if hasattr(o, "shape") else str(type(o))
                    for o in in_data
                ]
                input_shapes[module] = shapes if len(shapes) > 1 else shapes[0]
            except:
                input_shapes[module] = ""
        else:
            input_shapes[module] = (
                tuple(in_data.shape) if hasattr(in_data, "shape") else ""
            )
        if isinstance(out_data, (tuple, list)):
            try:
                shapes = [
                    tuple(o.shape) if hasattr(o, "shape") else str(type(o))
                    for o in out_data
                ]
                output_shapes[module] = shapes if len(shapes) > 1 else shapes[0]
            except:
                output_shapes[module] = ""
        else:
            output_shapes[module] = (
                tuple(out_data.shape) if hasattr(out_data, "shape") else ""
            )

    # Register hooks on leaf modules only
    hooks = []
    for mod in model.modules():
        # if mod != model:
        hooks.append(mod.register_forward_hook(hook_fn))

    # Run forward pass if input_size provided
    if input is not None:
        import torch

        model.eval()
        device_obj = torch.device(device)
        model.to(device_obj)
        # dummy_input = torch.zeros((1, *input_size), device=device_obj)
        try:
            with torch.no_grad():
                model(input_data.to(device_obj))
        except:
            pass

    def _print(
        module,
        prefix="",
        is_root=False,
        print_func=print,
        sep="  \t ",
        depth=-1,
        current_depth=1,
    ):
        if depth == 0:
            return
        children = list(module.named_children())
        current_depth_index = 1
        for i, (name, child) in enumerate(children):
            index_str = f"[{current_depth} - {current_depth_index}]"
            current_depth_index += 1
            is_last = i == len(children) - 1
            branch = "└─ " if is_last else "├─ "
            total, trainable = count_params(child)
            # Check if this child has repeated modules in its repr
            repeated_info = ""
            child_repr = child.__repr__()
            if "\n" in child_repr:
                lines = child_repr.split("\n")
                for line in lines:
                    if "x " in line and "(" in line and ")" in line and ":" in line:
                        # Extract the "(0-3): 4 x ModuleName" part
                        repeated_part = line.strip(" ").rstrip("(")
                        if "x " in repeated_part:
                            repeated_info = f" [{repeated_part}]"
                            break
            # Get detailed module info
            module_info, weight_shape, bias_shape = get_module_info(child)

            # Add shape info if available
            shape_info = f"{sep}"
            wandb_shape_infos = []
            if weight_shape is not None:
                wandb_shape_infos.append(f"w: {weight_shape}")
            if bias_shape is not None:
                wandb_shape_infos.append(f"b: {bias_shape}")
            if len(wandb_shape_infos) > 0:
                shape_info += ", ".join(wandb_shape_infos)
            else:
                shape_info += "  "
            if child in output_shapes:
                # shape = output_shapes[child]
                shape_info += f"{sep}{input_shapes[child]}{sep}{output_shapes[child]}"
            line = f"{prefix}{branch}{name}: {module_info}{repeated_info} {index_str}"
            if total > 0:
                line += f"{sep}{total:,}"
            else:
                line += f"{sep} "
            line += shape_info
            print_func(line)
            extension = "    " if is_last else "│   "
            _print(
                child,
                prefix + extension,
                print_func=print_func,
                sep=sep,
                depth=(depth - 1 if depth > 0 else -1),
                current_depth=current_depth + 1,
            )

    # Calculate model size estimates
    param_bytes = total_params * 4
    # Root
    # Collect all lines first for alignment
    lines = []

    def capture_print(line):
        lines.append(line)

    # Root
    sep = "  \t "
    root_info = get_module_info(model)
    lines.append(f"{root_info} | {total_params:,} params")
    max_depth = get_max_depth(model)
    effective_depth = compute_effective_depth(depth, max_depth)
    _print(
        model,
        is_root=True,
        print_func=capture_print,
        sep=sep,
        depth=effective_depth,
        current_depth=1,
    )

    # Align and print
    for line in align_columns(lines, sep=sep):
        print(line)

    print(f"\nParameter count statistics:\n==========================")
    print(f"Total params: {total_params:,}")
    print(f"Trainable params: {trainable_params:,}")
    print(f"Non-trainable params: {total_params - trainable_params:,}")
    print(f"\nMemory footprint statistcs:\n==========================")
    # If input_size provided, estimate memory sizes
    bytes_per_param = get_precision_bytes(precision)
    if input_size:
        # Calculate input size in bytes
        input_elements = 1
        for dim in input_size:
            input_elements *= dim
        input_bytes = input_elements * bytes_per_param

        # Calculate memory components
        param_bytes = total_params * bytes_per_param
        optimizer_bytes = param_bytes * 3  # AdamW uses ~3x param memory
        forward_pass_bytes = param_bytes * 2  # Forward/backward pass estimate
        total_bytes = input_bytes + param_bytes + optimizer_bytes + forward_pass_bytes

        print(f"Input size: {pretty_size(input_bytes)}")
        print(f"Forward/backward pass size: {pretty_size(forward_pass_bytes)}")
        print(f"Params size: {pretty_size(param_bytes)}")
        print(f"Optimizer states (AdamW): {pretty_size(optimizer_bytes)}")
        print(f"Estimated Total Size: {pretty_size(total_bytes)}")
    else:
        # Show params size even without input_size
        param_bytes = total_params * bytes_per_param
        optimizer_bytes = param_bytes * 3  # AdamW optimizer states
        print(f"Params size: {pretty_size(param_bytes)}")
        print(f"Optimizer states (AdamW): {pretty_size(optimizer_bytes)}")

    # Clean up hooks
    for hook in hooks:
        hook.remove()
