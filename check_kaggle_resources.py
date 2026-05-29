import os
import sys
import subprocess
import platform

print("=" * 60)
print("Kaggle Notebook 资源检测")
print("=" * 60)

print(f"\nPython: {sys.version}")
print(f"OS: {platform.system()} {platform.release()}")

print(f"\n{'='*60}")
print("CPU")
print("=" * 60)
try:
    import psutil
    print(f"物理核心: {psutil.cpu_count(logical=False)}")
    print(f"逻辑核心: {psutil.cpu_count(logical=True)}")
    freq = psutil.cpu_freq()
    if freq:
        print(f"主频: {freq.max:.0f} MHz")
except ImportError:
    print(f"逻辑核心: {os.cpu_count()}")
    print("pip install psutil 可获取更多信息")

print(f"\n{'='*60}")
print("内存")
print("=" * 60)
try:
    import psutil
    mem = psutil.virtual_memory()
    print(f"总内存: {mem.total / (1024**3):.1f} GB")
    print(f"可用内存: {mem.available / (1024**3):.1f} GB")
    print(f"使用率: {mem.percent:.1f}%")
except ImportError:
    pass

try:
    with open("/proc/meminfo") as f:
        for line in f:
            if "MemTotal" in line:
                kb = int(line.split()[1])
                print(f"总内存: {kb / (1024**2):.1f} GB")
                break
except Exception:
    pass

print(f"\n{'='*60}")
print("磁盘")
print("=" * 60)
try:
    import shutil
    for path in ["/kaggle", "/tmp", "/"]:
        try:
            usage = shutil.disk_usage(path)
            print(f"{path}: 总量 {usage.total/(1024**3):.1f} GB, "
                  f"已用 {usage.used/(1024**3):.1f} GB, "
                  f"可用 {usage.free/(1024**3):.1f} GB")
        except Exception:
            pass
except ImportError:
    pass

print(f"\n{'='*60}")
print("GPU")
print("=" * 60)

cuda_available = False
try:
    import torch
    cuda_available = torch.cuda.is_available()
    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA可用: {cuda_available}")
    if cuda_available:
        print(f"CUDA版本: {torch.version.cuda}")
        print(f"GPU数量: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"\n  GPU {i}: {torch.cuda.get_device_name(i)}")
            props = torch.cuda.get_device_properties(i)
            print(f"    显存: {props.total_memory / (1024**3):.1f} GB")
            print(f"    CUDA Capability: {props.major}.{props.minor}")
            print(f"    多处理器数: {props.multi_processor_count}")
except ImportError:
    print("PyTorch 未安装")

try:
    import tensorflow as tf
    gpus = tf.config.list_physical_devices('GPU')
    print(f"TensorFlow版本: {tf.__version__}")
    print(f"TF GPU: {len(gpus)}")
    for g in gpus:
        print(f"  {g}")
except ImportError:
    print("TensorFlow 未安装")

try:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,utilization.gpu",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=5
    )
    if result.returncode == 0:
        print("nvidia-smi:")
        for line in result.stdout.strip().split("\n"):
            parts = [p.strip() for p in line.split(",")]
            print(f"  GPU: {parts[0]}")
            print(f"    总显存: {int(parts[1])/1024:.1f} GB")
            print(f"    空闲显存: {int(parts[2])/1024:.1f} GB")
            print(f"    GPU利用率: {parts[3]}%")
except Exception:
    if not cuda_available:
        print("无 NVIDIA GPU 或驱动")

print(f"\n{'='*60}")
print("Kaggle 环境")
print("=" * 60)
for var in ["KAGGLE_GPU_COUNT", "KAGGLE_KERNEL_RUN_TYPE",
            "KAGGLE_DATA_PROXY_URL", "KAGGLE_COMPETITION",
            "KAGGLE_USER_NAME"]:
    val = os.environ.get(var, "未设置")
    print(f"  {var} = {val}")

internet_off = os.environ.get("KAGGLE_DATA_PROXY_URL") is None and \
              not os.path.exists("/kaggle/working/.internet_on")
print(f"\n  网络状态: {'禁用' if internet_off else '可用'}")

print(f"\n{'='*60}")
print("关键 Python 库")
print("=" * 60)
for lib in ["numpy", "pandas", "lightgbm", "xgboost", "sklearn",
            "scipy", "matplotlib", "seaborn", "torch", "tensorflow"]:
    try:
        mod = __import__(lib)
        ver = getattr(mod, "__version__", "?")
        print(f"  {lib}: {ver}")
    except ImportError:
        print(f"  {lib}: 未安装")
