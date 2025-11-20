try:
    import os
    import nvidia.cublas.lib
    import nvidia.cudnn.lib

    cublas_path = os.path.dirname(nvidia.cublas.lib.__file__)
    cudnn_path = os.path.dirname(nvidia.cudnn.lib.__file__)
    print(f"{cublas_path}:{cudnn_path}")
    os.environ["LD_LIBRARY_PATH"] = f"{cublas_path}:{cudnn_path}"
    os.environ["MV_LOG_LEVEL"] = "TRACE"
except ModuleNotFoundError:
    pass
