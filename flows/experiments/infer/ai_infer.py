import os
import time
import cupy as cp
import cv2

from app.ai.pipelines.fastflow_infers import FastFlowInfer
from app.core.datatypes import InferSetting, HeatMapConfig, ObjectData
from app.core.enums import LearnMethod
from app.utils import common


def run():
    img_dir = r"C:\Users\doandv\Desktop\DIM\2910\Dataset\Images"
    save_dir = r"C:\Users\doandv\Desktop\DIM\2910\Results\0411"
    m1_weight_path = r"C:\Users\doandv\Desktop\DIM\2910\Weights\tile_ip_448_pt_448.pth"
    # init infer
    infer_settings = InferSetting(
        learn_method=LearnMethod.PATCH,
        m1_input_size=448,
        m1_patch_size=448,
        backbone='wide_resnet50_2',
        m2_input_size=448,
        m2_patch_size=448,
        m1_weight_path=m1_weight_path,
        m2_weight_path=None,

    )
    heatmap_config = HeatMapConfig()
    fast_flow_infer = FastFlowInfer(
        infer_settings,
        heatmap_config=heatmap_config,
    )
    # image
    img_paths = []
    common.files_from_directory(img_paths, img_dir, '.png')
    for i, img_path in enumerate(img_paths):
        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        img_gpu = cp.asarray(img)
        obj_data = ObjectData(
            obj_id=i,
        )
        s_time = time.time()
        fast_flow_infer.process_heatmap(obj_data, img_gpu)
        end_time = time.time()
        process_time = (end_time - s_time) * 1000
        print(f"{os.path.basename(img_path)}\t{process_time:.3f}ms")


if __name__ == '__main__':
    try:
        run()
    except Exception as e:
        print(e)
        raise e
    finally:
        print('Done')
        exit(0)
